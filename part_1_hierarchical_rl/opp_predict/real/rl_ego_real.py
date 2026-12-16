"""ROS 2 node for the REAL car: the trained RL policy against ONE opponent seen by the camera.

    python3 -m opp_predict.real.rl_ego_real --ros-args -p model:=/path/to/pilot_v2.zip
"""
from __future__ import annotations

import math

import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from geometry_msgs.msg import PointStamped, PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Empty, String
from visualization_msgs.msg import MarkerArray

from ..controllers import CAR_LENGTH, OffsetPurePursuit, lane_change_guard, lateral_speed, safety_speed_cap
from ..prediction.camera import CameraConfig, CameraSensor
from ..ros.rl_ego import RLEgoNode
from ..ros.world import LR, RosWorld, resample_scan, yaw_from_quat
from ..tactical_env import LANES
from .real_predictor import RealPFPredictor


class RealWorld(RosWorld):
    """RosWorld with one opponent whose state comes from the filter, not from odometry."""

    def __init__(self):
        super().__init__(n_opponents=1)
        self.have_scan = False
        self.v_meas = 0.0

    def ready(self) -> bool:
        return self.cars[0] is not None and self.have_scan


class RLEgoReal(Node):
    def __init__(self):
        super().__init__("opp_predict_rl_ego_real")
        for name, default in (("model", ""), ("pf_models", "pure_pursuit,rrt"), ("opp_speed", 2.5),
                              ("speed_scale", 1.0), ("max_speed", 4.0), ("rate", 20.0), ("seed", 0),
                              ("pose_topic", "/pf/pose/odom"), ("pose_type", "odom"), ("pose_offset", 0.0),
                              ("speed_topic", "/odom"), ("scan_topic", "/scan"),
                              ("det_topic", "/opp_detection"), ("drive_topic", "/drive"),
                              ("fov_deg", 69.0), ("cam_range", 12.0), ("sigma_pos", 0.3), ("smooth", 0.3),
                              ("acc_gap", 0.9), ("acc_k", 1.5),
                              ("lane_frac", 0.6), ("lane_margin", 0.3), ("accel", 0.0), ("acc_bias", 0.0), ("pass_commit", 0), ("pass_hold", 0.0),
                              # low-level pure pursuit tuning for the real car (see README)
                              ("ld0", 0.6), ("ld_k", 0.3), ("ld_min", 1.0), ("ld_max", 2.0),
                              ("latency", 0.1), ("steer_gain", 1.0), ("steer_alpha", 0.7)):
            self.declare_parameter(name, default)
        gp = lambda k: self.get_parameter(k).value  # noqa: E731

        self.world = w = RealWorld()
        self.perfect = False
        self.camera = CameraSensor(CameraConfig(fov_deg=float(gp("fov_deg")), max_range=float(gp("cam_range"))))
        self.provider = RealPFPredictor([m.strip() for m in gp("pf_models").split(",") if m.strip()],
                                        opp_speed=float(gp("opp_speed")), seed=int(gp("seed")),
                                        sigma_pos=float(gp("sigma_pos")), smooth=float(gp("smooth")))
        self.provider.reset()
        self.speed_scale, self.max_speed = float(gp("speed_scale")), float(gp("max_speed"))
        self.pose_offset = float(gp("pose_offset"))
        self.get_logger().info(f"particle filter models: {self.provider.use_models}, "
                               f"speed x{self.speed_scale:g} (cap {self.max_speed:g} m/s)")

        self.model = None
        if gp("model") and gp("model") != "none":
            from ..rl.load import load_policy
            self.model = load_policy(gp("model"))
            self.get_logger().info(f"policy: {gp('model')}")
        else:
            self.get_logger().info("no model given: 'follow' policy")

        self.tracker = OffsetPurePursuit(w.ref)
        # lookahead = clip(ld0 + ld_k * v, ld_min, ld_max); training used 0.35, 0.18, 0.5, 1.5
        self.tracker.LD0, self.tracker.LD_K = float(gp("ld0")), float(gp("ld_k"))
        self.tracker.LD_MIN, self.tracker.LD_MAX = float(gp("ld_min")), float(gp("ld_max"))
        self.latency = float(gp("latency"))
        self.steer_gain = float(gp("steer_gain"))    # < 1 softens the steering
        self.steer_alpha = float(gp("steer_alpha"))
        self.steer_out = 0.0
        # ACC: target bumper gap acc_gap m, closing speed acc_k * (gap - acc_gap) (training: 0.9, 1.5)
        self.acc_gap, self.acc_k = float(gp("acc_gap")), float(gp("acc_k"))
        # passing lanes: offset = lane_frac * (safe half-width - lane_margin) (training: 0.6, 0.3).
        # Applied to the RefLine itself, so driving, the action mask and the markers all agree.
        lane_frac, lane_margin = float(gp("lane_frac")), float(gp("lane_margin"))
        orig_offset = w.ref.lane_offset
        w.ref.lane_offset = lambda s, frac, margin=None: orig_offset(
            s, frac / 0.6 * lane_frac, margin=lane_margin)
        self.acc_bias = float(gp("acc_bias"))
        self.pass_commit = bool(gp("pass_commit"))
        self.pass_hold = float(gp("pass_hold"))
        self.hold_t0 = None
        self.accel = float(gp("accel"))
        self.v_out = 0.0
        self.dt = 1.0 / float(gp("rate"))
        self.ticks_per_decision = max(1, int(round(0.1 / self.dt)))
        self.tick = 0
        self.tracker_ready = False
        self.pending = []
        self.n_det = 0
        self.mask = None

        if gp("pose_type") == "pose_stamped":
            self.create_subscription(PoseStamped, gp("pose_topic"), lambda m: self._pose(m.pose), 10)
        else:
            self.create_subscription(Odometry, gp("pose_topic"), lambda m: self._pose(m.pose.pose), 10)
        self.create_subscription(Odometry, gp("speed_topic"), self._speed, 10)
        self.create_subscription(LaserScan, gp("scan_topic"), self._scan, qos_profile_sensor_data)
        self.create_subscription(PointStamped, gp("det_topic"), self._det, 10)
        self.create_subscription(Empty, "/opp_predict/reset", self._reset, 10)
        self.drive_pub = self.create_publisher(AckermannDriveStamped, gp("drive_topic"), 10)
        self.marker_pub = self.create_publisher(MarkerArray, "/rl/markers", 10)
        self.action_pub = self.create_publisher(String, "/rl/action", 10)
        self.decision_pub = self.create_publisher(String, "/rl/decision", 10)   # JSON per decision
        from ..ros.prob_panel import ProbPanels
        self.panels = ProbPanels(self, 1)
        self.t0 = self.get_clock().now()
        self.create_timer(self.dt, self._tick)
        self.create_timer(5.0, self._status)
        from ..ros.show_track import attach_track_publisher
        attach_track_publisher(self, w.ref)

    def _t(self, stamp=None) -> float:
        """Seconds since start, from now or from a message stamp (same clock on the car)."""
        if stamp is None:
            return (self.get_clock().now() - self.t0).nanoseconds * 1e-9
        return (stamp.sec + stamp.nanosec * 1e-9) - self.t0.nanoseconds * 1e-9

    def _pose(self, pose):
        w = self.world
        yaw = yaw_from_quat(pose.orientation)
        # localization pose -> base_link (rear axle) -> CoG
        bx = pose.position.x - self.pose_offset * math.cos(yaw)
        by = pose.position.y - self.pose_offset * math.sin(yaw)
        w.set_car(0, bx + LR * math.cos(yaw), by + LR * math.sin(yaw), yaw, w.v_meas)

    def _speed(self, msg):
        self.world.v_meas = float(msg.twist.twist.linear.x)
        if self.world.cars[0] is not None:
            self.world.cars[0]["v"] = self.world.v_meas

    def _scan(self, msg):
        self.world.set_scan(0, resample_scan(msg))
        self.world.have_scan = True

    def _det(self, msg):
        self.pending.append((self._t(msg.header.stamp), msg.point.x, msg.point.y))
        self.n_det += 1

    def _reset(self, _msg):
        self.provider.reset()
        self.pending = []
        w = self.world
        w.ego_lane, w.ego_mode = 1, 0
        self.tracker_ready = False
        self.get_logger().info("reset")

    def _tick(self):
        w = self.world
        if not w.ready():
            return
        w.t = self._t()
        if not self.tracker_ready:
            self.tracker.reset(w.cars[0]["d"])
            self.tracker_ready = True
        if self.pending:
            for (t, x, y) in sorted(self.pending):
                self.provider.on_detection(w, t, x, y)
            self.pending = []
        self.provider.on_tick(w)               # particles up to now
        self.provider.cache = {}
        z = self.provider.estimate(w)
        if z is not None:
            w.set_car(1, *z)
        else:
            w.cars[1] = None

        if self.tick % self.ticks_per_decision == 0:
            RLEgoNode._decide(self)
        self.tick += 1
        self._drive()

    def _drive(self):
        w, ref = self.world, self.world.ref
        ego = w.cars[0]
        others = [(o["s"], o["d"], o["v"], lateral_speed(o, ref)) for o in w.cars[1:] if o is not None]
        d_t = ref.lane_offset(ego["s"], LANES[w.ego_lane])
        profile = w.ego_profiles[w.ego_mode]
        v_des = float(profile[ref.idx(ego["s"])])
        d_t = lane_change_guard(d_t, ego["s"], ego["d"], others, ref)
        d_t = self._hold_after_pass(d_t, ego, ref)
        # acc_bias > 0: the ACC assumes the opponent is that much faster -> we close in harder
        acc_others = [(so, do, vo + self.acc_bias, vdo) for so, do, vo, vdo in others
                      if not (self.pass_commit and ref.wrap_ds(so - ego["s"]) < CAR_LENGTH)]
        v_cap = safety_speed_cap(v_des, ego["s"], ego["d"], ego["v"], acc_others, ref, vd=lateral_speed(ego, ref),
                                gap_min=self.acc_gap, k_gap=self.acc_k)
        # latency compensation: steer for where the car will be when the command takes effect
        x, y, yaw, v = ego["x"], ego["y"], ego["yaw"], max(ego["v"], 0.0)
        if self.latency > 0:
            x += v * math.cos(yaw) * self.latency
            y += v * math.sin(yaw) * self.latency
            yaw += v * math.tan(self.steer_out) / 0.33 * self.latency
        s_pred = ref.project(x, y)[0] if self.latency > 0 else ego["s"]
        steer, _ = self.tracker(x, y, yaw, ego["v"], s_pred, d_t, self.dt, v_profile=profile, v_cap=v_cap)
        steer = self.steer_gain * steer
        steer = self.steer_out = self.steer_alpha * steer + (1 - self.steer_alpha) * self.steer_out
        w.steer_cmd[0] = steer
        msg = AckermannDriveStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.drive.steering_angle = float(steer)
        v_cmd = float(np.clip(self.speed_scale * min(v_des, v_cap), 0.0, self.max_speed))
        if self.accel > 0:
            v_cmd = min(v_cmd, self.v_out + self.accel * self.dt)
        self.v_out = v_cmd
        msg.drive.speed = v_cmd
        o = next((c for c in w.cars[1:] if c is not None), None)
        self.dbg_speed = (v_des, v_cap, v_cmd, None if o is None else
                          (ref.wrap_ds(o["s"] - ego["s"]) - CAR_LENGTH, o["d"] - ego["d"], o["v"]))
        self.drive_pub.publish(msg)

    def _hold_after_pass(self, d_t, ego, ref):
        """pass_hold > 0: don't swing back toward the middle while the opponent is beside or just
        behind us (from -2.0 to +0.8 m along the track)."""
        cur = self.tracker.d_cmd
        o = next((c for c in self.world.cars[1:] if c is not None), None)
        returning = abs(d_t) < abs(cur) - 0.05 or d_t * cur < 0
        if self.pass_hold <= 0 or o is None or not returning or abs(cur) < 0.1:
            self.hold_t0 = None
            return d_t
        ds = ref.wrap_ds(o["s"] - ego["s"])
        if not (-2.0 < ds < 0.8):
            self.hold_t0 = None
            return d_t
        t = self.world.t
        if self.hold_t0 is None:
            self.hold_t0 = t
        return cur if t - self.hold_t0 < self.pass_hold else d_t

    _publish_markers = RLEgoNode._publish_markers

    def _status(self):
        w = self.world
        if not w.ready():
            self.get_logger().info(f"waiting: pose {'ok' if w.cars[0] else 'MISSING'}, "
                                   f"scan {'ok' if w.have_scan else 'MISSING'}")
            return
        since = self.provider.since(w.t)
        self.get_logger().info(f"detections {self.n_det / 5.0:.1f} Hz, opponent "
                               f"{'tracked' if since <= 2.0 else 'lost'} (last seen {since:.1f} s ago), "
                               f"lane {w.ego_lane} mode {w.ego_mode}")
        sp = getattr(self, "dbg_speed", None)
        if sp is not None:
            v_des, v_cap, v_cmd, o = sp
            opp = "no opponent" if o is None else \
                f"opponent gap {o[0]:.2f} m (bumper), side {o[1]:+.2f} m, v {o[2]:.2f}"
            self.get_logger().info(f"speed: profile {v_des:.2f}, ACC cap {v_cap:.2f}, sent {v_cmd:.2f} | {opp}")
        self.n_det = 0


def main():
    rclpy.init()
    node = RLEgoReal()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        stop = AckermannDriveStamped()          # leave the car standing
        try:
            node.drive_pub.publish(stop)
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()