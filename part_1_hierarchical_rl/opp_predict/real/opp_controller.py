"""ROS 2 node for an OPPONENT car on the real track: drives it with one of the team's controllers
(the same cores and waypoints as in simulation and training).

    python3 -m opp_predict.real.opp_controller --ros-args -p controller:=pure_pursuit -p opp_speed:=2.5
    python3 -m opp_predict.real.opp_controller --ros-args -p controller:=rrt -p params:="1.8,0.85,2.5,0.6"
"""
from __future__ import annotations

import math

import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Empty

from ..controllers_lib import waypoint_path
from ..controllers_lib.pure_pursuit_core import PurePursuitCore
from ..prediction.behaviors import default_models
from ..ros.recovery import StuckRecovery
from ..ros.world import ANGLE_INC, ANGLE_MIN, LR, resample_scan, yaw_from_quat
from ..track_config import TRACK

NAMES = ("pure_pursuit", "mpc", "rrt")


def build_core(controller: str, th, seed=0, rrt_lookahead=0.85, rrt_max_lookahead=2.0):
    """The controller core with parameters th (4,), exactly as the simulated opponents build it."""
    if controller == "pure_pursuit":
        return PurePursuitCore(waypoint_path("pp"), L=th[0], Kp=th[1], speed_multiplier=th[2], max_V=th[3])
    if controller == "mpc":
        from ..controllers_lib.mpc_core import MPCCore
        return MPCCore(waypoint_path("mpc"), v_scale=th[0], v_cap=th[1] if th[1] > 0 else None)
    if controller == "rrt":
        from ..controllers_lib.rrt_core import RRTCore
        return RRTCore(waypoint_path("rrt"), L=th[0], Kp=th[1], max_V=th[2], track_lookahead=th[3], seed=seed,
                       lookahead_per_speed=rrt_lookahead, max_lookahead=rrt_max_lookahead)
    raise ValueError(f"controller must be one of {NAMES}, got {controller!r}")


class OppController(Node):
    def __init__(self):
        super().__init__("opp_predict_opp_controller")
        for name, default in (("controller", "pure_pursuit"), ("params", ""), ("opp_speed", 2.5),
                              ("seed", 0), ("rate", 20.0), ("rrt_period", 0.1),
                              ("speed_scale", 1.0), ("max_speed", 4.0), ("aeb", 1), ("unstick", 1),
                              ("steer_alpha", 1.0), ("rrt_lookahead", 0.85), ("rrt_max_lookahead", 2.0),
                              ("pose_topic", "/pf/pose/odom"), ("pose_type", "odom"), ("pose_offset", 0.0),
                              ("speed_topic", "/odom"), ("scan_topic", "/scan"), ("drive_topic", "/drive")):
            self.declare_parameter(name, default)
        gp = lambda k: self.get_parameter(k).value  # noqa: E731

        self.controller = gp("controller").strip()
        if self.controller not in NAMES:
            raise ValueError(f"controller must be one of {NAMES}")
        model = default_models(opp_speed=float(gp("opp_speed")))[NAMES.index(self.controller)]
        if gp("params").strip() not in ("", "none"):
            th = np.zeros(4)
            vals = [float(v) for v in gp("params").split(",")]
            th[:len(vals)] = vals
        else:
            th = 0.5 * (model.param_low + model.param_high)
        self.theta = th
        self.core = build_core(self.controller, th, seed=int(gp("seed")),
                               rrt_lookahead=float(gp("rrt_lookahead")),
                               rrt_max_lookahead=float(gp("rrt_max_lookahead")))
        self.fallback = PurePursuitCore(waypoint_path("pp"), L=1.2, max_V=0.5)
        self.period = {"pure_pursuit": 0.0, "mpc": 0.1, "rrt": float(gp("rrt_period"))}[self.controller]
        self.speed_scale, self.max_speed = float(gp("speed_scale")), float(gp("max_speed"))
        self.aeb, self.unstick = bool(int(gp("aeb"))), bool(int(gp("unstick")))
        self.steer_alpha = float(gp("steer_alpha"))
        self.pose_offset = float(gp("pose_offset"))
        self.recovery = StuckRecovery()
        named = ", ".join(f"{n}={v:.2f}" for n, v in zip(model.param_names, th) if n != "-")
        self.get_logger().info(f"track {TRACK}: {self.controller} ({named}), speed x{self.speed_scale:g}, "
                               f"cap {self.max_speed:g} m/s, aeb {self.aeb}, unstick {self.unstick}")

        self.state = None                  # x, y, yaw (CoG)
        self.v = 0.0
        self.scan_rs = None
        self.front = np.inf
        self.hold = None                   # (t, steer, speed)
        self.steer_out = 0.0
        self.n_fail = self.n_aeb = 0

        if gp("pose_type") == "pose_stamped":
            self.create_subscription(PoseStamped, gp("pose_topic"), lambda m: self._pose(m.pose), 10)
        else:
            self.create_subscription(Odometry, gp("pose_topic"), lambda m: self._pose(m.pose.pose), 10)
        self.create_subscription(Odometry, gp("speed_topic"), self._speed, 10)
        self.create_subscription(LaserScan, gp("scan_topic"), self._scan, qos_profile_sensor_data)
        self.create_subscription(Empty, "/opp_predict/reset", lambda _m: self._reset(), 10)
        self.pub = self.create_publisher(AckermannDriveStamped, gp("drive_topic"), 10)
        self.t0 = self.get_clock().now()
        self.create_timer(1.0 / float(gp("rate")), self._tick)
        self.create_timer(5.0, self._status)

    def _t(self):
        return (self.get_clock().now() - self.t0).nanoseconds * 1e-9

    def _pose(self, pose):
        yaw = yaw_from_quat(pose.orientation)
        bx = pose.position.x - self.pose_offset * math.cos(yaw)
        by = pose.position.y - self.pose_offset * math.sin(yaw)
        self.state = (bx + LR * math.cos(yaw), by + LR * math.sin(yaw), yaw)

    def _speed(self, msg):
        self.v = float(msg.twist.twist.linear.x)

    def _scan(self, msg):
        self.scan_rs = resample_scan(msg)
        # AEB distance: +-15 deg ahead of the cleaned scan, 3rd smallest beam and nothing under
        # 0.12 m, so one stray return (dust, the car's own mount) does not stop the car
        ang = ANGLE_MIN + np.arange(len(self.scan_rs)) * ANGLE_INC
        r = self.scan_rs[np.abs(ang) < math.radians(15)]
        r = r[r > 0.12]
        self.front = float(np.partition(r, 2)[2]) if len(r) >= 3 else np.inf

    def _reset(self):
        self.hold, self.steer_out = None, 0.0
        self.recovery.reset()
        self.get_logger().info("reset")

    def _control(self, t):
        x, y, yaw = self.state
        if self.hold is not None and t - self.hold[0] < self.period - 1e-9:
            return self.hold[1], self.hold[2]
        args = (x, y, yaw, self.v)
        if self.controller == "pure_pursuit":
            steer, speed = self.core.compute(*args)
        elif self.controller == "mpc":
            steer, speed, _ = self.core.compute(*args)
        else:
            steer, speed, _ = self.core.compute(*args, self.scan_rs, ANGLE_MIN, ANGLE_INC)
        if steer is None or speed is None or not (np.isfinite(steer) and np.isfinite(speed)):
            steer, _ = self.fallback.compute(*args)
            speed = max(0.8 * self.v, 0.5)
            self.n_fail += 1
        self.hold = (t, float(steer), float(speed))
        return self.hold[1], self.hold[2]

    def _tick(self):
        if self.state is None or (self.controller == "rrt" and self.scan_rs is None):
            return
        t = self._t()
        steer, speed = self._control(t)
        a = self.steer_alpha
        steer = self.steer_out = a * steer + (1 - a) * self.steer_out
        speed = float(np.clip(self.speed_scale * max(speed, 0.0), 0.0, self.max_speed))
        if self.aeb and self.front < 0.35 + 0.35 * max(self.v, 0.0):
            speed = 0.0
            self.n_aeb += 1
        if self.unstick:
            n0 = self.recovery.count
            steer, speed = self.recovery(t, steer, speed, self.v)
            if self.recovery.count > n0:
                self.get_logger().warn("stuck: backing up")
        msg = AckermannDriveStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.drive.steering_angle = float(steer)
        msg.drive.speed = float(speed)
        self.pub.publish(msg)

    def _status(self):
        if self.state is None:
            self.get_logger().info("waiting for the localization pose ...")
            return
        self.get_logger().info(f"v {self.v:.2f} m/s, no-solution fallbacks {self.n_fail}, "
                               f"AEB ticks {self.n_aeb}, unstuck {self.recovery.count}")
        self.n_fail = self.n_aeb = 0


def main():
    rclpy.init()
    node = OppController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.pub.publish(AckermannDriveStamped())    # stop
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
