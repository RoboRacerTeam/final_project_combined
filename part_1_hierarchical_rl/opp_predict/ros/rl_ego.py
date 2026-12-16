"""ROS 2 node: the ego car driven by a trained RL decision policy (e.g.

    python3 -m opp_predict.ros.rl_ego --ros-args -p model:=/path/to/final.zip
"""
from __future__ import annotations

import json
import math

import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from geometry_msgs.msg import Point
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Empty, String
from visualization_msgs.msg import Marker, MarkerArray

from ..controllers import OffsetPurePursuit, lane_change_guard, lateral_speed, safety_speed_cap
from ..prediction.behaviors import default_models
from ..prediction.camera import CameraConfig, CameraSensor
from ..rl import features as F
from ..tactical_env import LANES
from .world import RosWorld, odom_to_cog, opp_suffix, resample_scan

# PP, MPC, RRT: same colours as the probability panels (prob_panel.COLORS)
MODEL_COLORS = [(38 / 255, 115 / 255, 242 / 255), (26 / 255, 158 / 255, 77 / 255), (245 / 255, 148 / 255, 13 / 255)]
LANE_COLORS = [(0.6, 0.25, 0.9), (0.35, 0.1, 0.55)]


class RLEgoNode(Node):
    def __init__(self):
        super().__init__("opp_predict_rl_ego")
        for name, default in (("model", ""), ("labels", "pure_pursuit,rrt,pure_pursuit"), ("pred", "oracle"),
                              ("obs", "camera"), ("opp_speed", 2.5), ("rate", 20.0), ("seed", 0),
                              ("fov_deg", 69.0), ("cam_range", 12.0),
                              ("pf_models", "pure_pursuit,rrt")):
            self.declare_parameter(name, default)
        gp = lambda k: self.get_parameter(k).value  # noqa: E731
        labels = [l.strip() for l in gp("labels").split(",") if l.strip()]
        self.n = len(labels)
        self.world = w = RosWorld(n_opponents=self.n)
        rng = np.random.default_rng(int(gp("seed")))

        # what the oracle prediction knows about the opponents (as in training): their controller
        # family; parameters = middle of the prior range for that speed class
        models = default_models(opp_speed=float(gp("opp_speed")))
        names = [m.name for m in models]
        lab = {i: names.index(l) for i, l in enumerate(labels, start=1)}
        theta = {i: 0.5 * (models[k].param_low + models[k].param_high) for i, k in lab.items()}
        from types import SimpleNamespace
        w.cfg.opp_driver = SimpleNamespace(labels=lab, theta=theta, opp_speed=float(gp("opp_speed")))

        self.perfect = gp("obs") == "perfect"
        self.camera = CameraSensor(CameraConfig(fov_deg=float(gp("fov_deg")), max_range=float(gp("cam_range"))),
                                   seed=int(gp("seed")) + 7)
        pred = gp("pred")
        if pred == "oracle":
            self.provider = F.OraclePredictor(rng, confusion=(0.5, 0.5))
        elif pred == "none":
            self.provider = F.NoPredictor(rng, confusion=(0.5, 0.5))
        else:
            self.provider = F.PFPredictor(rng, self.camera, self.perfect, opp_speed=float(gp("opp_speed")))
            self.provider.use_models = [m.strip() for m in gp("pf_models").split(",") if m.strip()]
            self.get_logger().info(f"particle filter models: {self.provider.use_models}")
        self.provider_ready = False

        self.model = None
        if gp("model") and gp("model") != "none":
            from ..rl.load import load_policy
            self.model = load_policy(gp("model"))
            self.get_logger().info(f"policy: {gp('model')}")
        else:
            self.get_logger().info("no model given: 'follow' policy")

        self.tracker = OffsetPurePursuit(w.ref)
        # pure pursuit lookahead = clip(ld0 + ld_k * v, ld_min, ld_max); defaults = training
        for k in ("ld0", "ld_k", "ld_min", "ld_max"):
            attr = k.upper()
            self.declare_parameter(k, float(getattr(self.tracker, attr)))
            setattr(self.tracker, attr, float(self.get_parameter(k).value))
        self.dt = 1.0 / float(gp("rate"))
        self.ticks_per_decision = max(1, int(round(0.1 / self.dt)))
        self.tick = 0
        self.mask = np.ones(F.N_ACTIONS, bool)

        self.create_subscription(Odometry, "/ego_racecar/odom", lambda m: self._odom(0, m), 10)
        self.create_subscription(LaserScan, "/scan", lambda m: self._scan(0, m), 10)
        for i in range(1, self.n + 1):
            sfx = opp_suffix(i)
            self.create_subscription(Odometry, f"/opp_racecar{sfx}/odom", lambda m, i=i: self._odom(i, m), 10)
        self.drive_pub = self.create_publisher(AckermannDriveStamped, "/drive", 10)
        self.marker_pub = self.create_publisher(MarkerArray, "/rl/markers", 10)
        self.action_pub = self.create_publisher(String, "/rl/action", 10)
        self.t0 = self.get_clock().now()
        self.create_subscription(Empty, "/opp_predict/reset", self._reset, 10)
        self.create_timer(self.dt, self._tick)
        from .show_track import attach_track_publisher
        attach_track_publisher(self, w.ref)
        from .prob_panel import ProbPanels
        self.panels = ProbPanels(self, self.n, labels)

    def _reset(self, _msg):
        """New race (reset_race): forget tracked opponents, back to follow, clock from 0."""
        w = self.world
        w.ego_lane, w.ego_mode = 1, 0
        w.steer_cmd = [0.0] * len(w.steer_cmd)
        self.provider_ready = False
        self.tick = 0
        self.t0 = self.get_clock().now()
        self.get_logger().info("reset")

    def _odom(self, i, msg):
        self.world.set_car(i, *odom_to_cog(msg))

    def _scan(self, i, msg):
        self.world.set_scan(i, resample_scan(msg))

    def _tick(self):
        w = self.world
        if not w.ready():
            return
        w.t = (self.get_clock().now() - self.t0).nanoseconds * 1e-9
        if not self.provider_ready:
            self.provider.reset(w)
            self.tracker.reset(w.cars[0]["d"])
            self.provider_ready = True
        if isinstance(self.provider, F.PFPredictor):
            self.provider.on_substep(w)

        if self.tick % self.ticks_per_decision == 0:
            self._decide()
        self.tick += 1
        self._drive()

    def _decide(self):
        w = self.world
        obs, mask, info = F.build(w, self.provider, self.camera, self.perfect, debug=True)
        self.mask = mask
        if self.model is None:
            a = 2                                    # follow / normal
        else:
            a, _ = self.model.predict(obs, action_masks=mask, deterministic=True)
            a = int(a)
            if not mask[a]:
                a = F.FOLLOW_ACTIONS[a % F.N_MODES]
        w.ego_lane, w.ego_mode = divmod(a, F.N_MODES)
        allowed = ",".join(F.ACTION_NAMES[k] for k in range(F.N_ACTIONS) if mask[k])
        self.action_pub.publish(String(data=f"{F.ACTION_NAMES[a]}  (allowed: {allowed})"))
        self._publish_markers(info.get("debug", []), F.ACTION_NAMES[a])
        if getattr(self, "decision_pub", None) is not None:
            RLEgoNode._publish_decision(self, obs, mask, a, info.get("debug", []))
        panels = getattr(self, "panels", None)
        if panels is not None:
            panels.set_action(F.ACTION_NAMES[a])
            panels.mark_unseen()
            for (i, z, since, probs, lines, wts) in info.get("debug", []):
                panels.update(i, probs, since <= 0.0)

    def _drive(self):
        w, ref = self.world, self.world.ref
        ego = w.cars[0]
        others = [(o["s"], o["d"], o["v"], lateral_speed(o, ref)) for o in w.cars[1:]]
        d_t = ref.lane_offset(ego["s"], LANES[w.ego_lane])
        profile = w.ego_profiles[w.ego_mode]
        v_des = float(profile[ref.idx(ego["s"])])
        d_t = lane_change_guard(d_t, ego["s"], ego["d"], others, ref)
        v_cap = safety_speed_cap(v_des, ego["s"], ego["d"], ego["v"], others, ref, vd=lateral_speed(ego, ref))
        steer, _ = self.tracker(ego["x"], ego["y"], ego["yaw"], ego["v"], ego["s"], d_t, self.dt,
                                v_profile=profile, v_cap=v_cap)
        w.steer_cmd[0] = steer
        msg = AckermannDriveStamped()
        msg.drive.steering_angle = float(steer)
        msg.drive.speed = float(max(min(v_des, v_cap), 0.0))
        self.drive_pub.publish(msg)

    def _publish_decision(self, obs, mask, a, dbg):
        """One JSON line per decision on /rl/decision (recorded by scripts/record_run.sh):
        ego state, the action, the mask, the policy's probabilities and value, and for every
        tracked opponent the estimate, the controller probabilities and the predicted lines."""
        w = self.world
        ego = w.cars[0]
        probs, value = None, None
        if self.model is not None:
            try:
                import torch
                with torch.no_grad():
                    ot = torch.as_tensor(obs[None], dtype=torch.float32)
                    dist = self.model.get_distribution(ot, action_masks=mask[None])
                    probs = dist.distribution.probs[0].tolist()
                    value = float(self.model.predict_values(ot)[0, 0])
            except Exception:
                pass
        r = lambda v, n=3: round(float(v), n)  # noqa: E731
        rec = dict(t=r(w.t), action=F.ACTION_NAMES[a], mask=[bool(m) for m in mask],
                   probs=None if probs is None else [r(p) for p in probs], value=value,
                   ego=dict(x=r(ego["x"]), y=r(ego["y"]), yaw=r(ego["yaw"]), v=r(ego["v"]),
                            s=r(ego["s"]), d=r(ego["d"]), lane=int(w.ego_lane), mode=int(w.ego_mode)),
                   opponents=[dict(id=int(i), x=r(z[0]), y=r(z[1]), yaw=r(z[2]), v=r(z[3]),
                                   since=r(since), model_probs=[r(p) for p in probs_k],
                                   lines=np.round(np.asarray(lines), 3).tolist(),
                                   weights=[r(x) for x in wts])
                              for (i, z, since, probs_k, lines, wts) in dbg])
        self.decision_pub.publish(String(data=json.dumps(rec)))

    def _publish_markers(self, dbg, action_name):
        w = self.world
        stamp = self.get_clock().now().to_msg()
        arr = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)
        mid = 0
        for (i, z, since, probs, lines, wts) in dbg:
            k = int(np.argmax(probs)) if np.sum(probs) > 0 else 0
            for m in range(len(wts)):
                if wts[m] <= 0:
                    continue
                mk = Marker()
                mk.header.frame_id, mk.header.stamp = "map", stamp
                mk.ns, mk.id, mk.type, mk.action = "prediction", mid, Marker.LINE_STRIP, Marker.ADD
                mid += 1
                mk.scale.x = 0.05
                r, g, b = MODEL_COLORS[k % 3]
                mk.color.r, mk.color.g, mk.color.b = r, g, b
                mk.color.a = float(np.clip(0.3 + 0.7 * wts[m], 0.0, 1.0)) * (0.5 if since > 0 else 1.0)
                mk.points = [Point(x=float(z[0]), y=float(z[1]), z=0.05)] + \
                            [Point(x=float(px), y=float(py), z=0.05) for px, py in lines[m]]
                mk.pose.orientation.w = 1.0
                arr.markers.append(mk)
        ego = w.cars[0]
        ref = w.ref
        # opponent: the filter's current estimate (sphere; faded when not seen right now)
        for (i, z, since, probs, lines, wts) in dbg:
            op = Marker()
            op.header.frame_id, op.header.stamp = "map", stamp
            op.ns, op.id, op.type, op.action = "opponent", mid, Marker.SPHERE, Marker.ADD
            mid += 1
            op.pose.position.x, op.pose.position.y, op.pose.position.z = float(z[0]), float(z[1]), 0.1
            op.pose.orientation.w = 1.0
            op.scale.x = op.scale.y = op.scale.z = 0.35
            op.color.r, op.color.g, op.color.b = 1.0, 0.1, 0.8
            op.color.a = 1.0 if since <= 0 else 0.4
            arr.markers.append(op)
        # ego's chosen lane, the next 6 m (purple; darker = late braking)
        lane = Marker()
        lane.header.frame_id, lane.header.stamp = "map", stamp
        lane.ns, lane.id, lane.type, lane.action = "ego_lane", 0, Marker.LINE_STRIP, Marker.ADD
        lane.scale.x = 0.08
        lane.color.r, lane.color.g, lane.color.b = LANE_COLORS[0 if w.ego_mode == 0 else 1]
        lane.color.a = 0.9
        lane.pose.orientation.w = 1.0
        for ds in np.arange(0.0, 6.0, 0.2):
            si = (ego["s"] + ds) % ref.length
            k = ref.idx(si)
            d = ref.lane_offset(si, LANES[w.ego_lane])
            lane.points.append(Point(x=float(ref.x[k] - d * math.sin(ref.yaw[k])),
                                     y=float(ref.y[k] + d * math.cos(ref.yaw[k])), z=0.04))
        arr.markers.append(lane)
        # camera field of view
        fov = Marker()
        fov.header.frame_id, fov.header.stamp = "map", stamp
        fov.ns, fov.id, fov.type, fov.action = "camera_fov", 0, Marker.LINE_STRIP, Marker.ADD
        fov.scale.x = 0.03
        fov.color.r, fov.color.g, fov.color.b, fov.color.a = 0.9, 0.75, 0.1, 0.6
        fov.pose.orientation.w = 1.0
        half = math.radians(self.camera.cfg.fov_deg) / 2
        cx = ego["x"] + 0.27 * math.cos(ego["yaw"])
        cy = ego["y"] + 0.27 * math.sin(ego["yaw"])
        R = self.camera.cfg.max_range
        pts = [Point(x=cx, y=cy, z=0.02)]
        for a in np.linspace(-half, half, 15):
            pts.append(Point(x=cx + R * math.cos(ego["yaw"] + a), y=cy + R * math.sin(ego["yaw"] + a), z=0.02))
        pts.append(Point(x=cx, y=cy, z=0.02))
        fov.points = pts
        arr.markers.append(fov)
        # the maneuver and a legend are shown beside the map: /opp_predict/legend (prob_panel.py)
        self.marker_pub.publish(arr)


def main():
    rclpy.init()
    node = RLEgoNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()