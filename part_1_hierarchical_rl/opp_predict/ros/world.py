"""ROS side of opp_predict: turns f1tenth_gym_ros topics into the same objects the training code
uses, so the policy, the features, the opponents' controllers and the safety rules run unchanged.
"""
from __future__ import annotations

import math
import os
from types import SimpleNamespace

import numpy as np

from ..tactical_env import _default_ref_csv
from ..track_config import map_dir
from ..track_utils import RefLine

LR = 0.17145
N_BEAMS = 180
ANGLE_MIN = -math.pi / 2
ANGLE_INC = math.pi / (N_BEAMS - 1)


def opp_suffix(k: int) -> str:
    return "" if k == 1 else str(k)


def yaw_from_quat(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def odom_to_cog(msg):
    """Odometry (base_link) -> x, y, yaw, v at the CoG."""
    p = msg.pose.pose.position
    yaw = yaw_from_quat(msg.pose.pose.orientation)
    v = math.hypot(msg.twist.twist.linear.x, msg.twist.twist.linear.y)
    if msg.twist.twist.linear.x < 0:
        v = -v
    return p.x + LR * math.cos(yaw), p.y + LR * math.sin(yaw), yaw, v


def resample_scan(msg, max_range=10.0) -> np.ndarray:
    r = np.asarray(msg.ranges, np.float32).copy()
    ang = msg.angle_min + np.arange(len(r)) * msg.angle_increment
    if msg.angle_increment < 0:
        ang, r = ang[::-1], r[::-1]
    r[~np.isfinite(r) & (r > 0)] = max_range
    bad = ~np.isfinite(r) | (r <= max(float(msg.range_min), 0.01))
    if bad.all():
        r[:] = max_range
    elif bad.any():
        r[bad] = np.interp(ang[bad], ang[~bad], r[~bad])
    want = ANGLE_MIN + np.arange(N_BEAMS) * ANGLE_INC
    out = np.interp(want, ang, r, left=max_range, right=max_range)
    return np.clip(out, 0.0, max_range).astype(np.float32)


class RosWorld:
    """Stands in for TacticalRaceEnv: holds the latest state of every car, built from topics."""

    def __init__(self, n_opponents: int, v_max: float = 6.0, ego_modes=((5.5, 4.5), (6.5, 7.0)),
                 map_path: str | None = None):
        mp = map_path or map_dir()
        self.ref = RefLine.from_csv(_default_ref_csv(mp))
        self.cfg = SimpleNamespace(num_agents=n_opponents + 1, v_max=v_max, ego_modes=ego_modes,
                                   opp_driver=None)
        self.ego_profiles = [self.ref.speed_profile(v_max, a, b) for a, b in ego_modes]
        self.cars = [None] * (n_opponents + 1)
        self.scans = [np.full(N_BEAMS, 10.0, np.float32) for _ in range(n_opponents + 1)]
        self.scan_angle_min, self.scan_angle_inc = ANGLE_MIN, ANGLE_INC
        self.steer_cmd = [0.0] * (n_opponents + 1)
        self.t = 0.0
        self.ego_lane, self.ego_mode = 1, 0
        self.last_scan = self.scans[0]

    def set_car(self, i, x, y, yaw, v):
        s, d, _ = self.ref.project(x, y)
        self.cars[i] = dict(x=x, y=y, yaw=yaw, v=v, steer=self.steer_cmd[i], s=s, d=d)

    def set_scan(self, i, ranges):
        self.scans[i] = ranges
        if i == 0:
            self.last_scan = ranges

    def ready(self) -> bool:
        return all(c is not None for c in self.cars)


def repo_map_yaml() -> str:
    d = map_dir()
    return os.path.join(d, os.path.basename(os.path.normpath(d)) + ".yaml")
