"""Simulated camera detector: which opponents the ego "sees" and how noisy the detection is."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..controllers import CAR_LENGTH, CAR_WIDTH


@dataclass
class CameraConfig:
    fov_deg: float = 69.0
    max_range: float = 12.0
    min_range: float = 0.3         # m
    cam_offset: float = 0.27
    miss_prob: float = 0.05        # detector false negatives
    occlusion: bool = True
    pos_std: float = 0.03          # m
    pos_std_per_m: float = 0.01
    yaw_std: float = 0.10          # rad
    v_std: float = 0.25            # m/s


class CameraSensor:
    def __init__(self, cfg: CameraConfig | None = None, seed: int = 0):
        self.cfg = cfg or CameraConfig()
        self.rng = np.random.default_rng(seed)

    def visible(self, env, i: int) -> bool:
        """Geometric visibility of opponent i (no random miss, no noise)."""
        c = self.cfg
        ego, car = env.cars[0], env.cars[i]
        cx = ego["x"] + c.cam_offset * np.cos(ego["yaw"])
        cy = ego["y"] + c.cam_offset * np.sin(ego["yaw"])
        dx, dy = car["x"] - cx, car["y"] - cy
        dist = float(np.hypot(dx, dy))
        if not (c.min_range < dist < c.max_range):
            return False
        bearing = float(np.angle(np.exp(1j * (np.arctan2(dy, dx) - ego["yaw"]))))
        if abs(bearing) > np.deg2rad(c.fov_deg) / 2:
            return False
        if c.occlusion and getattr(env, "scans", None) is not None:
            scan = np.asarray(env.scans[0])
            # beams across the car's apparent width; visible if any of them reaches it
            half = np.arctan2(CAR_WIDTH / 2, dist)
            angles = bearing + np.linspace(-half, half, 5)
            idx = np.round((angles - env.scan_angle_min) / env.scan_angle_inc).astype(int)
            idx = idx[(idx >= 0) & (idx < len(scan))]
            if len(idx) == 0:
                return False
            if not np.any(scan[idx] > dist - CAR_LENGTH * 0.75):
                return False
        return True

    def observe(self, env) -> dict[int, np.ndarray]:
        """{opponent index: noisy [x, y, yaw, v]} for every opponent detected right now."""
        c = self.cfg
        out = {}
        ego = env.cars[0]
        for i in range(1, env.cfg.num_agents):
            if not self.visible(env, i) or self.rng.random() < c.miss_prob:
                continue
            car = env.cars[i]
            dist = np.hypot(car["x"] - ego["x"], car["y"] - ego["y"])
            sp = c.pos_std + c.pos_std_per_m * dist
            out[i] = np.array([
                car["x"] + self.rng.normal(0, sp),
                car["y"] + self.rng.normal(0, sp),
                float(np.angle(np.exp(1j * (car["yaw"] + self.rng.normal(0, c.yaw_std))))),
                max(0.0, car["v"] + self.rng.normal(0, c.v_std)),
            ])
        return out
