"""Pure pursuit core, extracted from pure_pursuit/scripts/pure_pursuit_node.py."""
from __future__ import annotations

import math

import numpy as np


class PurePursuitCore:
    def __init__(self, track_csv: str, L: float = 1.8, Kp: float = 0.75, max_V: float = 5.0,
                 max_steering_angle_deg: float = 45.0, speed_multiplier: float = 1.0,
                 max_brake: float = 100.0, accel_in_turn: bool = False):
        """Same parameters as the node, without Kd/Ki (Kd was 0 on the car)."""
        self.L = L
        self.Kp = Kp
        self.max_V = max_V
        self.max_steering_angle = math.radians(max_steering_angle_deg)
        self.speed_multiplier = speed_multiplier
        self.max_brake = max_brake
        self.accel_in_turn = accel_in_turn
        # columns: x, y, max_v   (max_v == 0 means "no limit", as in the node)
        self.track = np.genfromtxt(track_csv, delimiter=",", skip_header=1)

    def find_closest_point_index(self, position: np.ndarray) -> int:
        distances = np.sum((self.track[:, :2] - position) ** 2, axis=1)
        return int(np.argmin(distances))

    def find_goal_point_index(self, position: np.ndarray, L: float | None = None) -> int:
        """Copy from the node; use `L if L is not None else self.L` as the lookahead."""
        L = self.L if L is None else L
        closest = self.find_closest_point_index(position)
        for i in range(1, len(self.track)):
            nxt = self.track[(closest + i) % self.track.shape[0]]
            if np.sum((nxt[:2] - position) ** 2) > L ** 2:
                return (closest + i) % self.track.shape[0]
        return closest

    @staticmethod
    def goal_to_car_frame(goal_xy: np.ndarray, car_xy: np.ndarray, yaw: float) -> np.ndarray:
        """Replaces convert_goal_map_to_car_frame: same result, but from yaw instead of a
        quaternion (rotate the map-frame difference by -yaw). Returns (2,) [x_car, y_car]."""
        d = np.asarray(goal_xy, float) - np.asarray(car_xy, float)
        c, s = math.cos(yaw), math.sin(yaw)
        return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])

    def compute(self, x: float, y: float, yaw: float, v: float) -> tuple[float, float]:
        """Body of pose_callback (lines ~146-176 of the node) without the ROS message parts.
        Returns (steering_angle, speed), steering already clipped.

        Note: the node does `steering_speed = inf if steering_angle < radians(15) else 3.0`.
        For right turns steering_angle is negative, so it never slows down there. Decide
        whether that is intended (abs()?) and keep the core identical to what the car runs."""
        pos = np.array([x, y])
        goal = self.track[self.find_goal_point_index(pos)]
        g = self.goal_to_car_frame(goal[:2], pos, yaw)
        curvature = 2 * g[1] / (g[0] ** 2 + g[1] ** 2)
        steer = self.Kp * curvature
        steer = max(min(steer, self.max_steering_angle), -self.max_steering_angle)
        steering_speed = float("inf") if steer < math.radians(15) else 3.0
        gs = goal[2] if goal[2] > 0 else float("inf")
        if not self.accel_in_turn:
            cs = self.track[self.find_closest_point_index(pos)][2]
            cs = cs if cs > 0 else float("inf")
            speed = min(steering_speed, self.max_V, cs * self.speed_multiplier, gs * self.speed_multiplier)
        else:
            speed = min(steering_speed, self.max_V, gs)
        speed = max(speed, v - self.max_brake)
        return float(steer), float(speed)

    def compute_batch(self, states: np.ndarray, L=None, Kp=None, speed_multiplier=None,
                      max_V=None) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized compute for states (N, 4) [x, y, yaw, v].

        L, Kp, speed_multiplier, max_V: None -> use self.<param>; or (N,) arrays, one value per
        particle (this is how particles with different parameters are evaluated at once).

        Hints:
          - closest index for all states: distance matrix (N, n_waypoints), argmin
          - goal index: the node walks forward from the closest index until the distance to
            the car exceeds L. Vectorized: build an index window
                idx = (closest[:, None] + np.arange(1, W)[None, :]) % n_waypoints    (N, W-1)
            compute all distances, take the first column where dist > L (argmax of a boolean
            matrix). W = n_waypoints is safe; a smaller W is faster.
          - rotate (goal - car) by -yaw for all states at once
        Returns: steer (N,), speed (N,)
        """
        N = len(states)
        def arr(p, default):
            return np.full(N, default, float) if p is None else np.asarray(p, float)
        L, Kp, mult, maxV = arr(L, self.L), arr(Kp, self.Kp), arr(speed_multiplier, self.speed_multiplier), arr(max_V, self.max_V)
        xy = states[:, :2]
        n = len(self.track)
        d2 = ((xy[:, None, :] - self.track[None, :, :2]) ** 2).sum(-1)
        closest = d2.argmin(1)
        idx = (closest[:, None] + np.arange(1, n)[None, :]) % n
        dist2 = ((self.track[idx, :2] - xy[:, None, :]) ** 2).sum(-1)
        exceed = dist2 > (L ** 2)[:, None]
        first = np.argmax(exceed, axis=1)
        goal_i = np.where(exceed.any(1), idx[np.arange(N), first], closest)
        goal = self.track[goal_i]
        dx, dy = goal[:, 0] - xy[:, 0], goal[:, 1] - xy[:, 1]
        c, s = np.cos(states[:, 2]), np.sin(states[:, 2])
        gx, gy = c * dx + s * dy, -s * dx + c * dy
        curv = 2 * gy / (gx ** 2 + gy ** 2)
        steer = np.clip(Kp * curv, -self.max_steering_angle, self.max_steering_angle)
        steering_speed = np.where(steer < math.radians(15), np.inf, 3.0)
        gs = np.where(goal[:, 2] > 0, goal[:, 2], np.inf)
        if not self.accel_in_turn:
            cs = self.track[closest, 2]
            cs = np.where(cs > 0, cs, np.inf)
            speed = np.minimum.reduce([steering_speed, maxV, cs * mult, gs * mult])
        else:
            speed = np.minimum.reduce([steering_speed, maxV, gs])
        speed = np.maximum(speed, states[:, 3] - self.max_brake)
        return steer, speed
