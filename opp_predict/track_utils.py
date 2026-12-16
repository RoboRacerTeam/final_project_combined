"""Reference line utilities: Frenet projection, lateral offsets, speed profiles."""
from __future__ import annotations

import numpy as np


class RefLine:
    def __init__(self, xy: np.ndarray, w_right=None, w_left=None, ds: float = 0.1,
                 default_half_width: float = 0.8):
        xy = np.asarray(xy, dtype=np.float64)
        if np.linalg.norm(xy[0] - xy[-1]) < 1e-3:
            xy = xy[:-1]
        n0 = len(xy)
        if w_right is None:
            w_right = np.full(n0, default_half_width)
            w_left = np.full(n0, default_half_width)
        w_right = np.asarray(w_right, dtype=np.float64)[:n0]
        w_left = np.asarray(w_left, dtype=np.float64)[:n0]

        # resample uniformly along arc length (closed loop)
        closed = np.vstack([xy, xy[:1]])
        seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
        s_raw = np.concatenate([[0.0], np.cumsum(seg)])
        self.length = float(s_raw[-1])
        n = int(np.round(self.length / ds))
        self.ds = self.length / n
        self.s = np.arange(n) * self.ds
        self.x = np.interp(self.s, s_raw, closed[:, 0])
        self.y = np.interp(self.s, s_raw, closed[:, 1])
        wr = np.concatenate([w_right, w_right[:1]])
        wl = np.concatenate([w_left, w_left[:1]])
        self.w_right = np.interp(self.s, s_raw, wr)
        self.w_left = np.interp(self.s, s_raw, wl)
        self.n = n
        # conservative widths: min over +-2 m so lanes don't swing out in corners
        win = int(round(2.0 / self.ds))
        idx = (np.arange(n)[:, None] + np.arange(-win, win + 1)[None, :]) % n
        self.w_right_safe = self.w_right[idx].min(axis=1)
        self.w_left_safe = self.w_left[idx].min(axis=1)
        self._corner_idx = idx

        # heading + curvature (circular smoothing)
        dx = np.roll(self.x, -1) - np.roll(self.x, 1)
        dy = np.roll(self.y, -1) - np.roll(self.y, 1)
        self.yaw = np.arctan2(dy, dx)
        dyaw = np.angle(np.exp(1j * (np.roll(self.yaw, -1) - np.roll(self.yaw, 1))))
        k = dyaw / (2 * self.ds)
        win = max(1, int(round(0.5 / self.ds)))  # 0.5 m smoothing window
        kernel = np.ones(2 * win + 1) / (2 * win + 1)
        kp = np.concatenate([k[-win:], k, k[:win]])
        self.kappa = np.convolve(kp, kernel, mode="valid")
        # trackers cut the inside of tight corners: keep extra room on that side
        k_win = self.kappa[self._corner_idx]
        k_left = np.clip(k_win, 0, None).max(axis=1)
        k_right = np.clip(-k_win, 0, None).max(axis=1)
        self.w_left_safe = self.w_left_safe - 0.3 * np.clip(k_left, 0, 1)
        self.w_right_safe = self.w_right_safe - 0.3 * np.clip(k_right, 0, 1)
        self.nx = -np.sin(self.yaw)  # left normal
        self.ny = np.cos(self.yaw)

    @classmethod
    def from_csv(cls, path: str, **kw) -> "RefLine":
        data = np.loadtxt(path, delimiter=",", comments="#")
        if data.shape[1] >= 4:
            return cls(data[:, :2], data[:, 2], data[:, 3], **kw)
        return cls(data[:, :2], **kw)

    def idx(self, s):
        return (np.round(np.asarray(s) / self.ds).astype(int)) % self.n

    def project(self, x: float, y: float):
        """Return (s, d, yaw_ref) of a point; d positive to the left."""
        d2 = (self.x - x) ** 2 + (self.y - y) ** 2
        i = int(np.argmin(d2))
        j = (i + 1) % self.n
        vx, vy = self.x[j] - self.x[i], self.y[j] - self.y[i]
        px, py = x - self.x[i], y - self.y[i]
        t = (px * vx + py * vy) / (vx * vx + vy * vy)
        s = (self.s[i] + t * self.ds) % self.length
        d = px * self.nx[i] + py * self.ny[i]
        return s, d, self.yaw[i]

    def point(self, s, d=0.0):
        i = self.idx(s)
        return self.x[i] + d * self.nx[i], self.y[i] + d * self.ny[i], self.yaw[i]

    def wrap_ds(self, ds):
        """Signed shortest arc distance."""
        return (ds + self.length / 2) % self.length - self.length / 2

    def lane_offset(self, s, frac: float, margin: float = 0.3):
        """Lateral offset for a lane fraction in [-1, 1] (+ = left), clipped to the track."""
        i = self.idx(s)
        if frac >= 0:
            return frac * max(self.w_left_safe[i] - margin, 0.0)
        return frac * max(self.w_right_safe[i] - margin, 0.0)

    def speed_profile(self, v_max: float, a_lat: float, a_brake: float, a_acc: float = 4.0):
        """Curvature-limited speed with forward/backward passes on a closed loop."""
        v = np.minimum(v_max, np.sqrt(a_lat / np.maximum(np.abs(self.kappa), 1e-4)))
        for _ in range(2):
            for i in range(self.n - 1, -1, -1):  # backward: braking
                v[i] = min(v[i], np.sqrt(v[(i + 1) % self.n] ** 2 + 2 * a_brake * self.ds))
            for i in range(self.n):  # forward: acceleration
                v[i] = min(v[i], np.sqrt(v[i - 1] ** 2 + 2 * a_acc * self.ds))
        return v
