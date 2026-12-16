"""Low-level layer shared by the ego and the scripted opponents."""
from __future__ import annotations

import numpy as np

from .track_utils import RefLine

WHEELBASE = 0.15875 + 0.17145
MAX_STEER = 0.4189
CAR_WIDTH = 0.31
CAR_LENGTH = 0.58
K_SPEED = 5.0
A_MAX, A_BRAKE = 6.0, 8.0


def speed_to_accel(v_target, v):
    """Longitudinal P loop (stands in for the VESC speed controller on the car)."""
    return float(np.clip(K_SPEED * (v_target - v), -A_BRAKE, A_MAX))


class OffsetPurePursuit:
    """Old tracker, kept for the opponents (cheap) and as a fallback."""

    """Pure pursuit on the reference line shifted by a (rate-limited) lateral offset."""

    LD0, LD_K, LD_MIN, LD_MAX = 0.35, 0.18, 0.5, 1.5

    def __init__(self, ref: RefLine, d_rate: float = 1.2):
        self.ref = ref
        self.d_rate = d_rate
        self.d_cmd = 0.0

    def reset(self, d0: float = 0.0):
        self.d_cmd = d0

    def __call__(self, x, y, yaw, v, s, d_target, dt, v_profile=None, v_cap=None):
        """Returns (steer, accel)."""
        step = self.d_rate * dt
        self.d_cmd += np.clip(d_target - self.d_cmd, -step, step)
        ld = float(np.clip(self.LD0 + self.LD_K * v, self.LD_MIN, self.LD_MAX))
        tx, ty, _ = self.ref.point(s + ld, self.d_cmd)
        dx, dy = tx - x, ty - y
        local_y = -np.sin(yaw) * dx + np.cos(yaw) * dy
        dist2 = max(dx * dx + dy * dy, 1e-3)
        steer = np.arctan(2.0 * WHEELBASE * local_y / dist2)
        return float(np.clip(steer, -MAX_STEER, MAX_STEER)), speed_to_accel(v_cap, v)


class OffsetMPPI:
    """The team's MPPI (mppi_core.mppi_step) tracking the reference line shifted by a lane offset."""

    def __init__(self, ref: RefLine, cfg, seed: int = 0, d_rate: float = 1.2):
        import jax
        import jax.numpy as jnp

        self._jax, self._jnp = jax, jnp
        self.ref, self.cfg, self.d_rate = ref, cfg, d_rate
        self.key = jax.random.PRNGKey(seed)
        self.reset()

    def reset(self, d0: float = 0.0):
        self.U = self._jnp.zeros((self.cfg.H, self.cfg.NU))
        self.d_cmd = d0
        self.t_since = np.inf
        self.cmd = (0.0, 0.0)

    def build_ref(self, x, y, v, s, d_target, v_profile, v_cap):
        """Reference [x, y, yaw, v] for H steps, like calc_interpolated_ref_trajectory but:
        - the reference speed ramps up from the car's current speed (<= MAX_ACCEL), so a slow
          car is not asked to chase points far ahead (that made MPPI cut corners into walls);"""
        c, ref = self.cfg, self.ref
        H = c.H
        out = np.empty((H + 1, 4), np.float32)
        si, vi = s, max(v, 0.0)
        for i in range(H + 1):
            t = i * c.DT
            d = self.d_cmd + np.clip(d_target - self.d_cmd, -self.d_rate * t, self.d_rate * t)
            j = ref.idx(si)
            out[i] = (ref.x[j] + d * ref.nx[j], ref.y[j] + d * ref.ny[j], ref.yaw[j], vi)
            si += vi * c.DT
            vi = min(v_profile[ref.idx(si)], v_cap, vi + c.MAX_ACCEL * c.DT)
        return out

    def __call__(self, x, y, yaw, v, s, d_target, dt, v_profile=None, v_cap=None):
        from .mppi_core import mppi_step

        self.t_since += dt
        if self.t_since >= self.cfg.DT - 1e-9:
            self.t_since = 0.0
            step = self.d_rate * self.cfg.DT
            self.d_cmd += np.clip(d_target - self.d_cmd, -step, step)
            x0 = np.array([x, y, yaw, v], dtype=np.float32)
            r = self.build_ref(x, y, v, s, d_target, v_profile, v_cap)
            U_warm = self._jnp.vstack([self.U[1:], self.U[-1:]])  # same warm start as the node
            self.key, sub = self._jax.random.split(self.key)
            self.U, _, _ = mppi_step(sub, U_warm, x0, r, self.cfg)
            a0, delta0 = (float(u) for u in np.asarray(self.U[0]))
            self.cmd = (float(np.clip(delta0, self.cfg.MIN_STEER, self.cfg.MAX_STEER)), a0)
        steer, a0 = self.cmd
        # The car's node publishes speed = v + a0*DT and the VESC tracks it; here we apply a0
        # directly (the gym's own speed P loop is ~4x too soft). Safety cap always wins.
        return steer, min(a0, speed_to_accel(v_cap, v)) if v > v_cap - 0.05 else a0


def lateral_speed(car, ref: RefLine) -> float:
    """Speed across the track (+ = to the left), from the heading relative to the reference."""
    return car["v"] * float(np.sin(car["yaw"] - ref.yaw[ref.idx(car["s"])]))


def safety_speed_cap(v_des, s, d, v, others, ref: RefLine,
                     look: float = 4.0, gap_min: float = 0.9, k_gap: float = 1.5,
                     vd: float = 0.0, horizon: float = 1.0):
    """ACC / AEB: never drive into a car that overlaps our corridor ahead, now or within
    `horizon` s given both cars' lateral speeds (so a car merging in front counts before it
    is in our lane)."""
    cap = v_des
    taus = np.linspace(0.0, horizon, 5)
    for o in others:
        so, do, vo = o[:3]
        vdo = o[3] if len(o) > 3 else 0.0
        gap = ref.wrap_ds(so - s) - CAR_LENGTH
        if not (-CAR_LENGTH < gap < look):
            continue
        dd = (do + vdo * taus) - (d + vd * taus)
        if np.min(np.abs(dd)) < CAR_WIDTH + 0.09:
            cap = min(cap, max(0.0, vo + k_gap * (gap - gap_min)))
    return cap


def lane_change_guard(d_target, s, d, others, ref: RefLine, half_len: float = 1.0):
    """Don't swing into a car that is alongside us: hold the current offset instead."""
    lo, hi = sorted((d, d_target))
    for so, do, *_ in others:
        if abs(ref.wrap_ds(so - s)) < half_len and lo - CAR_WIDTH - 0.1 < do < hi + CAR_WIDTH + 0.1 \
                and abs(do - d) > 0.2:
            return d
    return d_target
