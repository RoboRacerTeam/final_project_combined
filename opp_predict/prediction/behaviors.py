"""Behavior models ("prototypes") = one of the team's controllers + the kinematic vehicle model."""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from ..controllers_lib import waypoint_path
from ..controllers_lib.pure_pursuit_core import PurePursuitCore
from ..track_utils import RefLine
from . import vehicle_model
from .types import P_MAX


@dataclass
class Context:
    """Everything a behavior may need besides its own state."""
    ref: RefLine
    t: float = 0.0
    ego_state: np.ndarray | None = None


def speed_to_accel(v: np.ndarray, speed_cmd: np.ndarray, k: float = 5.0) -> np.ndarray:
    """Vectorized P loop turning the controller's speed command into an acceleration
    (stands in for the VESC / gym speed controller)."""
    return np.clip(k * (np.asarray(speed_cmd) - np.asarray(v)), -vehicle_model.MAX_DECEL, vehicle_model.MAX_ACCEL)


class BehaviorModel:
    name = "base"
    control_period = 0.0
    param_names = ("p0", "p1", "p2", "p3")
    param_low = np.zeros(P_MAX)
    param_high = np.zeros(P_MAX)

    def sample_params(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """(n, P_MAX) uniform samples in [param_low, param_high]."""
        return rng.uniform(self.param_low, self.param_high, size=(n, P_MAX))

    def drive(self, states: np.ndarray, theta: np.ndarray, ctx: Context):
        """Override: return steer (N,), speed (N,) from the controller core."""
        raise NotImplementedError

    def control(self, states: np.ndarray, theta: np.ndarray, ctx: Context) -> np.ndarray:
        """(N, 2) [steer, accel] = drive() + speed_to_accel()."""
        steer, speed = self.drive(states, theta, ctx)
        return np.column_stack([steer, speed_to_accel(states[:, 3], speed)])

    def rollout(self, states: np.ndarray, theta: np.ndarray, ctx: Context,
                horizon: float = 2.0, dt: float = 0.05) -> np.ndarray:
        """Simulate the closed loop forward."""
        H = int(round(horizon / dt))
        out = np.empty((len(states), H + 1, 5))
        s = vehicle_model.with_steer(states).copy()
        out[:, 0, 0] = 0.0
        out[:, 0, 1:] = s[:, :4]
        for h in range(1, H + 1):
            s = vehicle_model.step(s, self.control(s, theta, ctx), dt)
            out[:, h, 0] = h * dt
            out[:, h, 1:] = s[:, :4]
        return out


class PurePursuitBehavior(BehaviorModel):
    """Opponent runs pure_pursuit_node on a raceline."""
    name = "pure_pursuit"
    param_names = ("L", "Kp", "speed_multiplier", "max_V")
    param_low = np.array([1.2, 0.60, 0.80, 4.0])
    param_high = np.array([2.2, 0.90, 1.10, 6.0])

    def __init__(self, track_csv: str = waypoint_path("pp")):
        self.core = PurePursuitCore(track_csv)

    def drive(self, states, theta, ctx):
        """core.compute_batch with one parameter value per particle (theta columns)."""
        return self.core.compute_batch(states[:, :4], L=theta[:, 0], Kp=theta[:, 1], speed_multiplier=theta[:, 2], max_V=theta[:, 3])


class MPCBehavior(BehaviorModel):
    """Opponent runs mpc_node."""
    name = "mpc"
    control_period = 0.1
    param_names = ("v_scale", "v_cap", "-", "-")      # v_cap 0 = no cap
    param_low = np.array([0.8, 0.0, 0.0, 0.0])
    param_high = np.array([1.2, 0.0, 0.0, 0.0])

    def __init__(self, waypoints_csv: str = waypoint_path("mpc")):
        self._csv, self._core = waypoints_csv, None

    @property
    def core(self):
        if self._core is None:
            from ..controllers_lib.mpc_core import MPCCore
            self._core = MPCCore(self._csv)
        return self._core

    def drive(self, states, theta, ctx):
        """Loop over particles (unavoidable): core.compute(x, y, yaw, v, warm_start=False,
        v_scale=theta[i, 0])."""
        out = np.array([self.core.compute(*st[:4], warm_start=False, v_scale=th[0], v_cap=th[1])[:2]
                        for st, th in zip(states, theta)])
        return out[:, 0], out[:, 1]

    plan_chain = False

    def rollout(self, states, theta, ctx, horizon=2.0, dt=0.05):
        """Closed loop, like the real car: re-solve the MPC every control_period (0.1 s), hold
        [steer, speed] in between, integrate the kinematic model (with the steering-rate limit)
        every dt."""
        if self.plan_chain:
            return self._rollout_plan_chain(states, theta, ctx, horizon, dt)
        H = int(round(horizon / dt))
        out = np.empty((len(states), H + 1, 5))
        s = vehicle_model.with_steer(np.asarray(states, float)).copy()
        out[:, 0, 0] = 0.0
        out[:, 0, 1:] = s[:, :4]
        t_since = np.inf
        steer = speed = None
        for h in range(1, H + 1):
            if t_since >= self.control_period - 1e-9:
                steer, speed = self.drive(s, theta, ctx)   # one solve per line
                t_since = 0.0
            u = np.column_stack([steer, speed_to_accel(s[:, 3], speed)])
            s = vehicle_model.step(s, u, dt)
            t_since += dt
            out[:, h, 0] = h * dt
            out[:, h, 1:] = s[:, :4]
        return out

    def _rollout_plan_chain(self, states, theta, ctx, horizon=2.0, dt=0.05):
        """Old fast rollout: use the MPC's OWN predicted plan (TK * DTK = 0.8 s) instead of
        re-solving, and re-solve only at the end of each plan."""
        H = int(round(horizon / dt))
        t_grid = np.arange(H + 1) * dt
        out = np.empty((len(states), H + 1, 5))
        cfg = self.core.config
        for n, (st, th) in enumerate(zip(np.asarray(states, float), theta)):
            ts, xs, ys, yaws, vs = [0.0], [st[0]], [st[1]], [st[2]], [st[3]]
            cur, t0 = st[:4].copy(), 0.0
            ok = True
            while t0 < horizon - 1e-9:
                _, _, plan = self.core.compute(*cur, warm_start=False, v_scale=th[0], v_cap=th[1])
                if plan is None:
                    ok = False
                    break
                px, py, pv, pyaw = plan
                k = np.arange(1, plan.shape[1])
                ts += list(t0 + k * cfg.DTK); xs += list(px[1:]); ys += list(py[1:])
                yaws += list(pyaw[1:]); vs += list(np.maximum(pv[1:], 0.0))
                t0 += (plan.shape[1] - 1) * cfg.DTK
                cur = np.array([px[-1], py[-1], pyaw[-1], max(pv[-1], 0.0)])
            if not ok:
                out[n] = BehaviorModel.rollout(self, st[None], th[None], ctx, horizon, dt)[0]
                continue
            ts = np.array(ts); yaws = np.unwrap(np.array(yaws))
            out[n, :, 0] = t_grid
            out[n, :, 1] = np.interp(t_grid, ts, xs)
            out[n, :, 2] = np.interp(t_grid, ts, ys)
            out[n, :, 3] = np.angle(np.exp(1j * np.interp(t_grid, ts, yaws)))
            out[n, :, 4] = np.interp(t_grid, ts, vs)
            out[n, 0, 1:] = st[:4]
        return out


class RRTApproxBehavior(BehaviorModel):
    """Approximation of rrt_node for prediction (the real one needs a scan per particle)."""
    name = "rrt"
    param_names = ("L", "Kp", "max_V", "track_lookahead")
    param_low = np.array([1.5, 0.70, 1.40, 0.5])
    param_high = np.array([2.0, 1.00, 1.90, 0.8])
    grid_length, grid_width, wheelbase = 4.0, 2.0, 0.33

    def __init__(self, track_csv: str = waypoint_path("rrt")):
        self.core = PurePursuitCore(track_csv)  # only used for the goal point

    def drive(self, states, theta, ctx):
        core = self.core
        L = theta[:, 0]
        n = len(core.track)
        xy = states[:, :2]
        d2 = ((xy[:, None, :] - core.track[None, :, :2]) ** 2).sum(-1)
        closest = d2.argmin(1)
        idx = (closest[:, None] + np.arange(1, n)[None, :]) % n
        dist2 = ((core.track[idx, :2] - xy[:, None, :]) ** 2).sum(-1)
        first = np.argmax(dist2 > (L ** 2)[:, None], axis=1)
        goal = core.track[idx[np.arange(len(states)), first], :2]
        dx, dy = goal[:, 0] - xy[:, 0], goal[:, 1] - xy[:, 1]
        c, s_ = np.cos(states[:, 2]), np.sin(states[:, 2])
        gx, gy = c * dx + s_ * dy, -s_ * dx + c * dy
        m = 0.1
        gx = np.clip(gx, 0.3, self.grid_length / 2 - m)
        gy = np.clip(gy, -self.grid_width / 2 + m, self.grid_width / 2 - m)
        dist = np.hypot(gx, gy)
        la = theta[:, 3]
        scale = np.where(dist > la, la / np.maximum(dist, 1e-9), 1.0)
        tx, ty = gx * scale, gy * scale
        d_sq = tx ** 2 + ty ** 2
        curv = np.where(d_sq > 1e-6, 2 * ty / np.maximum(d_sq, 1e-9), 0.0)
        steer = np.clip(theta[:, 1] * np.arctan(self.wheelbase * curv), -vehicle_model.MAX_STEER, vehicle_model.MAX_STEER)
        speed = np.where(np.abs(steer) > 0.35, theta[:, 2] * np.exp(-2.0 * np.abs(steer) / 2.5), theta[:, 2])
        return steer, speed


def default_models(opp_speed: float | None = None) -> list[BehaviorModel]:
    """Order matters: the sim driver uses the same indices as true labels."""
    models = [PurePursuitBehavior(), MPCBehavior(), RRTApproxBehavior()]
    if opp_speed:
        lo, hi = 0.9 * opp_speed, 1.1 * opp_speed
        pp, mpc, rrt = models[0], models[1], models[2]
        pp.param_low = np.array([1.2, 0.60, 0.95, lo]);  pp.param_high = np.array([2.2, 0.90, 1.05, hi])
        # MPC: keep its curvature-based speed profile, but cap it at the common speed
        mpc.param_low = np.array([0.95, lo, 0.0, 0.0]); mpc.param_high = np.array([1.05, hi, 0.0, 0.0])
        rrt.param_low = np.array([1.5, 0.70, lo, 0.5]);  rrt.param_high = np.array([2.0, 1.00, hi, 0.8])
    return models
