"""Drives the sim opponents with the team's REAL controllers, so every opponent has a true label."""
from __future__ import annotations

import numpy as np

from ..controllers import lateral_speed, safety_speed_cap, speed_to_accel
from ..controllers_lib import waypoint_path
from ..controllers_lib.pure_pursuit_core import PurePursuitCore
from ..controllers_lib.rrt_core import RRTCore
from .behaviors import BehaviorModel, Context

TRUE_LABELS = (0, 1, 2)
PERIOD = {0: 0.0, 1: 0.1, 2: 0.05}


def context_from_env(env) -> Context:
    """Build a Context from the env's current state."""
    e = env.cars[0]
    return Context(ref=env.ref, t=env.t, ego_state=np.array([e["x"], e["y"], e["yaw"], e["v"]]))


class BehaviorOpponentDriver:
    def __init__(self, models: list[BehaviorModel], label_probs=None, use_safety: bool = True,
                 seed: int = 0, fixed_labels=None, period: dict | None = None,
                 fallback_creep: float = 0.0, rrt_kwargs: dict | None = None):
        """label_probs: probability of each label in TRUE_LABELS (default uniform)."""
        self.models = models
        self.period = {**PERIOD, **(period or {})}
        self.label_probs = label_probs
        # fixed_labels: list of model names or indices, one per opponent (car 1, 2, 3, ...).
        # None -> every opponent gets a DIFFERENT allowed controller when possible (random order);
        #         with fewer allowed controllers than opponents they are reused round-robin.
        self.fixed_labels = fixed_labels
        self.use_safety = use_safety
        self.seed = seed
        self.labels: dict[int, int] = {}          # opponent index -> true label
        self.theta: dict[int, np.ndarray] = {}
        self.cores: dict[int, object] = {}
        self.hold: dict[int, tuple] = {}
        # failed solve (MPC infeasible / RRT no path): training keeps the last steering and slows
        # to 0.8 v, which can end in a standstill (0.8 * 0 = 0). fallback_creep > 0 (ROS, real
        # car): steer with pure pursuit on the same waypoints instead, at >= this speed (m/s)
        self.fallback_creep = fallback_creep
        self.rrt_kwargs = dict(rrt_kwargs or {})
        self._fallback_pp = None

    def reset(self, env, rng: np.random.Generator) -> None:
        """For every opponent i in 1 .."""
        self.labels, self.theta, self.cores, self.hold = {}, {}, {}, {}
        n_opp = env.cfg.num_agents - 1
        names = [m.name for m in self.models]
        if self.fixed_labels is not None:
            assign = [names.index(l) if isinstance(l, str) else int(l) for l in self.fixed_labels]
            if len(assign) < n_opp:
                raise ValueError(f"fixed_labels has {len(assign)} entries for {n_opp} opponents")
        else:
            probs = self.label_probs if self.label_probs is not None else [1.0] * len(TRUE_LABELS)
            allowed = [lab for lab, p in zip(TRUE_LABELS, probs) if p > 0]
            order = list(rng.permutation(allowed))
            assign = [order[k % len(order)] for k in range(n_opp)]
        for i in range(1, env.cfg.num_agents):
            lab = int(assign[i - 1])
            if lab not in TRUE_LABELS:
                raise ValueError(f"{names[lab]} cannot drive a sim car (prediction fallback only)")
            th = self.models[lab].sample_params(rng, 1)[0]
            if lab == 0:
                core = PurePursuitCore(waypoint_path("pp"), L=th[0], Kp=th[1], speed_multiplier=th[2], max_V=th[3])
            elif lab == 1:
                from ..controllers_lib.mpc_core import MPCCore
                core = MPCCore(waypoint_path("mpc"), v_scale=th[0], v_cap=th[1] if th[1] > 0 else None)
            else:
                core = RRTCore(waypoint_path("rrt"), L=th[0], Kp=th[1], max_V=th[2], track_lookahead=th[3], seed=int(rng.integers(1 << 30)),
                               **self.rrt_kwargs)
            self.labels[i], self.theta[i], self.cores[i] = lab, th, core

    def act(self, env, i: int, ctx: Context) -> tuple[float, float]:
        """Control for opponent i."""
        car, lab, core = env.cars[i], self.labels[i], self.cores[i]
        h = self.hold.get(i)
        if h is not None and env.t - h[0] < self.period[lab] - 1e-9:
            steer, speed = h[1], h[2]
        else:
            args = (car["x"], car["y"], car["yaw"], car["v"])
            if lab == 0:
                steer, speed = core.compute(*args)
            elif lab == 1:
                steer, speed, _ = core.compute(*args)
            else:
                steer, speed, _ = core.compute(*args, env.scans[i], env.scan_angle_min, env.scan_angle_inc)
            if steer is None or speed is None or not (np.isfinite(steer) and np.isfinite(speed)):
                # a failed solve (MPC infeasible, RRT no path): keep the last command, slow down
                h_prev = self.hold.get(i)
                steer = h_prev[1] if h_prev is not None else 0.0
                speed = 0.8 * car["v"]
                if self.fallback_creep > 0:
                    if self._fallback_pp is None:
                        self._fallback_pp = PurePursuitCore(waypoint_path("pp"), L=1.2, max_V=self.fallback_creep)
                    steer, _ = self._fallback_pp.compute(*args)
                    speed = max(speed, self.fallback_creep)
            self.hold[i] = (env.t, steer, speed)
        if self.use_safety:
            others = [(o["s"], o["d"], o["v"], lateral_speed(o, env.ref)) for j, o in enumerate(env.cars) if j != i]
            speed = min(speed, safety_speed_cap(speed, car["s"], car["d"], car["v"], others, env.ref,
                                                vd=lateral_speed(car, env.ref)))
        self.last_cmd = getattr(self, "last_cmd", {})
        self.last_cmd[i] = (float(steer), float(speed))
        return float(steer), speed_to_accel(speed, car["v"])
