"""opp_predict on the real car: ONE opponent, detections give its position only."""
from __future__ import annotations

import numpy as np

from collections import deque

from ..prediction.behaviors import default_models
from ..prediction.opponent_driver import context_from_env
from ..prediction.particle_filter import PFConfig
from ..prediction.predictor import Predictor
from ..prediction.types import Observation
from ..rl.features import M_LINES, MAX_COAST, N_MODELS, PRED_DT, T_FEAT

OPP = 1


class RealPFPredictor:
    name = "pf_real"

    def __init__(self, use_models=("pure_pursuit", "rrt"), opp_speed=2.5, seed=0,
                 seen_window=0.2, sigma_yaw=0.4, sigma_v=0.8, v_window=0.6, sigma_pos=0.3, smooth=0.3):
        """seen_window: s; a detection younger than this counts as 'seen now' (since = 0)
        v_window: s of detections used for the speed (line fit of s over t; a longer window is
        smoother, a shorter one follows braking faster)"""
        self.use_models = list(use_models)
        self.opp_speed, self.seed = opp_speed, seed
        self.seen_window, self.sigma_yaw, self.sigma_v, self.v_window = seen_window, sigma_yaw, sigma_v, v_window
        self.sigma_pos = sigma_pos
        self.smooth = smooth
        self.pred = None

    def reset(self, inner=None):
        models = default_models(opp_speed=self.opp_speed)
        keep = [k for k, m in enumerate(models) if m.name in self.use_models]
        self.keep_idx = np.array(keep)
        models = [models[k] for k in keep]
        cfg = PFConfig()
        cfg.n_per_model["mpc"] = 4
        cfg.sigma_yaw, cfg.sigma_v, cfg.sigma_pos = self.sigma_yaw, self.sigma_v, self.sigma_pos
        cfg.reanchor_dist = max(cfg.reanchor_dist, 3.0 * self.sigma_pos)
        self.pred = Predictor(models, cfg, seed=self.seed, max_coast=MAX_COAST, start="filtered")
        self.last_det = None          # (t, s, x, y)
        self.last_obs = None          # (t, s, d) smoothed detection
        self.hist = deque()
        self.v_est = self.opp_speed
        self.cache = {}

    def on_detection(self, inner, t, x, y):
        """A detection at time t (s, same clock as inner.t), map frame."""
        ref = inner.ref
        s, d, _ = ref.project(float(x), float(y))
        if self.last_det is not None:
            dt = t - self.last_det[0]
            if dt <= 1e-3:
                return
            if dt > 1.0:
                self.hist.clear()
        s_u = s if not self.hist else self.hist[-1][1] + ref.wrap_ds(s - self.last_det[1])
        self.hist.append((t, s_u, d))
        while self.hist and self.hist[0][0] < t - self.v_window:
            self.hist.popleft()
        x_raw, y_raw, s_raw = x, y, s
        if len(self.hist) >= 3 and self.hist[-1][0] - self.hist[0][0] > 0.25:
            ts, ss, dd = np.array(self.hist).T
            v, s0 = np.polyfit(ts - ts[0], ss, 1)
            self.v_est = float(np.clip(v, 0.0, 9.0))
            if self.smooth > 0:
                # smoothed detection: s from the straight-line fit (no lag at constant speed),
                # d = median of the last `smooth` seconds; back to x, y on the race line
                s = float((s0 + v * (t - ts[0])) % ref.length)
                d = float(np.median(dd[ts >= t - self.smooth]))
                x, y, _ = ref.point(s, d)
        yaw = float(ref.yaw[ref.idx(s)])
        if OPP in self.pred.last_t:
            t = max(t, self.pred.last_t[OPP] + 1e-3)
        z = np.array([x, y, yaw, self.v_est])
        self.pred.on_observation(Observation(t=t, opp_id=OPP, state=z), context_from_env(inner))
        self.last_det = (t, s_raw, x_raw, y_raw)
        self.last_obs = (t, s, d)

    def on_tick(self, inner):
        """No new detection this tick: move the particles to inner.t."""
        self.pred.advance(OPP, inner.t, context_from_env(inner))

    def since(self, t):
        return self.pred.since_obs(OPP, t) if self.pred is not None else np.inf

    def estimate(self, inner):
        """Filtered [x, y, yaw, v] of the opponent now, or None if lost / never seen."""
        since = self.since(inner.t)
        if since > MAX_COAST:
            return None
        if self.last_obs is not None and since <= self.seen_window:
            # seen just now: the (smoothed) detection moved on along the race line at the
            # measured speed. The particles keep driving between detections (their models never
            # stand still), so their mean jumps back and forth with a slow or stopped car.
            ref = inner.ref
            t0, s0, d0 = self.last_obs
            x, y, yaw = ref.point((s0 + self.v_est * max(inner.t - t0, 0.0)) % ref.length, d0)
            return np.array([x, y, yaw, self.v_est])
        p = self.cache.get(OPP) or self.pred.predict(OPP, context_from_env(inner), horizon=T_FEAT[-1], dt=PRED_DT)
        if p is None:
            return None
        self.cache[OPP] = p
        w = p.traj_weights / max(p.traj_weights.sum(), 1e-9)
        st = p.trajectories[:, 0, 1:5]
        return np.array([w @ st[:, 0], w @ st[:, 1],
                         np.arctan2(w @ np.sin(st[:, 2]), w @ np.cos(st[:, 2])), w @ st[:, 3]])

    def tracks(self, inner, camera=None, perfect=False):
        self.cache = {}
        z = self.estimate(inner)
        if z is None:
            return {}
        since = self.since(inner.t)
        return {OPP: (z, 0.0 if since < self.seen_window else since)}

    def predict(self, inner, i, z, since=0.0):
        p = self.cache.get(i) or self.pred.predict(i, context_from_env(inner), horizon=T_FEAT[-1], dt=PRED_DT)
        if p is None:
            return np.zeros(N_MODELS), np.zeros((M_LINES, len(T_FEAT), 2)), np.zeros(M_LINES)
        order = np.argsort(-p.traj_weights)[:M_LINES]
        idx = [int(round(t / PRED_DT)) for t in T_FEAT]
        lines = p.trajectories[order][:, idx, 1:3]
        w = p.traj_weights[order]
        if len(order) < M_LINES:
            pad = M_LINES - len(order)
            lines = np.concatenate([lines, np.zeros((pad, len(T_FEAT), 2))])
            w = np.r_[w, np.zeros(pad)]
        probs = np.zeros(N_MODELS)
        probs[self.keep_idx] = np.asarray(p.strategy_probs, float)
        return probs, lines, w / max(w.sum(), 1e-9)
