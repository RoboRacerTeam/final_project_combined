"""What the RL decision layer sees: ego features + one slot per visible opponent with its predicted
future, and which of the 6 maneuvers are safe (action mask).
"""
from __future__ import annotations

import numpy as np

from ..controllers import CAR_LENGTH, CAR_WIDTH
from ..prediction.behaviors import PurePursuitBehavior, default_models
from ..prediction.camera import CameraConfig, CameraSensor
from ..prediction.opponent_driver import context_from_env
from ..prediction.particle_filter import PFConfig
from ..prediction.predictor import Predictor
from ..prediction.types import Observation
from ..tactical_env import LANES, N_LIDAR_BINS, PREVIEW

K_OPP = 3                                   # opponent slots
N_MODELS = 3                                # pure_pursuit, mpc, rrt
M_LINES = 3                                 # predicted lines per opponent
T_FEAT = (0.4, 0.8, 1.2, 1.6, 2.0)
PRED_DT = 0.1
MAX_COAST = 2.0
N_MODES = 2                                 # normal, late braking
N_ACTIONS = len(LANES) * N_MODES
FOLLOW_ACTIONS = (2, 3)
ACTION_NAMES = [f"{l}/{m}" for l in ("right", "follow", "left") for m in ("normal", "late")]

EGO_DIM = 4 + len(LANES) + N_MODES + len(PREVIEW) + N_LIDAR_BINS
OPP_DIM = 6 + N_MODELS + M_LINES * len(T_FEAT) * 2 + M_LINES
OBS_DIM = EGO_DIM + K_OPP * OPP_DIM + N_ACTIONS     # + the action mask itself


class OraclePredictor:
    name = "oracle"

    def __init__(self, rng, confusion=(0.2, 0.8)):
        self.rng = rng
        self.confusion = confusion
        self.pp = PurePursuitBehavior()

    def reset(self, inner):
        self.last = {}
        self.eps = self.rng.uniform(*self.confusion)
        drv = inner.cfg.opp_driver
        self.prob = {}
        for i, lab in drv.labels.items():
            p = (1 - self.eps) * np.eye(N_MODELS)[lab] + self.eps * self.rng.dirichlet(np.ones(N_MODELS))
            self.prob[i] = p / p.sum()

    def on_substep(self, inner):
        pass

    def tracks(self, inner, camera, perfect):
        """-> {i: (z (4,) estimated now, seconds since seen)} for seen + recently seen opponents"""
        if perfect:
            dets = {i: np.array([c["x"], c["y"], c["yaw"], c["v"]]) for i, c in enumerate(inner.cars) if i > 0}
        else:
            dets = camera.observe(inner)
        self._cache = {}
        out = {}
        for i, z in dets.items():
            self.last[i] = (inner.t, z, inner.cars[i]["steer"])
            out[i] = (z, 0.0)
        for i, (t0, z0, _) in self.last.items():
            since = inner.t - t0
            if i not in out and since <= MAX_COAST + 1e-9:
                out[i] = (self._coast_position(inner, i, since), since)
        return out

    def _coast_position(self, inner, i, since):
        """Where the opponent is believed to be now: its model rolled out from where it was seen."""
        tr = self._rollout(inner, i, since)
        k = int(round(since / PRED_DT))
        return tr[0, k, 1:5]

    def _rollout(self, inner, i, since):
        if i in getattr(self, "_cache", {}):
            return self._cache[i]
        self._cache = getattr(self, "_cache", {})
        self._cache[i] = tr = self._rollout_uncached(inner, i, since)
        return tr

    def _rollout_uncached(self, inner, i, since):
        drv = inner.cfg.opp_driver
        lab, th = drv.labels[i], drv.theta[i]
        if lab == 0:
            base = np.array(th, float)                              # L, Kp, speed_mult, max_V
        elif lab == 1:
            base = np.array([1.7, 0.75, 1.0, th[1] if th[1] > 0 else 4.0])   # MPC: v_cap
        else:
            base = np.array([th[0], th[1], 1.0, th[2]])             # RRT: L, Kp, max_V
        theta = np.repeat(base[None], M_LINES, 0)
        theta[:, 3] *= np.array([1.0, 0.85, 1.15])
        t0, z0, steer0 = self.last[i]
        st = np.repeat(np.r_[z0[:4], steer0][None], M_LINES, 0)
        return self.pp.rollout(st, theta, context_from_env(inner), horizon=since + T_FEAT[-1], dt=PRED_DT)

    def predict(self, inner, i, z, since=0.0):
        """-> probs (3,), lines (M, len(T_FEAT), 2) xy, weights (M,)."""
        tr = self._rollout(inner, i, since)
        idx = [int(round((since + t) / PRED_DT)) for t in T_FEAT]
        lines = tr[:, idx, 1:3]
        spread = (since + np.array(T_FEAT))[None, :, None]
        lines = lines + self.rng.normal(0, 0.05, lines.shape) * spread
        return self.prob[i], lines, np.array([0.6, 0.2, 0.2])


class NoPredictor(OraclePredictor):
    """No prediction: an unseen car stays where it was last seen (no motion model)."""
    name = "none"

    def _coast_position(self, inner, i, since):
        return self.last[i][1]

    def predict(self, inner, i, z, since=0.0):
        return np.zeros(N_MODELS), np.zeros((M_LINES, len(T_FEAT), 2)), np.zeros(M_LINES)


class PFPredictor:
    """The real opp_predict."""
    name = "pf"

    def __init__(self, rng, camera: CameraSensor, perfect: bool, opp_speed: float, seed: int = 0):
        self.rng, self.camera, self.perfect = rng, camera, perfect
        self.opp_speed, self.seed = opp_speed, seed
        self.use_models = None

    def reset(self, inner):
        models = default_models(opp_speed=inner.cfg.opp_driver.opp_speed)
        # the policy always sees N_MODELS probabilities (pure_pursuit, mpc, rrt): a model that is
        # switched off keeps its slot with probability 0
        keep = [k for k, m in enumerate(models) if self.use_models is None or m.name in self.use_models]
        self.keep_idx = np.array(keep)
        models = [models[k] for k in keep]
        cfg = PFConfig()
        cfg.n_per_model["mpc"] = 4
        self.pred = Predictor(models, cfg, seed=self.seed, max_coast=2.0,
                              start="obs" if self.perfect else "filtered")
        self.last = {}
        self.cache = {}
        self.on_substep(inner)

    def on_substep(self, inner):
        ctx = context_from_env(inner)
        if self.perfect:
            dets = {i: np.array([c["x"], c["y"], c["yaw"], c["v"]]) for i, c in enumerate(inner.cars) if i > 0}
        else:
            dets = self.camera.observe(inner)
        for i in range(1, inner.cfg.num_agents):
            if i in dets:
                self.pred.on_observation(Observation(t=inner.t, opp_id=i, state=dets[i]), ctx)
            else:
                self.pred.advance(i, inner.t, ctx)
        self.last = dets

    def tracks(self, inner, camera, perfect):
        """Seen now: the detection."""
        out, self.cache = {}, {}
        ctx = context_from_env(inner)
        for i in range(1, inner.cfg.num_agents):
            if i in self.last:
                out[i] = (self.last[i], 0.0)
                continue
            since = self.pred.since_obs(i, inner.t)
            if since <= MAX_COAST:
                p = self.pred.predict(i, ctx, horizon=T_FEAT[-1], dt=PRED_DT)
                if p is not None:
                    w = p.traj_weights / max(p.traj_weights.sum(), 1e-9)
                    st = p.trajectories[:, 0, 1:5]
                    z = np.array([w @ st[:, 0], w @ st[:, 1],
                                  np.arctan2(w @ np.sin(st[:, 2]), w @ np.cos(st[:, 2])), w @ st[:, 3]])
                    self.cache[i] = p
                    out[i] = (z, since)
        return out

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


def ego_features(inner):
    c, ref, ego = inner.cfg, inner.ref, inner.cars[0]
    heading_err = np.angle(np.exp(1j * (ego["yaw"] - ref.yaw[ref.idx(ego["s"])])))
    lane_oh = np.eye(len(LANES))[inner.ego_lane]
    mode_oh = np.eye(N_MODES)[min(inner.ego_mode, N_MODES - 1)]
    kap = [ref.kappa[ref.idx(ego["s"] + p)] * 0.5 for p in PREVIEW]
    scan = np.asarray(inner.last_scan, np.float32)[: N_LIDAR_BINS * 5]
    lidar = scan.reshape(N_LIDAR_BINS, -1).min(axis=1) / 10.0
    return np.concatenate([[ego["v"] / c.v_max, ego["steer"] / 0.42, ego["d"], heading_err],
                           lane_oh, mode_oh, kap, lidar])


def build(inner, provider, camera, perfect, debug=False):
    """-> obs (OBS_DIM,), mask (N_ACTIONS,) bool, info dict"""
    ref, ego = inner.ref, inner.cars[0]
    tracks = provider.tracks(inner, camera, perfect)
    slots = []
    for i, (z, since) in tracks.items():
        s, d, _ = ref.project(float(z[0]), float(z[1]))
        ds = ref.wrap_ds(s - ego["s"])
        if -3.0 < ds < 15.0:
            slots.append((abs(ds), i, z, ds, d, since))
    slots.sort(key=lambda t: t[0])
    opp = np.zeros((K_OPP, OPP_DIM))
    futures = []
    dbg = []
    for k, (_, i, z, ds, d, since) in enumerate(slots[:K_OPP]):
        probs, lines, w = provider.predict(inner, i, z, since)
        if debug:
            dbg.append((i, np.array(z), since, np.array(probs), np.array(lines), np.array(w)))
        rel = np.zeros((M_LINES, len(T_FEAT), 2))
        for m in range(M_LINES):
            if w[m] <= 0:
                continue
            for j in range(len(T_FEAT)):
                sl, dl, _ = ref.project(float(lines[m, j, 0]), float(lines[m, j, 1]))
                rel[m, j] = (ref.wrap_ds(sl - ego["s"]), dl)
            futures.append((rel[m].copy(), w[m]))
        feat_lines = rel.copy()
        feat_lines[..., 0] /= 10.0
        feat_lines[..., 1] -= ego["d"]
        feat_lines[w <= 0] = 0.0
        opp[k] = np.concatenate([[1.0, ds / 10.0, d - ego["d"], z[3] / inner.cfg.v_max,
                                  (z[3] - ego["v"]) / inner.cfg.v_max, since / MAX_COAST],
                                 probs, feat_lines.ravel(), w])
        # current position counts as a line too (t = 0 .. 2 s at constant speed) for the mask
        cv = np.stack([ds + z[3] * np.array(T_FEAT), np.full(len(T_FEAT), d)], 1)
        futures.append((cv, 0.5))
    mask = action_mask(inner, futures)
    obs = np.concatenate([ego_features(inner), opp.ravel(), mask.astype(float)]).astype(np.float32)
    n_seen = sum(1 for t in slots if t[5] == 0.0)
    info = dict(n_visible=n_seen, n_tracked=len(slots))
    if debug:
        info["debug"] = dbg
    return np.clip(obs, -5, 5), mask, info


def action_mask(inner, futures, w_min=0.15):
    """A lane change is unsafe if, during the next 2 s, the ego's path toward that lane overlaps a
    likely opponent future (same s within a car length, lateral gap under a car width)."""
    ref, ego = inner.ref, inner.cars[0]
    t = np.array(T_FEAT)
    mask = np.ones(N_ACTIONS, bool)
    s_e = ego["v"] * t
    for li, frac in enumerate(LANES):
        if li == 1:
            continue
        d_t = ref.lane_offset(ego["s"], frac)
        d_e = ego["d"] + np.clip(d_t - ego["d"], -1.2 * t, 1.2 * t)
        for rel, w in futures:
            if w < w_min:
                continue
            hit = (np.abs(rel[:, 0] - s_e) < CAR_LENGTH + 0.2) & (np.abs(rel[:, 1] - d_e) < CAR_WIDTH + 0.1)
            if hit.any():
                mask[li * N_MODES:(li + 1) * N_MODES] = False
                break
    return mask
