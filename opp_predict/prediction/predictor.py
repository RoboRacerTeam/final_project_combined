"""Glue: one ParticleFilter per opponent, fed with observations, queried for predictions."""
from __future__ import annotations

import numpy as np

from .behaviors import BehaviorModel, Context
from .particle_filter import PFConfig, ParticleFilter
from .types import Observation, Prediction


class Predictor:
    def __init__(self, models: list[BehaviorModel], pf_cfg: PFConfig | None = None,
                 seed: int = 0, max_coast: float = 2.0, start: str = "obs"):
        """max_coast: s; an opponent not observed for longer than this gets no prediction
        (its filter is kept, so the controller belief survives until it is seen again)."""
        self.start = start
        self.models = models
        self.pf_cfg = pf_cfg or PFConfig()
        self.rng = np.random.default_rng(seed)
        self.filters: dict[int, ParticleFilter] = {}
        self.last_t: dict[int, float] = {}
        self.last_z: dict[int, np.ndarray] = {}
        self.t_obs: dict[int, float] = {}          # time of the latest observation
        self.max_coast = max_coast

    @property
    def strategy_names(self) -> list[str]:
        return [m.name for m in self.models]

    def on_observation(self, obs: Observation, ctx: Context) -> None:
        """Feed one observation."""
        pf = self.filters.get(obs.opp_id)
        if pf is None:
            pf = ParticleFilter(self.models, self.pf_cfg, self.rng)
            pf.init(obs.state)
            self.filters[obs.opp_id] = pf
        else:
            dt = obs.t - self.last_t[obs.opp_id]
            if dt <= 0:
                return
            pf.predict(dt, ctx)
            pf.update(obs.state)
            pf.resample()
        self.last_t[obs.opp_id] = obs.t
        self.last_z[obs.opp_id] = np.asarray(obs.state, float)[:4].copy()
        self.t_obs[obs.opp_id] = obs.t

    def advance(self, opp_id: int, t: float, ctx: Context) -> None:
        """The opponent was NOT observed at time t (out of view, occluded, missed): move its
        particles forward with their models, no update."""
        pf = self.filters.get(opp_id)
        if pf is None:
            return
        dt = t - self.last_t[opp_id]
        if dt <= 0:
            return
        if t - self.t_obs[opp_id] > self.max_coast:
            self.last_t[opp_id] = t
            return
        pf.predict(dt, ctx)
        self.last_t[opp_id] = t

    def since_obs(self, opp_id: int, t: float) -> float:
        """Seconds since opponent opp_id was last observed (inf if never)."""
        return t - self.t_obs[opp_id] if opp_id in self.t_obs else np.inf

    def predict(self, opp_id: int, ctx: Context, horizon: float = 2.0, dt: float = 0.05,
                m: int = 10) -> Prediction | None:
        """Trajectory bundle for one opponent (None if never observed)."""
        pf = self.filters.get(opp_id)
        if pf is None:
            return None
        stale = self.last_t[opp_id] - self.t_obs[opp_id]   # s since the last observation
        if stale > self.max_coast:
            return None
        fresh = stale < 1e-9
        w = pf.weights()
        mu = pf.strategy_probs()
        K = len(self.models)
        base = np.ones(K, int) if m >= K else np.zeros(K, int)   # every model shows >= 1 line
        raw = mu * (m - base.sum())
        slots = base + np.floor(raw).astype(int)
        for k in np.argsort(-(raw - np.floor(raw)))[: m - slots.sum()]:
            slots[k] += 1
        best = int(np.argmax(mu))
        if slots[best] == 0:
            slots[best] = 1
            slots[int(np.argmax(slots))] -= 1
        top, tw = [], []
        for k in range(K):
            members = np.flatnonzero(pf.model_idx == k)
            n_k = min(slots[k], len(members))
            if n_k == 0:
                continue
            chosen = members[np.argsort(-w[members])[:n_k]]
            wk = w[chosen] / max(w[chosen].sum(), 1e-300)
            top.append(chosen)
            tw.append(mu[k] * wk)
        top = np.concatenate(top)
        tw = np.concatenate(tw)
        tw = tw / tw.sum()
        if self.start == "filtered":
            st, ww = pf.states, w / w.sum()
            z0 = np.array([ww @ st[:, 0], ww @ st[:, 1],
                           np.arctan2(ww @ np.sin(st[:, 2]), ww @ np.cos(st[:, 2])), ww @ st[:, 3]])
        else:
            z0 = self.last_z[opp_id]
        H = int(round(horizon / dt))
        trajs = np.empty((len(top), H + 1, 5))
        for k, model in enumerate(self.models):
            sel = np.flatnonzero(pf.model_idx[top] == k)
            if len(sel):
                start = pf.states[top[sel]].copy()
                if fresh:
                    start[:, :4] = z0
                # not observed now: start where each particle believes the car is
                trajs[sel] = model.rollout(start, pf.theta[top[sel]], ctx, horizon, dt)
        pos = trajs[:, :, 1:3]
        mean = (tw[:, None, None] * pos).sum(0)
        std = np.sqrt((tw[:, None] * ((pos - mean) ** 2).sum(-1)).sum(0))
        return Prediction(opp_id, self.last_t[opp_id], self.strategy_names, mu, trajs, tw,
                          pf.model_idx[top].copy(), extra={"pos_std": std, "since_obs": stale})
