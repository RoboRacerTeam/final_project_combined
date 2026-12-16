"""Particle filter over (state, behavior model, parameters) for ONE opponent."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import vehicle_model
from .behaviors import BehaviorModel, Context


@dataclass
class PFConfig:
    # initial particles per model name; expensive models (MPC) get few
    n_per_model: dict = field(default_factory=lambda: {
        "pure_pursuit": 60, "mpc": 6, "rrt": 30})
    # measurement noise used for scoring (NOT the true sensor noise: it must also absorb the
    # mismatch between the gym dynamics and our kinematic model)
    sigma_pos: float = 0.15        # m
    sigma_yaw: float = 0.15        # rad
    sigma_v: float = 0.30          # m/s
    # process noise added in predict(), per second (scaled by sqrt(dt))
    q_pos: float = 0.05
    q_yaw: float = 0.05
    q_v: float = 0.20
    q_steer: float = 0.10
    sigma_steer: float = 0.05
    switch_prob: float = 0.01
    min_model_prob: float = 0.01
    min_per_model: int = 3
    ess_threshold: float = 0.5
    theta_jitter: float = 0.05
    max_step: float = 0.05
    # model evidence (how fast P(model) moves). One observation changes the log-odds between two
    # models by at most evidence_temper * (difference of their log-likelihoods), clipped to
    # +-max_logodds_step. The models differ from the gym by a few cm themselves (kinematic vs
    # dynamic model), so a single observation must not be able to flip 0.01 -> 0.98.
    evidence_temper: float = 0.3
    max_logodds_step: float = 0.15
    reanchor_dist: float = 0.5


class ParticleFilter:
    def __init__(self, models: list[BehaviorModel], cfg: PFConfig | None = None,
                 rng: np.random.Generator | None = None):
        self.models = models
        self.cfg = cfg or PFConfig()
        self.rng = rng or np.random.default_rng()
        self.states = self.model_idx = self.theta = self.logw = None

    @property
    def n(self) -> int:
        return 0 if self.states is None else len(self.states)

    def init(self, state: np.ndarray) -> None:
        """Create cfg.n_per_model[model.name] particles for every model around the first
        observation."""
        c, rng = self.cfg, self.rng
        K = len(self.models)
        counts = [c.n_per_model.get(m.name, 20) for m in self.models]
        N = sum(counts)
        self.states = np.tile(np.append(np.asarray(state, float)[:4], 0.0), (N, 1))  # + steer
        self.states += rng.normal(0, [c.sigma_pos, c.sigma_pos, c.sigma_yaw, c.sigma_v, c.sigma_steer],
                                  (N, 5))
        self.states[:, 3] = np.maximum(self.states[:, 3], 0)
        self.model_idx = np.concatenate([np.full(n, k) for k, n in enumerate(counts)])
        self.theta = np.vstack([m.sample_params(rng, n) for m, n in zip(self.models, counts)])
        self.logw = np.concatenate([np.full(n, -np.log(K * n)) for n in counts])

    def predict(self, dt: float, ctx: Context) -> None:
        """Move every particle forward by dt with its own model, then add process noise."""
        c = self.cfg
        n_sub = max(1, int(np.ceil(dt / c.max_step - 1e-9)))
        h = dt / n_sub
        if getattr(self, "u_hold", None) is None or len(self.u_hold) != self.n:
            self.u_hold = np.zeros((self.n, 2))
            self.t_hold = np.full(self.n, np.inf)
        for _ in range(n_sub):
            u = np.zeros((self.n, 2))
            for k, m in enumerate(self.models):
                mask = self.model_idx == k
                if not mask.any():
                    continue
                if m.control_period > 0:
                    stale = mask & (self.t_hold >= m.control_period - 1e-9)
                    if stale.any():
                        self.u_hold[stale] = m.control(self.states[stale], self.theta[stale], ctx)
                        self.t_hold[stale] = 0.0
                    u[mask] = self.u_hold[mask]
                else:
                    u[mask] = m.control(self.states[mask], self.theta[mask], ctx)
            self.t_hold += h
            self.states = vehicle_model.step(self.states, u, h)
        s = self.states
        s += self.rng.normal(0, [c.q_pos, c.q_pos, c.q_yaw, c.q_v, c.q_steer], (self.n, 5)) * np.sqrt(dt)
        s[:, 4] = np.clip(s[:, 4], -vehicle_model.MAX_STEER, vehicle_model.MAX_STEER)
        s[:, 3] = np.maximum(s[:, 3], 0)
        self.states = s

    def update(self, z: np.ndarray) -> None:
        """Score particles against the observation z = [x, y, yaw, v]."""
        c = self.cfg
        z = np.asarray(z, float)[:4]
        e = self.states[:, :4] - z[None]   # steering is not observed
        yaw_e = np.angle(np.exp(1j * e[:, 2]))
        ll = -0.5 * ((e[:, 0] ** 2 + e[:, 1] ** 2) / c.sigma_pos ** 2 + yaw_e ** 2 / c.sigma_yaw ** 2
                     + e[:, 3] ** 2 / c.sigma_v ** 2)
        # two levels:
        #   inside a model: full likelihood (pick the particles that match best)
        #   between models: tempered + clipped marginal likelihood (P(model) moves slowly)
        K = len(self.models)
        lse = lambda a: a.max() + np.log(np.exp(a - a.max()).sum()) if len(a) else -np.inf  # noqa: E731
        log_mass = np.full(K, -np.inf)
        evid = np.zeros(K)                   # log p(z | model)
        new = self.logw + ll
        for k in range(K):
            mk = self.model_idx == k
            if not mk.any():
                continue
            log_mass[k] = lse(self.logw[mk])
            evid[k] = lse(new[mk]) - log_mass[k]
            new[mk] -= lse(new[mk])          # normalized inside the model
        ok = np.isfinite(log_mass)
        ev = c.evidence_temper * (evid - evid[ok].max())
        ev = np.clip(ev - ev[ok].mean(), -c.max_logodds_step, c.max_logodds_step)
        log_mass = log_mass + ev
        log_mass -= lse(log_mass[ok])
        for k in range(K):
            mk = self.model_idx == k
            if mk.any():
                new[mk] += log_mass[k]
        self.logw = new
        mx = self.logw.max()
        self.logw -= mx + np.log(np.exp(self.logw - mx).sum())
        # re-anchor: a model that drifted away keeps its weight (it was scored above) but its
        # particles restart from the observed state. Predictions always start at the observation
        # anyway (Predictor.predict); this keeps the hidden steering of a long-unlikely model
        # meaningful and lets it be judged again from where the car really is.
        c = self.cfg
        dist = np.hypot(e[:, 0], e[:, 1])
        for k in range(len(self.models)):
            mask = self.model_idx == k
            if mask.any() and dist[mask].min() > c.reanchor_dist:
                n_k = int(mask.sum())
                self.states[mask, :4] = z + self.rng.normal(
                    0, [c.sigma_pos, c.sigma_pos, c.sigma_yaw, c.sigma_v], (n_k, 4))
                self.states[mask, 3] = np.maximum(self.states[mask, 3], 0)
                if getattr(self, "t_hold", None) is not None:
                    self.t_hold[mask] = np.inf

    def weights(self) -> np.ndarray:
        """(N,) normalized weights = exp(logw) / sum."""
        w = np.exp(self.logw - self.logw.max())
        return w / w.sum()

    def ess(self) -> float:
        """Effective sample size 1 / sum(w^2)."""
        w = self.weights()
        return float(1.0 / np.sum(w ** 2))

    def strategy_probs(self) -> np.ndarray:
        """(K,) P(model k) = sum of the weights of particles with model_idx == k."""
        return np.bincount(self.model_idx, weights=self.weights(), minlength=len(self.models))

    def resample(self, force: bool = False) -> bool:
        """Resample WITHIN each model, keeping the model probabilities."""
        c, rng, K = self.cfg, self.rng, len(self.models)
        if not force and self.ess() >= c.ess_threshold * self.n:
            return False
        w = self.weights()
        mu = np.bincount(self.model_idx, weights=w, minlength=K)
        if K > 1:
            mu = (1 - c.switch_prob) * mu + c.switch_prob * (1 - mu) / (K - 1)
        mu = np.maximum(mu, c.min_model_prob)
        mu /= mu.sum()

        new_idx, new_logw = [], []
        for k, m in enumerate(self.models):
            n_k = c.n_per_model.get(m.name, 20)
            members = np.flatnonzero(self.model_idx == k)
            if len(members) == 0:
                members = np.array([int(np.argmax(w))])
            wk = w[members]
            wk = wk / wk.sum() if wk.sum() > 0 else np.full(len(members), 1.0 / len(members))
            u = (np.arange(n_k) + rng.random()) / n_k
            pick = members[np.minimum(np.searchsorted(np.cumsum(wk), u), len(members) - 1)]
            new_idx.append(pick)
            new_logw.append(np.full(n_k, np.log(mu[k] / n_k)))
        idx = np.concatenate(new_idx)
        counts = [len(x) for x in new_idx]
        self.states = self.states[idx].copy()
        self.theta = self.theta[idx].copy()
        self.model_idx = np.concatenate([np.full(n, k) for k, n in enumerate(counts)])
        self.logw = np.concatenate(new_logw)
        # a particle copied from another model (empty-model fallback) gets that model's params
        for k, m in enumerate(self.models):
            mask = self.model_idx == k
            bad = mask & ((self.theta < m.param_low - 1e-12) | (self.theta > m.param_high + 1e-12)).any(1)
            if bad.any():
                self.theta[bad] = m.sample_params(rng, int(bad.sum()))
            span = m.param_high - m.param_low
            self.theta[mask] = np.clip(
                self.theta[mask] + rng.normal(0, 1, (int(mask.sum()), len(span))) * c.theta_jitter * span,
                m.param_low, m.param_high)
        if getattr(self, "u_hold", None) is not None:
            self.u_hold = self.u_hold[idx]
            self.t_hold = np.full(len(idx), np.inf)      # recompute at the next predict
        return True

    def top_particles(self, m: int) -> np.ndarray:
        """Indices of the m highest-weight particles (descending)."""
        return np.argsort(-self.weights())[:m]
