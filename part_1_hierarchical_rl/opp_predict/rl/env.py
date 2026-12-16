"""RL decision layer environment: choose one of 6 maneuvers every 0.1 s."""
from __future__ import annotations

from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ..prediction.behaviors import default_models
from ..prediction.camera import CameraConfig, CameraSensor
from ..prediction.opponent_driver import BehaviorOpponentDriver
from ..tactical_env import TacticalConfig, TacticalRaceEnv
from . import features as F


@dataclass
class RLConfig:
    n_opponents: int = 3
    pred: str = "oracle"                    # oracle | none | pf
    obs: str = "camera"                     # camera | perfect
    ego_controller: str = "pp"              # pp (training) | mppi
    sim_dt: float = 0.05                    # 0.025 needed for mppi
    decision_dt: float = 0.1
    episode_seconds: float = 40.0
    ego_v_max: float = 6.0
    ego_modes: tuple = ((5.5, 4.5), (6.5, 7.0))
    opp_speed_range: tuple = (2.0, 3.5)
    rrt_period: float = 0.1
    action_delay: tuple = (0.0, 0.1)                   # s, per episode
    label_confusion: tuple = (0.2, 0.8)
    camera: dict = field(default_factory=lambda: dict(fov_deg=69.0, max_range=12.0, miss_prob=0.05))
    use_mask: bool = True
    spawn_gap: tuple = (2.5, 4.5)
    ego_gap: tuple = (3.0, 6.0)
    spawn_opp_lanes: tuple = (-0.25, 0.0, 0.25)
    # reward (TacticalRaceEnv). v1 (0.2 per m, overtake 1) taught "always follow": progress behind
    # a car is set by that car, and an overtake was worth only 1 of ~20 points per episode.
    # v2: little absolute progress, reward for metres GAINED on the opponents, big overtake bonus.
    w_progress: float = 0.05
    w_rel_progress: float = 0.5
    w_overtake: float = 3.0
    w_collision: float = 10.0
    w_lane_change: float = 0.02
    w_near_miss: float = 0.05
    pass_commit: bool = False
    seed: int = 0


class PredRaceEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg: RLConfig | None = None):
        super().__init__()
        self.cfg = cfg or RLConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        self.action_space = spaces.Discrete(F.N_ACTIONS)
        self.observation_space = spaces.Box(-5.0, 5.0, (F.OBS_DIM,), np.float32)
        self.inner = None
        self._build(self.cfg.n_opponents)

    def _build(self, n_opp):
        c = self.cfg
        self.driver = BehaviorOpponentDriver(default_models(opp_speed=2.5), seed=c.seed,
                                             period={2: c.rrt_period})
        tc = TacticalConfig(num_agents=n_opp + 1, sim_dt=c.sim_dt, decision_dt=c.decision_dt,
                            episode_seconds=c.episode_seconds, v_max=c.ego_v_max,
                            ego_modes=c.ego_modes, ego_controller=c.ego_controller,
                            p_static_obstacle=0.0, seed=c.seed, opp_driver=self.driver,
                            spawn_gap=c.spawn_gap, ego_gap=c.ego_gap,
                            spawn_opp_lanes=c.spawn_opp_lanes,
                            substep_callback=self._on_substep,
                            w_progress=c.w_progress, w_rel_progress=c.w_rel_progress,
                            w_overtake=c.w_overtake,
                            w_collision=c.w_collision, w_lane_change=c.w_lane_change,
                            w_near_miss=c.w_near_miss, pass_commit=c.pass_commit)
        self.inner = TacticalRaceEnv(tc)
        self.n_opp = n_opp
        cam = CameraConfig(**c.camera)
        self.camera = CameraSensor(cam, seed=c.seed + 7)
        perfect = c.obs == "perfect"
        if c.pred == "oracle":
            self.provider = F.OraclePredictor(self.rng, c.label_confusion)
        elif c.pred == "none":
            self.provider = F.NoPredictor(self.rng, c.label_confusion)
        elif c.pred == "pf":
            self.provider = F.PFPredictor(self.rng, self.camera, perfect, opp_speed=2.5, seed=c.seed)
        else:
            raise ValueError(c.pred)

    def set_stage(self, n_opponents: int):
        """Curriculum: number of opponents (1..3)."""
        if int(n_opponents) != self.n_opp:
            self._build(int(n_opponents))

    def _on_substep(self, inner):
        self.provider.on_substep(inner)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        c = self.cfg
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.provider.rng = self.rng
            self.camera.rng = np.random.default_rng(seed + 7)
        opp_speed = float(self.rng.uniform(*c.opp_speed_range))
        self.driver.models = default_models(opp_speed=opp_speed)
        self.driver.opp_speed = opp_speed
        self.inner.delay_substeps = int(round(self.rng.uniform(*c.action_delay) / c.sim_dt))
        self.inner.reset(seed=int(self.rng.integers(1 << 30)))
        self.provider.reset(self.inner)
        self.ep = dict(masked=0, steps=0, opp_speed=opp_speed)
        return self._observe(), {}

    def step(self, action):
        action = int(action)
        if self.cfg.use_mask and not self.mask[action]:
            self.ep["masked"] += 1
            action = F.FOLLOW_ACTIONS[action % F.N_MODES]
        _, reward, term, trunc, info = self.inner.step(action)
        self.ep["steps"] += 1
        obs = self._observe()
        info = dict(info, action=action, n_visible=self.last_info["n_visible"],
                    mean_speed=None)
        if term or trunc:
            info["episode_stats"] = dict(self.ep, progress=info["progress"],
                                         collision=info["collision"], rank=info["rank"],
                                         time=self.inner.t, n_opp=self.n_opp)
        return obs, float(reward), term, trunc, info

    def _observe(self):
        obs, mask, info = F.build(self.inner, self.provider, self.camera, self.cfg.obs == "perfect")
        self.mask = mask if self.cfg.use_mask else np.ones(F.N_ACTIONS, bool)
        self.last_info = info
        return obs

    def action_masks(self):
        """sb3-contrib MaskablePPO reads this."""
        return self.mask.copy()


def make_env(rank: int = 0, **kw):
    def _f():
        import os
        os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        return PredRaceEnv(RLConfig(seed=1000 * (rank + 1), **kw))
    return _f
