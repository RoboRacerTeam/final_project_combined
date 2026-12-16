"""4-car tactical racing environment on top of f1tenth_gym (dev-jax)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .controllers import (CAR_LENGTH, CAR_WIDTH, OffsetMPPI, OffsetPurePursuit,
                          lane_change_guard, lateral_speed, safety_speed_cap)
from .prediction.opponent_driver import context_from_env

_PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from .track_config import MAPS_DIR, map_dir  # noqa: E402

DEFAULT_MAP = map_dir()
from .track_utils import RefLine

LANES = (-0.6, 0.0, 0.6)
N_OPP_OBS = 3
N_LIDAR_BINS = 36
PREVIEW = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0)


@dataclass
class TacticalConfig:
    map_name: str = DEFAULT_MAP
    ref_csv: str | None = None
    num_agents: int = 4
    sim_dt: float = 0.025
    decision_dt: float = 0.1            # RL step
    ego_controller: str = "mppi"        # "mppi" | "pp"
    opp_controller: str = "pp"          # "pp" | "mppi" (4x slower)
    mppi_config: str = os.path.join(_PKG_ROOT, "config", "mppi_sim.yaml")
    episode_seconds: float = 40.0
    v_max: float = 6.0
    # (a_lat, a_brake) per ego mode: safe / normal / attack
    ego_modes: tuple = ((4.5, 3.0), (5.5, 4.5), (6.5, 7.0))
    opp_alat_range: tuple = (3.0, 5.2)  # opponent skill spread
    p_static_obstacle: float = 0.25
    spawn_gap: tuple = (1.3, 3.5)
    ego_gap: tuple | None = None
    spawn_opp_lanes: tuple | None = None
    p_defend: float = 0.4
    opp_obs_mode: str = "perfect"       # "perfect" | "camera"
    camera_half_fov: float = np.deg2rad(35)
    camera_range: float = 8.0
    camera_pos_noise: float = 0.05
    camera_miss_prob: float = 0.05
    lidar_noise: float = 0.01
    # reward weights
    w_progress: float = 0.2             # per metre
    w_rel_progress: float = 0.0
    w_overtake: float = 1.0
    w_collision: float = 10.0
    w_lane_change: float = 0.02
    w_near_miss: float = 0.05
    pass_commit: bool = False
    seed: int | None = None
    # prediction experiments: drive opponents with prediction.BehaviorOpponentDriver, and get a
    # callback after every sim step (40 Hz) with the env as argument
    opp_driver: object = None
    substep_callback: object = None


def _default_ref_csv(map_name: str) -> str:
    if not os.path.exists(map_name) and os.path.isdir(os.path.join(MAPS_DIR, map_name)):
        map_name = os.path.join(MAPS_DIR, map_name)
    if os.path.exists(map_name):
        base = map_name if os.path.isdir(map_name) else os.path.dirname(map_name)
        stem = os.path.basename(os.path.normpath(base))
    else:
        import f1tenth_gym
        base = os.path.join(os.path.dirname(os.path.dirname(f1tenth_gym.__file__)), "maps", map_name)
        stem = map_name
    for suffix in ("_raceline.csv", "_centerline.csv"):
        p = os.path.join(base, stem + suffix)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"no reference csv for map {map_name}; pass ref_csv=")


class TacticalRaceEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config: TacticalConfig | None = None):
        super().__init__()
        from f1tenth_gym.envs.action import LongitudinalActionType
        from f1tenth_gym.envs.collision_models import CollisionCheckMode
        from f1tenth_gym.envs.env_config import (ControlConfig, EnvConfig, ObservationConfig,
                                                 SimulationConfig, TerminationConfig)
        from f1tenth_gym.envs.lidar import LiDARConfig
        from f1tenth_gym.envs.observation import ObservationType

        self.cfg = c = config or TacticalConfig()
        self.ref = RefLine.from_csv(c.ref_csv or _default_ref_csv(c.map_name))
        env_cfg = EnvConfig(
            map_name=c.map_name, num_agents=c.num_agents, render_enabled=False,
            collision_check=CollisionCheckMode.SEGMENT_CONTACT,
            control_config=ControlConfig(longitudinal_mode=LongitudinalActionType.ACCL),
            observation_config=ObservationConfig(type=ObservationType.DEFAULT),
            # integrator step <= 0.0125 s: the dynamic model blows up at 0.025 when a car is slow
            simulation_config=SimulationConfig(timestep=c.sim_dt,
                                               integrator_timestep=c.sim_dt / max(2, int(np.ceil(c.sim_dt / 0.0125))),
                                               max_laps=None),
            termination_config=TerminationConfig(terminate_on_collision=False),
            lidar_config=LiDARConfig(num_beams=180, angle_min=-np.pi / 2, angle_max=np.pi / 2,
                                     range_max=10.0, noise_std=c.lidar_noise),
        )
        self.sim = gym.make("f1tenth_gym:f1tenth-v0", config=env_cfg, render_mode=None).unwrapped
        self.substeps = int(round(c.decision_dt / c.sim_dt))
        self.scan_angle_min = -np.pi / 2
        self.scan_angle_inc = np.pi / (180 - 1)
        self.max_steps = int(round(c.episode_seconds / c.decision_dt))

        from .mppi_core import load_config_from_file  # jax only when MPPI is used

        self.mppi_cfg = load_config_from_file(c.mppi_config)
        if self.mppi_cfg is None:
            raise FileNotFoundError(c.mppi_config)
        self.ego_profiles = [self.ref.speed_profile(c.v_max, a, b) for a, b in c.ego_modes]
        self.action_space = spaces.Discrete(len(LANES) * len(c.ego_modes))
        obs_dim = 10 + len(PREVIEW) + N_LIDAR_BINS + 4 * N_OPP_OBS
        self.observation_space = spaces.Box(-5.0, 5.0, (obs_dim,), np.float32)
        self.np_random_local = np.random.default_rng(c.seed)

    def _car_states(self, obs):
        out = []
        for i in range(self.cfg.num_agents):
            st = obs[f"agent_{i}"]["std_state"]
            x, y, steer, v, yaw = (float(st[k]) for k in range(5))
            s, d, _ = self.ref.project(x, y)
            out.append(dict(x=x, y=y, v=v, yaw=yaw, steer=steer, s=s, d=d))
        return out

    def _spawn(self, rng):
        c, ref = self.cfg, self.ref
        s0 = rng.uniform(0, ref.length)
        poses, lanes = [], []
        s = s0
        for i in range(c.num_agents):
            if i == 1 and c.ego_gap is not None:
                s += rng.uniform(*c.ego_gap)          # ego starts behind, with room
            elif i > 0:
                s += rng.uniform(*c.spawn_gap)
            lane = rng.choice(LANES if (i == 0 or c.spawn_opp_lanes is None) else c.spawn_opp_lanes)
            d = ref.lane_offset(s, lane)
            x, y, yaw = ref.point(s, d)
            poses.append([x, y, yaw])
            lanes.append(lane)
        return np.array(poses, np.float32), lanes, s0

    def _make_tracker(self, i):
        kind = self.cfg.ego_controller if i == 0 else self.cfg.opp_controller
        if kind == "mppi":
            return OffsetMPPI(self.ref, self.mppi_cfg, seed=int(self.np_random_local.integers(1 << 30)))
        return OffsetPurePursuit(self.ref)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random if seed is not None else self.np_random_local
        c = self.cfg
        poses, lanes, s0 = self._spawn(rng)
        obs, _ = self.sim.reset(seed=int(rng.integers(1 << 30)), options={"poses": poses})
        self.cars = self._car_states(obs)
        self.trackers = [self._make_tracker(i) for i in range(c.num_agents)] \
            if not hasattr(self, "trackers") else self.trackers
        for t, car in zip(self.trackers, self.cars):
            t.reset(car["d"])

        # opponents: skill, lane habit, static obstacle?
        self.opp = []
        static_idx = (rng.integers(1, c.num_agents)
                      if c.num_agents > 1 and rng.random() < c.p_static_obstacle else -1)
        for i in range(1, c.num_agents):
            a_lat = rng.uniform(*c.opp_alat_range)
            self.opp.append(dict(
                static=(i == static_idx), lane=lanes[i],
                profile=self.ref.speed_profile(c.v_max, a_lat, rng.uniform(2.5, 5.0)),
                next_switch=rng.uniform(1.0, 6.0), defend=rng.random() < c.p_defend))

        if c.opp_driver is not None:
            for o in self.opp:
                o["static"] = False
            c.opp_driver.reset(self, rng)

        # unwrapped progress for overtake counting
        self.prog = np.array([self.ref.wrap_ds(car["s"] - s0) for car in self.cars])
        self.prev_s = np.array([car["s"] for car in self.cars])
        self.ego_lane, self.ego_mode = 1, min(1, len(c.ego_modes) - 1)
        self._prev_action = (self.ego_lane, self.ego_mode)
        self.t, self.steps = 0.0, 0
        self.last_scan = obs["agent_0"]["scan"]
        self.scans = [obs[f"agent_{i}"]["scan"] for i in range(c.num_agents)]
        self.ahead = self.prog[1:] > self.prog[0]
        return self._obs(), {}

    def step(self, action):
        c, ref = self.cfg, self.ref
        lane_i, mode_i = divmod(int(action), len(c.ego_modes))
        lane_changed = lane_i != self.ego_lane
        self.ego_lane, self.ego_mode = lane_i, mode_i
        rng = self.np_random_local

        # opponent tactics (once per decision step)
        ego = self.cars[0]
        for k, o in enumerate(self.opp):
            if o["static"] or c.opp_driver is not None:
                continue
            o["next_switch"] -= c.decision_dt
            if o["next_switch"] <= 0:
                o["lane"] = rng.choice(LANES)
                o["next_switch"] = rng.uniform(2.0, 7.0)
            car = self.cars[k + 1]
            behind = ref.wrap_ds(car["s"] - ego["s"])
            if o["defend"] and 0.0 < behind < 2.0:
                o["lane"] = LANES[int(np.argmin([abs(ref.lane_offset(car["s"], l) - ego["d"])
                                                  for l in LANES]))]
            # go around slow / stopped cars ahead (other teams' cars avoid obstacles too)
            for j, other in enumerate(self.cars):
                if j == k + 1:
                    continue
                gap = ref.wrap_ds(other["s"] - car["s"])
                if 0.0 < gap < 3.0 and other["v"] < 0.6 * max(car["v"], 1.0) \
                        and abs(other["d"] - ref.lane_offset(car["s"], o["lane"])) < 0.45:
                    o["lane"] = LANES[int(np.argmax([abs(ref.lane_offset(car["s"], l) - other["d"])
                                                     for l in LANES]))]

        # actuation delay (RL training randomizes it): the previous decision stays in force for the
        # first delay_substeps sim steps of this decision
        prev_lane, prev_mode = getattr(self, "_prev_action", (lane_i, mode_i))
        self._prev_action = (lane_i, mode_i)
        delay = int(getattr(self, "delay_substeps", 0))
        new_lane, new_mode = lane_i, mode_i
        collided = False
        for k_sub in range(self.substeps):
            lane_i, mode_i = (prev_lane, prev_mode) if k_sub < delay else (new_lane, new_mode)
            acts = np.zeros((c.num_agents, 2), np.float32)
            drv_ctx = context_from_env(self) if c.opp_driver is not None else None
            for i, car in enumerate(self.cars):
                if i > 0 and c.opp_driver is not None:
                    steer, accel = c.opp_driver.act(self, i, drv_ctx)
                    acts[i] = (steer, max(accel, -max(car["v"], 0.0) / c.sim_dt))
                    continue
                others = [(o["s"], o["d"], o["v"], lateral_speed(o, ref))
                          for j, o in enumerate(self.cars) if j != i]
                if i == 0:
                    d_t = ref.lane_offset(car["s"], LANES[lane_i])
                    profile = self.ego_profiles[mode_i]
                else:
                    o = self.opp[i - 1]
                    if o["static"]:
                        acts[i] = (0.0, -car["v"] / c.sim_dt)
                        continue
                    d_t = ref.lane_offset(car["s"], o["lane"])
                    profile = o["profile"]
                v_des = profile[ref.idx(car["s"])]
                d_t = lane_change_guard(d_t, car["s"], car["d"], others, ref)
                acc_others = others
                if i == 0 and c.pass_commit:
                    acc_others = [o for o in others if ref.wrap_ds(o[0] - car["s"]) >= CAR_LENGTH]
                v_cap = safety_speed_cap(v_des, car["s"], car["d"], car["v"], acc_others, ref,
                                         vd=lateral_speed(car, ref))
                steer, accel = self.trackers[i](car["x"], car["y"], car["yaw"], car["v"], car["s"],
                                                d_t, c.sim_dt, v_profile=profile, v_cap=v_cap)
                accel = max(accel, -max(car["v"], 0.0) / c.sim_dt)  # brake to 0, never reverse
                acts[i] = (steer, accel)
            obs, _, _, _, info = self.sim.step(acts)
            self.cars = self._car_states(obs)
            self.scans = [obs[f"agent_{i}"]["scan"] for i in range(c.num_agents)]
            self.t += c.sim_dt
            if c.substep_callback is not None:
                c.substep_callback(self)
            if info["collisions"][0] > 0:
                collided = True
                break
        self.last_scan = obs["agent_0"]["scan"]

        # progress bookkeeping
        s_now = np.array([car["s"] for car in self.cars])
        ds = np.array([ref.wrap_ds(a - b) for a, b in zip(s_now, self.prev_s)])
        self.prog += ds
        self.prev_s = s_now
        ahead = self.prog[1:] > self.prog[0]
        moving = np.array([not o["static"] for o in self.opp], dtype=bool)
        passed = int(np.sum(self.ahead & ~ahead & moving))
        lost = int(np.sum(~self.ahead & ahead & moving))
        self.ahead = ahead

        near = any(abs(ref.wrap_ds(o["s"] - self.cars[0]["s"])) < CAR_LENGTH + 0.1
                   and abs(o["d"] - self.cars[0]["d"]) < CAR_WIDTH + 0.05 for o in self.cars[1:])
        rel = ds[0] - float(np.mean(ds[1:][moving])) if moving.any() else 0.0
        reward = (c.w_progress * ds[0] + c.w_rel_progress * rel + c.w_overtake * (passed - lost)
                  - c.w_lane_change * lane_changed - c.w_near_miss * near
                  - c.w_collision * collided)

        self.steps += 1
        terminated = collided
        truncated = self.steps >= self.max_steps
        info = dict(progress=float(self.prog[0]), passed=passed, lost=lost, collision=collided,
                    rank=int(np.sum(ahead & moving)) + 1)
        return self._obs(), float(reward), terminated, truncated, info

    def _opponent_detections(self):
        """'Perfect RT-DETR': ground truth (optionally camera-FOV masked + noisy)."""
        c, ref, ego = self.cfg, self.ref, self.cars[0]
        dets = []
        for car in self.cars[1:]:
            dx, dy = car["x"] - ego["x"], car["y"] - ego["y"]
            if c.opp_obs_mode == "camera":
                bearing = np.angle(np.exp(1j * (np.arctan2(dy, dx) - ego["yaw"])))
                if (abs(bearing) > c.camera_half_fov or np.hypot(dx, dy) > c.camera_range
                        or self.np_random_local.random() < c.camera_miss_prob):
                    continue
            s_rel = ref.wrap_ds(car["s"] - ego["s"])
            d = car["d"]
            if c.opp_obs_mode == "camera":
                s_rel += self.np_random_local.normal(0, c.camera_pos_noise)
                d += self.np_random_local.normal(0, c.camera_pos_noise)
            if -3.0 < s_rel < 10.0:
                dets.append((s_rel, d - ego["d"], car["v"] - ego["v"]))
        dets.sort(key=lambda t: abs(t[0]))
        return dets[:N_OPP_OBS]

    def _obs(self):
        c, ref, ego = self.cfg, self.ref, self.cars[0]
        heading_err = np.angle(np.exp(1j * (ego["yaw"] - ref.yaw[ref.idx(ego["s"])])))
        lane_oh = np.eye(len(LANES))[self.ego_lane]
        mode_oh = np.eye(len(c.ego_modes))[self.ego_mode]
        ego_f = [ego["v"] / c.v_max, ego["steer"] / 0.42, ego["d"], heading_err]
        kap = [ref.kappa[ref.idx(ego["s"] + p)] * 0.5 for p in PREVIEW]
        scan = np.asarray(self.last_scan, np.float32)[: N_LIDAR_BINS * 5]
        lidar = scan.reshape(N_LIDAR_BINS, -1).min(axis=1) / 10.0
        opp = np.zeros((N_OPP_OBS, 4), np.float32)
        for k, (s_rel, d_rel, v_rel) in enumerate(self._opponent_detections()):
            opp[k] = (s_rel / 10.0, d_rel, v_rel / c.v_max, 1.0)
        o = np.concatenate([ego_f, lane_oh, mode_oh, kap, lidar, opp.ravel()]).astype(np.float32)
        return np.clip(o, -5.0, 5.0)


def make_env(seed: int = 0, **kw):
    def _f():
        return TacticalRaceEnv(TacticalConfig(seed=seed, **kw))
    return _f
