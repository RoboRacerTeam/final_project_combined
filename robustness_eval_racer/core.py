"""ROS-free core of the PPO racer: observation, action scaling, policy and AEB filter.

Everything here is a 1:1 port of gf_dynamicobs_ppo_ood_v2.ipynb (v2 notebook):
  * observation  = F1TenthDynamicOpponentWrapper._observation   (110 = 108 LiDAR beams + speed + steering)
  * action       = F1TenthDynamicOpponentWrapper._scale_action  ([steering velocity, speed], both in [-1, 1])
  * policy       = ActorCritic (mod2_2: actor MLP 110-64-64-2, tanh), deterministic action = mean
  * AEB filter   = aeb_safe_speed / aeb_command_speed with the v2 defaults
                   (opponent lateral gating, wall guard 0.6 m, opponent box mask + opponent-beam TTC)
No ROS import here, so it can be unit-tested anywhere (test/test_parity.py).
"""
import math
import numpy as np

# ───────────────────────── training constants (notebook config cell) ─────────────────────────
NUM_BEAMS, LIDAR_CLIP = 108, 10.0
TRAIN_FOV = 4.712389                    # f1tenth_gym v1 LiDARConfig default field_of_view (beam angles = linspace(-fov/2, fov/2, 108))
LIDAR_FREQUENCY_HZ = 15.0
POLICY_DT = 1.0 / LIDAR_FREQUENCY_HZ
V_MAX = 6.0
MIN_SPEED, MAX_SPEED = 1.5, V_MAX
MAX_STEER = 0.4189
MAX_STEER_VEL = 3.2                     # gym sv_max (STEERING_SPEED action is scaled by this)
WHEELBASE = 0.33
GAP_ANGLE_MIN = -2.35619449
GAP_ANGLE_MAX = 2.35619449
OBS_DIM, ACT_DIM = NUM_BEAMS + 2, 2

# AEB (values as in the v2 notebook after all overrides)
AEB_TTC_S = 1.2
AEB_TTC_RELEASE_FACTOR = 1.5
AEB_GUARD_GAP_M = 0.6
AEB_LATERAL_M = 0.45
AEB_FRENET_RANGE_M = 10.0
AEB_LATCH_EXTRA_M = 0.25
AEB_CAR_LENGTH_M = 0.58
AEB_STANDOFF_M = 0.3
AEB_USE_WALL_TTC = True
AEB_WALL_HALF_FOV_DEG = 30.0
AEB_WALL_TTC_S = 0.50
AEB_WALL_USE_MEASURED_CLOSING = True
AEB_WALL_USE_PATH_GATE = True
AEB_WALL_PATH_MARGIN_M = 0.05
AEB_WALL_STEER_LOOKAHEAD_S = 0.2
AEB_WALL_PLAN_DECEL_MPS2 = 6.0
AEB_WALL_STANDOFF_M = 0.6
VEHICLE_HALF_WIDTH_M = 0.155
AEB_OPP_MASK_RADIUS_M = 0.5
AEB_MAX_DECEL_MPS2 = 6.0
AEB_EMERGENCY_DECEL_MPS2 = 9.0
AEB_EMERGENCY_FACTOR = 0.5
AEB_SPEED_CTRL_KP = 10.0 * 9.51 / 5.0
AEB_DECEL_TRACKING_COMP = 1.0 / (1.0 - math.exp(-AEB_SPEED_CTRL_KP * POLICY_DT))
AEB_OPP_LATERAL_GATING = True
AEB_OPP_GATE_MARGIN_M = 0.10
AEB_OPP_GATE_USE_PATH = True
AEB_OPP_GATE_LATCH_EXTRA_M = 0.10
AEB_OPP_GATE_M = 2.0 * VEHICLE_HALF_WIDTH_M + AEB_OPP_GATE_MARGIN_M
AEB_WALL_GUARD_M = 0.6                  # AEB_FIX_SMALL_WALL_GUARD=True -> AEB_WALL_GUARD_M_FIXED
AEB_WALL_CREEP_SPEED_MPS = 0.0
AEB_OPP_MASK_MODE = "box"
AEB_OPP_MASK_MARGIN_M = 0.10
AEB_OPP_BEAM_TTC = True
AEB_OPP_BEAM_PATH_MARGIN_M = 0.05
AEB_LIDAR_X_FROM_REF_M = 0.275
AEB_OPP_BODY_DX_M = 0.1651 - 0.17145
AEB_OPP_USE_MEASURED_CLOSING = False
AEB_GRIP_AWARE_DECEL = False
AEB_GRIP_LIMIT_MPS2 = 8.0
AEB_GRIP_MIN_DECEL_MPS2 = 2.0


# ───────────────────────── LiDAR resampling (gym_ros 1080 beams -> training 108 beams) ─────────────────────────
def train_beam_angles():
    return np.linspace(-TRAIN_FOV / 2.0, TRAIN_FOV / 2.0, NUM_BEAMS)


def resample_scan(ranges, angle_min, angle_max, angle_increment=None, mode="linspace"):
    """Pick, for each of the 108 training beam angles, the NEAREST beam of the incoming scan (no interpolation: interpolating
    across an edge would invent points between the opponent and the wall).
    mode="linspace": beam k is at angle_min + k (angle_max-angle_min)/(n-1)  (f1tenth_gym / f1tenth_gym_ros: the bridge publishes
                     angle_increment = fov/n, but the gym really spreads the n beams over [angle_min, angle_max] inclusive)
    mode="increment": beam k is at angle_min + k*angle_increment (real LiDAR drivers, e.g. urg_node)."""
    r = np.asarray(ranges, dtype=np.float64)
    n = r.size
    if n == NUM_BEAMS and mode == "linspace" and abs((angle_max - angle_min) - TRAIN_FOV) < 0.05:
        return r.copy()
    if mode == "increment" and angle_increment:
        src = angle_min + np.arange(n) * angle_increment
    else:
        src = np.linspace(angle_min, angle_max, n)
    tgt = train_beam_angles()
    step = (src[-1] - src[0]) / max(n - 1, 1)
    idx = np.clip(np.rint((tgt - src[0]) / step).astype(int), 0, n - 1)
    return r[idx]


def clean_scan(scan):
    """Sanitise like the gym output: NaN/inf -> LIDAR_CLIP, negatives -> 0, clipped to [0, LIDAR_CLIP] (no return = max range)."""
    s = np.asarray(scan, dtype=np.float64)
    s = np.nan_to_num(s, nan=LIDAR_CLIP, posinf=LIDAR_CLIP, neginf=0.0)
    return np.clip(s, 0.0, LIDAR_CLIP)


# ───────────────────────── observation / action (wrapper._observation / _scale_action) ─────────────────────────
def build_observation(scan108, speed, steer):
    scan = np.asarray(scan108, dtype=np.float32)
    if scan.size != NUM_BEAMS:
        raise ValueError(f"Configured {NUM_BEAMS} beams, received {scan.size}")
    scan = np.clip(np.nan_to_num(scan, nan=LIDAR_CLIP, posinf=LIDAR_CLIP, neginf=0.0), 0, LIDAR_CLIP) / LIDAR_CLIP
    sp = np.clip(float(speed) / MAX_SPEED, 0, 1)
    st = np.clip((float(steer) + MAX_STEER) / (2 * MAX_STEER), 0, 1)
    return np.r_[scan, np.array([sp, st], dtype=np.float32)].astype(np.float32)


def scale_action(action, max_steer_vel=MAX_STEER_VEL):
    steer_vel = float(np.clip(action[0], -1, 1)) * max_steer_vel
    speed = (float(np.clip(action[1], -1, 1)) + 1.0) * 0.5 * (MAX_SPEED - MIN_SPEED) + MIN_SPEED
    return steer_vel, speed


# ───────────────────────── policy ─────────────────────────
class NumpyPolicy:
    """Deterministic actor of the mod2_2 ActorCritic: mean = W3 tanh(W2 tanh(W1 x + b1) + b2) + b3."""

    def __init__(self, weights):
        self.W1, self.b1 = np.asarray(weights["actor.0.weight"], np.float64), np.asarray(weights["actor.0.bias"], np.float64)
        self.W2, self.b2 = np.asarray(weights["actor.2.weight"], np.float64), np.asarray(weights["actor.2.bias"], np.float64)
        self.W3, self.b3 = np.asarray(weights["actor_mean.weight"], np.float64), np.asarray(weights["actor_mean.bias"], np.float64)
        if self.W1.shape[1] != OBS_DIM or self.W3.shape[0] != ACT_DIM:
            raise ValueError(f"checkpoint obs/act dims {self.W1.shape[1]}/{self.W3.shape[0]} != {OBS_DIM}/{ACT_DIM}")

    def __call__(self, obs):
        h = np.tanh(self.W1 @ np.asarray(obs, np.float64) + self.b1)
        h = np.tanh(self.W2 @ h + self.b2)
        return self.W3 @ h + self.b3


_STORAGE_DTYPES = {"FloatStorage": "<f4", "DoubleStorage": "<f8", "HalfStorage": "<f2", "BFloat16Storage": None,
                   "LongStorage": "<i8", "IntStorage": "<i4", "ShortStorage": "<i2", "CharStorage": "i1", "ByteStorage": "u1",
                   "BoolStorage": "?"}


def _np_module_remap(module):
    # checkpoints pickled under numpy 2 reference numpy._core.*; numpy 1.x (ROS Foxy / Jetson python3.8) only has numpy.core.*
    if module == "numpy._core" or module.startswith("numpy._core."):
        import numpy as _np
        if not hasattr(_np, "_core"):
            return "numpy.core" + module[len("numpy._core"):]
    return module


def load_pt_without_torch(path):
    """Read a torch.save() zip checkpoint with numpy + pickle only (no torch, any numpy version).
    Tensors come back as numpy arrays. Handles numpy 2 -> numpy 1 (numpy._core) pickles."""
    import pickle, zipfile
    zf = zipfile.ZipFile(path)
    names = zf.namelist()
    pkl = [n for n in names if n.endswith("data.pkl")]
    if not pkl:
        raise ValueError("not a zip-format torch checkpoint (no data.pkl)")
    prefix = pkl[0][:-len("data.pkl")]
    storages = {}

    class _StorageType(object):
        def __init__(self, name): self.name = name

    def _rebuild_tensor_v2(storage, offset, size, stride, *args):
        dt, buf = storage
        n = int(np.prod(size)) if len(size) else 1
        if n == 0:
            return np.zeros(size, dtype=dt)
        itemsize = np.dtype(dt).itemsize
        flat = np.frombuffer(buf, dtype=dt)
        return np.lib.stride_tricks.as_strided(flat[offset:], shape=tuple(size), strides=tuple(st * itemsize for st in stride)).copy()

    def _rebuild_parameter(data, *args):
        return data

    class _U(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "torch._utils" and name == "_rebuild_tensor_v2": return _rebuild_tensor_v2
            if module == "torch._utils" and name in ("_rebuild_parameter", "_rebuild_parameter_with_state"): return _rebuild_parameter
            if module == "torch" and name.endswith("Storage"): return _StorageType(name)
            if module == "torch" and name == "Size": return tuple
            if module.startswith("torch"):
                return lambda *a, **k: None   # anything else torch-specific (not needed for the actor weights)
            return super().find_class(_np_module_remap(module), name)

        def persistent_load(self, pid):
            typename, stype, key, location, numel = pid[:5]
            if typename != "storage": raise pickle.UnpicklingError("unknown persistent id %r" % (pid,))
            sname = stype.name if isinstance(stype, _StorageType) else str(stype)
            dt = _STORAGE_DTYPES.get(sname, "u1")
            if dt is None: raise ValueError("bfloat16 checkpoints are not supported without torch")
            if key not in storages:
                storages[key] = zf.read(prefix + "data/" + str(key))
            return (dt, storages[key])

    with zf.open(pkl[0]) as f:
        return _U(f).load()


def _weights_from_ckpt(ckpt):
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    out = {}
    for k, v in sd.items():
        if k.startswith(("actor.", "actor_mean.")):
            out[k] = v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)
    return out


NPZ_HINT = ("Convert the checkpoint once to .npz (numpy only):  python3 tools/export_npz.py <file>.pt   "
            "(or the Colab snippet in README_KO.md), then use pt_path:=<file>.npz")


def load_policy(path):
    """.npz (tools/export_npz.py; numpy only, recommended) or .pt (the notebook's checkpoint dict).
    .pt is read first WITHOUT torch (zip + pickle, numpy._core remapped for numpy 1.x), then with torch as a fallback."""
    path = str(path)
    if path.endswith(".npz"):
        d = np.load(path)
        return NumpyPolicy({k: d[k] for k in d.files}), {"format": "npz"}
    errors = []
    ckpt = None
    try:
        ckpt = load_pt_without_torch(path); fmt = "pt (numpy loader)"
    except Exception as e:  # noqa
        errors.append("numpy loader: %r" % (e,))
    if ckpt is None:
        try:
            import pickle as _pickle, types as _types
            import torch

            class _RemapUnpickler(_pickle.Unpickler):
                def find_class(self, module, name):
                    return super().find_class(_np_module_remap(module), name)
            pm = _types.ModuleType("remap_pickle"); pm.__dict__.update(_pickle.__dict__); pm.Unpickler = _RemapUnpickler
            try:
                ckpt = torch.load(path, map_location="cpu", weights_only=False, pickle_module=pm)
            except TypeError:
                ckpt = torch.load(path, map_location="cpu", pickle_module=pm)
            fmt = "pt (torch)"
        except Exception as e:  # noqa
            errors.append("torch loader: %r" % (e,))
    if ckpt is None:
        raise RuntimeError("Could not load %s. %s\n  details: %s" % (path, NPZ_HINT, " | ".join(errors)))
    w = _weights_from_ckpt(ckpt)
    meta = {"format": fmt}
    if isinstance(ckpt, dict):
        meta.update({"obs_dim": ckpt.get("obs_dim"), "act_dim": ckpt.get("act_dim"), "config": ckpt.get("config") or {},
                     "global_step": ckpt.get("global_step")})
        if meta["obs_dim"] not in (None, OBS_DIM) or meta["act_dim"] not in (None, ACT_DIM):
            raise ValueError("checkpoint obs/act dims %s/%s != %d/%d" % (meta["obs_dim"], meta["act_dim"], OBS_DIM, ACT_DIM))
    return NumpyPolicy(w), meta


# ───────────────────────── centerline / Frenet (for the AEB Frenet in-path candidate) ─────────────────────────
class Centerline:
    def __init__(self, csv_path):
        pts = np.genfromtxt(csv_path, delimiter=",", comments="#")[:, :2]
        self.p = pts
        seg = np.diff(np.vstack([pts, pts[:1]]), axis=0)
        self.seg = seg
        self.seglen = np.linalg.norm(seg, axis=1)
        self.s0 = np.r_[0.0, np.cumsum(self.seglen)[:-1]]
        self.length = float(np.sum(self.seglen))

    def frenet(self, x, y):
        d = np.array([x, y]) - self.p
        t = np.clip(np.sum(d * self.seg, axis=1) / np.maximum(self.seglen ** 2, 1e-9), 0.0, 1.0)
        proj = self.p + t[:, None] * self.seg
        dist = np.hypot(x - proj[:, 0], y - proj[:, 1])
        i = int(np.argmin(dist))
        s = float(self.s0[i] + t[i] * self.seglen[i])
        cross = self.seg[i, 0] * (y - self.p[i, 1]) - self.seg[i, 1] * (x - self.p[i, 0])
        ey = float(math.copysign(dist[i], cross))   # left of the centerline = +
        return s, ey

    def signed_gap(self, s_from, s_to):
        d = (float(s_to) - float(s_from)) % self.length
        return d - self.length if d > 0.5 * self.length else d

    def pose_at(self, s):
        s = float(s) % self.length
        i = int(np.searchsorted(self.s0, s, side="right") - 1)
        t = (s - self.s0[i]) / max(self.seglen[i], 1e-9)
        xy = self.p[i] + t * self.seg[i]
        return float(xy[0]), float(xy[1]), float(math.atan2(self.seg[i, 1], self.seg[i, 0]))


# ───────────────────────── AEB filter (verbatim port of the notebook) ─────────────────────────
def ego_frame(ego_state, other_xy):
    dx = float(other_xy[0]) - float(ego_state[0]); dy = float(other_xy[1]) - float(ego_state[1]); th = float(ego_state[4])
    return math.cos(th) * dx + math.sin(th) * dy, -math.sin(th) * dx + math.cos(th) * dy


def aeb_safe_speed(ego_state, scan, opp_state=None, frenet=None, latched=False, prev_scan=None, steer_vel_cmd=0.0, latched_wall=False, opp_range_rate=None):
    """ego_state / opp_state = gym std_state [x, y, steer, v, yaw, yaw_rate, slip]. scan = 108 beams over GAP_ANGLE_MIN..MAX."""
    v = max(float(ego_state[3]), 0.0); out = {"ttc_opp": float("inf"), "ttc_wall": float("inf"), "v_safe": float("inf"), "source": "", "in_path": False, "emergency": False}
    out["a_lat"] = abs(v * float(ego_state[5]))
    if opp_state is not None:
        v_opp_long = float(opp_state[3]) * math.cos(float(opp_state[4]) - float(ego_state[4]))
        cands = []
        rx, ry = ego_frame(ego_state, opp_state[:2])
        if AEB_OPP_LATERAL_GATING:
            gate = AEB_OPP_GATE_M + (AEB_OPP_GATE_LATCH_EXTRA_M if latched else 0.0)
            lat = abs(ry); ahead = rx > 0.0
            if AEB_OPP_GATE_USE_PATH:
                kap = math.tan(float(np.clip(float(ego_state[2]) + float(steer_vel_cmd) * AEB_WALL_STEER_LOOKAHEAD_S, -MAX_STEER, MAX_STEER))) / WHEELBASE
                if abs(kap) >= 1e-3:
                    R = 1.0 / kap; lat = abs(math.hypot(rx, ry - R) - abs(R)); ahead = ahead and math.atan2(rx, abs(R) - math.copysign(1.0, R) * ry) > 0.0
            out["opp_lat"] = lat
            lat_ok = ahead and lat <= gate
            if lat_ok: cands.append(rx)
            if frenet is not None:
                ds, ey_e, ey_o = frenet
                if lat_ok and 0.0 < ds <= AEB_FRENET_RANGE_M and abs(ey_o - ey_e) <= gate: cands.append(ds)
        else:
            gate = AEB_LATERAL_M + (AEB_LATCH_EXTRA_M if latched else 0.0)
            if rx > 0.0 and abs(ry) <= gate: cands.append(rx)
            if frenet is not None:
                ds, ey_e, ey_o = frenet
                if 0.0 < ds <= AEB_FRENET_RANGE_M and abs(ey_o - ey_e) <= gate: cands.append(ds)
        for dist in cands:
            gap = dist - AEB_CAR_LENGTH_M; closing = v - v_opp_long
            if AEB_OPP_USE_MEASURED_CLOSING and opp_range_rate is not None:
                closing = min(closing, -float(opp_range_rate))
            ttc = 0.0 if gap <= 0.0 else (gap / closing if closing > 1e-3 else float("inf"))
            out["in_path"] = True; out["ttc_opp"] = min(out["ttc_opp"], ttc)
            thr = AEB_TTC_S * (AEB_TTC_RELEASE_FACTOR if latched else 1.0)
            if ttc < thr or gap < AEB_GUARD_GAP_M:
                vs = max(0.0, v_opp_long + (gap - AEB_STANDOFF_M) / AEB_TTC_S)
                if vs < out["v_safe"]: out["v_safe"] = vs; out["source"] = "opponent"
                if ttc < AEB_EMERGENCY_FACTOR * AEB_TTC_S or gap < AEB_GUARD_GAP_M: out["emergency"] = True
    if AEB_USE_WALL_TTC:
        r = np.nan_to_num(np.asarray(scan, dtype=np.float64), nan=LIDAR_CLIP, posinf=LIDAR_CLIP, neginf=LIDAR_CLIP)
        ang = np.linspace(GAP_ANGLE_MIN, GAP_ANGLE_MAX, len(r))
        valid = (np.abs(ang) <= np.deg2rad(AEB_WALL_HALF_FOV_DEG)) & (r > 0.0)
        if opp_state is not None:
            orx, ory = ego_frame(ego_state, opp_state[:2])
            if AEB_OPP_MASK_MODE == "box":
                dyaw = float(opp_state[4]) - float(ego_state[4]); c, s_ = math.cos(dyaw), math.sin(dyaw)
                ex = r * np.cos(ang) + AEB_LIDAR_X_FROM_REF_M - (orx + AEB_OPP_BODY_DX_M * c); ey = r * np.sin(ang) - (ory + AEB_OPP_BODY_DX_M * s_)
                lx = c * ex + s_ * ey; ly = -s_ * ex + c * ey
                opp_hit = valid & (np.abs(lx) <= 0.5 * AEB_CAR_LENGTH_M + AEB_OPP_MASK_MARGIN_M) & (np.abs(ly) <= VEHICLE_HALF_WIDTH_M + AEB_OPP_MASK_MARGIN_M)
                valid &= ~opp_hit
                if AEB_OPP_BEAM_TTC and np.any(opp_hit):
                    kap_b = math.tan(float(np.clip(float(ego_state[2]) + float(steer_vel_cmd) * AEB_WALL_STEER_LOOKAHEAD_S, -MAX_STEER, MAX_STEER))) / WHEELBASE
                    pxb = r * np.cos(ang); pyb = r * np.sin(ang); hw = VEHICLE_HALF_WIDTH_M + AEB_OPP_BEAM_PATH_MARGIN_M
                    if abs(kap_b) < 1e-3: corr = np.abs(pyb) <= hw
                    else:
                        Rb = 1.0 / kap_b; corr = (np.abs(np.hypot(pxb, pyb - Rb) - abs(Rb)) <= hw) & (np.arctan2(pxb, abs(Rb) - np.sign(Rb) * pyb) > 0.0)
                    hit = opp_hit & corr
                    if np.any(hit):
                        rd = v * np.cos(ang) - float(opp_state[3]) * np.cos(dyaw - ang)
                        gapb = np.maximum(pxb + AEB_LIDAR_X_FROM_REF_M - (AEB_OPP_BODY_DX_M + 0.5 * AEB_CAR_LENGTH_M), 0.0)
                        tb = np.where(hit & (rd > 1e-3), gapb / np.maximum(rd, 1e-3), np.inf); tb = np.where(hit & (gapb <= 0.0), 0.0, tb)
                        j = int(np.argmin(tb)); tmin = float(tb[j]); out["ttc_opp_beam"] = tmin; out["ttc_opp"] = min(out["ttc_opp"], tmin)
                        thr_b = AEB_TTC_S * (AEB_TTC_RELEASE_FACTOR if latched else 1.0); gj = float(gapb[j])
                        if tmin < thr_b or gj < AEB_GUARD_GAP_M:
                            v_opp_beam = float(opp_state[3]) * math.cos(dyaw - float(ang[j])) / max(math.cos(float(ang[j])), 0.2)
                            vs = max(0.0, v_opp_beam + (gj - AEB_STANDOFF_M) / AEB_TTC_S)
                            if vs < out["v_safe"]: out["v_safe"] = vs; out["source"] = "opponent"
                            if tmin < AEB_EMERGENCY_FACTOR * AEB_TTC_S or gj < AEB_GUARD_GAP_M: out["emergency"] = True
            else:
                valid &= np.hypot(r * np.cos(ang) - orx, r * np.sin(ang) - ory) > AEB_OPP_MASK_RADIUS_M
        base = valid.copy(); rdot = v * np.cos(ang)
        if AEB_WALL_USE_MEASURED_CLOSING:
            if prev_scan is None: valid[:] = False
            else:
                rp = np.nan_to_num(np.asarray(prev_scan, dtype=np.float64), nan=LIDAR_CLIP, posinf=LIDAR_CLIP, neginf=LIDAR_CLIP)
                rdot = np.minimum(rdot, (rp - r) / POLICY_DT)
        guard_ok = base.copy()
        if AEB_WALL_USE_PATH_GATE:
            px = r * np.cos(ang); py = r * np.sin(ang); kappa = math.tan(float(np.clip(float(ego_state[2]) + float(steer_vel_cmd) * AEB_WALL_STEER_LOOKAHEAD_S, -MAX_STEER, MAX_STEER))) / WHEELBASE

            def in_corridor(hw):
                if abs(kappa) < 1e-3: return np.abs(py) <= hw
                R = 1.0 / kappa; return (np.abs(np.hypot(px, py - R) - abs(R)) <= hw) & (np.arctan2(px, abs(R) - np.sign(R) * py) > 0.0)
            valid &= in_corridor(VEHICLE_HALF_WIDTH_M + AEB_WALL_PATH_MARGIN_M)
            guard_ok &= in_corridor(VEHICLE_HALF_WIDTH_M)
        xf = np.maximum(r * np.cos(ang) - AEB_WALL_STANDOFF_M, 0.0)
        ittc = np.where(valid, r / np.maximum(rdot, 1e-6), np.inf)
        if np.any(valid): i = int(np.argmin(ittc)); out["ttc_wall"] = float(ittc[i])
        thr = AEB_WALL_TTC_S * (AEB_TTC_RELEASE_FACTOR if latched_wall else 1.0)
        trig = (valid & (ittc < thr)) | (guard_ok & (r * np.cos(ang) <= AEB_WALL_GUARD_M))
        if np.any(trig):
            vw = float(np.min(np.where(trig, np.sqrt(2.0 * AEB_WALL_PLAN_DECEL_MPS2 * xf), np.inf)))
            if AEB_WALL_CREEP_SPEED_MPS > 0.0 and not np.any(valid & (ittc < thr)): vw = max(vw, AEB_WALL_CREEP_SPEED_MPS)
            if vw < out["v_safe"]: out["v_safe"] = vw; out["source"] = "wall"
            if v * v / (2.0 * max(float(np.min(np.where(trig, xf, np.inf))), 1e-3)) > AEB_MAX_DECEL_MPS2: out["emergency"] = True
    return out


def aeb_command_speed(rl_speed, v_ego, aeb):
    if not (rl_speed > aeb["v_safe"] + 1e-6): return rl_speed
    a = AEB_EMERGENCY_DECEL_MPS2 if aeb.get("emergency") else AEB_MAX_DECEL_MPS2
    if AEB_GRIP_AWARE_DECEL:
        a = min(a, max(AEB_GRIP_MIN_DECEL_MPS2, math.sqrt(max(AEB_GRIP_LIMIT_MPS2 ** 2 - float(aeb.get("a_lat", 0.0)) ** 2, 0.0))))
    v_floor = max(float(v_ego), 0.0) - a * POLICY_DT * AEB_DECEL_TRACKING_COMP
    return float(min(rl_speed, max(aeb["v_safe"], v_floor, 0.0)))


# ───────────────────────── one 15 Hz decision (policy + optional filter), shared by the node and the tests ─────────────────────────
class RacerCore:
    """Holds the per-episode filter state exactly like the wrapper (aeb_latched, aeb_latched_wall, prev_scan, prev_opp_dist)
    and the integrated steering command (the gym integrates the policy's steering VELOCITY for 1/15 s; f1tenth_gym_ros takes a
    steering ANGLE, so the node integrates it itself and publishes the angle)."""

    def __init__(self, policy, use_filter=True, max_speed_cap=MAX_SPEED, centerline=None, max_steer_vel=MAX_STEER_VEL):
        self.policy = policy; self.use_filter = bool(use_filter); self.max_speed_cap = float(max_speed_cap)
        self.centerline = centerline; self.max_steer_vel = float(max_steer_vel)
        self.reset()

    def reset(self, steer=0.0):
        self.steer_cmd = float(steer); self.aeb_latched = False; self.aeb_latched_wall = False
        self.prev_scan = None; self.prev_opp_dist = None; self.s_ego = None; self.s_opp = None

    def step(self, scan108, ego_state, opp_state=None, dt=None):
        """scan108: cleaned 108-beam scan. ego_state: [x, y, steer, v, yaw, yaw_rate, slip] (steer = our own integrated command).
        dt: time over which the steering-velocity command is integrated (default 1/15 s = training; scan-triggered mode passes
        the measured scan period). The AEB keeps the training POLICY_DT (its range-rate / decel terms were tuned for 15 Hz).
        Returns dict with steering_angle (rad), speed (m/s) and diagnostics."""
        ego_state = np.asarray(ego_state, dtype=np.float64)
        obs = build_observation(scan108, ego_state[3], ego_state[2])
        act = np.asarray(self.policy(obs), dtype=np.float64)
        rl_sv, rl_speed = scale_action(act, self.max_steer_vel)
        cmd_speed = rl_speed; aeb = None
        if self.use_filter:
            frenet = None; rr = None
            if opp_state is not None:
                opp_state = np.asarray(opp_state, dtype=np.float64)
                if self.centerline is not None:
                    se, eye = self.centerline.frenet(ego_state[0], ego_state[1]); so, eyo = self.centerline.frenet(opp_state[0], opp_state[1])
                    frenet = (self.centerline.signed_gap(se, so), eye, eyo)
                d_now = float(math.hypot(float(opp_state[0]) - float(ego_state[0]), float(opp_state[1]) - float(ego_state[1])))
                rr = None if self.prev_opp_dist is None else (d_now - self.prev_opp_dist) / POLICY_DT; self.prev_opp_dist = d_now
            aeb = aeb_safe_speed(ego_state, scan108, opp_state, frenet=frenet, latched=self.aeb_latched, prev_scan=self.prev_scan,
                                 steer_vel_cmd=rl_sv, latched_wall=self.aeb_latched_wall, opp_range_rate=rr)
            self.aeb_latched = aeb["source"] == "opponent"; self.aeb_latched_wall = aeb["source"] == "wall"
            cmd_speed = aeb_command_speed(rl_speed, ego_state[3], aeb)
        self.prev_scan = np.asarray(scan108, dtype=np.float64).copy()
        filter_intervened = bool(cmd_speed < rl_speed - 1e-6)   # AEB only (the max_speed cap is not an intervention)
        cmd_speed = min(cmd_speed, self.max_speed_cap)
        # steering: integrate the steering-velocity command over one policy step, saturate at the steering limit (gym behaviour)
        self.steer_cmd = float(np.clip(self.steer_cmd + rl_sv * (POLICY_DT if dt is None else float(dt)), -MAX_STEER, MAX_STEER))
        return {"steering_angle": self.steer_cmd, "speed": float(cmd_speed), "rl_speed": float(rl_speed), "rl_steer_vel": float(rl_sv),
                "action": act, "obs": obs, "aeb": aeb, "intervened": filter_intervened}
