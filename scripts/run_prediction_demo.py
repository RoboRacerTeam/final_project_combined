"""Run the 4-car sim with controller-driven opponents and predict all of them online.

    python3 scripts/run_prediction_demo.py --seconds 30 --out logs/demo.pkl
    python3 scripts/eval_prediction.py logs/demo.pkl --plot-dir logs/plots
"""
import argparse
import os
import pickle
import sys
import time
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from opp_predict.prediction.behaviors import default_models  # noqa: E402
from opp_predict.prediction.camera import CameraConfig, CameraSensor  # noqa: E402
from opp_predict.prediction.opponent_driver import BehaviorOpponentDriver, context_from_env  # noqa: E402
from opp_predict.prediction.particle_filter import PFConfig  # noqa: E402
from opp_predict.prediction.predictor import Predictor  # noqa: E402
from opp_predict.prediction.types import Observation  # noqa: E402
from opp_predict.tactical_env import TacticalConfig, TacticalRaceEnv  # noqa: E402

OBS_EVERY = 2
PRED_EVERY = 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--horizon", type=float, default=2.0)
    ap.add_argument("--out", default="logs/demo.pkl")
    ap.add_argument("--opponents", type=int, default=3,
                    help="number of opponent cars (ego is extra); with more opponents than "
                         "controllers some are reused. Ignored when --labels is given (its length decides)")
    ap.add_argument("--truth", default="pure_pursuit,mpc,rrt",
                    help="controllers the sim opponents may use (comma list); each opponent gets a "
                         "different one when possible")
    ap.add_argument("--labels", default=None,
                    help="exact controller per opponent car 1,2,3,4, e.g. pure_pursuit,mpc,rrt,pure_pursuit "
                         "(overrides --truth)")
    ap.add_argument("--mpc-plan-chain", action="store_true",
                    help="old fast MPC prediction (chain the open-loop plans, ~7x faster, "
                         "wrong in tight turns); default re-solves every 0.1 s like the car")
    ap.add_argument("--mpc-particles", type=int, default=4,
                    help="particles for the MPC hypothesis (each costs ~20 ms per step)")
    ap.add_argument("--obs-every", type=int, default=OBS_EVERY, help="sim steps between observations")
    ap.add_argument("--pred-every", type=int, default=PRED_EVERY, help="sim steps between predictions")
    ap.add_argument("--opp-speed", type=float, default=2.5,
                    help="common opponent speed (m/s): every controller is tuned to about this "
                         "speed +-10%%; 0 = each controller's own speed range")
    ap.add_argument("--obs", choices=("camera", "perfect"), default="camera",
                    help="camera: only opponents in the ego camera view, with noise (default); "
                         "perfect: every opponent, exact, every observation (the old setting)")
    ap.add_argument("--fov", type=float, default=69.0, help="camera horizontal FOV, deg (D435i: 69)")
    ap.add_argument("--cam-range", type=float, default=12.0, help="max detection distance, m")
    ap.add_argument("--miss-prob", type=float, default=0.05, help="detector miss probability")
    ap.add_argument("--no-noise", action="store_true", help="camera mode without measurement noise")
    ap.add_argument("--predict-unseen", action="store_true",
                    help="also output predictions for opponents not seen right now (default: only "
                         "for opponents in view; unseen cars are not overtaken, so they don't matter)")
    ap.add_argument("--max-coast", type=float, default=2.0,
                    help="s; stop predicting an opponent not seen for longer than this")
    ap.add_argument("--ego-speed", type=float, default=2.4,
                    help="cap the ego speed (m/s) so it stays behind the opponents and can see "
                         "them; 0 = no cap (ego races at up to 6 m/s and soon leads)")
    ap.add_argument("--log-every", type=float, default=1.0,
                    help="print a progress line every this many SIMULATED seconds")
    a = ap.parse_args()

    models = default_models(opp_speed=a.opp_speed or None)
    for mdl in models:
        if mdl.name == "mpc":
            mdl.plan_chain = a.mpc_plan_chain
    names = [m.name for m in models]
    allowed = [names.index(n) for n in a.truth.split(",")]
    label_probs = [1.0 / len(allowed) if k in allowed else 0.0 for k in range(len(names))]
    fixed = a.labels.split(",") if a.labels else None
    driver = BehaviorOpponentDriver(models, label_probs=label_probs, seed=a.seed, fixed_labels=fixed)
    pf_cfg = PFConfig()
    pf_cfg.n_per_model["mpc"] = a.mpc_particles
    if a.labels:
        a.opponents = len(a.labels.split(","))
    noisy = a.obs == "camera" and not a.no_noise
    predictor = Predictor(models, pf_cfg, seed=a.seed, max_coast=a.max_coast,
                          start="filtered" if noisy else "obs")
    cam_cfg = CameraConfig(fov_deg=a.fov, max_range=a.cam_range, miss_prob=a.miss_prob)
    if a.no_noise:
        cam_cfg.pos_std = cam_cfg.pos_std_per_m = cam_cfg.yaw_std = cam_cfg.v_std = 0.0
    camera = CameraSensor(cam_cfg, seed=a.seed + 1)
    log = dict(models=[m.name for m in models], gt=[], predictions=[], labels=None, theta=None,
               ref_xy=None, seen=[], obs_mode=a.obs,
               camera=dict(fov_deg=a.fov, max_range=a.cam_range) if a.obs == "camera" else None)
    counter = {"n": 0}
    timing = {"predictor": 0.0, "next_log": a.log_every}
    t_wall0 = time.time()

    def progress(env):
        """One line: simulated time, wall time, speed, ETA, time share of the predictor, and the
        current best guess for every opponent (true label in brackets)."""
        wall = time.time() - t_wall0
        rate = env.t / max(wall, 1e-9)  # simulated s per wall s
        eta = (a.seconds - env.t) / max(rate, 1e-9)
        guesses = []
        for i in range(1, env.cfg.num_agents):
            pf = predictor.filters.get(i)
            if pf is None:
                continue
            p = pf.strategy_probs()
            k = int(np.argmax(p))
            true = names[driver.labels[i]]
            mark = "ok" if k == driver.labels[i] else "--"
            so = predictor.since_obs(i, env.t)
            seen = " seen" if so < 0.06 else (f" lost {so:3.1f}s" if so < 99 else " lost")
            guesses.append(f"{i}:{names[k][:4]} {p[k]:.2f}[{true[:4]}]{mark}{seen}")
        print(f"[sim {env.t:5.1f}/{a.seconds:.0f} s | wall {wall:6.1f} s | {rate:4.2f}x real time | "
              f"ETA {eta:6.0f} s | predictor {100 * timing['predictor'] / max(wall, 1e-9):3.0f}%] "
              + "  ".join(guesses), flush=True)

    def on_substep(env):
        counter["n"] += 1
        n = counter["n"]
        t_pred = time.time()
        # ground truth of every car, every sim step
        log["gt"].append((env.t, np.array([[c["x"], c["y"], c["yaw"], c["v"], c["s"], c["d"]]
                                           for c in env.cars])))
        if n % a.obs_every == 0:
            ctx = context_from_env(env)
            if a.obs == "camera":
                dets = camera.observe(env)
            else:
                dets = {i: np.array([c["x"], c["y"], c["yaw"], c["v"]])
                        for i, c in enumerate(env.cars) if i > 0}
            log["seen"].append((env.t, sorted(dets)))
            for i in range(1, env.cfg.num_agents):
                if i in dets:
                    predictor.on_observation(Observation(t=env.t, opp_id=i, state=dets[i]), ctx)
                else:
                    predictor.advance(i, env.t, ctx)
        if n % a.pred_every == 0:
            ctx = context_from_env(env)
            for i in range(1, env.cfg.num_agents):
                if not a.predict_unseen and predictor.since_obs(i, env.t) > 1e-6:
                    continue
                p = predictor.predict(i, ctx, horizon=a.horizon)
                if p is not None:
                    log["predictions"].append(p)
        timing["predictor"] += time.time() - t_pred
        if env.t >= timing["next_log"] - 1e-9:
            timing["next_log"] += a.log_every
            progress(env)

    env = TacticalRaceEnv(TacticalConfig(seed=a.seed, opp_driver=driver, substep_callback=on_substep,
                                         num_agents=a.opponents + 1,
                                         episode_seconds=a.seconds, p_static_obstacle=0.0))
    env.reset(seed=a.seed)
    if a.ego_speed > 0:
        env.ego_profiles = [np.minimum(pr, a.ego_speed) for pr in env.ego_profiles]
    log["labels"] = dict(driver.labels)
    log["theta"] = {k: v.copy() for k, v in driver.theta.items()}
    log["ref_xy"] = np.stack([env.ref.x, env.ref.y], 1)
    map_dir = env.cfg.map_name
    stem = os.path.basename(os.path.normpath(map_dir))
    log["map_yaml"] = os.path.abspath(os.path.join(map_dir, stem + ".yaml"))  # for plot backgrounds
    log["opp_speed"] = a.opp_speed
    print("true labels:", {i: models[k].name for i, k in driver.labels.items()}, flush=True)
    print(f"observations: {a.obs}" + (f" (FOV {a.fov:.0f} deg, range {a.cam_range:.1f} m)"
                                       if a.obs == "camera" else ""), flush=True)
    print("progress line: opp:guess prob[true] ok/-- seen/lost ; Ctrl+C stops early and still saves the log",
          flush=True)

    t_wall0 = time.time()
    t0, done, info = t_wall0, False, {"collision": False}
    try:
        while not done:
            _, _, term, trunc, info = env.step(4)  # ego: center lane, normal speed
            done = term or trunc
    except KeyboardInterrupt:
        print("\ninterrupted, saving what was simulated so far", flush=True)
    print(f"simulated {env.t:.1f} s in {time.time() - t0:.1f} s wall, "
          f"{len(log['predictions'])} predictions, ego collision={info['collision']}")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "wb") as f:
        pickle.dump(log, f)
    print("saved", a.out)


if __name__ == "__main__":
    main()
