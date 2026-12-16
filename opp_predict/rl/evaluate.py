"""Evaluate decision policies on the SAME seeds (paired), with confidence intervals.

    python3 -m opp_predict.rl.evaluate --policies follow,rule,rl:runs/oracle_v1/final.zip
    python3 -m opp_predict.rl.evaluate --policies rule,rl:runs/oracle_v1/final.zip --pred pf --seeds 5
"""
from __future__ import annotations

import argparse
import json
import os
import warnings

import numpy as np

warnings.filterwarnings("ignore")

from . import features as F  # noqa: E402
from .env import PredRaceEnv, RLConfig  # noqa: E402

SEED0 = 100_000


def rule_policy(env: PredRaceEnv, obs):
    o = obs[F.EGO_DIM:F.EGO_DIM + F.K_OPP * F.OPP_DIM].reshape(F.K_OPP, F.OPP_DIM)
    mask = env.action_masks()
    kappa_ahead = obs[4 + 3 + 2 + 4]
    blocker = None
    for slot in o:
        if slot[0] > 0.5 and 0.0 < slot[1] * 10 < 4.0 and abs(slot[2]) < 0.45:
            blocker = slot
            break
    if blocker is None:
        return 3                                               # follow, late braking
    inside = 2 if kappa_ahead > 0.05 else 0 if kappa_ahead < -0.05 else None
    away = 0 if blocker[2] > 0 else 2                          # side the blocker is not on
    for lane in ([inside] if inside == away else []) + [away, 2 - away]:
        if lane is not None and lane != 1 and mask[lane * F.N_MODES]:
            return lane * F.N_MODES
    return 2                                                   # wait behind


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


class EpisodeTimeout(Exception):
    pass


def run(policy_name, env, seed, model=None, timeout_s=0):
    """One episode."""
    if timeout_s > 0:
        import signal

        def _alarm(*_):
            raise EpisodeTimeout()
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(int(timeout_s))
    try:
        return _run(policy_name, env, seed, model)
    finally:
        if timeout_s > 0:
            import signal
            signal.alarm(0)


def _run(policy_name, env, seed, model=None):
    obs, _ = env.reset(seed=SEED0 + seed)
    done, passed, lost = False, 0, 0
    while not done:
        if policy_name == "follow":
            a = 2
        elif policy_name == "rule":
            a = rule_policy(env, obs)
        else:
            a, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
        obs, r, term, trunc, info = env.step(int(a))
        passed += info["passed"]
        lost += info["lost"]
        done = term or trunc
    st = info["episode_stats"]
    t = max(st["time"], 1e-6)
    return dict(policy=policy_name, seed=seed, collision=int(st["collision"]), progress_m=st["progress"],
                mean_speed=st["progress"] / t,
                cf_progress_per_s=0.0 if st["collision"] else st["progress"] / t,
                overtakes=passed, lost=lost, rank=st["rank"],
                masked_rate=st["masked"] / max(st["steps"], 1), opp_speed=st["opp_speed"])


# Bump when the environment changes in a way that changes baseline results (spawn, ACC, opponents),
# so cached baseline episodes from older code are not reused.
ENV_VERSION = 3
BASELINES = ("follow", "rule")


def make_cfg(a) -> RLConfig:
    return RLConfig(n_opponents=a.opponents, pred=a.pred, obs=a.obs, ego_controller=a.ego,
                    sim_dt=0.025 if a.ego == "mppi" else 0.05, seed=SEED0,
                    action_delay=tuple(float(x) for x in a.delay.split(",")),
                    opp_speed_range=tuple(float(x) for x in a.opp_speed.split(",")),
                    rrt_period=a.rrt_period)


def cache_key(a, policy, seed):
    return json.dumps(dict(v=ENV_VERSION, policy=policy, seed=seed, pred=a.pred, obs=a.obs,
                           opponents=a.opponents, ego=a.ego, delay=a.delay, opp_speed=a.opp_speed,
                           rrt_period=a.rrt_period), sort_keys=True)


def _worker(args):
    """Runs a list of (policy spec, seed) jobs in its own process with its own env."""
    a, jobs = args
    import os as _os
    _os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
    import torch
    torch.set_num_threads(1)
    env = PredRaceEnv(make_cfg(a))
    models, out = {}, []
    for spec, seed in jobs:
        model = None
        if spec.startswith("rl:"):
            if spec not in models:
                from sb3_contrib import MaskablePPO
                models[spec] = MaskablePPO.load(spec[3:], device="cpu", custom_objects=dict(
                    learning_rate=0.0, lr_schedule=lambda _: 0.0, clip_range=lambda _: 0.2))
            model = models[spec]
        try:
            r = run(spec if model is None else "rl", env, seed, model, timeout_s=a.episode_timeout)
        except EpisodeTimeout:
            print(f"{policy_label(spec):24s} seed {seed:3d}  TIMEOUT after {a.episode_timeout:.0f} s "
                  f"(hung computation) - left out of the summary", flush=True)
            env = PredRaceEnv(make_cfg(a))
            out.append((spec, dict(policy=policy_label(spec), seed=seed, timeout=1)))
            continue
        r["policy"] = policy_label(spec)
        r["timeout"] = 0
        out.append((spec, r))
        print(f"{r['policy']:24s} seed {seed:3d}  coll {r['collision']}  prog {r['progress_m']:6.1f} m  "
              f"v {r['mean_speed']:.2f}  +{r['overtakes']} -{r['lost']}  rank {r['rank']}", flush=True)
    return out


def policy_label(spec):
    if spec.startswith("rl:"):
        path = spec[3:]
        return "rl:" + (os.path.basename(os.path.dirname(path)) or os.path.basename(path))
    return spec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", default="follow,rule")
    ap.add_argument("--pred", default="oracle", choices=["oracle", "none", "pf"])
    ap.add_argument("--obs", default="camera", choices=["camera", "perfect"])
    ap.add_argument("--opponents", type=int, default=3)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--ego", default="pp", choices=["pp", "mppi"])
    ap.add_argument("--delay", default="0,0.1", help="actuation delay range, s")
    ap.add_argument("--opp-speed", default="2.0,3.5", help="opponent speed class range, m/s")
    ap.add_argument("--rrt-period", type=float, default=0.1,
                    help="RRT opponent replanning period, s (training default 0.1; real car 0.05)")
    ap.add_argument("--workers", type=int, default=0, help="parallel processes (0 = number of CPUs)")
    ap.add_argument("--cache", default=None,
                    help="json file that stores follow/rule episodes, so they are computed only once "
                         "per setting (put it on Drive)")
    ap.add_argument("--no-cache", action="store_true", help="recompute the baselines even if cached")
    ap.add_argument("--episode-timeout", type=float, default=300,
                    help="wall-clock seconds before an episode is given up as hung (0 = never)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    cache = {}
    if a.cache and os.path.exists(a.cache) and not a.no_cache:
        cache = json.load(open(a.cache))
    specs = a.policies.split(",")
    rows, jobs = [], []
    for spec in specs:
        for s in range(a.seeds):
            key = cache_key(a, spec, s)
            if spec in BASELINES and key in cache:
                rows.append(dict(cache[key], policy=spec))
            else:
                jobs.append((spec, s))
    n_cached = len(rows)
    if n_cached:
        print(f"{n_cached} baseline episodes taken from {a.cache}")
    if jobs:
        n_workers = max(1, min(a.workers or os.cpu_count() or 1, len(jobs)))
        print(f"running {len(jobs)} episodes on {n_workers} process(es)", flush=True)
        chunks = [jobs[i::n_workers] for i in range(n_workers)]
        if n_workers == 1:
            results = [_worker((a, chunks[0]))]
        else:
            import multiprocessing as mp
            with mp.get_context("spawn").Pool(n_workers) as pool:
                results = pool.map(_worker, [(a, c) for c in chunks])
        timeouts = []
        for res in results:
            for spec, r in res:
                if r.get("timeout"):
                    timeouts.append((r["policy"], r["seed"]))
                    continue
                rows.append(r)
                if spec in BASELINES and a.cache:
                    cache[cache_key(a, spec, r["seed"])] = r
        if a.cache:
            os.makedirs(os.path.dirname(os.path.abspath(a.cache)), exist_ok=True)
            json.dump(cache, open(a.cache, "w"))
        if timeouts:
            print(f"\n{len(timeouts)} episode(s) timed out and are left out: {timeouts}")
    order = {policy_label(sp): k for k, sp in enumerate(specs)}
    rows.sort(key=lambda r: (order.get(r["policy"], 99), r["seed"]))

    print("\npolicy                    n | coll [95% CI]        | speed | cfP/s | overtakes | lost | rank | masked")
    summary = []
    for name in dict.fromkeys(r["policy"] for r in rows):
        rr = [r for r in rows if r["policy"] == name]
        n, k = len(rr), sum(r["collision"] for r in rr)
        lo, hi = wilson(k, n)
        m = lambda key: float(np.mean([r[key] for r in rr]))  # noqa: E731
        summary.append(dict(policy=name, n=n, collision=k / n, coll_lo=lo, coll_hi=hi,
                            mean_speed=m("mean_speed"), cf_progress_per_s=m("cf_progress_per_s"),
                            overtakes=m("overtakes"), lost=m("lost"), rank=m("rank"), masked=m("masked_rate")))
        s_ = summary[-1]
        print(f"{name:24s} {n:3d} | {s_['collision']:.2f} [{lo:.2f}, {hi:.2f}] | {s_['mean_speed']:.2f}  | "
              f"{s_['cf_progress_per_s']:.2f}  | {s_['overtakes']:.2f}      | {s_['lost']:.2f} | {s_['rank']:.2f} | {s_['masked']:.3f}")
    if a.out:
        import csv
        os.makedirs(a.out, exist_ok=True)
        for fname, data in (("episodes.csv", rows), ("summary.csv", summary)):
            with open(os.path.join(a.out, fname), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(data[0]))
                w.writeheader()
                w.writerows(data)
        json.dump(vars(a), open(os.path.join(a.out, "config.json"), "w"), indent=2)
        print(f"saved {a.out}/episodes.csv, summary.csv")


if __name__ == "__main__":
    main()
