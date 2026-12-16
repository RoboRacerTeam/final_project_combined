"""Replay ONE evaluation episode (same seed, same settings as opp_predict.rl.evaluate) and plot
what happened, especially the seconds before a collision.

    python3 scripts/replay_episode.py --policy rl:/path/main_v1/final.zip --seed 17
    python3 scripts/replay_episode.py --policy rl:/path/pilot_v2/final.zip --seed 1 --last 3 --gif
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from opp_predict.rl import evaluate as E  # noqa: E402
from opp_predict.rl import features as F  # noqa: E402
from opp_predict.rl.env import PredRaceEnv  # noqa: E402

OPP_COLORS = ["C0", "C2", "C4", "C1", "C5"]
MODEL_COLORS = ["C0", "C1", "C2"]


def load_map_image(map_dir):
    import yaml
    from PIL import Image
    stem = os.path.basename(os.path.normpath(map_dir))
    meta = yaml.safe_load(open(os.path.join(map_dir, stem + ".yaml")))
    img = np.array(Image.open(os.path.join(map_dir, meta["image"])).convert("L"))
    res = float(meta["resolution"])
    ox, oy = (float(v) for v in meta["origin"][:2])
    return img, [ox, ox + img.shape[1] * res, oy, oy + img.shape[0] * res]


def run(a):
    # the evaluation's RRT (fixed 0.5-0.8 m lookahead), whatever the code default is now
    from opp_predict.controllers_lib import rrt_core
    orig_init = rrt_core.RRTCore.__init__

    def _init(self, *args, **kw):
        try:
            orig_init(self, *args, **dict(kw, lookahead_per_speed=a.rrt_lookahead))
        except TypeError:
            orig_init(self, *args, **kw)
    rrt_core.RRTCore.__init__ = _init

    ns = argparse.Namespace(opponents=a.opponents, pred=a.pred, obs=a.obs, ego="pp",
                            delay=a.delay, opp_speed=a.opp_speed, rrt_period=a.rrt_period)
    env = PredRaceEnv(E.make_cfg(ns))
    np.random.seed(a.np_seed if a.np_seed is not None else E.SEED0 + a.seed)

    model = None
    if a.policy.startswith("rl:"):
        from sb3_contrib import MaskablePPO
        model = MaskablePPO.load(a.policy[3:], device="cpu", custom_objects=dict(
            learning_rate=0.0, lr_schedule=lambda _: 0.0, clip_range=lambda _: 0.2))

    # record every sim step (the provider is called once per sub-step)
    states = []
    prov = env.provider
    orig_sub = prov.on_substep

    def on_substep(inner):
        states.append((inner.t, np.array([[c["x"], c["y"], c["yaw"], c["v"], c["s"], c["d"]]
                                          for c in inner.cars])))
        orig_sub(inner)
    prov.on_substep = on_substep

    # the same observation as the evaluation, plus the debug info (predicted lines)
    dbg_holder = {}

    def _observe():
        obs, mask, info = F.build(env.inner, env.provider, env.camera, env.cfg.obs == "perfect", debug=True)
        env.mask = mask if env.cfg.use_mask else np.ones(F.N_ACTIONS, bool)
        env.last_info = info
        dbg_holder["dbg"] = info.get("debug", [])
        return obs
    env._observe = _observe

    obs, _ = env.reset(seed=E.SEED0 + a.seed)
    prov.on_substep = on_substep
    labels = dict(env.driver.labels)
    decisions = []       # (t, action, mask, dbg)
    done = False
    info = {}
    while not done:
        mask = env.action_masks()
        if a.policy == "follow":
            act = 2
        elif a.policy == "rule":
            act = E.rule_policy(env, obs)
        else:
            act, _ = model.predict(obs, action_masks=mask, deterministic=True)
        decisions.append((env.inner.t, int(act), mask.copy(), dbg_holder.get("dbg", [])))
        obs, r, term, trunc, info = env.step(int(act))
        done = term or trunc
    st = info["episode_stats"]
    return env, states, decisions, labels, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, help="follow | rule | rl:/path/final.zip")
    ap.add_argument("--seed", type=int, required=True, help="evaluation seed index")
    ap.add_argument("--last", type=float, default=3.0, help="seconds before the end to zoom on")
    ap.add_argument("--out", default=None)
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--np-seed", type=int, default=None)
    ap.add_argument("--rrt-lookahead", type=float, default=0.0,
                    help="RRTCore lookahead_per_speed; 0 = as in the trained/evaluated version")
    # same defaults as opp_predict.rl.evaluate
    ap.add_argument("--pred", default="oracle")
    ap.add_argument("--obs", default="camera")
    ap.add_argument("--opponents", type=int, default=3)
    ap.add_argument("--delay", default="0,0.1")
    ap.add_argument("--opp-speed", default="2.0,3.5")
    ap.add_argument("--rrt-period", type=float, default=0.1)
    a = ap.parse_args()

    env, states, decisions, labels, st = run(a)
    tag = "rl_" + os.path.basename(os.path.dirname(a.policy[3:])) if a.policy.startswith("rl:") else a.policy
    out = a.out or f"replay_{tag}_seed{a.seed}"
    os.makedirs(out, exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scripts.eval_prediction import draw_car

    names = ["pure_pursuit", "mpc", "rrt"]
    t = np.array([s[0] for s in states])
    X = np.stack([s[1] for s in states])                 # (T, cars, 6)
    n = X.shape[1]
    ref = env.inner.ref
    T_end = t[-1]
    collided = bool(st["collision"])
    hit = None
    if collided:
        e = X[-1, 0]
        dist = [np.hypot(X[-1, i, 0] - e[0], X[-1, i, 1] - e[1]) for i in range(1, n)]
        k = int(np.argmin(dist)) + 1
        hit = (k, dist[k - 1]) if dist[k - 1] < 1.0 else (None, min(dist))
    lab = {i: names[labels[i]] for i in labels}
    summary = (f"{a.policy} seed {a.seed}: {'COLLISION' if collided else 'no collision'} at t {T_end:.2f} s, "
               f"progress {st['progress']:.1f} m, rank {st['rank']}, opponent speed class {st['opp_speed']:.2f} m/s\n"
               f"opponents: " + ", ".join(f"opp {i} = {lab[i]}" for i in sorted(lab)))
    if collided:
        summary += (f"\ncollided with opp {hit[0]} ({lab[hit[0]]}), {hit[1]:.2f} m apart"
                    if hit[0] else f"\nno car within 1 m at the collision (nearest {hit[1]:.2f} m): a WALL")
    print(summary)

    img, ext = load_map_image(env.inner.cfg.map_name)
    colors = ["C3"] + OPP_COLORS

    def base_ax(ax):
        ax.imshow(img, cmap="gray", extent=ext, origin="upper", alpha=0.6)
        ax.plot(ref.x, ref.y, "k--", lw=0.4, alpha=0.4)
        ax.set_aspect("equal")

    fig, ax = plt.subplots(figsize=(10, 8))
    base_ax(ax)
    for i in range(n):
        ax.plot(X[:, i, 0], X[:, i, 1], color=colors[i], lw=1.0,
                label="ego" if i == 0 else f"opp {i} ({lab[i]})")
    if collided:
        ax.plot(X[-1, 0, 0], X[-1, 0, 1], "rx", ms=14, mew=3)
    pad = 6
    ax.set_xlim(min(X[:, :, 0].min(), X[-1, 0, 0]) - pad, X[:, :, 0].max() + pad)
    ax.set_ylim(X[:, :, 1].min() - pad, X[:, :, 1].max() + pad)
    ax.legend(loc="best", fontsize=8)
    ax.set_title(summary.split("\n")[0], fontsize=9)
    fig.savefig(os.path.join(out, "overview.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)

    w = t >= T_end - a.last
    fig, ax = plt.subplots(figsize=(10, 8))
    base_ax(ax)
    for i in range(n):
        xs, ys = X[w, i, 0], X[w, i, 1]
        for j in range(len(xs) - 1):
            ax.plot(xs[j:j + 2], ys[j:j + 2], color=colors[i], lw=1.5, alpha=0.2 + 0.8 * j / max(len(xs) - 1, 1))
    snap = np.arange(T_end - a.last, T_end + 1e-6, 0.5)
    for ts in snap:
        j = int(np.argmin(np.abs(t - ts)))
        for i in range(n):
            draw_car(ax, X[j, i, 0], X[j, i, 1], X[j, i, 2], colors[i])
        ax.text(X[j, 0, 0], X[j, 0, 1] + 0.45, f"{ts - T_end:+.1f}s", fontsize=6, ha="center", color="C3")
    prev = None
    for (td, act, mask, dbg) in decisions:
        if td < T_end - a.last or act == prev:
            prev = act
            continue
        prev = act
        j = int(np.argmin(np.abs(t - td)))
        ax.annotate(F.ACTION_NAMES[act], (X[j, 0, 0], X[j, 0, 1]), xytext=(6, -12), textcoords="offset points",
                    fontsize=7, color="C3", fontweight="bold")
    for (td, act, mask, dbg) in decisions[-3:]:
        for (i, z, since, probs, lines, wts) in dbg:
            kk = int(np.argmax(probs)) if np.sum(probs) > 0 else 0
            for m in range(len(wts)):
                if wts[m] > 0:
                    ax.plot(np.r_[z[0], lines[m, :, 0]], np.r_[z[1], lines[m, :, 1]], color=MODEL_COLORS[kk % 3],
                            lw=0.8, alpha=0.3 + 0.6 * float(wts[m]), ls="--")
    if collided:
        ax.plot(X[-1, 0, 0], X[-1, 0, 1], "rx", ms=16, mew=3, zorder=10)
    xs, ys = X[w, :, 0], X[w, :, 1]
    ax.set_xlim(xs.min() - 2, xs.max() + 2)
    ax.set_ylim(ys.min() - 2, ys.max() + 2)
    ax.set_title(f"last {a.last:.1f} s (cars every 0.5 s, dashed = predicted lines at the last 3 decisions)",
                 fontsize=9)
    fig.savefig(os.path.join(out, "zoom.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    td = np.array([d[0] for d in decisions])
    acts = np.array([d[1] for d in decisions])
    allowed = np.array([d[2] for d in decisions])
    ego = X[:, 0]
    fig, axs = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    for k in range(F.N_ACTIONS):
        axs[0].scatter(td[~allowed[:, k]], np.full((~allowed[:, k]).sum(), k), marker="x", color="0.7", s=8)
    axs[0].step(td, acts, where="post", color="C3")
    axs[0].set_yticks(range(F.N_ACTIONS))
    axs[0].set_yticklabels(F.ACTION_NAMES, fontsize=7)
    axs[0].set_title("maneuver (red) and masked actions (grey x)", fontsize=9)
    axs[1].plot(t, ego[:, 3], color="C3", label="ego")
    for i in range(1, n):
        axs[1].plot(t, X[:, i, 3], color=colors[i], lw=0.8, label=f"opp {i}")
    axs[1].set_ylabel("speed m/s")
    axs[1].legend(fontsize=7, ncol=4)
    for i in range(1, n):
        ds = np.array([ref.wrap_ds(s) for s in X[:, i, 4] - ego[:, 4]])
        axs[2].plot(t, ds, color=colors[i], label=f"opp {i} ({lab[i]})")
        axs[3].plot(t, X[:, i, 5] - ego[:, 5], color=colors[i])
    axs[2].axhline(0, color="k", lw=0.5)
    axs[2].set_ylim(-6, 10)
    axs[2].set_ylabel("ds (opp - ego), m")
    axs[2].legend(fontsize=7)
    axs[3].axhline(0, color="k", lw=0.5)
    axs[3].set_ylim(-1.5, 1.5)
    axs[3].set_ylabel("dd (opp - ego), m\n(+ = opp left)")
    axs[3].set_xlabel("t, s")
    for ax in axs:
        ax.axvspan(T_end - a.last, T_end, color="y", alpha=0.08)
        if collided:
            ax.axvline(T_end, color="r", lw=1)
    fig.savefig(os.path.join(out, "timeline.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)

    with open(os.path.join(out, "last.txt"), "w") as f:
        f.write(summary + "\n\n")
        f.write("   t     maneuver      allowed        ego v  ego d | " +
                " | ".join(f"opp{i} ds   dd    v" for i in range(1, n)) + "\n")
        for (tdd, act, mask, dbg) in decisions:
            if tdd < T_end - a.last:
                continue
            j = int(np.argmin(np.abs(t - tdd)))
            row = f"{tdd:6.2f}  {F.ACTION_NAMES[act]:12s}  " + "".join("x" if m else "." for m in mask) + \
                  f"  {ego[j, 3]:5.2f}  {ego[j, 5]:+.2f} | "
            row += " | ".join(f"{ref.wrap_ds(X[j, i, 4] - ego[j, 4]):+5.1f} {X[j, i, 5] - ego[j, 5]:+.2f} {X[j, i, 3]:4.1f}"
                              for i in range(1, n))
            f.write(row + "\n")
        f.write("\nallowed: x = allowed, . = masked, order " + ", ".join(F.ACTION_NAMES) + "\n")
    print(f"wrote {out}/overview.png, zoom.png, timeline.png, last.txt")

    if a.gif:
        from matplotlib.animation import FuncAnimation, PillowWriter
        idx = np.flatnonzero(w)[::2]
        fig, ax = plt.subplots(figsize=(7, 6))

        def frame(j):
            ax.clear()
            base_ax(ax)
            for i in range(n):
                ax.plot(X[max(0, j - 40):j + 1, i, 0], X[max(0, j - 40):j + 1, i, 1], color=colors[i], lw=1)
                draw_car(ax, X[j, i, 0], X[j, i, 1], X[j, i, 2], colors[i])
            k = int(np.searchsorted(td, t[j], side="right")) - 1
            ax.set_title(f"t {t[j] - T_end:+.2f} s   ego: {F.ACTION_NAMES[acts[max(k, 0)]]}", fontsize=9)
            ax.set_xlim(xs.min() - 2, xs.max() + 2)
            ax.set_ylim(ys.min() - 2, ys.max() + 2)
        anim = FuncAnimation(fig, frame, frames=list(idx), interval=100)
        anim.save(os.path.join(out, "replay.gif"), writer=PillowWriter(fps=10))
        plt.close(fig)
        print(f"wrote {out}/replay.gif")


if __name__ == "__main__":
    main()
