"""Overtake filmstrip: one evaluation episode, 4 panels (follow -> change lane -> side by side ->
pass), each with the RL action and the filter's controller probabilities for the opponent.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from opp_predict.rl import features as F  # noqa: E402
from opp_predict.tactical_env import LANES  # noqa: E402
from scripts.replay_episode import load_map_image, run  # noqa: E402

NAMES = ("Pure Pursuit", "MPC", "RRT")
SHORT = ("PP", "MPC", "RRT")
MCOL = ("#2673f2", "#1a9e4d", "#f5940d")
EGO_COL, OPP_COL, PINK, LANE_COL = "#d62728", "#7f7f7f", "#ff1acc", "#9940e6"
ACTION_TEXT = {"right": "Overtake right", "follow": "Follow", "left": "Overtake left"}


def action_text(a):
    lane, mode = F.ACTION_NAMES[a].split("/")
    return ACTION_TEXT[lane] + ("  (late brake)" if mode == "late" else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="rl:model/pilot_v2.zip")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--np-seed", type=int, default=None)
    ap.add_argument("--rrt-lookahead", type=float, default=0.0)
    ap.add_argument("--pred", default="pf")
    ap.add_argument("--obs", default="camera")
    ap.add_argument("--opponents", type=int, default=1)
    ap.add_argument("--delay", default="0,0.1")
    ap.add_argument("--opp-speed", default="1.5,2.0")
    ap.add_argument("--rrt-period", type=float, default=0.1)
    ap.add_argument("--pass-time", type=float, default=None, help="which pass (s); default: the first")
    ap.add_argument("--out", default="overtake.png")
    a = ap.parse_args()

    env, states, decisions, labels, st = run(a)
    ref = env.inner.ref
    t = np.array([s[0] for s in states])
    X = np.stack([s[1] for s in states])                       # (T, cars, 6): x y yaw v s d
    n = X.shape[1]

    # progress of every car, and when the ego passes someone (opponent goes from ahead to behind)
    dprog = np.array([[ref.wrap_ds(X[k, i, 4] - X[k - 1, i, 4]) for i in range(n)] for k in range(1, len(X))])
    prog = np.vstack([np.zeros(n), np.cumsum(dprog, 0)])
    passes = []
    for i in range(1, n):
        rel = prog[:, i] - prog[:, 0] + ref.wrap_ds(X[0, i, 4] - X[0, 0, 4])
        for k in np.where((rel[:-1] > 0) & (rel[1:] <= 0))[0]:
            passes.append((t[k + 1], i, rel))
    if not passes:
        sys.exit(f"seed {a.seed}: no pass in this episode (collision {st['collision']}); try another seed")
    passes.sort()
    tp, opp, rel = passes[0] if a.pass_time is None else min(passes, key=lambda p: abs(p[0] - a.pass_time))
    print(f"pass of opp {opp} ({SHORT[labels[opp]]}) at t {tp:.2f} s")

    dec_t = np.array([d[0] for d in decisions])
    # frames around the pass: closing in, moving out, side by side (gap closest to 0), ahead
    w = (t >= tp - 1.5) & (t <= tp + 0.5)
    t_side = t[w][np.argmin(np.abs(rel[w]))]
    times = [max(tp - 2.2, t[0]), max(tp - 1.1, t[0]), t_side, min(tp + 1.0, t[-1])]
    titles = ["1  Closing in", "2  Moving out", "3  Side by side", "4  Ahead"]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import scripts.eval_prediction as EP
    EP.CAR_SCALE = 1.3
    draw_car = EP.draw_car

    img, ext = load_map_image(env.inner.cfg.map_name)
    jj = [int(np.argmin(np.abs(t - ts))) for ts in times]
    HW, HH = 3.6, 2.3
    fig = plt.figure(figsize=(16, 4.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[2.6, 1.25], hspace=0.04, wspace=0.06)
    for p, (ts, j) in enumerate(zip(times, jj)):
        ax = fig.add_subplot(gs[0, p])
        ax.imshow(img, cmap="gray", extent=ext, origin="upper", alpha=0.55)
        ax.plot(ref.x, ref.y, "k--", lw=0.5, alpha=0.35)
        k = max(int(np.searchsorted(dec_t, ts, side="right")) - 1, 0)
        td, act, mask, dbg = decisions[k]
        ego = X[j, 0]
        # our chosen lane, next 6 m
        lane, mode = divmod(act, F.N_MODES)
        pts = []
        for ds in np.arange(0, 6.0, 0.2):
            si = (ego[4] + ds) % ref.length
            ii = ref.idx(si)
            d = ref.lane_offset(si, LANES[lane])
            pts.append((ref.x[ii] - d * math.sin(ref.yaw[ii]), ref.y[ii] + d * math.cos(ref.yaw[ii])))
        pts = np.array(pts)
        ax.plot(pts[:, 0], pts[:, 1], color=LANE_COL, lw=4, alpha=0.85 if mode == 0 else 0.55, zorder=3)
        # trails
        j0 = jj[0]
        ax.plot(X[j0:j + 1, 0, 0], X[j0:j + 1, 0, 1], color=EGO_COL, lw=1.2, alpha=0.5)
        ax.plot(X[j0:j + 1, opp, 0], X[j0:j + 1, opp, 1], color=OPP_COL, lw=1.2, alpha=0.5)
        # prediction for this opponent at that decision
        probs, seen = np.zeros(3), False
        for (i, z, since, pr, lines, wts) in dbg:
            if i != opp:
                continue
            probs, seen = np.asarray(pr, float), True
            kk = int(np.argmax(probs)) if probs.sum() > 0 else 0
            for m in range(len(wts)):
                if wts[m] > 0:
                    ax.plot(np.r_[z[0], lines[m, :, 0]], np.r_[z[1], lines[m, :, 1]], color=MCOL[kk],
                            lw=2.0, alpha=0.35 + 0.6 * float(wts[m]), zorder=4)
            ax.plot(z[0], z[1], "o", color=PINK, ms=9, zorder=6, alpha=1.0 if since <= 0 else 0.45)
        for i in (opp, 0):
            draw_car(ax, X[j, i, 0], X[j, i, 1], X[j, i, 2], EGO_COL if i == 0 else OPP_COL, zorder=7)
        c = (X[j, 0, :2] + X[j, opp, :2]) / 2
        ax.set_xlim(c[0] - HW, c[0] + HW)
        ax.set_ylim(c[1] - HH, c[1] + HH)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{titles[p]}   ({ts - tp + 0.0:+.1f} s)".replace("-0.0", "0.0").replace("+0.0", "0.0"), fontsize=13, fontweight="bold", loc="left")
        # caption: action + probability bars
        cx = fig.add_subplot(gs[1, p])
        cx.set_xlim(0, 1)
        cx.set_ylim(0, 1)
        cx.axis("off")
        cx.text(0.0, 0.88, "RL action: ", fontsize=12, color="#555", va="center")
        cx.text(0.27, 0.88, action_text(act), fontsize=12, fontweight="bold", va="center")
        if not seen:
            cx.text(0.0, 0.42, "opponent out of camera view:\nno estimate", fontsize=11, color="#888",
                    va="center", style="italic")
        for r, (nm, col) in enumerate(zip(NAMES, MCOL) if seen else []):
            y = 0.58 - r * 0.24
            cx.text(0.0, y, nm, fontsize=11, color=col, fontweight="bold", va="center")
            cx.add_patch(plt.Rectangle((0.36, y - 0.08), 0.48, 0.16, color="#dedee4"))
            cx.add_patch(plt.Rectangle((0.36, y - 0.08), 0.48 * float(probs[r]), 0.16, color=col))
            cx.text(0.87, y, f"{100 * probs[r]:.0f}%", fontsize=11, va="center")
    # legend
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=EGO_COL, lw=6, label="ego"),
               Line2D([], [], color=OPP_COL, lw=6, label=f"opponent (true: {NAMES[labels[opp]]})"),
               Line2D([], [], marker="o", color=PINK, lw=0, ms=9, label="estimated opponent"),
               Line2D([], [], color=MCOL[0], lw=2.5, label="predicted opponent path"),
               Line2D([], [], color=LANE_COL, lw=3, label="our chosen lane")]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=11, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.savefig(a.out, dpi=160, bbox_inches="tight")
    print("saved", a.out)


if __name__ == "__main__":
    main()
