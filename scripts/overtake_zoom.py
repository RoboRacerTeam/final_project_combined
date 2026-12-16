"""Overtake zoom: one evaluation episode, the seconds around a pass on ONE map panel (the format of
replay_episode.py's zoom.png): paths fading in, all cars every 0.5 s with time stamps, the ego's
RL action where it changes, and the opponents' predicted paths at a few decisions.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from opp_predict.rl import features as F  # noqa: E402
from scripts.replay_episode import load_map_image, run  # noqa: E402

NAMES = ("Pure Pursuit", "MPC", "RRT")
MCOL = ("#2673f2", "#1a9e4d", "#f5940d")
EGO_COL = "#d62728"
OPP_COLS = ("#555555", "#8c564b", "#17becf", "#bcbd22")
ACTION_TEXT = {"right": "overtake right", "follow": "follow", "left": "overtake left"}


def action_text(a):
    lane, mode = F.ACTION_NAMES[a].split("/")
    return ACTION_TEXT[lane] + (" + late brake" if mode == "late" else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="rl:model/pilot_v2.zip")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--np-seed", type=int, default=None)
    ap.add_argument("--rrt-lookahead", type=float, default=0.0)
    ap.add_argument("--pred", default="pf")
    ap.add_argument("--obs", default="camera")
    ap.add_argument("--opponents", type=int, default=3)
    ap.add_argument("--delay", default="0,0.1")
    ap.add_argument("--opp-speed", default="1.5,2.0")
    ap.add_argument("--rrt-period", type=float, default=0.1)
    ap.add_argument("--before", type=float, default=3.0, help="s shown before the pass")
    ap.add_argument("--after", type=float, default=1.5, help="s shown after the pass")
    ap.add_argument("--pass-time", type=float, default=None)
    ap.add_argument("--car-scale", type=float, default=1.4)
    ap.add_argument("--out", default="overtake_zoom.png")
    a = ap.parse_args()

    env, states, decisions, labels, st = run(a)
    ref = env.inner.ref
    t = np.array([s[0] for s in states])
    X = np.stack([s[1] for s in states])                  # (T, cars, 6): x y yaw v s d
    n = X.shape[1]

    dprog = np.array([[ref.wrap_ds(X[k, i, 4] - X[k - 1, i, 4]) for i in range(n)] for k in range(1, len(X))])
    prog = np.vstack([np.zeros(n), np.cumsum(dprog, 0)])
    passes = []
    for i in range(1, n):
        rel = prog[:, i] - prog[:, 0] + ref.wrap_ds(X[0, i, 4] - X[0, 0, 4])
        for k in np.where((rel[:-1] > 0) & (rel[1:] <= 0))[0]:
            # how many other cars are within 6 m of the ego at the pass
            near = sum(np.hypot(*(X[k, j, :2] - X[k, 0, :2])) < 6.0 for j in range(1, n))
            passes.append((t[k + 1], i, near))
    if not passes:
        sys.exit(f"seed {a.seed}: no pass (collision {st['collision']}); try another seed")
    if a.pass_time is None:
        tp, opp, near = max(passes, key=lambda p: (p[2], -p[0]))
    else:
        tp, opp, near = min(passes, key=lambda p: abs(p[0] - a.pass_time))
    print("passes:", [(round(p[0], 1), p[1], p[2]) for p in passes])
    print(f"showing the pass of opp {opp} ({NAMES[labels[opp]]}) at t {tp:.2f} s, {near} car(s) within 6 m;"
          f" collision in episode: {bool(st['collision'])}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import scripts.eval_prediction as EP
    EP.CAR_SCALE = a.car_scale

    t0, t1 = tp - a.before, tp + a.after
    w = (t >= t0) & (t <= t1)
    img, ext = load_map_image(env.inner.cfg.map_name)
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(img, cmap="gray", extent=ext, origin="upper", alpha=0.5)
    ax.plot(ref.x, ref.y, "k--", lw=0.5, alpha=0.35)
    cols = [EGO_COL] + [OPP_COLS[(i - 1) % len(OPP_COLS)] for i in range(1, n)]
    # which cars matter: ego + every opponent that comes within 8 m in the window
    show = [0] + [i for i in range(1, n) if np.min(np.hypot(X[w, i, 0] - X[w, 0, 0], X[w, i, 1] - X[w, 0, 1])) < 8.0]
    for i in show:                                       # fading paths
        xs, ys = X[w, i, 0], X[w, i, 1]
        for j in range(len(xs) - 1):
            ax.plot(xs[j:j + 2], ys[j:j + 2], color=cols[i], lw=2.2 if i == 0 else 1.6,
                    alpha=0.15 + 0.85 * j / max(len(xs) - 1, 1), solid_capstyle="round")
    for ts in np.arange(t0, t1 + 1e-6, 0.5):
        j = int(np.argmin(np.abs(t - ts)))
        whole = abs((ts - tp) - round(ts - tp)) < 1e-6
        for i in show:
            if i == 0 or whole:
                EP.draw_car(ax, X[j, i, 0], X[j, i, 1], X[j, i, 2], cols[i], zorder=6 if i else 7)
        lbl = f"{ts - tp:+.1f}s".replace("+0.0s", "0.0s").replace("-0.0s", "0.0s")
        ax.text(X[j, 0, 0], X[j, 0, 1] + 0.55, lbl, fontsize=9, ha="center", color=EGO_COL, fontweight="bold",
                zorder=9, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75))
    # the RL action where it changes and then holds for >= 0.3 s (skips one-decision flickers);
    # labels alternate sides of the path so they do not pile up
    seg = [(d[0], d[1]) for d in decisions if t0 - 0.5 <= d[0] <= t1]
    marks, k = [], 0
    while k < len(seg):
        k2 = k
        while k2 + 1 < len(seg) and seg[k2 + 1][1] == seg[k][1]:
            k2 += 1
        if seg[k2][0] - seg[k][0] >= 0.25 and (not marks or marks[-1][1] != seg[k][1]):
            marks.append(seg[k])
        k = k2 + 1
    for m_i, (td, act) in enumerate(marks):
        j = int(np.argmin(np.abs(t - max(td, t0))))
        side = 1 if m_i % 2 == 0 else -1
        ax.annotate(action_text(act), (X[j, 0, 0], X[j, 0, 1]), xytext=(18 * side, -30 * side),
                    textcoords="offset points", fontsize=11, color="#222", fontweight="bold", zorder=10,
                    ha="left" if side > 0 else "right",
                    arrowprops=dict(arrowstyle="-", color="#888", lw=0.8),
                    bbox=dict(boxstyle="round,pad=0.25", fc="#fff6d6", ec="#d9b84a", lw=0.8))
    # predicted paths the policy saw, at 3 decisions before the pass
    pick = [k for k, d in enumerate(decisions) if t0 <= d[0] <= tp]
    pick = pick[:: max(len(pick) // 3, 1)][:3]
    used = set()
    for k in pick:
        td, act, mask, dbg = decisions[k]
        for (i, z, since, probs, lines, wts) in dbg:
            if i not in show:
                continue
            kk = int(np.argmax(probs)) if np.sum(probs) > 0 else 0
            used.add(kk)
            for m in range(len(wts)):
                if wts[m] > 0:
                    ax.plot(np.r_[z[0], lines[m, :, 0]], np.r_[z[1], lines[m, :, 1]], color=MCOL[kk], lw=1.4,
                            alpha=0.3 + 0.6 * float(wts[m]), ls="--", zorder=4)
    xs, ys = X[w][:, show, 0], X[w][:, show, 1]
    ax.set_xlim(xs.min() - 1.5, xs.max() + 1.5)
    ax.set_ylim(ys.min() - 1.5, ys.max() + 1.5)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    handles = [Line2D([], [], color=EGO_COL, lw=6, label="ego (RL)")]
    for i in show[1:]:
        handles.append(Line2D([], [], color=cols[i], lw=6, label=f"opponent: {NAMES[labels[i]]}"))
    handles += [Line2D([], [], color=c_, lw=1.6, ls="--", label=f"predicted path, likely {nm}")
                for kk, (c_, nm) in enumerate(zip(MCOL, ("PP", "MPC", "RRT"))) if kk in used]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=11, frameon=False)
    fig.savefig(a.out, dpi=160, bbox_inches="tight")
    print("saved", a.out)


if __name__ == "__main__":
    main()
