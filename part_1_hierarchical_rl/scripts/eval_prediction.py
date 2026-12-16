"""Evaluate a log from run_prediction_demo.py.

    python3 scripts/eval_prediction.py logs/demo.pkl [--plot-dir logs/plots]
"""
import argparse
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402


def gt_arrays(log):
    """Returns t (T,), states (T, num_agents, 6)."""
    t = np.array([g[0] for g in log["gt"]])
    states = np.stack([g[1] for g in log["gt"]])
    return t, states


# Car sprite: top-down render of the f1tenth_gym_ros URDF meshes (meshes/roboracer_*.glb, the car
# Foxglove/RViz shows), made by scripts/assets/render_car_sprite.py. The image is in the URDF
# base_link frame (rear axle at the origin, x forward), spanning SPRITE_EXTENT metres.
ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
SPRITE_EXTENT = (-0.08, 0.48, -0.18, 0.18)   # x0, x1, y0, y1 in base_link
LR = 0.17145
CAR_SCALE = 1.0
_SPRITES = {}


def _car_sprite(color):
    """Car image with its accent plate (the part Foxglove tints per car) recoloured."""
    if color not in _SPRITES:
        import matplotlib.colors as mcolors
        import matplotlib.image as mpimg
        body = mpimg.imread(os.path.join(ASSETS, "car_body.png")).copy()
        mask = mpimg.imread(os.path.join(ASSETS, "car_accent_mask.png"))
        mask = (mask[..., 0] if mask.ndim == 3 else mask) > 0.5
        rgb = np.array(mcolors.to_rgb(color))
        shade = body[..., :3].mean(-1, keepdims=True) / 0.5   # keep the plate's shading
        body[..., :3] = np.where(mask[..., None], np.clip(rgb * shade, 0, 1), body[..., :3])
        _SPRITES[color] = body
    return _SPRITES[color]


def draw_car(ax, x, y, yaw, color, zorder=5):
    """Draw the f1tenth car at gym pose (x, y, yaw); `color` tints its accent plate."""
    from matplotlib.transforms import Affine2D
    im = ax.imshow(_car_sprite(color), extent=SPRITE_EXTENT, origin="upper",
                   zorder=zorder, interpolation="bilinear")
    # base_link -> CoG frame (rear axle is LR behind the CoG), enlarge about the CoG, place
    im.set_transform(Affine2D().translate(-LR, 0).scale(CAR_SCALE).rotate(yaw).translate(x, y)
                     + ax.transData)


MODEL_COLORS = ["C0", "C1", "C2", "C4", "C5", "C6"]


def model_color(k):
    return MODEL_COLORS[int(k) % len(MODEL_COLORS)]


STRAIGHT_KAPPA = 0.15
STRAIGHT_AHEAD = 5.0


def straight_mask(log, opp, t):
    """True where opponent `opp` is on a straight at times t (no corner within STRAIGHT_AHEAD m)."""
    ref = log["ref_xy"]
    d = np.diff(ref, axis=0, append=ref[:1])
    ds = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-6)
    yaw = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    kappa = np.abs(np.gradient(yaw) / ds)
    n_ahead = max(1, int(round(STRAIGHT_AHEAD / np.median(ds))))
    k_ahead = np.array([kappa[np.arange(i, i + n_ahead) % len(kappa)].max() for i in range(len(kappa))])
    t_gt, gt = gt_arrays(log)
    x = np.interp(t, t_gt, gt[:, opp, 0])
    y = np.interp(t, t_gt, gt[:, opp, 1])
    idx = np.argmin((ref[None, :, 0] - x[:, None]) ** 2 + (ref[None, :, 1] - y[:, None]) ** 2, axis=1)
    return k_ahead[idx] < STRAIGHT_KAPPA


def plot_segments(ax, t, y, straight, gap=0.15, **kw):
    """Plot y(t) as runs: broken where samples are more than `gap` s apart (car not seen),
    solid in corners, dashed on straights."""
    label = kw.pop("label", None)
    start = 0
    for i in range(1, len(t) + 1):
        if i == len(t) or t[i] - t[i - 1] > gap or straight[i] != straight[start]:
            end = i + 1 if (i < len(t) and t[i] - t[i - 1] <= gap) else i   # join to next run
            ax.plot(t[start:end], y[start:end], ls="--" if straight[start] else "-",
                    label=label, **kw)
            label = None
            start = i


def draw_fov(ax, ego, cam):
    """Camera field of view of the ego as a translucent wedge."""
    from matplotlib.patches import Wedge
    x, y, yaw = ego[0], ego[1], ego[2]
    x, y = x + 0.27 * np.cos(yaw), y + 0.27 * np.sin(yaw)
    half = cam["fov_deg"] / 2
    ax.add_patch(Wedge((x, y), cam["max_range"], np.rad2deg(yaw) - half, np.rad2deg(yaw) + half,
                       facecolor="gold", alpha=0.15, edgecolor="goldenrod", lw=0.8, zorder=3))


def load_map(log):
    """(image array, extent) of the map used in the run, or None."""
    import yaml
    from PIL import Image

    path = log.get("map_yaml")
    if not path or not os.path.exists(path):
        from opp_predict.track_config import TRACK, map_dir
        path = os.path.join(map_dir(), TRACK + ".yaml")
        if not os.path.exists(path):
            return None
    spec = yaml.safe_load(open(path))
    img = np.array(Image.open(os.path.join(os.path.dirname(path), spec["image"])).convert("L"))
    res, (ox, oy) = float(spec["resolution"]), (float(spec["origin"][0]), float(spec["origin"][1]))
    h, w = img.shape
    return img, (ox, ox + w * res, oy, oy + h * res)


def identification(log) -> dict:
    """Per opponent: arrays t (P,), probs (P, K) over time, and the true label."""
    out = {}
    for opp, label in log["labels"].items():
        ps = [p for p in log["predictions"] if p.opp_id == opp]
        if not ps:
            continue
        t = np.array([p.t for p in ps])
        probs = np.stack([p.strategy_probs for p in ps])
        acc = float(np.mean(np.argmax(probs, 1) == label))
        ok = probs[:, label] > 0.8
        t_conf = None
        if ok[-1]:
            bad = np.flatnonzero(~ok)
            first = bad[-1] + 1 if len(bad) else 0
            t_conf = float(t[first])
        corner = ~straight_mask(log, opp, t)
        acc_c = float(np.mean(np.argmax(probs[corner], 1) == label)) if corner.any() else None
        out[opp] = dict(t=t, probs=probs, label=label, accuracy=acc, t_confident=t_conf,
                        accuracy_corner=acc_c, n_corner=int(corner.sum()))
    return out


def displacement_errors(log) -> dict:
    """minADE / minFDE of the trajectory bundles against the ground truth future."""
    t_gt, gt = gt_arrays(log)
    per = {}
    for p in log["predictions"]:
        tq = p.t + p.trajectories[0, :, 0]
        if tq[-1] > t_gt[-1]:
            continue
        gx = np.interp(tq, t_gt, gt[:, p.opp_id, 0])
        gy = np.interp(tq, t_gt, gt[:, p.opp_id, 1])
        err = np.hypot(p.trajectories[:, :, 1] - gx, p.trajectories[:, :, 2] - gy)  # (M, H+1)
        ade, fde = err.mean(1), err[:, -1]
        top = int(np.argmax(p.traj_weights))
        coast = float(p.extra.get("since_obs", 0.0)) > 1e-6     # predicted without a fresh view
        per.setdefault(p.opp_id, []).append((ade.min(), fde.min(), ade[top], coast))
    out = {}
    allv = []

    def stats(v):
        d = dict(minADE=v[:, 0].mean(), minFDE=v[:, 1].mean(), topADE=v[:, 2].mean(), n=len(v))
        for name, m in (("seen", v[:, 3] == 0), ("coast", v[:, 3] == 1)):
            d[name] = (dict(minADE=v[m, 0].mean(), minFDE=v[m, 1].mean(), topADE=v[m, 2].mean(),
                            n=int(m.sum())) if m.any() else None)
        return d

    for opp, v in sorted(per.items()):
        v = np.array(v)
        allv.append(v)
        out[opp] = stats(v)
    if allv:
        out["all"] = stats(np.vstack(allv))
    return out


def visibility(log) -> dict:
    """Fraction of observation times each opponent was detected, and its longest gap (s)."""
    seen = log.get("seen") or []
    if not seen:
        return {}
    t = np.array([s_[0] for s_ in seen])
    out = {}
    for opp in sorted(log["labels"]):
        v = np.array([opp in s_[1] for s_ in seen])
        gap, best, t0 = 0.0, 0.0, None
        for ti, vi in zip(t, v):
            if not vi and t0 is None:
                t0 = ti
            if vi and t0 is not None:
                best = max(best, ti - t0); t0 = None
        if t0 is not None:
            best = max(best, t[-1] - t0)
        out[opp] = dict(frac=float(v.mean()), longest_gap=best)
    return out


def plot(log, out_dir):
    """Suggested figures (matplotlib):
      1."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = log["models"]
    ident = identification(log)
    # 1. strategy probabilities over time
    fig, axes = plt.subplots(len(ident), 1, figsize=(8, 2.6 * len(ident)), sharex=True, squeeze=False)
    seen = log.get("seen") or []
    t_seen = np.array([s_[0] for s_ in seen])
    for ax, (opp, r) in zip(axes[:, 0], ident.items()):
        if len(t_seen) and log.get("obs_mode", "perfect") == "camera":   # gray = not observed
            vis = np.array([opp in s_[1] for s_ in seen])
            dt_ = np.median(np.diff(t_seen)) if len(t_seen) > 1 else 0.05
            for ti, vi in zip(t_seen, vis):
                if not vi:
                    ax.axvspan(ti - dt_ / 2, ti + dt_ / 2, color="0.88", lw=0, zorder=0)
        straight = straight_mask(log, opp, r["t"])
        for k, n in enumerate(names):
            plot_segments(ax, r["t"], r["probs"][:, k], straight, color=model_color(k),
                          lw=2 if k == r["label"] else 1,
                          label=n + (" (true)" if k == r["label"] else ""))
        ax.set_ylim(-0.02, 1.02)
        ax.set_ylabel(f"opp {opp}")
        ax.legend(fontsize=8, loc="center right")
    axes[-1, 0].set_xlabel("time (s)")
    fig.suptitle("P(controller) over time   (dashed = straight, gaps = not seen"
                 + (", gray = not seen" if log.get("obs_mode") == "camera" else "") + ")")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "strategy_probs.png"), dpi=120)
    plt.close(fig)

    # 2. map snapshots: one figure every ~2 s, one subplot per opponent, on top of the map
    from matplotlib.lines import Line2D
    t_gt, gt = gt_arrays(log)
    preds = log["predictions"]
    bg = load_map(log)
    ref = log["ref_xy"]
    opps = sorted(log["labels"])
    times = sorted({round(p.t, 2) for p in preds})
    grid = np.arange(np.ceil(times[0] * 10) / 10, times[-1] + 1e-9, 2.0) if times else []
    cam = log.get("camera")
    handles = [Line2D([], [], color=model_color(k), lw=2, label=n) for k, n in enumerate(names)]
    from matplotlib.patches import Patch
    handles += [Line2D([], [], color="k", ls="--", lw=1.5, label="truth"),
                Patch(facecolor="tab:blue", edgecolor="k", label="this opponent"),
                Patch(facecolor="0.6", edgecolor="k", label="other opponents"),
                Patch(facecolor="red", edgecolor="k", label="ego")]
    for ts in grid:
        fig, axes = plt.subplots(len(opps), 1, figsize=(7, 3.4 * len(opps)), squeeze=False)
        i_gt = min(np.searchsorted(t_gt, ts), len(t_gt) - 1)
        for ax, opp in zip(axes[:, 0], opps):
            if bg is not None:
                ax.imshow(bg[0], cmap="gray", extent=bg[1], vmin=0, vmax=255, interpolation="nearest")
            ax.plot(ref[:, 0], ref[:, 1], color="0.75", lw=0.8)
            ps = [q for q in preds if q.opp_id == opp and abs(q.t - ts) < 0.06]
            if not ps:
                for j in range(gt.shape[1]):
                    draw_car(ax, gt[i_gt, j, 0], gt[i_gt, j, 1], gt[i_gt, j, 2],
                             "red" if j == 0 else ("tab:blue" if j == opp else "0.6"))
                if cam:
                    draw_fov(ax, gt[i_gt, 0], cam)
                cx, cy = gt[i_gt, opp, 0], gt[i_gt, opp, 1]
                ax.set_xlim(cx - 8, cx + 8); ax.set_ylim(cy - 5, cy + 5); ax.set_aspect("equal")
                ax.set_title(f"opp {opp}: not seen (no prediction)", fontsize=10)
                continue
            p = ps[0]
            for m in range(len(p.trajectories)):
                ax.plot(p.trajectories[m, :, 1], p.trajectories[m, :, 2], color=model_color(p.traj_strategy[m]),
                        alpha=float(np.clip(0.2 + 0.8 * p.traj_weights[m] / p.traj_weights.max(), 0.0, 1.0)),
                        lw=1.4)
            sel = (t_gt >= ts) & (t_gt <= ts + p.trajectories[0, -1, 0])
            ax.plot(gt[sel, opp, 0], gt[sel, opp, 1], "k--", lw=1.5)
            for j in range(gt.shape[1]):
                if j == 0:
                    draw_car(ax, gt[i_gt, 0, 0], gt[i_gt, 0, 1], gt[i_gt, 0, 2], "red", zorder=6)
                else:
                    draw_car(ax, gt[i_gt, j, 0], gt[i_gt, j, 1], gt[i_gt, j, 2],
                             "tab:blue" if j == opp else "0.6", zorder=6 if j == opp else 4)
            if cam:
                draw_fov(ax, gt[i_gt, 0], cam)
            # zoom on this opponent: its predictions + true future, with a margin
            xs = np.concatenate([p.trajectories[:, :, 1].ravel(), gt[sel, opp, 0]])
            ys = np.concatenate([p.trajectories[:, :, 2].ravel(), gt[sel, opp, 1]])
            cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
            half = max(xs.max() - xs.min(), ys.max() - ys.min(), 3.0) / 2 + 1.0
            ax.set_xlim(cx - half * 1.6, cx + half * 1.6)
            ax.set_ylim(cy - half, cy + half)
            ax.set_aspect("equal")
            k = int(np.argmax(p.strategy_probs))
            true = names[log["labels"][opp]]
            mark = "correct" if k == log["labels"][opp] else "WRONG"
            so = float(p.extra.get("since_obs", 0.0))
            view = "" if not cam else ("   [seen]" if so < 1e-6 else f"   [not seen {so:.1f} s]")
            ax.set_title(f"opp {opp}   true: {true}   guess: {names[k]} ({p.strategy_probs[k]:.2f}, {mark}){view}",
                         fontsize=10)
        fig.suptitle(f"t = {ts:.1f} s   (line opacity = weight, 2 s horizon)")
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=8, frameon=False)
        fig.tight_layout(rect=(0, 0.03, 1, 0.97))
        fig.savefig(os.path.join(out_dir, f"snapshot_{ts:06.2f}.png"), dpi=110)
        plt.close(fig)
    print("plots in", out_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--plot-dir", default=None)
    ap.add_argument("--car-scale", type=float, default=1.0,
                    help="draw cars this many times life size (1 = true size)")
    a = ap.parse_args()
    global CAR_SCALE
    CAR_SCALE = a.car_scale
    with open(a.log, "rb") as f:
        log = pickle.load(f)
    names = log["models"]
    for opp, r in identification(log).items():
        ac = "n/a" if r["accuracy_corner"] is None else f"{r['accuracy_corner']:.2f}"
        tc = "never" if r["t_confident"] is None else f"{r['t_confident']:.1f} s"
        print(f"opp {opp}: true={names[r['label']]:13s} accuracy={r['accuracy']:.2f}  "
              f"in corners={ac} (n={r['n_corner']})  confident from {tc}")
    for opp, r in visibility(log).items():
        if log.get("obs_mode") == "camera":
            print(f"opp {opp}: seen {100 * r['frac']:.0f}% of the time, longest gap {r['longest_gap']:.1f} s")
    for opp, r in displacement_errors(log).items():
        line = (f"opp {opp}: minADE={r['minADE']:.3f} m  minFDE={r['minFDE']:.3f} m  "
                f"topADE={r['topADE']:.3f} m  (n={r['n']})")
        if r.get("coast"):
            sn, co = r["seen"], r["coast"]
            line += (f"   | seen: topADE={sn['topADE']:.3f} (n={sn['n']})" if sn else "") + \
                    f"   not seen: topADE={co['topADE']:.3f} (n={co['n']})"
        print(line)
    if a.plot_dir:
        os.makedirs(a.plot_dir, exist_ok=True)
        plot(log, a.plot_dir)


if __name__ == "__main__":
    main()
