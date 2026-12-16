"""Make a track for a map whose walls / obstacles differ from the track it is based on
(e.g.

    python3 -m opp_predict.tools.fit_track --map ~/sim_ws/src/f1tenth_gym_ros/maps/levine_blocked
    python3 -m opp_predict.tools.fit_track --map ~/maps/levine_real --line ~/waypoints.csv --name levine_real
"""
from __future__ import annotations

import argparse
import os
import shutil

import numpy as np
import yaml
from PIL import Image
from scipy import ndimage

from ..track_config import MAPS_DIR, WAYPOINT_DIR


def load_map(path_no_ext):
    meta = yaml.safe_load(open(path_no_ext + ".yaml"))
    img_path = os.path.join(os.path.dirname(path_no_ext + ".yaml"), meta["image"])
    img = np.array(Image.open(img_path).convert("L"), dtype=np.float64)
    p = img / 255.0 if meta.get("negate", 0) else (255.0 - img) / 255.0      # occupancy prob
    free = p < float(meta.get("free_thresh", 0.196))                            # unknown = not free
    return meta, img_path, free


class Clearance:
    """Distance (m) to the nearest non-free pixel, bilinear lookup in map coordinates."""

    def __init__(self, meta, free):
        self.res = float(meta["resolution"])
        self.ox, self.oy = (float(v) for v in meta["origin"][:2])
        self.H, self.W = free.shape
        self.d = ndimage.distance_transform_edt(free) * self.res
        self.free = free

    def __call__(self, x, y):
        col = (np.asarray(x) - self.ox) / self.res - 0.5
        row = (self.H - 1) - ((np.asarray(y) - self.oy) / self.res - 0.5)       # image row 0 = top
        return ndimage.map_coordinates(self.d, [np.atleast_1d(row), np.atleast_1d(col)], order=1, mode="constant")

    def ray(self, x, y, dx, dy, max_len=3.0, step=0.02):
        """Distance along (dx, dy) until the first non-free pixel (per point, vectorized)."""
        out = np.full(len(x), max_len)
        hit = np.zeros(len(x), bool)
        for k in np.arange(step, max_len, step):
            c = ((x + k * dx - self.ox) / self.res).astype(int)
            r = (self.H - 1 - ((y + k * dy - self.oy) / self.res)).astype(int)
            inside = (c >= 0) & (c < self.W) & (r >= 0) & (r < self.H)
            blocked = ~inside.copy()
            blocked[inside] = ~self.free[r[inside], c[inside]]
            new = blocked & ~hit
            out[new] = k
            hit |= blocked
            if hit.all():
                break
        return out


def resample_closed(xy, ds):
    p = np.vstack([xy, xy[:1]])
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    n = max(int(round(s[-1] / ds)), 10)
    q = np.arange(n) * s[-1] / n
    return np.c_[np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])]


def normals(xy):
    t = np.roll(xy, -1, axis=0) - np.roll(xy, 1, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    return np.c_[-t[:, 1], t[:, 0]], t                # left normal, tangent


def smooth_closed(v, sigma_pts):
    return ndimage.gaussian_filter1d(v, sigma_pts, axis=0, mode="wrap")


def reachable(c, i0, blocked_thr):
    """(N, K) clearances along each normal, offset index i0 = 0 m."""
    N, K = c.shape
    ok = np.zeros((N, K), bool)
    free = c > blocked_thr
    for side in (range(i0, K), range(i0, -1, -1)):
        idx = list(side)
        f = free[:, idx]
        started = f[:, 0].copy()           # free at the line itself
        inside = ~started
        alive = started.copy()
        ok[:, idx[0]] |= started
        for j in range(1, len(idx)):
            col = f[:, j]
            leave = inside & col
            inside &= ~col
            alive = (alive | leave) & col
            ok[:, idx[j]] |= alive
    return ok


def fit(xy, clear, margin=0.55, search=1.5, iters=8, ds=0.1, smooth_m=0.6):
    xy = resample_closed(xy, ds)
    offs = np.arange(-search, search + 1e-9, 0.05)
    i0 = int(np.argmin(np.abs(offs)))
    thr = 1.5 * clear.res
    for _ in range(iters):
        n, _ = normals(xy)
        cand = xy[:, None, :] + offs[None, :, None] * n[:, None, :]          # (N, K, 2)
        c = clear(cand[..., 0].ravel(), cand[..., 1].ravel()).reshape(len(xy), len(offs))
        ok = reachable(c, i0, thr)
        score = np.minimum(c, margin) - 0.02 * np.abs(offs)[None, :]          # clear first, then stay
        score[~ok] = -np.inf
        best = np.where(ok.any(axis=1), offs[np.argmax(score, axis=1)], 0.0)
        best = smooth_closed(best, smooth_m / ds)
        xy = resample_closed(xy + best[:, None] * n, ds)
    xy = resample_closed(smooth_closed(xy, 0.3 / ds), ds)
    return xy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True, help="map path without extension (.yaml next to it)")
    ap.add_argument("--base", default="levine", help="track whose line is the starting point")
    ap.add_argument("--line", default=None,
                    help="csv whose first two columns are x, y of a line IN THIS MAP's frame (e.g. your "
                         "pure pursuit waypoints recorded on the real car); used instead of --base's line")
    ap.add_argument("--name", default=None, help="new track name (default: the map's file name)")
    ap.add_argument("--margin", type=float, default=0.55, help="wanted clearance of the line, m")
    ap.add_argument("--search", type=float, default=1.5, help="max sideways move per iteration, m")
    a = ap.parse_args()

    mp = os.path.splitext(os.path.abspath(os.path.expanduser(a.map)))[0]
    name = a.name or os.path.basename(mp)
    meta, img_path, free = load_map(mp)
    clear = Clearance(meta, free)

    if a.line:
        raw = np.genfromtxt(os.path.expanduser(a.line), delimiter=",", comments="#")
        base_xy = raw[~np.isnan(raw[:, :2]).any(axis=1), :2]      # skips a header row
    else:
        base_c = os.path.join(MAPS_DIR, a.base, f"{a.base}_centerline.csv")
        base_xy = np.loadtxt(base_c, delimiter=",", comments="#")[:, :2]
    c0 = clear(base_xy[:, 0], base_xy[:, 1])
    xy = fit(base_xy, clear, margin=a.margin, search=a.search)
    c1 = clear(xy[:, 0], xy[:, 1])
    n, t = normals(xy)
    w_left = clear.ray(xy[:, 0], xy[:, 1], n[:, 0], n[:, 1])
    w_right = clear.ray(xy[:, 0], xy[:, 1], -n[:, 0], -n[:, 1])
    yaw = np.arctan2(t[:, 1], t[:, 0])

    # speeds for MPC: from the base track's mpc.csv, nearest point
    if a.line:
        src = raw[~np.isnan(raw[:, :2]).any(axis=1)]
        near = np.argmin(((xy[:, None, :] - src[None, :, :2]) ** 2).sum(-1), axis=1)
        v = np.where(src[near, 2] > 0, src[near, 2], 4.0) if src.shape[1] > 2 else np.full(len(xy), 4.0)
    else:
        base_mpc = np.genfromtxt(os.path.join(WAYPOINT_DIR, a.base, "mpc.csv"), delimiter=",", skip_header=1)
        near = np.argmin(((xy[:, None, :] - base_mpc[None, :, :2]) ** 2).sum(-1), axis=1)
        v = base_mpc[near, 3]

    out_map = os.path.join(MAPS_DIR, name)
    out_wp = os.path.join(WAYPOINT_DIR, name)
    os.makedirs(out_map, exist_ok=True)
    os.makedirs(out_wp, exist_ok=True)
    ext = os.path.splitext(img_path)[1]
    shutil.copy(img_path, os.path.join(out_map, name + ext))
    meta2 = dict(meta)
    meta2["image"] = name + ext
    meta2["centerline"] = f"{name}_centerline.csv"
    with open(os.path.join(out_map, name + ".yaml"), "w") as f:
        yaml.safe_dump(meta2, f, sort_keys=False)
    L = float(np.sum(np.linalg.norm(np.diff(np.vstack([xy, xy[:1]]), axis=0), axis=1)))
    np.savetxt(os.path.join(out_map, f"{name}_centerline.csv"), np.c_[xy, w_right, w_left], delimiter=",",
               fmt="%.4f", header=f"x_m, y_m, w_tr_right_m, w_tr_left_m\n{name}: {a.base} line fitted to "
               f"{os.path.basename(img_path)} by tools/fit_track.py (margin {a.margin} m), {len(xy)} points, "
               f"{L:.2f} m")
    wp = xy[::2]                                                    # 0.2 m like bodek
    for k in ("pp", "rrt"):
        np.savetxt(os.path.join(out_wp, k + ".csv"), np.c_[wp, np.zeros(len(wp))], delimiter=",",
                   fmt="%.4f", header="x,y,max_v", comments="")
    np.savetxt(os.path.join(out_wp, "mpc.csv"), np.c_[wp, yaw[::2], v[::2]], delimiter=",",
               fmt="%.4f", header="x,y,yaw,v", comments="")

    # picture
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res, (ox, oy) = clear.res, (clear.ox, clear.oy)
    img = np.array(Image.open(img_path).convert("L"))
    fig, ax = plt.subplots(figsize=(14, 9))
    ax.imshow(img, cmap="gray", extent=[ox, ox + clear.W * res, oy, oy + clear.H * res])
    ax.plot(base_xy[:, 0], base_xy[:, 1], "r-", lw=0.8, label=f"{a.base} line")
    ax.plot(xy[:, 0], xy[:, 1], "g-", lw=1.4, label=f"{name} line")
    tight = c1 < a.margin - 0.05
    ax.plot(xy[tight, 0], xy[tight, 1], "m.", ms=4, label=f"clearance < {a.margin - 0.05:.2f} m")
    for sgn, w in ((1, w_left), (-1, w_right)):
        ax.plot(xy[:, 0] + sgn * w * n[:, 0], xy[:, 1] + sgn * w * n[:, 1], "c-", lw=0.4)
    ax.set_xlim(xy[:, 0].min() - 2, xy[:, 0].max() + 2)
    ax.set_ylim(xy[:, 1].min() - 2, xy[:, 1].max() + 2)
    ax.legend(loc="upper right")
    ax.set_title(f"{name}: min clearance {a.base} line {c0.min():.2f} m -> fitted {c1.min():.2f} m")
    fig.savefig(os.path.join(out_map, f"{name}_fit.png"), dpi=110, bbox_inches="tight")

    print(f"track '{name}' written: {out_map}, {out_wp}")
    print(f"  {len(xy)} points, {L:.1f} m; clearance of the line: min {c1.min():.2f} m "
          f"(base line on this map: {c0.min():.2f} m); width min {np.min(w_left + w_right):.2f} m")
    if c1.min() < 0.25:
        print("  WARNING: somewhere the line is < 0.25 m from a wall: the gap may be too narrow for a car "
              f"(see {name}_fit.png, magenta points)")
    print(f"  check {os.path.join(out_map, name + '_fit.png')}, then: export OPP_TRACK={name}")


if __name__ == "__main__":
    main()
