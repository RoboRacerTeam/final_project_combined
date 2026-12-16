"""Generate everything a new track needs from a map + a reference path.

    python3 scripts/make_track.py --name bodek --yaml path/to/map.yaml --ref path/to/waypoints.csv
"""
import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402

from opp_predict.track_config import MAPS_DIR, WAYPOINT_DIR  # noqa: E402
from opp_predict.track_utils import RefLine  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--yaml", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--mpc-vmax", type=float, default=4.0)
    ap.add_argument("--spacing", type=float, default=0.2, help="controller waypoint spacing (m)")
    a = ap.parse_args()

    spec = yaml.safe_load(open(a.yaml))
    img_src = os.path.join(os.path.dirname(os.path.abspath(a.yaml)), spec["image"])
    out = os.path.join(MAPS_DIR, a.name)
    os.makedirs(out, exist_ok=True)
    ext = os.path.splitext(img_src)[1]
    shutil.copy(img_src, os.path.join(out, a.name + ext))
    spec["image"] = a.name + ext
    with open(os.path.join(out, a.name + ".yaml"), "w") as f:
        yaml.safe_dump(spec, f)

    im = np.array(Image.open(img_src).convert("L")).astype(float)
    if spec.get("negate", 0):
        im = 255 - im
    H, W = im.shape
    res = float(spec["resolution"])
    ox, oy = float(spec["origin"][0]), float(spec["origin"][1])
    free = (255 - im) / 255.0 < float(spec.get("free_thresh", 0.196))  # unknown counts as wall

    raw = np.genfromtxt(a.ref, delimiter=",", skip_header=1)[:, :2]
    ref = RefLine(raw, ds=0.1)

    def is_free(x, y):
        c = int((x - ox) / res)
        r = int(H - 1 - (y - oy) / res)
        return 0 <= c < W and 0 <= r < H and free[r, c]

    def march(i, sign):
        for k in range(1, 300):
            dd = k * 0.02
            if not is_free(ref.x[i] + sign * dd * ref.nx[i], ref.y[i] + sign * dd * ref.ny[i]):
                return dd - 0.02
        return 6.0

    bad = [i for i in range(ref.n) if not is_free(ref.x[i], ref.y[i])]
    if bad:
        print(f"WARNING: {len(bad)} reference points are not in free space (first index {bad[0]})")
    wl = np.array([march(i, +1) for i in range(ref.n)])
    wr = np.array([march(i, -1) for i in range(ref.n)])
    with open(os.path.join(out, f"{a.name}_centerline.csv"), "w") as f:
        f.write("# x_m, y_m, w_tr_right_m, w_tr_left_m\n")
        f.write(f"# reference: {os.path.basename(a.ref)} resampled to 0.1 m; widths measured on the map\n")
        np.savetxt(f, np.column_stack([ref.x, ref.y, wr, wl]), delimiter=",", fmt="%.4f")

    step = max(1, int(round(a.spacing / ref.ds)))
    xs, ys, yaw = ref.x[::step], ref.y[::step], ref.yaw[::step]
    wd = os.path.join(WAYPOINT_DIR, a.name)
    os.makedirs(wd, exist_ok=True)
    for kind in ("pp", "rrt"):
        np.savetxt(os.path.join(wd, kind + ".csv"), np.column_stack([xs, ys, np.zeros_like(xs)]),
                   delimiter=",", fmt="%.4f", header="x,y,max_v", comments="")
    v = ref.speed_profile(a.mpc_vmax, 4.0, 3.0)[::step]
    np.savetxt(os.path.join(wd, "mpc.csv"), np.column_stack([xs, ys, yaw, v]), delimiter=",", fmt="%.4f",
               header="x,y,yaw,v", comments="")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.imshow(im, cmap="gray", extent=[ox, ox + W * res, oy, oy + H * res])
    ax.plot(ref.x, ref.y, "r-", lw=1.2, label="reference")
    ax.plot(ref.x + wl * ref.nx, ref.y + wl * ref.ny, "c-", lw=0.6, label="left edge")
    ax.plot(ref.x - wr * ref.nx, ref.y - wr * ref.ny, "y-", lw=0.6, label="right edge")
    ax.plot(ref.x[0], ref.y[0], "go", label="start")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"{a.name}_check.png"), dpi=110)
    print(f"track {a.name}: {ref.length:.1f} m, width left {wl.min():.2f}-{wl.max():.2f}, "
          f"right {wr.min():.2f}-{wr.max():.2f}; files in {out} and {wd}")


if __name__ == "__main__":
    main()
