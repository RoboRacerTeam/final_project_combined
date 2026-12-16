"""Write a f1tenth_gym_ros config (sim.yaml) for an opp_predict race on the Bodek map.

    python3 -m opp_predict.ros.make_sim_config
    python3 -m opp_predict.ros.make_sim_config
"""
from __future__ import annotations

import argparse
import math
import os

import numpy as np
import yaml

from ..track_config import map_dir
from .world import LR, RosWorld


_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def start_poses(world: RosWorld, n_opp: int, gaps=(4.5, 3.5, 3.5, 3.5), s_start=None):
    ref = world.ref
    if s_start is None:
        dyaw = np.abs(np.diff(np.unwrap(np.r_[ref.yaw, ref.yaw[0]])))
        n_look = int(15.0 / ref.ds)
        turn = [dyaw[np.arange(i, i + n_look) % len(dyaw)].sum() for i in range(len(dyaw))]
        s_start = float(ref.s[int(np.argmin(turn))]) + 2.0
    out, s = [], s_start
    for i in range(n_opp + 1):
        if i > 0:
            s += gaps[min(i - 1, len(gaps) - 1)]
        x, y, yaw = ref.point(s, 0.0)
        # the bridge takes base_link (rear axle) poses; ours are the CoG
        out.append((x - LR * math.cos(yaw), y - LR * math.sin(yaw), yaw))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.expanduser("~/sim_ws/src/f1tenth_gym_ros/config/sim.yaml"))
    ap.add_argument("--out", default=os.path.join(_REPO, "sim_opp_predict.yaml"))
    ap.add_argument("--opponents", type=int, default=3)
    ap.add_argument("--s-start", type=float, default=None, help="start position along the race line, m")
    ap.add_argument("--map", default=None,
                    help="map for the bridge, path without extension (e.g. .../maps/levine_blocked); "
                         "default: this repo's map of OPP_TRACK")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.base))
    p = cfg["bridge"]["ros__parameters"]
    d = map_dir()
    stem = os.path.basename(os.path.normpath(d))
    if a.map:
        mp = os.path.abspath(os.path.expanduser(a.map))
        mp = os.path.splitext(mp)[0] if mp.endswith((".yaml", ".png", ".pgm")) else mp
        ext = next((e for e in (".png", ".pgm") if os.path.exists(mp + e)), None)
        if ext is None or not os.path.exists(mp + ".yaml"):
            raise SystemExit(f"--map {mp}: need {mp}.yaml and {mp}.png (or .pgm)")
        # the race line is in the track's frame: the bridge map must be in the same frame
        mine = yaml.safe_load(open(os.path.join(d, stem + ".yaml")))
        theirs = yaml.safe_load(open(mp + ".yaml"))
        if (abs(float(mine["resolution"]) - float(theirs["resolution"])) > 1e-6 or
                np.abs(np.array(mine["origin"][:2], float) - np.array(theirs["origin"][:2], float)).max() > 1e-3):
            print(f"WARNING: {mp}.yaml (origin {theirs['origin']}, res {theirs['resolution']}) is not in "
                  f"the frame of track '{stem}' (origin {mine['origin']}, res {mine['resolution']}): "
                  f"the race line will not match the walls")
        p["map_path"], p["map_img_ext"] = mp, ext
    else:
        p["map_path"] = os.path.join(os.path.abspath(d), stem)          # .../maps/bodek/bodek
        p["map_img_ext"] = ".pgm" if os.path.exists(os.path.join(d, stem + ".pgm")) else ".png"
    p["num_agents"] = a.opponents + 1
    poses = start_poses(RosWorld(n_opponents=a.opponents), a.opponents, s_start=a.s_start)
    p["sx"], p["sy"], p["stheta"] = (float(v) for v in poses[0])
    for i in range(1, a.opponents + 1):
        p[f"sx{i}"], p[f"sy{i}"], p[f"stheta{i}"] = (float(v) for v in poses[i])
    with open(a.out, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    print(f"wrote {os.path.abspath(a.out)}: track '{stem}', map {p['map_path']}{p['map_img_ext']}, "
          f"{a.opponents + 1} cars")
    for i, (x, y, th) in enumerate(poses):
        print(f"  {'ego ' if i == 0 else f'opp {i}'}: x {x:7.2f}  y {y:7.2f}  theta {th:5.2f}")


if __name__ == "__main__":
    main()
