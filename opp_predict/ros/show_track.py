"""Show the track opp_predict uses (OPP_TRACK) in Foxglove / RViz: race line, the three lanes, the
track edges from the widths, and the pp / rrt / mpc waypoints.

    python3 -m opp_predict.ros.show_track
    python3 -m opp_predict.ros.show_track --ros-args -p every:=5     # every 5th waypoint only
"""
from __future__ import annotations

import os

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from rclpy.node import Node
from visualization_msgs.msg import Marker, MarkerArray

from ..tactical_env import LANES, _default_ref_csv
from ..track_config import TRACK, map_dir, waypoint_path
from ..track_utils import RefLine

COLORS = {"race_line": (0.1, 0.1, 0.1), "lanes": (0.2, 0.6, 1.0), "edges": (0.9, 0.3, 0.3),
          "wp_pp": (0.12, 0.47, 0.71), "wp_rrt": (0.17, 0.63, 0.17), "wp_mpc": (1.0, 0.5, 0.05)}


SHOW = ("race_line",)


def track_markers(ref, every: int = 1, show=SHOW) -> MarkerArray:
    """Race line (+ optionally lanes, edges, pp / rrt / mpc waypoints) of OPP_TRACK, frame "map"."""
    ma = MarkerArray()
    mid = 0

    def strip(ns, xs, ys, width=0.03, closed=True, kind=Marker.LINE_STRIP, alpha=0.9):
        nonlocal mid
        if ns not in show:
            return
        m = Marker()
        m.header.frame_id = "map"
        m.ns, m.id, m.type, m.action = ns, mid, kind, Marker.ADD
        mid += 1
        m.scale.x = width
        if kind == Marker.POINTS:
            m.scale.y = width
        m.pose.orientation.w = 1.0
        r, g, b = COLORS[ns]
        m.color.r, m.color.g, m.color.b, m.color.a = r, g, b, alpha
        xs, ys = list(xs), list(ys)
        if closed and kind == Marker.LINE_STRIP:
            xs, ys = xs + xs[:1], ys + ys[:1]
        m.points = [Point(x=float(x), y=float(y), z=0.02) for x, y in zip(xs, ys)]
        ma.markers.append(m)

    s = np.arange(0.0, ref.length, 0.1)
    idx = [ref.idx(si) for si in s]
    x, y, yaw = ref.x[idx], ref.y[idx], ref.yaw[idx]
    nx, ny = -np.sin(yaw), np.cos(yaw)                         # left normal
    strip("race_line", x, y, 0.04)
    for frac in LANES:
        if frac == 0.0:
            continue
        d = np.array([ref.lane_offset(si, frac) for si in s])
        strip("lanes", x + d * nx, y + d * ny, 0.02, alpha=0.7)
    wl, wr = ref.w_left[idx], ref.w_right[idx]
    strip("edges", x + wl * nx, y + wl * ny, 0.02, alpha=0.6)
    strip("edges", x - wr * nx, y - wr * ny, 0.02, alpha=0.6)
    for kind in ("pp", "rrt", "mpc"):
        p = waypoint_path(kind)
        if os.path.exists(p):
            wp = np.genfromtxt(p, delimiter=",", skip_header=1)[::every]
            strip("wp_" + kind, wp[:, 0], wp[:, 1], 0.06, kind=Marker.POINTS)
    return ma


def attach_track_publisher(node, ref, every: int = 1, period: float = 2.0):
    """Publish the track on /opp_predict/track from an existing node, every `period` s."""
    ma = track_markers(ref, every)
    pub = node.create_publisher(MarkerArray, "/opp_predict/track", 1)
    node.create_timer(period, lambda: pub.publish(ma))
    pub.publish(ma)
    return pub


class ShowTrack(Node):
    def __init__(self):
        super().__init__("opp_predict_show_track")
        self.declare_parameter("every", 1)
        ref = RefLine.from_csv(_default_ref_csv(map_dir()))
        attach_track_publisher(self, ref, max(1, int(self.get_parameter("every").value)), 1.0)
        self.get_logger().info(f"track '{TRACK}': race line {ref.length:.1f} m -> /opp_predict/track (frame map)")


def main():
    rclpy.init()
    node = ShowTrack()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()