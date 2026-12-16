"""Real car, the OPPONENT car: one of our controllers.

    ros2 launch launch/real_opp.launch.py track:=levine_real controller:=rrt
    ros2 launch ... controller:=rrt rrt_max_lookahead:=1.5 speed_scale:=0.6
"""
import os
import sys

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import node  # noqa: E402

ARGS = [
    ("track", "levine", "OPP_TRACK: must be the map the localization runs on"),
    ("controller", "pure_pursuit", "pure_pursuit | rrt | mpc"),
    ("params", "none", "controller parameters, comma separated (none = middle of the prior)"),
    ("opp_speed", "2.5", "speed class, m/s"),
    ("rrt_lookahead", "0.85", "RRT lookahead = this * speed (s); 0 = original 0.5-0.8 m"),
    ("rrt_max_lookahead", "2.0", "RRT lookahead at most this, m"),
    ("steer_alpha", "1.0", "low-pass on the steering (1 = off)"),
    ("speed_scale", "1.0", "multiplies the speed command"),
    ("max_speed", "4.0", "hard cap on the speed command, m/s"),
    ("aeb", "1", "LiDAR emergency stop"),
    ("unstick", "1", "back up when stuck"),
    ("pose_topic", "/pf/pose/odom", "localization pose"),
    ("pose_offset", "0.0", "x of the localization pose in base_link (0 = base_link, ~0.27 = laser)"),
]


def generate_launch_description():
    ld = [DeclareLaunchArgument(n, default_value=d, description=h) for n, d, h in ARGS]
    ld.append(node("opp_predict.real.opp_controller", [n for n, _, _ in ARGS if n != "track"]))
    return LaunchDescription(ld)
