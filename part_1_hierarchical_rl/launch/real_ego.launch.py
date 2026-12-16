"""Real car, OUR car: camera detection + RL ego.

    ros2 launch launch/real_ego.launch.py track:=levine_real engine:=$HOME/rtdetrv2_fp16.engine
    ros2 launch ... speed_scale:=0.7 max_speed:=3.5 pose_offset:=0.27 laser_x:=0.27
"""
import os
import sys

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import REPO, node  # noqa: E402

ARGS = [
    ("track", "levine", "OPP_TRACK: must be the map the localization runs on"),
    ("engine", os.path.expanduser("~/rtdetrv2_fp16.engine"), "TensorRT engine"),
    ("laser_x", "0.27", "LiDAR x in base_link, m"),
    ("model", os.path.join(REPO, "models", "pilot_v2.zip"), "MaskablePPO zip (none = always follow)"),
    ("speed_scale", "0.5", "multiplies every ego speed command"),
    ("max_speed", "4.0", "hard cap on the ego speed command, m/s"),
    ("opp_speed", "2.5", "prior on the opponent's speed, m/s"),
    ("pf_models", "pure_pursuit,rrt", "models in the particle filter"),
    ("pose_topic", "/pf/pose/odom", "localization pose"),
    ("pose_offset", "0.0", "x of the localization pose in base_link (0 = base_link, ~0.27 = laser)"),
]


def generate_launch_description():
    ld = [DeclareLaunchArgument(n, default_value=d, description=h) for n, d, h in ARGS]
    L = LaunchConfiguration
    ld.append(ExecuteProcess(
        cmd=["python3", "-m", "opp_predict.real.opp_detect", "--engine", L("engine"), "--laser-x", L("laser_x"),
             "--pose-topic", L("pose_topic"), "--pose-offset", L("pose_offset")],
        cwd=REPO, output="screen", name="opp_detect",
        additional_env={"OPP_TRACK": L("track"), "PYTHONPATH": REPO + os.pathsep + os.environ.get("PYTHONPATH", "")}))
    ld.append(node("opp_predict.real.rl_ego_real",
                   ["model", "speed_scale", "max_speed", "opp_speed", "pf_models", "pose_topic", "pose_offset"]))
    return LaunchDescription(ld)
