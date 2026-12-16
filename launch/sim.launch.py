"""Simulation: f1tenth_gym_ros bridge + opp_predict opponents + RL ego, in one command.

    ros2 launch launch/sim.launch.py config:=$PWD/sim_levine_blocked.yaml track:=levine
    ros2 launch launch/sim.launch.py ... rrt_max_lookahead:=1.5 opp_speed:=3.0 pred:=oracle
"""
import os
import sys

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import REPO, node  # noqa: E402

ARGS = [
    # (name, default, description)
    ("track", "levine", "OPP_TRACK: waypoints + race line (bodek | levine | ...)"),
    ("config", os.path.join(REPO, "sim_levine_blocked.yaml"), "bridge config from make_sim_config"),
    ("bridge", "true", "also launch the f1tenth_gym_ros bridge"),
    # opponents
    ("labels", "pure_pursuit,rrt,pure_pursuit", "controller per opponent car"),
    ("opp_speed", "2.5", "opponents' speed class, m/s (training covered 2.0-3.5)"),
    ("rrt_lookahead", "0.85", "RRT lookahead = this * speed (s); 0 = original 0.5-0.8 m"),
    ("rrt_max_lookahead", "2.0", "RRT lookahead at most this, m"),
    ("steer_alpha", "1.0", "low-pass on the opponents' steering (1 = off)"),
    ("unstick", "1", "opponents back up when stuck, creep on when MPC/RRT find no solution"),
    ("seed", "0", "opponents' parameter draw"),
    # ego
    ("model", os.path.join(REPO, "models", "pilot_v2.zip"), "MaskablePPO zip (none = always follow)"),
    ("pred", "pf", "oracle | pf | none"),
    ("obs", "camera", "camera | perfect"),
    ("pf_models", "pure_pursuit,rrt", "models in the particle filter"),
]


def generate_launch_description():
    ld = [DeclareLaunchArgument(n, default_value=d, description=h) for n, d, h in ARGS]
    try:
        from ament_index_python.packages import get_package_share_directory
        bridge = os.path.join(get_package_share_directory("f1tenth_gym_ros"), "launch", "gym_bridge_launch.py")
        ld.append(IncludeLaunchDescription(PythonLaunchDescriptionSource(bridge),
                                           launch_arguments={"config": LaunchConfiguration("config")}.items(),
                                           condition=IfCondition(LaunchConfiguration("bridge"))))
    except Exception:
        pass
    ld.append(node("opp_predict.ros.opponents",
                   ["labels", "opp_speed", "rrt_lookahead", "rrt_max_lookahead", "steer_alpha", "unstick", "seed"]))
    ld.append(node("opp_predict.ros.rl_ego", ["model", "pred", "obs", "opp_speed", "pf_models"]))
    return LaunchDescription(ld)
