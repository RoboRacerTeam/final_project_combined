"""Shared helper for the opp_predict launch files: run `python3 -m <module> --ros-args -p k:=v ...`
from the repo root, with OPP_TRACK set.
"""
import os

from launch.actions import ExecuteProcess
from launch.substitutions import LaunchConfiguration

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def node(module, params, name=None, extra_args=()):
    """params: list of parameter names, each taken from the launch argument of the same name."""
    cmd = ["python3", "-m", module, *extra_args, "--ros-args"]
    for p in params:
        cmd += ["-p", [p, ":=", LaunchConfiguration(p)]]
    return ExecuteProcess(cmd=cmd, cwd=REPO, output="screen", name=name or module.split(".")[-1],
                          additional_env={"OPP_TRACK": LaunchConfiguration("track"),
                                          "PYTHONPATH": REPO + os.pathsep + os.environ.get("PYTHONPATH", "")})
