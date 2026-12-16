"""Which track everything runs on."""
import os

TRACK = os.environ.get("OPP_TRACK", "bodek")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAPS_DIR = os.path.join(REPO_ROOT, "maps")
WAYPOINT_DIR = os.path.join(REPO_ROOT, "opp_predict", "controllers_lib", "waypoints")


def map_dir(track: str = TRACK) -> str:
    return os.path.join(MAPS_DIR, track)


def waypoint_path(kind: str, track: str = TRACK) -> str:
    """kind: 'pp', 'mpc' or 'rrt' (or any other file name stem in waypoints/<track>/)."""
    return os.path.join(WAYPOINT_DIR, track, kind + ".csv")
