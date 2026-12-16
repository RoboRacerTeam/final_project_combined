"""Real car (one opponent): camera + LiDAR detection -> opp_predict particle filter -> RL policy."""
import os

# real car: track3 unless OPP_TRACK is set (must run before track_config is imported)
os.environ.setdefault("OPP_TRACK", "track3")
