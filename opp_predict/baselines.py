"""Hand-written tactical policies: the fallback if RL is not ready, and the bar RL must beat."""
import numpy as np

from .tactical_env import LANES, N_LIDAR_BINS, N_OPP_OBS, PREVIEW

N_MODES = 3
_OPP0 = 10 + len(PREVIEW) + N_LIDAR_BINS


def act(lane_i, mode_i):
    return lane_i * N_MODES + mode_i


def center_normal(obs):
    """Stay on the reference line, normal speed (= race2 behaviour without overtaking)."""
    return act(1, 1)


def rule_overtake(obs):
    """If a car is ahead in our corridor, move to the side with more room; prefer the
    inside of the upcoming corner."""
    ego_d = obs[2]
    kappa_ahead = obs[10 + 4]
    opp = obs[_OPP0:_OPP0 + 4 * N_OPP_OBS].reshape(N_OPP_OBS, 4)
    blocker = None
    for s_rel, d_rel, v_rel, valid in opp:
        if valid and 0.0 < s_rel * 10 < 3.5 and abs(d_rel) < 0.45:
            blocker = (s_rel * 10, d_rel)
            break
    if blocker is None:
        return act(1, 2)
    inside = 2 if kappa_ahead > 0.05 else 0 if kappa_ahead < -0.05 else None
    opp_d = ego_d + blocker[1]
    away = 0 if opp_d > 0 else 2
    lane = inside if inside is not None and inside == away else away
    # is the target lane free?
    for s_rel, d_rel, v_rel, valid in opp:
        if valid and -0.8 < s_rel * 10 < 1.5 and abs(ego_d + d_rel - LANES[lane] * 0.6) < 0.35:
            return act(1, 1)  # wait behind
    return act(lane, 1)
