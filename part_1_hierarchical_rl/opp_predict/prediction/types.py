"""Data passed between the prediction modules."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

P_MAX = 4


@dataclass
class Observation:
    """One measurement of one opponent."""
    t: float
    opp_id: int
    state: np.ndarray  # (4,) [x, y, yaw, v]


@dataclass
class Prediction:
    """Output of Predictor.predict() for one opponent."""
    opp_id: int
    t: float
    strategy_names: list[str]
    strategy_probs: np.ndarray            # (K,) sums to 1
    trajectories: np.ndarray              # (M, H+1, 5) [t, x, y, yaw, v]
    traj_weights: np.ndarray              # (M,) sums to 1
    traj_strategy: np.ndarray
    extra: dict = field(default_factory=dict)

    @property
    def most_likely_strategy(self) -> str:
        return self.strategy_names[int(np.argmax(self.strategy_probs))]
