"""Kinematic bicycle model with steering-rate limit, vectorized over N states."""
import numpy as np

WHEELBASE = 0.33
MAX_STEER = 0.4189
MAX_STEER_RATE = 3.2
MAX_ACCEL = 6.0
MAX_DECEL = 8.0


def step(states: np.ndarray, controls: np.ndarray, dt: float) -> np.ndarray:
    """Advance every state by dt with forward Euler."""
    x, y, yaw, v = states[:, 0], states[:, 1], states[:, 2], states[:, 3]
    cmd = np.clip(controls[:, 0], -MAX_STEER, MAX_STEER)
    acc = np.clip(controls[:, 1], -MAX_DECEL, MAX_ACCEL)
    out = np.empty_like(states, dtype=float)
    if states.shape[1] >= 5:
        steer0 = states[:, 4]
        step_max = MAX_STEER_RATE * dt
        steer1 = np.clip(steer0 + np.clip(cmd - steer0, -step_max, step_max), -MAX_STEER, MAX_STEER)
        steer_eff = 0.5 * (steer0 + steer1)
        out[:, 4] = steer1
    else:
        steer_eff = cmd
    out[:, 0] = x + v * np.cos(yaw) * dt
    out[:, 1] = y + v * np.sin(yaw) * dt
    out[:, 2] = np.angle(np.exp(1j * (yaw + v / WHEELBASE * np.tan(steer_eff) * dt)))
    out[:, 3] = np.maximum(v + acc * dt, 0.0)
    return out


def with_steer(states: np.ndarray, steer=0.0) -> np.ndarray:
    """(N, 4) -> (N, 5) by appending a steering column (no-op for (N, 5))."""
    states = np.asarray(states, float)
    if states.shape[1] >= 5:
        return states
    return np.column_stack([states, np.broadcast_to(steer, (len(states),))])
