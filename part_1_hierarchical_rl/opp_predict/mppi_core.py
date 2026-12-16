"""MPPI core from the team's mppi package (mppi/scripts/mppi_node.py), without ROS."""
import os
from dataclasses import dataclass, fields
from functools import partial

import jax
import jax.numpy as jnp
import yaml


def _warn(msg):
    print(f"[mppi_core] {msg}")


@dataclass(frozen=True)
class MPPIConfig:
    # frozen so jax.jit can take it as a static argument: use tuples, not arrays
    NX: int = 4  # length of state vector: x = [p_x, p_y, yaw, v]
    NU: int = 2  # length of input vector: u = [a, delta]
    T: int = 1024  # number of sampled control sequences
    H: int = 18  # horizon length
    DT: float = 0.05  # time step [s]
    INTEGRATOR: str = "euler"  # "euler" or "rk4" (bonus)

    LAMBDA: float = 0.05  # temperature
    U_STD: tuple = (0.5, 0.25)  # std of the sampled inputs [a, delta]
    Q: tuple = (5.0, 5.0, 1.0, 1.0)  # state error cost [x, y, yaw, v]
    Qf: tuple = (5.0, 5.0, 1.0, 1.0)  # final state error cost [x, y, yaw, v]
    R: tuple = (0.01, 0.01)  # input cost [a, delta]
    Rd: tuple = (0.01, 3)  # input difference cost [a, delta]

    WB: float = 0.33  # Wheelbase [m]
    MIN_STEER: float = -0.4189  # minimum steering angle [rad]
    MAX_STEER: float = 0.4189  # maximum steering angle [rad]
    MIN_ACCEL: float = -2.0  # minimum acceleration [m/ss]
    MAX_ACCEL: float = 2.0  # maximum acceleration [m/ss]
    MIN_SPEED: float = 0.0  # minimum speed [m/s]
    MAX_SPEED: float = 2.0  # maximum speed [m/s]
    VISUALIZE: bool = False
    SIM: bool = True

def load_config_from_file(config_path):
    """Update matching attributes on cfg from a YAML file."""

    cfg = MPPIConfig()

    if not config_path:
        print("Invalid path")
        return None

    if not os.path.isfile(config_path):
        print(f"Error loading file at config path: {config_path}")
        return None

    with open(config_path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f) or {}

    defaults = MPPIConfig()
    overrides = {}
    valid_fields = {f.name: f for f in fields(MPPIConfig)}
    for key, value in data.items():
        if key not in valid_fields:
            _warn(f"Unknown config key '{key}' in '{config_path}'; ignoring.")
            continue
        default_val = getattr(defaults, key)
        if isinstance(default_val, tuple) and isinstance(value, list):
            value = tuple(value)
        overrides[key] = value

    return MPPIConfig(**overrides)

def dynamics(x, u, cfg):
    """
    Kinematic bicycle model f(x, u) of a single state (README Section II.a)
    Use jnp instead of np or math so JAX can trace it.
    :param x: state [p_x, p_y, yaw, v], shape (NX,)
    :param u: input [a, delta], shape (NU,)
    :param cfg: MPPIConfig, cfg.WB is the wheelbase
    :return: dx/dt, shape (NX,)
    """
    # TODO: fill in the kinematic model
    # Inputs to variables
    px, py, yaw, v = x
    a, delta = u
    L = cfg.WB
    # Differentials
    d_px = v * jnp.cos(yaw)
    d_py = v * jnp.sin(yaw)
    d_yaw = v * jnp.tan(delta) / L
    d_v = a
    return jnp.array([d_px, d_py, d_yaw, d_v])


def step_euler(x, u, cfg):
    """
    Forward Euler step: x_{k+1} = x_k + f(x_k, u_k) * DT (README Section II.b.i)
    :return: next state, shape (NX,)
    """
    # TODO: fill in the Euler step
    x_next = x + dynamics(x, u, cfg) * cfg.DT
    v_next = jnp.clip(x_next[3], cfg.MIN_SPEED, cfg.MAX_SPEED)
    return x_next.at[3].set(v_next)


def step_rk4(x, u, cfg):
    """
    Bonus: Runge-Kutta 4 step (README Section II.b.ii)
    :return: next state, shape (NX,)
    """
    # TODO: fill in the RK4 step
    pass


def step(x, u, cfg):
    """
    Discretized dynamics F(x, u): the state after DT, holding u constant
    """
    if cfg.INTEGRATOR == "rk4":
        return step_rk4(x, u, cfg)
    return step_euler(x, u, cfg)


def simulate(x0, U, cfg):
    """
    Simulate one control sequence from x0
    :param x0: initial state, shape (NX,)
    :param U: control sequence u_0 ... u_{H-1}, shape (H, NU)
    :return: states x_0 ... x_H, shape (H+1, NX), starting with x0
    """
    # TODO: apply step() H times. A for loop works, but jax.lax.scan compiles
    #       much faster: jax.lax.scan(f, x0, U) calls carry, out = f(carry, u)
    #       for each row u of U and returns the last carry and the stacked outs
    def lax_body(carry, u):
            x_next = step(carry, u, cfg)
            return x_next, x_next

    _, states_1_to_h = jax.lax.scan(lax_body, x0, U)
    return jnp.vstack([x0[None, :], states_1_to_h])


def rollout(x0, U, cfg):
    """
    Simulate all T sampled control sequences from x0, in parallel
    :param x0: initial state, shape (NX,)
    :param U: sampled control sequences, shape (T, H, NU)
    :return: states, shape (T, H+1, NX)
    """
    # TODO: vectorize simulate() over the first axis of U with jax.vmap
    #       (its in_axes say which axis of each argument to map over, None for none)
    vectorized_simulate = jax.vmap(simulate, in_axes=(None, 0, None))
    return vectorized_simulate(x0, U, cfg)

def wrap_to_pi(angle):
    """Wraps an angle or array of angles in radians to [-pi, pi]."""
    return (angle + jnp.pi) % (2.0 * jnp.pi) - jnp.pi

def cost(X, U, ref, cfg):
    """
    Cost of each step of one trajectory (README Section III.a): c[t] is the cost
    of applying u_t and reaching x_{t+1}
        c[t] = (x_{t+1} - ref_{t+1})^T Q (x_{t+1} - ref_{t+1})   (Qf for the last step)
             + u_t^T R u_t
             + (u_t - u_{t-1})^T Rd (u_t - u_{t-1})              (from t = 1)
    :param X: states x_0 ... x_H, shape (H+1, NX)
    :param U: inputs u_0 ... u_{H-1}, shape (H, NU)
    :param ref: reference states, shape (H+1, NX)
    :return: c, shape (H,)
    """


    # TODO: Q, Qf, R and Rd are diagonal: e^T Q e = sum(jnp.array(cfg.Q) * e**2)
    e = X[1:] - ref[1:]
    # TODO: wrap the heading error to [-pi, pi]
    heading_idx = getattr(cfg, "heading_idx", 2)
    e = e.at[:, heading_idx].set(wrap_to_pi(e[:, heading_idx]))
    speed_idx = getattr(cfg, "speed_idx", 3)
    over_speed = jnp.maximum(0.0, X[1:U.shape[0] + 1, speed_idx] - cfg.MAX_SPEED)
    speed_penalty = 100.0 * (over_speed ** 2)

    state_cost = jnp.sum(jnp.array(cfg.Q) * e ** 2, axis=1)
    control_cost = jnp.sum(jnp.array(cfg.R) * U ** 2, axis=1)
    total_cost = state_cost + control_cost + speed_penalty

    if X.shape[0] > U.shape[0] and hasattr(cfg, 'Qf'):
        e_f = X[-1] - ref[-1]
        e_f = e_f.at[heading_idx].set(wrap_to_pi(e_f[heading_idx]))
        terminal_cost = jnp.sum(jnp.array(cfg.Qf) * e_f ** 2)
        total_cost = total_cost.at[-1].set(terminal_cost)

    if U.shape[0] > 1 and hasattr(cfg, 'Rd'):
        du = jnp.diff(U, axis=0)
        diff_cost = jnp.sum(jnp.array(cfg.Rd) * du ** 2, axis=1)
        total_cost = total_cost.at[1:].add(diff_cost)

    return total_cost

@partial(jax.jit, static_argnames=("cfg",))
def mppi_step(key, U, x0, ref, cfg):
    """
    One MPPI update (README Section IV)
    :param key: JAX random key, a new one at every call
    :param U: mean control sequence, already warm started, shape (H, NU)
    :param x0: current state, shape (NX,)
    :param ref: reference states, shape (H+1, NX)
    :param cfg: MPPIConfig
    :return: the new mean control sequence, shape (H, NU),
             the sampled trajectories (for visualization), shape (T, H+1, NX),
             and the weights of the samples at each step, shape (T, H)
    For the covariance update (bonus), you may change the inputs and outputs.
    """
    # TODO 1. Sample: T control sequences around U with noise of std cfg.U_STD
    #         (jax.random.normal(key, shape)), clipped to the input bounds.
    #         Bonus: sample from a truncated distribution instead of clipping
    std = jnp.array(cfg.U_STD)[None, None, :]
    noise = jax.random.normal(key, shape=(cfg.T, cfg.H, cfg.NU)) * std
    u_min = jnp.array([cfg.MIN_ACCEL, cfg.MIN_STEER])[None, None, :]
    u_max = jnp.array([cfg.MAX_ACCEL, cfg.MAX_STEER])[None, None, :]
    U_samples = jnp.clip(U[None, :, :] + noise, u_min, u_max)

    # TODO 2. Simulate: roll out all T sequences from x0
    X_samples = rollout(x0, U_samples, cfg)

    # TODO 3. Score: the cost of each step of each sample, c of shape (T, H)
    #         (vectorize cost() with jax.vmap), then the cost-to-go
    #         S[k, t] = c[k, t] + ... + c[k, H-1] (cumsum of the reversed steps)
    c = jax.vmap(cost, in_axes=(0, 0, None, None))(X_samples, U_samples, ref, cfg)
    S = jnp.cumsum(c[:, ::-1], axis=1)[:, ::-1]

    # TODO 4. Weight: for each step t, normalize S[:, t] to [0, 1] over the
    #         samples, (S - min) / (max - min + 1e-6), then take its softmax
    #         over the samples, w[:, t] = softmax(-S[:, t] / cfg.LAMBDA)
    s_min = jnp.min(S, axis=0, keepdims=True)
    s_max = jnp.max(S, axis=0, keepdims=True)
    s_norm = (S - s_min) / (s_max - s_min + 1e-6)
    w = jax.nn.softmax(-s_norm / cfg.LAMBDA, axis=0)

    # TODO 5. Update: U_new[t] = sum over the samples k of w[k, t] * u_k[t]
    #         Bonus: also update the covariance
    U_new = jnp.sum(w[:, :, None] * U_samples, axis=0)
    return U_new, X_samples, w
