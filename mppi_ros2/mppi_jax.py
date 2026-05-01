"""
mppi_jax.py — JAX MPPI core for F1TENTH.

State:  [x, y, yaw, v]
Action: [steering_angle, accel]

Key improvements over v1:
  - Fully vectorised cost: no vmap over T inside trajectory_cost
  - Smoothing penalty on consecutive control deltas (kills chattering)
  - Contiguous nearest-index search (argmin over squared distances)
  - Runge-Kutta 4 integration option for more accurate rollouts
  - Exponential speed-target cost instead of raw progress dot-product
"""

from __future__ import annotations
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp


# ─────────────────────────────────────────────────────────────────────────────
# Parameters
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class MPPIParams:
    # Sampling
    num_samples:  int   = 1024
    horizon:      int   = 50
    dt:           float = 0.05      # s

    # Noise σ  [delta, accel]
    sigma_delta:  float = 0.10      # rad  — tighter = smoother steering
    sigma_accel:  float = 0.8       # m/s²

    # Temperature λ — higher = more averaging = smoother but lazier
    temperature:  float = 0.05

    # Vehicle
    wheelbase:    float = 0.33      # m
    v_min:        float = 0.0
    v_max:        float = 8.0
    delta_max:    float = 0.35      # rad
    accel_min:    float = -4.0
    accel_max:    float = 4.0

    # Cost weights
    w_track:      float = 15.0      # cross-track error
    w_heading:    float = 3.0       # heading error
    w_speed:      float = 2.0       # track speed profile
    w_smooth:     float = 0.5       # consecutive Δu penalty (anti-chatter)
    w_obstacle:   float = 100.0     # occupancy collision


# ─────────────────────────────────────────────────────────────────────────────
# Dynamics
# ─────────────────────────────────────────────────────────────────────────────

def _bicycle_deriv(state: jnp.ndarray, action: jnp.ndarray, L: float) -> jnp.ndarray:
    """Continuous-time kinematic bicycle derivatives."""
    x, y, yaw, v = state[0], state[1], state[2], state[3]
    delta, accel = action[0], action[1]
    return jnp.array([
        v * jnp.cos(yaw),
        v * jnp.sin(yaw),
        v / L * jnp.tan(delta),
        accel,
    ])


def kinematic_step(state: jnp.ndarray, action: jnp.ndarray,
                   dt: float, L: float) -> jnp.ndarray:
    """RK4 integration step — works on any leading batch dims."""
    k1 = _bicycle_deriv(state, action, L)
    k2 = _bicycle_deriv(state + 0.5 * dt * k1, action, L)
    k3 = _bicycle_deriv(state + 0.5 * dt * k2, action, L)
    k4 = _bicycle_deriv(state + dt * k3, action, L)
    return state + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)


# ─────────────────────────────────────────────────────────────────────────────
# Rollout
# ─────────────────────────────────────────────────────────────────────────────

@partial(jax.jit, static_argnames=["params"])
def rollout_trajectories(
    state0:  jnp.ndarray,   # (4,)
    U_nom:   jnp.ndarray,   # (T, 2)
    eps:     jnp.ndarray,   # (K, T, 2)
    params:  MPPIParams,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """
    Returns
    -------
    trajs  : (K, T+1, 4)
    U_pert : (K, T, 2)   clipped perturbed controls
    """
    U_pert = jnp.clip(
        U_nom[None] + eps,
        jnp.array([-params.delta_max, params.accel_min]),
        jnp.array([ params.delta_max, params.accel_max]),
    )  # (K, T, 2)

    # Vectorise over K with vmap, scan over T
    def single_rollout(u_seq):
        """u_seq: (T, 2) → states (T, 4)"""
        def step(s, u):
            s_next = kinematic_step(s, u, params.dt, params.wheelbase)
            return s_next, s_next
        _, states = jax.lax.scan(step, state0, u_seq)
        return states  # (T, 4)

    traj_steps = jax.vmap(single_rollout)(U_pert)            # (K, T, 4)
    init = jnp.broadcast_to(state0, (U_pert.shape[0], 1, 4))
    trajs = jnp.concatenate([init, traj_steps], axis=1)      # (K, T+1, 4)
    return trajs, U_pert


# ─────────────────────────────────────────────────────────────────────────────
# Cost
# ─────────────────────────────────────────────────────────────────────────────

@partial(jax.jit, static_argnames=["params"])
def batch_trajectory_cost(
    trajs:    jnp.ndarray,   # (K, T+1, 4)
    U_pert:   jnp.ndarray,   # (K, T, 2)
    path:     jnp.ndarray,   # (N, 3)  [x, y, yaw]
    speeds:   jnp.ndarray,   # (N,)    reference speed at each waypoint
    occ:      jnp.ndarray,   # (H, W)
    og_meta:  jnp.ndarray,   # (3,)  [ox, oy, res]
    params:   MPPIParams,
) -> jnp.ndarray:             # (K,)
    """
    Compute total cost for all K trajectories in one vectorised pass.
    No Python loops over T or K.
    """
    K, Tp1, _ = trajs.shape
    T = Tp1 - 1

    # States at t=1..T  shape (K, T, 4)
    states = trajs[:, 1:, :]
    xs   = states[..., 0]   # (K, T)
    ys   = states[..., 1]
    yaws = states[..., 2]
    vs   = states[..., 3]

    # ── Nearest waypoint for every (k, t) ──────────────────────────────────
    # path[:, :2] shape (N, 2);  states (K, T, 2)
    # diff → (K, T, N, 2)
    pos = jnp.stack([xs, ys], axis=-1)              # (K, T, 2)
    diff = pos[:, :, None, :] - path[None, None, :, :2]   # (K, T, N, 2)
    d2   = jnp.sum(diff ** 2, axis=-1)              # (K, T, N)
    nn   = jnp.argmin(d2, axis=-1)                  # (K, T)

    ref_yaw = path[nn, 2]                           # (K, T)
    ref_spd = speeds[nn]                            # (K, T)
    d_nn    = jnp.sqrt(jnp.min(d2, axis=-1))       # (K, T)  cross-track err

    # ── Track cost ──────────────────────────────────────────────────────────
    track_cost = params.w_track * d_nn              # (K, T)

    # ── Heading cost ────────────────────────────────────────────────────────
    yaw_err = jnp.abs(jnp.arctan2(
        jnp.sin(yaws - ref_yaw), jnp.cos(yaws - ref_yaw)))
    heading_cost = params.w_heading * yaw_err       # (K, T)

    # ── Speed tracking cost ─────────────────────────────────────────────────
    speed_cost = params.w_speed * (vs - ref_spd) ** 2  # (K, T)

    # ── Occupancy collision ─────────────────────────────────────────────────
    ox, oy, res = og_meta[0], og_meta[1], og_meta[2]
    H, W = occ.shape
    pxi = jnp.int32((xs - ox) / res)
    pyi = jnp.int32((ys - oy) / res)
    in_b = (pxi >= 0) & (pxi < W) & (pyi >= 0) & (pyi < H)
    pxi_c = jnp.clip(pxi, 0, W - 1)
    pyi_c = jnp.clip(pyi, 0, H - 1)
    occ_val = jnp.where(in_b, occ[pyi_c, pxi_c], 0.0)   # (K, T)
    obs_cost = params.w_obstacle * occ_val

    # ── Control smoothness penalty (anti-chatter) ───────────────────────────
    # Penalise change in steering between consecutive timesteps
    du = jnp.diff(U_pert[:, :, 0], axis=1)          # (K, T-1)
    smooth_cost_padded = jnp.concatenate(
        [jnp.zeros((K, 1)), params.w_smooth * du ** 2], axis=1)  # (K, T)

    # ── Sum over time ────────────────────────────────────────────────────────
    total = jnp.sum(
        track_cost + heading_cost + speed_cost + obs_cost + smooth_cost_padded,
        axis=1)  # (K,)
    return total


# ─────────────────────────────────────────────────────────────────────────────
# MPPI update
# ─────────────────────────────────────────────────────────────────────────────

@partial(jax.jit, static_argnames=["params"])
def mppi_step(
    state0:  jnp.ndarray,   # (4,)
    U_nom:   jnp.ndarray,   # (T, 2)
    eps:     jnp.ndarray,   # (K, T, 2)
    path:    jnp.ndarray,   # (N, 3)
    speeds:  jnp.ndarray,   # (N,)
    occ:     jnp.ndarray,   # (H, W)
    og_meta: jnp.ndarray,   # (3,)
    params:  MPPIParams,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """One MPPI iteration. Returns (U_shifted, optimal_action, costs)."""
    trajs, U_pert = rollout_trajectories(state0, U_nom, eps, params)

    costs   = batch_trajectory_cost(trajs, U_pert, path, speeds, occ, og_meta, params)

    # Softmin weights
    beta    = jnp.min(costs)
    w       = jnp.exp(-(costs - beta) / params.temperature)
    w       = w / (jnp.sum(w) + 1e-10)

    # Weighted perturbation
    delta_U = jnp.einsum("k,ktd->td", w, eps)       # (T, 2)
    U_new   = jnp.clip(
        U_nom + delta_U,
        jnp.array([-params.delta_max, params.accel_min]),
        jnp.array([ params.delta_max, params.accel_max]),
    )

    optimal_action = U_new[0]
    U_shifted = jnp.concatenate([U_new[1:], U_new[-1:]], axis=0)
    return U_shifted, optimal_action, costs


# ─────────────────────────────────────────────────────────────────────────────
# Stateful controller wrapper
# ─────────────────────────────────────────────────────────────────────────────

class MPPIController:
    def __init__(self, params: MPPIParams, seed: int = 42):
        self.params = params
        self.rng    = jax.random.PRNGKey(seed)
        self.U_nom  = jnp.zeros((params.horizon, 2))
        self._warmup()

    def _warmup(self):
        p  = self.params
        N  = 10
        s  = jnp.zeros(4)
        Un = jnp.zeros((p.horizon, 2))
        e  = jnp.zeros((p.num_samples, p.horizon, 2))
        pt = jnp.zeros((N, 3))
        sp = jnp.zeros(N)
        oc = jnp.zeros((20, 20))
        om = jnp.array([0.0, 0.0, 0.05])
        mppi_step(s, Un, e, pt, sp, oc, om, p)

    def reset(self):
        self.U_nom = jnp.zeros_like(self.U_nom)

    def compute(
        self,
        state:   jnp.ndarray,   # (4,)
        path:    jnp.ndarray,   # (N, 3)
        speeds:  jnp.ndarray,   # (N,)
        occ:     jnp.ndarray,   # (H, W)
        og_meta: jnp.ndarray,   # (3,)
    ) -> tuple[float, float]:
        """Returns (steering_rad, accel_mss)."""
        p = self.params
        self.rng, key = jax.random.split(self.rng)
        eps = jax.random.normal(key, (p.num_samples, p.horizon, 2))
        eps = eps * jnp.array([p.sigma_delta, p.sigma_accel])

        self.U_nom, action, _ = mppi_step(
            state, self.U_nom, eps, path, speeds, occ, og_meta, p)

        return float(action[0]), float(action[1])
