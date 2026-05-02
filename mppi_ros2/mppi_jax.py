"""
mppi_jax.py — JAX MPPI core for F1TENTH.

State:  [x, y, yaw, v]
Action: [steering_angle, accel]

Features
────────
- Map distance field: static global distance field (from PGM map) passed
  alongside lidar occupancy. Provides long-range repulsion from walls even
  before lidar can see them. Combined with lidar at node level.

- Heading discount: heading cost is multiplied by a discount schedule
  γ^(T-t), so early timesteps pay discounted heading cost and the last
  step pays full cost. This prevents near-term yaw jitter caused by the
  planner overcorrecting heading errors it can't yet act on.
  γ=1.0 → uniform heading cost (old behaviour)
  γ=0.9 → exponential ramp, late steps ~5× more expensive than early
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
    num_samples:       int   = 1024
    horizon:           int   = 50
    dt:                float = 0.05

    # Noise σ
    sigma_delta:       float = 0.10
    sigma_accel:       float = 0.8

    # Nominal sequence bias
    path_bias_weight:       float = 0.30
    path_bias_lookahead:    float = 1.0
    path_bias_speed_gain:   float = 0.15

    # Temperature — set to ~cost_spread/5 (measure with diagnostics)
    temperature:       float = 300.0

    # Vehicle
    wheelbase:         float = 0.33
    v_min:             float = 0.0
    v_max:             float = 8.0
    delta_max:         float = 0.35
    accel_min:         float = -4.0
    accel_max:         float = 4.0

    # Cost weights
    w_track:           float = 15.0
    w_heading:         float = 3.0
    w_speed:           float = 2.0
    w_smooth:          float = 0.5
    w_obstacle:        float = 100.0  # lidar occupancy hit
    w_collision:       float = 1500.0  # hard map/lidar distance-field collision
    collision_radius:  float = 0.05    # [m] after map/lidar inflation
    w_repulsion:       float = 80.0    # map distance field repulsion
    repulsion_radius:  float = 0.9     # [m] repulsion active within this dist

    # Heading discount factor γ ∈ (0, 1]
    # Heading weight at step t = w_heading * γ^(T - t)
    # γ=1.0 → uniform (old behaviour)
    # γ=0.9 → last step costs full weight, first step costs ~0.005×
    heading_discount:  float = 0.97


# ─────────────────────────────────────────────────────────────────────────────
# Dynamics  (RK4 kinematic bicycle — unchanged)
# ─────────────────────────────────────────────────────────────────────────────

def _bicycle_deriv(state, action, L):
    x, y, yaw, v = state[0], state[1], state[2], state[3]
    delta, accel = action[0], action[1]
    return jnp.array([
        v * jnp.cos(yaw),
        v * jnp.sin(yaw),
        v / L * jnp.tan(delta),
        accel,
    ])


def kinematic_step(state, action, dt, L):
    k1 = _bicycle_deriv(state, action, L)
    k2 = _bicycle_deriv(state + 0.5*dt*k1, action, L)
    k3 = _bicycle_deriv(state + 0.5*dt*k2, action, L)
    k4 = _bicycle_deriv(state +    dt*k3,  action, L)
    return state + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)


@partial(jax.jit, static_argnames=["params"])
def bias_nominal_controls(state, U_nom, path, params):
    """
    Nudge the sampling center toward a pure-pursuit steering guess.

    MPPI still chooses the final action from sampled costs; this only gives the
    randomization a better mean than "whatever won last cycle."
    """
    pos = state[:2]
    d = jnp.linalg.norm(path[:, :2] - pos[None, :], axis=1)
    nn = jnp.argmin(d)

    lookahead = params.path_bias_lookahead + params.path_bias_speed_gain * jnp.maximum(state[3], 0.0)
    idx = jnp.arange(path.shape[0])
    candidates = (idx >= nn) & (d >= lookahead)
    fallback = jnp.minimum(nn + 5, path.shape[0] - 1)
    target_idx = jnp.where(jnp.any(candidates), jnp.argmax(candidates), fallback)
    target = path[target_idx, :2]

    dx = target[0] - state[0]
    dy = target[1] - state[1]
    alpha = jnp.arctan2(
        jnp.sin(jnp.arctan2(dy, dx) - state[2]),
        jnp.cos(jnp.arctan2(dy, dx) - state[2]),
    )
    pp_delta = jnp.arctan2(
        2.0 * params.wheelbase * jnp.sin(alpha),
        jnp.maximum(lookahead, 1e-3),
    )
    pp_delta = jnp.clip(pp_delta, -params.delta_max, params.delta_max)

    w = jnp.clip(params.path_bias_weight, 0.0, 1.0)
    U_biased = U_nom.at[:, 0].set((1.0 - w) * U_nom[:, 0] + w * pp_delta)
    return U_biased


# ─────────────────────────────────────────────────────────────────────────────
# Rollout  (unchanged)
# ─────────────────────────────────────────────────────────────────────────────

@partial(jax.jit, static_argnames=["params"])
def rollout_trajectories(state0, U_nom, eps, params):
    U_pert = jnp.clip(
        U_nom[None] + eps,
        jnp.array([-params.delta_max, params.accel_min]),
        jnp.array([ params.delta_max, params.accel_max]),
    )

    def single_rollout(u_seq):
        def step(s, u):
            s_next = kinematic_step(s, u, params.dt, params.wheelbase)
            return s_next, s_next
        _, states = jax.lax.scan(step, state0, u_seq)
        return states

    traj_steps = jax.vmap(single_rollout)(U_pert)
    init  = jnp.broadcast_to(state0, (U_pert.shape[0], 1, 4))
    trajs = jnp.concatenate([init, traj_steps], axis=1)
    return trajs, U_pert


# ─────────────────────────────────────────────────────────────────────────────
# Cost
# ─────────────────────────────────────────────────────────────────────────────

@partial(jax.jit, static_argnames=["params"])
def batch_trajectory_cost(
    trajs:      jnp.ndarray,   # (K, T+1, 4)
    U_pert:     jnp.ndarray,   # (K, T, 2)
    path:       jnp.ndarray,   # (N, 3)  [x, y, yaw]
    speeds:     jnp.ndarray,   # (N,)
    occ:        jnp.ndarray,   # (H, W)  lidar occupancy
    dist_field: jnp.ndarray,   # (H, W)  map distance field [m] (or lidar-only)
    og_meta:    jnp.ndarray,   # (3,)    [ox, oy, resolution]
    params:     MPPIParams,
) -> jnp.ndarray:               # (K,)
    K, Tp1, _ = trajs.shape
    T = Tp1 - 1

    states = trajs[:, 1:, :]
    xs   = states[..., 0]   # (K, T)
    ys   = states[..., 1]
    yaws = states[..., 2]
    vs   = states[..., 3]

    # ── Nearest waypoint ─────────────────────────────────────────────────────
    pos  = jnp.stack([xs, ys], axis=-1)
    diff = pos[:, :, None, :] - path[None, None, :, :2]
    d2   = jnp.sum(diff**2, axis=-1)
    nn   = jnp.argmin(d2, axis=-1)

    ref_yaw = path[nn, 2]
    ref_spd = speeds[nn]
    d_nn    = jnp.sqrt(jnp.min(d2, axis=-1))

    # ── Track cost ────────────────────────────────────────────────────────────
    track_cost = params.w_track * d_nn

    # ── Heading cost with discount schedule ───────────────────────────────────
    # discount[t] = γ^(T-t), t=0..T-1
    # t=T-1 (last step) → γ^0 = 1.0  (full weight)
    # t=0   (first step) → γ^(T-1)   (heavily discounted)
    # This means yaw matching is enforced at the END of the horizon where
    # the planner has had time to act, not at the start where it can't.
    t_idx    = jnp.arange(T, dtype=jnp.float32)           # 0..T-1
    discount = params.heading_discount ** (T - 1 - t_idx)  # (T,)
    yaw_err  = jnp.abs(jnp.arctan2(
        jnp.sin(yaws - ref_yaw), jnp.cos(yaws - ref_yaw)))
    heading_cost = params.w_heading * discount[None, :] * yaw_err

    # ── Speed cost ────────────────────────────────────────────────────────────
    speed_cost = params.w_speed * (vs - ref_spd)**2

    # ── Grid lookup helpers ───────────────────────────────────────────────────
    ox, oy, res = og_meta[0], og_meta[1], og_meta[2]
    H, W  = occ.shape
    pxi   = jnp.int32((xs - ox) / res)
    pyi   = jnp.int32((ys - oy) / res)
    in_b  = (pxi >= 0) & (pxi < W) & (pyi >= 0) & (pyi < H)
    pxi_c = jnp.clip(pxi, 0, W - 1)
    pyi_c = jnp.clip(pyi, 0, H - 1)

    # ── Lidar occupancy collision cost ────────────────────────────────────────
    occ_val  = jnp.where(in_b, occ[pyi_c, pxi_c], 0.0)
    obs_cost = params.w_obstacle * occ_val

    # ── Distance-field collision + repulsion cost ────────────────────────────
    # dist_field[y, x] = metres to nearest obstacle (0 inside obstacle).
    # Collision is intentionally much larger than track/heading costs so the
    # optimizer treats map walls as invalid, not merely inconvenient.
    # Cost rises quadratically as distance falls below repulsion_radius.
    # If no map is loaded, pass a large-value constant array — cost is zero.
    dist_val = jnp.where(in_b, dist_field[pyi_c, pxi_c], params.repulsion_radius)
    coll_cost = params.w_collision * (dist_val < params.collision_radius)
    margin   = jnp.maximum(0.0, params.repulsion_radius - dist_val)
    rep_cost = params.w_repulsion * margin**2

    # ── Control smoothness ────────────────────────────────────────────────────
    du = jnp.diff(U_pert[:, :, 0], axis=1)
    smooth_cost = jnp.concatenate(
        [jnp.zeros((K, 1)), params.w_smooth * du**2], axis=1)

    total = jnp.sum(
        track_cost + heading_cost + speed_cost
        + obs_cost + coll_cost + rep_cost + smooth_cost,
        axis=1,
    )
    return total


# ─────────────────────────────────────────────────────────────────────────────
# MPPI step
# ─────────────────────────────────────────────────────────────────────────────

@partial(jax.jit, static_argnames=["params"])
def mppi_step(
    state0:     jnp.ndarray,   # (4,)
    U_nom:      jnp.ndarray,   # (T, 2)
    eps:        jnp.ndarray,   # (K, T, 2)
    path:       jnp.ndarray,   # (N, 3)
    speeds:     jnp.ndarray,   # (N,)
    occ:        jnp.ndarray,   # (H, W)
    dist_field: jnp.ndarray,   # (H, W)
    og_meta:    jnp.ndarray,   # (3,)
    params:     MPPIParams,
):
    trajs, U_pert = rollout_trajectories(state0, U_nom, eps, params)
    costs = batch_trajectory_cost(
        trajs, U_pert, path, speeds, occ, dist_field, og_meta, params)

    beta  = jnp.min(costs)
    w     = jnp.exp(-(costs - beta) / params.temperature)
    w     = w / (jnp.sum(w) + 1e-10)

    delta_U = jnp.einsum("k,ktd->td", w, eps)
    U_new   = jnp.clip(
        U_nom + delta_U,
        jnp.array([-params.delta_max, params.accel_min]),
        jnp.array([ params.delta_max, params.accel_max]),
    )

    optimal_action = U_new[0]
    U_shifted      = jnp.concatenate([U_new[1:], U_new[-1:]], axis=0)
    return U_shifted, optimal_action, costs


# ─────────────────────────────────────────────────────────────────────────────
# Controller
# ─────────────────────────────────────────────────────────────────────────────

class MPPIController:
    def __init__(self, params: MPPIParams, seed: int = 42):
        self.params = params
        self.rng    = jax.random.PRNGKey(seed)
        self.U_nom  = jnp.zeros((params.horizon, 2))
        self._warmup()

    def _warmup(self):
        p  = self.params
        s  = jnp.zeros(4)
        Un = jnp.zeros((p.horizon, 2))
        e  = jnp.zeros((p.num_samples, p.horizon, 2))
        pt = jnp.zeros((10, 3))
        sp = jnp.zeros(10)
        oc = jnp.zeros((20, 20))
        df = jnp.full((20, 20), 10.0)   # large = no repulsion
        om = jnp.array([0.0, 0.0, 0.05])
        mppi_step(s, Un, e, pt, sp, oc, df, om, p)

    def reset(self):
        self.U_nom = jnp.zeros_like(self.U_nom)

    def compute(
        self,
        state:      jnp.ndarray,   # (4,)
        path:       jnp.ndarray,   # (N, 3)
        speeds:     jnp.ndarray,   # (N,)
        occ:        jnp.ndarray,   # (H, W)  lidar occupancy
        dist_field: jnp.ndarray,   # (H, W)  map+lidar distance field
        og_meta:    jnp.ndarray,   # (3,)
    ) -> tuple[float, float]:
        p = self.params
        self.U_nom = bias_nominal_controls(state, self.U_nom, path, p)

        self.rng, key = jax.random.split(self.rng)
        eps = jax.random.normal(key, (p.num_samples, p.horizon, 2))
        eps = eps * jnp.array([p.sigma_delta, p.sigma_accel])

        self.U_nom, action, _ = mppi_step(
            state, self.U_nom, eps, path, speeds, occ, dist_field, og_meta, p)

        return float(action[0]), float(action[1])
