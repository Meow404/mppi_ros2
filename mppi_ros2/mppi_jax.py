"""
mppi_jax.py — JAX MPPI core for F1TENTH.

State:  [x, y, yaw, v]
Action: [steering_angle, accel]

Improvements over previous version (in order of safety / likelihood to succeed)
────────────────────────────────────────────────────────────────────────────────
1. Noise taper over horizon        σ(t) = σ₀ · max(floor, 1 − α·t/T)
   Late-horizon samples explore less, preventing wild end-of-horizon trajectories.

2. Absolute steering penalty       cost += w_steer · δ²
   Complements Δδ smoothness — biases toward gentle arcs at all steps.

3. Exponential hazard cost         cost += w_obs · exp(−margin / (0.3·band))
   Steeper gradient near walls than quadratic, stronger avoidance signal.

4. Collision early-exit mask       crashed samples get large_cost, rest zeroed
   Stops wasted weight on doomed rollouts (JAX-safe: no break, uses carry mask).

5. First-step plan smoothing       U_nom[0] ← α·u_opt[0] + (1-α)·U_nom_prev[0]
   Feeds back into next iteration's sampling distribution, more principled than EMA.

Pre-existing features kept unchanged
─────────────────────────────────────
- Map distance field (static PGM map + lidar blend)
- Heading discount γ^(T-t)
- Pure-pursuit / FTG nominal bias (bias_nominal_controls)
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

    # Noise σ (base, before taper)
    sigma_delta:       float = 0.10
    sigma_accel:       float = 0.8

    # ── NEW: Noise taper ──────────────────────────────────────────────────────
    # σ(t) = σ₀ · max(taper_floor, 1 − taper_alpha · t / (T-1))
    # t=0 → full noise, t=T-1 → taper_floor × noise
    # Set taper_alpha=0.0 to disable (old behaviour)
    taper_alpha:       float = 0.5
    taper_floor:       float = 0.3

    # Nominal sequence bias (pure-pursuit or FTG)
    path_bias_weight:       float = 0.30
    path_bias_lookahead:    float = 1.0
    path_bias_speed_gain:   float = 0.15

    # Temperature
    temperature:       float = 300.0

    # ── NEW: First-step plan smoothing ────────────────────────────────────────
    # U_nom[0] ← output_smoothing·u_opt[0] + (1-output_smoothing)·U_nom_prev[0]
    # 1.0 = no smoothing (old behaviour), 0.7 = blend 70% new / 30% previous
    output_smoothing:  float = 0.8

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
    w_smooth:          float = 0.5    # Δδ between consecutive steps
    # ── NEW: absolute steering penalty ───────────────────────────────────────
    w_steer:           float = 0.05   # δ² — biases toward gentle arcs
    w_obstacle:        float = 100.0  # lidar occupancy binary hit
    w_collision:       float = 1500.0 # hard distance-field collision
    collision_radius:  float = 0.05   # [m] — treat as crashed below this
    # ── NEW: exponential hazard replaces quadratic repulsion ─────────────────
    w_repulsion:       float = 80.0
    repulsion_radius:  float = 0.9    # [m] hazard active within this
    # ── NEW: large cost for crashed samples ───────────────────────────────────
    large_cost:        float = 1.0e6

    # Heading discount
    heading_discount:  float = 0.97


# ─────────────────────────────────────────────────────────────────────────────
# Dynamics (RK4 kinematic bicycle — unchanged)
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


# ─────────────────────────────────────────────────────────────────────────────
# Nominal bias (pure-pursuit — unchanged)
# ─────────────────────────────────────────────────────────────────────────────

@partial(jax.jit, static_argnames=["params"])
def bias_nominal_controls(state, U_nom, path, params):
    """
    Nudge the sampling mean toward a pure-pursuit steering guess.
    Called by compute() before sampling — gives MPPI a better starting point.
    FTG bias (when enabled) is applied in the node before calling compute().
    """
    pos = state[:2]
    d   = jnp.linalg.norm(path[:, :2] - pos[None, :], axis=1)
    nn  = jnp.argmin(d)

    lookahead   = params.path_bias_lookahead + params.path_bias_speed_gain * jnp.maximum(state[3], 0.0)
    idx         = jnp.arange(path.shape[0])
    candidates  = (idx >= nn) & (d >= lookahead)
    fallback    = jnp.minimum(nn + 5, path.shape[0] - 1)
    target_idx  = jnp.where(jnp.any(candidates), jnp.argmax(candidates), fallback)
    target      = path[target_idx, :2]

    dx    = target[0] - state[0]
    dy    = target[1] - state[1]
    alpha = jnp.arctan2(
        jnp.sin(jnp.arctan2(dy, dx) - state[2]),
        jnp.cos(jnp.arctan2(dy, dx) - state[2]),
    )
    pp_delta = jnp.arctan2(
        2.0 * params.wheelbase * jnp.sin(alpha),
        jnp.maximum(lookahead, 1e-3),
    )
    pp_delta = jnp.clip(pp_delta, -params.delta_max, params.delta_max)

    w        = jnp.clip(params.path_bias_weight, 0.0, 1.0)
    U_biased = U_nom.at[:, 0].set((1.0 - w) * U_nom[:, 0] + w * pp_delta)
    return U_biased


# ─────────────────────────────────────────────────────────────────────────────
# Rollout — with noise taper and crash early-exit mask
# ─────────────────────────────────────────────────────────────────────────────

@partial(jax.jit, static_argnames=["params"])
def rollout_trajectories(state0, U_nom, eps, params):
    """
    Roll out K perturbed trajectories.

    NEW: noise taper applied before clipping.
         eps[:, t, :] *= taper[t]  so late-horizon samples explore less.

    Returns trajs (K, T+1, 4), U_pert (K, T, 2).
    """
    T = eps.shape[1]

    # ── Noise taper ───────────────────────────────────────────────────────────
    t_idx   = jnp.arange(T, dtype=jnp.float32)
    taper   = jnp.maximum(
        params.taper_floor,
        1.0 - params.taper_alpha * t_idx / jnp.maximum(T - 1, 1),
    )  # (T,)
    eps_tapered = eps * taper[None, :, None]   # (K, T, 2)

    U_pert = jnp.clip(
        U_nom[None] + eps_tapered,
        jnp.array([-params.delta_max, params.accel_min]),
        jnp.array([ params.delta_max, params.accel_max]),
    )

    def single_rollout(u_seq):
        def step(s, u):
            s_next = kinematic_step(s, u, params.dt, params.wheelbase)
            return s_next, s_next
        _, states = jax.lax.scan(step, state0, u_seq)
        return states

    traj_steps = jax.vmap(single_rollout)(U_pert)             # (K, T, 4)
    init  = jnp.broadcast_to(state0, (U_pert.shape[0], 1, 4))
    trajs = jnp.concatenate([init, traj_steps], axis=1)       # (K, T+1, 4)
    return trajs, U_pert, eps_tapered


# ─────────────────────────────────────────────────────────────────────────────
# Cost — with absolute steering, exponential hazard, crash masking
# ─────────────────────────────────────────────────────────────────────────────

@partial(jax.jit, static_argnames=["params"])
def batch_trajectory_cost(
    trajs:      jnp.ndarray,   # (K, T+1, 4)
    U_pert:     jnp.ndarray,   # (K, T, 2)
    path:       jnp.ndarray,   # (N, 3)
    speeds:     jnp.ndarray,   # (N,)
    occ:        jnp.ndarray,   # (H, W)
    dist_field: jnp.ndarray,   # (H, W)
    og_meta:    jnp.ndarray,   # (3,)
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

    # ── Heading cost with discount ────────────────────────────────────────────
    t_idx    = jnp.arange(T, dtype=jnp.float32)
    discount = params.heading_discount ** (T - 1 - t_idx)
    yaw_err  = jnp.abs(jnp.arctan2(
        jnp.sin(yaws - ref_yaw), jnp.cos(yaws - ref_yaw)))
    heading_cost = params.w_heading * discount[None, :] * yaw_err

    # ── Speed cost ────────────────────────────────────────────────────────────
    speed_cost = params.w_speed * (vs - ref_spd)**2

    # ── Grid lookup ───────────────────────────────────────────────────────────
    ox, oy, res = og_meta[0], og_meta[1], og_meta[2]
    H, W  = occ.shape
    pxi   = jnp.int32((xs - ox) / res)
    pyi   = jnp.int32((ys - oy) / res)
    in_b  = (pxi >= 0) & (pxi < W) & (pyi >= 0) & (pyi < H)
    pxi_c = jnp.clip(pxi, 0, W - 1)
    pyi_c = jnp.clip(pyi, 0, H - 1)

    # ── Lidar occupancy ───────────────────────────────────────────────────────
    occ_val  = jnp.where(in_b, occ[pyi_c, pxi_c], 0.0)
    obs_cost = params.w_obstacle * occ_val

    # ── Distance field ────────────────────────────────────────────────────────
    dist_val  = jnp.where(in_b, dist_field[pyi_c, pxi_c], params.repulsion_radius + 1.0)
    coll_cost = params.w_collision * (dist_val < params.collision_radius).astype(jnp.float32)

    # ── NEW: exponential hazard ───────────────────────────────────────────────
    # Replaces the old quadratic: w_repulsion * margin²
    # exp(−margin / (0.3·band)) rises steeply as dist→0 and decays smoothly.
    band      = jnp.maximum(params.repulsion_radius - params.collision_radius, 1e-3)
    margin    = dist_val - params.collision_radius
    rep_cost  = jnp.where(
        (dist_val < params.repulsion_radius) & (dist_val >= params.collision_radius),
        params.w_repulsion * jnp.exp(-jnp.maximum(margin, 0.0) / (0.3 * band)),
        0.0,
    )

    # ── NEW: crash early-exit mask ────────────────────────────────────────────
    # A sample "crashes" if it enters a cell where dist < collision_radius.
    # Once crashed, all subsequent steps of that sample get large_cost.
    # We implement this with a cumulative OR: crashed_mask[k,t] = any(crash[k,0..t])
    crashed_step = (dist_val < params.collision_radius)  # (K, T) bool
    # cummax via scan over T: carry = has_crashed_so_far
    def crash_scan(carry, crash_t):
        carry = carry | crash_t
        return carry, carry
    init_crash = jnp.zeros(K, dtype=bool)
    _, crash_mask = jax.lax.scan(
        crash_scan, init_crash, crashed_step.T)   # scan over T, each step shape (K,)
    crash_mask = crash_mask.T                     # (K, T)
    # Crashed steps get large_cost; non-crashed steps keep their cost
    per_step_cost = (track_cost + heading_cost + speed_cost
                     + obs_cost + coll_cost + rep_cost)
    per_step_cost = jnp.where(crash_mask, params.large_cost, per_step_cost)

    # ── NEW: absolute steering penalty ───────────────────────────────────────
    # Penalise large steering angles directly (in addition to Δδ smoothness).
    steer_cost = params.w_steer * U_pert[:, :, 0]**2

    # ── Δδ smoothness ─────────────────────────────────────────────────────────
    du = jnp.diff(U_pert[:, :, 0], axis=1)
    smooth_cost = jnp.concatenate(
        [jnp.zeros((K, 1)), params.w_smooth * du**2], axis=1)

    total = jnp.sum(per_step_cost + steer_cost + smooth_cost, axis=1)
    return total


# ─────────────────────────────────────────────────────────────────────────────
# MPPI step — with first-step plan smoothing
# ─────────────────────────────────────────────────────────────────────────────

@partial(jax.jit, static_argnames=["params"])
def mppi_step(
    state0:     jnp.ndarray,   # (4,)
    U_nom:      jnp.ndarray,   # (T, 2)  U_nom_prev (before update)
    eps:        jnp.ndarray,   # (K, T, 2)
    path:       jnp.ndarray,   # (N, 3)
    speeds:     jnp.ndarray,   # (N,)
    occ:        jnp.ndarray,   # (H, W)
    dist_field: jnp.ndarray,   # (H, W)
    og_meta:    jnp.ndarray,   # (3,)
    params:     MPPIParams,
):
    trajs, U_pert, eps_tapered = rollout_trajectories(state0, U_nom, eps, params)
    costs = batch_trajectory_cost(
        trajs, U_pert, path, speeds, occ, dist_field, og_meta, params)

    beta    = jnp.min(costs)
    w       = jnp.exp(-(costs - beta) / params.temperature)
    w       = w / (jnp.sum(w) + 1e-10)

    # Weighted update uses tapered eps so the update is consistent with rollouts
    delta_U = jnp.einsum("k,ktd->td", w, eps_tapered)
    U_opt   = jnp.clip(
        U_nom + delta_U,
        jnp.array([-params.delta_max, params.accel_min]),
        jnp.array([ params.delta_max, params.accel_max]),
    )

    # ── NEW: first-step plan smoothing ────────────────────────────────────────
    # Blend the first action against the previous nominal rather than taking
    # u_opt[0] raw. This propagates back into the next iteration's sampling
    # distribution — more principled than output EMA in the node.
    # Tail (t=1..T-1) is taken directly from u_opt.
    a = params.output_smoothing
    first_smoothed = a * U_opt[0] + (1.0 - a) * U_nom[0]
    first_smoothed = jnp.clip(
        first_smoothed,
        jnp.array([-params.delta_max, params.accel_min]),
        jnp.array([ params.delta_max, params.accel_max]),
    )
    U_new = U_opt.at[0].set(first_smoothed)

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
        df = jnp.full((20, 20), 10.0)
        om = jnp.array([0.0, 0.0, 0.05])
        mppi_step(s, Un, e, pt, sp, oc, df, om, p)

    def reset(self):
        self.U_nom = jnp.zeros_like(self.U_nom)

    def compute(
        self,
        state:      jnp.ndarray,   # (4,)
        path:       jnp.ndarray,   # (N, 3)
        speeds:     jnp.ndarray,   # (N,)
        occ:        jnp.ndarray,
        dist_field: jnp.ndarray,
        og_meta:    jnp.ndarray,
        ftg_delta:  float | None = None,   # optional FTG warm-start delta
    ) -> tuple[float, float]:
        p = self.params

        # Apply nominal bias: pure-pursuit from path, then optionally blend FTG
        self.U_nom = bias_nominal_controls(state, self.U_nom, path, p)

        if ftg_delta is not None:
            # Blend FTG steering into the first few steps of U_nom.
            # Only the steering channel (index 0); accel left to PP.
            # FTG tells MPPI "there's open space this way" — samples cluster there.
            ftg_d = float(jnp.clip(ftg_delta, -p.delta_max, p.delta_max))
            w     = p.path_bias_weight   # reuse same blend weight
            blend_horizon = max(1, p.horizon // 4)   # bias first quarter of horizon
            new_col = (1.0 - w) * self.U_nom[:blend_horizon, 0] + w * ftg_d
            self.U_nom = self.U_nom.at[:blend_horizon, 0].set(
                jnp.clip(new_col, -p.delta_max, p.delta_max))

        self.rng, key = jax.random.split(self.rng)
        eps = jax.random.normal(key, (p.num_samples, p.horizon, 2))
        eps = eps * jnp.array([p.sigma_delta, p.sigma_accel])

        self.U_nom, action, _ = mppi_step(
            state, self.U_nom, eps, path, speeds, occ, dist_field, og_meta, p)

        return float(action[0]), float(action[1])
