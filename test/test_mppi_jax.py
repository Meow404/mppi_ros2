"""
test/test_mppi_jax.py
pytest tests for the JAX MPPI core (no ROS required).
Run with:  pytest test/test_mppi_jax.py -v
"""

import math
import numpy as np
import pytest
import jax
import jax.numpy as jnp

# Allow running from repo root without installing
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from mppi_ros2.mppi_jax import MPPIParams, MPPIController, kinematic_step, mppi_step


# ---------------------------------------------------------------------------
# kinematic_step
# ---------------------------------------------------------------------------

def test_kinematic_step_straight():
    """Straight-line motion: yaw=0, delta=0, accel=0."""
    state  = jnp.array([0.0, 0.0, 0.0, 2.0])
    action = jnp.array([0.0, 0.0])
    s_next = kinematic_step(state, action, dt=0.1, L=0.33)
    assert math.isclose(float(s_next[0]), 0.2, abs_tol=1e-5), "x should advance"
    assert math.isclose(float(s_next[1]), 0.0, abs_tol=1e-5), "y should stay 0"
    assert math.isclose(float(s_next[2]), 0.0, abs_tol=1e-5), "yaw should stay 0"
    assert math.isclose(float(s_next[3]), 2.0, abs_tol=1e-5), "v should stay 2"


def test_kinematic_step_turning():
    """Turning right: positive delta should produce positive yaw rate."""
    state  = jnp.array([0.0, 0.0, 0.0, 1.0])
    action = jnp.array([0.2, 0.0])  # 0.2 rad steering
    s_next = kinematic_step(state, action, dt=0.1, L=0.33)
    assert float(s_next[2]) > 0.0, "yaw should increase with positive delta"


def test_kinematic_step_accel():
    """Positive acceleration increases speed."""
    state  = jnp.array([0.0, 0.0, 0.0, 1.0])
    action = jnp.array([0.0, 2.0])
    s_next = kinematic_step(state, action, dt=0.1, L=0.33)
    assert float(s_next[3]) > 1.0, "speed should increase with positive accel"


# ---------------------------------------------------------------------------
# MPPIController integration test
# ---------------------------------------------------------------------------

def _make_straight_path(length=50, ds=0.1):
    """Straight path along x-axis."""
    xs  = np.arange(0, length, ds, dtype=np.float32)
    pts = np.zeros((len(xs), 3), dtype=np.float32)
    pts[:, 0] = xs
    return pts


def test_controller_returns_finite_output():
    params = MPPIParams(num_samples=64, horizon=10)
    ctrl   = MPPIController(params, seed=0)

    state   = jnp.array([0.0, 0.0, 0.0, 1.0])
    path    = jnp.array(_make_straight_path())
    W       = int(params.horizon)          # small grid for speed
    occ     = jnp.zeros((20, 20), dtype=jnp.float32)
    og_meta = jnp.array([-0.5, -0.5, 0.05], dtype=jnp.float32)

    delta, accel = ctrl.compute(state, path, occ, og_meta)
    assert math.isfinite(delta), f"delta must be finite, got {delta}"
    assert math.isfinite(accel), f"accel must be finite, got {accel}"


def test_controller_steers_toward_path():
    """Car offset from path should produce corrective steering."""
    params = MPPIParams(
        num_samples=256, horizon=20,
        w_track=50.0, w_heading=5.0, w_progress=-1.0,
        w_obstacle=0.0, temperature=0.05,
    )
    ctrl = MPPIController(params, seed=42)

    # Car is 0.5 m above the path (y > 0); expect negative steering (steer right)
    state   = jnp.array([0.0, 0.5, 0.0, 1.0])
    path    = jnp.array(_make_straight_path())
    occ     = jnp.zeros((20, 20), dtype=jnp.float32)
    og_meta = jnp.array([-0.5, -0.5, 0.05], dtype=jnp.float32)

    delta, _ = ctrl.compute(state, path, occ, og_meta)
    # Run a few iterations to let U_nom converge
    for _ in range(5):
        delta, _ = ctrl.compute(state, path, occ, og_meta)

    assert delta < 0.0, (
        f"Car above path → expect right-turn (delta<0), got {delta:.4f}")


def test_u_nom_shifts_after_compute():
    """U_nom should shift by one step after each compute() call."""
    params = MPPIParams(num_samples=32, horizon=5)
    ctrl   = MPPIController(params, seed=0)

    state   = jnp.array([0.0, 0.0, 0.0, 1.0])
    path    = jnp.array(_make_straight_path())
    occ     = jnp.zeros((20, 20), dtype=jnp.float32)
    og_meta = jnp.array([-0.5, -0.5, 0.05], dtype=jnp.float32)

    ctrl.compute(state, path, occ, og_meta)
    U1 = np.array(ctrl.U_nom)
    ctrl.compute(state, path, occ, og_meta)
    U2 = np.array(ctrl.U_nom)

    # They will differ because both the shift and the new perturbations change U
    assert not np.allclose(U1, U2), "U_nom should update each step"


def test_mppi_step_jit_compatible():
    """mppi_step must execute without error under jax.jit."""
    params = MPPIParams(num_samples=32, horizon=5)
    key    = jax.random.PRNGKey(7)
    state  = jnp.zeros(4)
    U_nom  = jnp.zeros((5, 2))
    eps    = jax.random.normal(key, (32, 5, 2))
    path   = jnp.zeros((10, 3))
    occ    = jnp.zeros((10, 10))
    meta   = jnp.array([0.0, 0.0, 0.05])

    U_new, action, costs = mppi_step(state, U_nom, eps, path, occ, meta, params)
    assert U_new.shape   == (5, 2)
    assert action.shape  == (2,)
    assert costs.shape   == (32,)
    assert jnp.all(jnp.isfinite(action))
