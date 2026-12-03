"""Exercise periodic MD with analytic and independently enumerated cases."""

import mlx.core as mx
import numpy as np
import pytest

from mlxmolkit.md import Dynamics, Topology, run_nvt


def _dynamics(
    n=2, *, boxes=1, epsilon=0.0, masses=None, constraints=(), **kwargs,
):
    constraints = np.asarray(constraints, dtype=np.float64).reshape(-1, 3)
    exceptions = constraints[:, :2].astype(np.int32)
    data = {
        "box": np.diag([5.0, 5.0, 5.0]),
        "q": np.zeros(n),
        "sigma": np.full(n, 0.4),
        "eps": np.full(n, epsilon),
        "masses": np.ones(n) if masses is None else np.asarray(masses),
        "constraints": constraints,
        "bond_idx": np.empty((0, 2), dtype=np.int32),
        "bond_r0": np.empty(0),
        "bond_k": np.empty(0),
        "angle_idx": np.empty((0, 3), dtype=np.int32),
        "angle_t0": np.empty(0),
        "angle_k": np.empty(0),
        "tors_idx": np.empty((0, 4), dtype=np.int32),
        "tors_n": np.empty(0),
        "tors_phase": np.empty(0),
        "tors_k": np.empty(0),
        "exc_idx": exceptions,
        "exc_qq": np.zeros(len(exceptions)),
        "exc_sigma": np.zeros(len(exceptions)),
        "exc_eps": np.zeros(len(exceptions)),
        "cutoff": 1.0,
        "switch": 0.9,
        "pme_alpha": 3.0,
        "pme_grid": [8, 8, 8],
        "e_disp": 0.0,
    }
    return Dynamics(Topology.from_npz(data), data, boxes, **kwargs)


def test_ballistic_batched_trajectory_records_initial_and_last_step():
    dyn = _dynamics(boxes=2, dt_ps=0.01, friction=0, temperature=0, nlist_every=2)
    x = np.array([[[0.2, 0.3, 0.4], [1.6, 0.4, 0.5]],
                  [[0.3, 0.2, 0.1], [1.7, 0.3, 0.2]]], dtype=np.float32)
    v = np.array([[[0.01, 0.02, 0.03], [0.02, 0.0, 0.01]],
                  [[0.05, 0.02, 0.01], [0.01, 0.03, 0.04]]], dtype=np.float32)
    trajectory = run_nvt(dyn, x, v, [[5, 5, 5], [5, 5, 6]], steps=5, sample_every=3)
    assert trajectory.steps == (0, 3, 5)
    assert trajectory.neighbor_list_rebuilds == 3
    assert isinstance(trajectory.positions, mx.array)
    np.testing.assert_allclose(trajectory.positions, x + np.array([0, 0.03, 0.05])[:, None, None, None] * v, atol=6e-7)
    np.testing.assert_array_equal(trajectory.potential_energies, np.zeros((3, 2)))
    np.testing.assert_array_equal(trajectory.final_state.forces, np.zeros_like(x))
    np.testing.assert_array_equal(trajectory.final_state.velocities, v)
    np.testing.assert_array_equal(trajectory.final_state.positions, trajectory.positions[-1])


def test_neighbor_rebuild_precedes_force_after_crossing_cutoff():
    dyn = _dynamics(epsilon=0.5, dt_ps=0.01, friction=0, temperature=0, nlist_every=100)
    trajectory = run_nvt(
        dyn, [[[0.2, 0, 0], [1.6, 0, 0]]], [[[0, 0, 0], [-60.0, 0, 0]]], [5, 5, 5], steps=1,
    )
    assert trajectory.neighbor_list_rebuilds == 2
    ratio6 = (0.4 / 0.8) ** 6
    energy = 4 * 0.5 * (ratio6**2 - ratio6)
    force = 4 * 0.5 * (-12 * ratio6**2 + 6 * ratio6) / 0.8
    np.testing.assert_allclose(trajectory.potential_energies, [[0], [energy]], atol=1e-7)
    np.testing.assert_allclose(trajectory.final_state.forces, [[[force, 0, 0], [-force, 0, 0]]], atol=5e-7)


def test_split_trajectory_keeps_seeded_thermostat_state():
    params = dict(dt_ps=0.003, friction=1.4, temperature=285, seed=73)
    unsplit = _dynamics(**params)
    split = _dynamics(**params)
    x = [[[0.2, 0.3, 0.4], [1.6, 0.4, 0.5]]]
    v = [[[0.02, 0.01, 0.04], [0.01, 0.0, 0.03]]]
    box = [5, 5, 5]
    expected = run_nvt(unsplit, x, v, box, steps=8)
    first = run_nvt(split, x, v, box, steps=3)
    second = run_nvt(split, first.final_state.positions, first.final_state.velocities, box, steps=5)
    np.testing.assert_array_equal(expected.positions, mx.concatenate([first.positions, second.positions[1:]]))
    np.testing.assert_array_equal(expected.final_state.velocities, second.final_state.velocities)
    np.testing.assert_array_equal(unsplit.key, split.key)


def test_nlist_overflow_restores_random_stream_after_advance():
    dyn = _dynamics(n=3, dt_ps=0.01, friction=0, temperature=0, nlist_every=100, maxnb=1)
    key = np.array(dyn.key)
    with pytest.raises(ValueError, match="neighbor list overflow with maxnb=1"):
        run_nvt(dyn, [[[0.2, 0, 0], [1.7, 0, 0], [3.2, 0, 0]]],
                [[[100, 0, 0], [0, 0, 0], [-100, 0, 0]]], [5, 5, 5], steps=1)
    np.testing.assert_array_equal(dyn.key, key)


def test_trajectory_keeps_bond_constraint_and_transverse_velocity():
    dyn = _dynamics(masses=[12, 1], constraints=[(0, 1, 0.15)], dt_ps=0.003, seed=71)
    trajectory = run_nvt(
        dyn, [[[0.1, 0, 0], [0.25, 0, 0]]], [[[0, 0.1, 0], [0, -0.1, 0]]], [5, 5, 5], steps=5,
    )
    x = np.asarray(trajectory.positions)
    np.testing.assert_allclose(np.linalg.norm(x[:, :, 1] - x[:, :, 0], axis=-1), 0.15, atol=2e-7)
    v = np.asarray(trajectory.final_state.velocities)
    direction = x[-1, :, 1] - x[-1, :, 0]
    np.testing.assert_allclose(np.sum(direction * (v[:, 1] - v[:, 0]), axis=-1), 0, atol=2e-8)


def test_trajectory_validates_zero_step_forces():
    dyn = _dynamics(epsilon=0.5)
    x = [[[0.2, 0, 0], [1.6, 0, 0]]]
    v = np.zeros((1, 2, 3))
    result = run_nvt(dyn, x, v, [5, 5, 5], steps=0)
    assert result.steps == (0,)
    np.testing.assert_allclose(result.positions, np.array([x]))
    with pytest.raises(ValueError, match="nonfinite potential energies or final forces"):
        run_nvt(dyn, np.zeros((1, 2, 3)), v, [5, 5, 5], steps=0)


def test_dynamics_rejects_shared_constraint_atoms():
    with pytest.raises(ValueError, match="disjoint X-H constraint clusters"):
        _dynamics(n=3, masses=[12, 1, 12], constraints=[(0, 1, 0.15), (2, 1, 0.15)])
