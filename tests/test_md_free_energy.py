"""Free-energy estimation and replica exchange on cases with known answers."""

import mlx.core as mx
import numpy as np
import pytest

from mlxmolkit.md import Topology
from mlxmolkit.md.alchemy import Alchemy, AlchemicalDynamics
from mlxmolkit.md.free_energy import decoupling_ladder, exchange_neighbours, mbar, run_hrex


def test_ladder_removes_charges_before_sterics():
    lam_s, lam_e = decoupling_ladder([1.0, 0.5, 0.0], [1.0, 0.6, 0.2, 0.0])
    np.testing.assert_array_equal(lam_e, [1.0, 0.5, 0.0, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(lam_s, [1.0, 1.0, 1.0, 0.6, 0.2, 0.0])


@pytest.mark.parametrize("bad", [[1.0, 0.0, 0.5], [0.9, 0.0], [1.0, 0.1], [1.0]])
def test_ladder_rejects_schedules_that_do_not_decrease_from_one_to_zero(bad):
    with pytest.raises(ValueError):
        decoupling_ladder(bad, [1.0, 0.0])


def _harmonic_samples(springs, n, seed):
    """Samples of exp(-k x^2 / 2) for each spring constant, and their reduced
    energies at every state. The exact free energy is ln(k) / 2 + const."""
    rng = np.random.default_rng(seed)
    x = np.concatenate([rng.normal(0.0, 1.0 / np.sqrt(k), n_k) for k, n_k in zip(springs, n)])
    return 0.5 * np.asarray(springs)[:, None] * x[None, :] ** 2


def test_mbar_recovers_harmonic_free_energies():
    springs = np.array([1.0, 2.0, 4.0, 9.0])
    n = np.full(4, 20000)
    f = mbar(_harmonic_samples(springs, n, 11), n)
    np.testing.assert_allclose(f, 0.5 * np.log(springs / springs[0]), atol=0.02)


def test_mbar_estimates_a_state_that_was_never_sampled():
    springs = np.array([1.0, 2.0, 4.0])
    n = np.array([30000, 0, 30000])
    f = mbar(_harmonic_samples(springs, n, 12), n)
    np.testing.assert_allclose(f, 0.5 * np.log(springs), atol=0.02)


def test_mbar_checks_sample_counts():
    with pytest.raises(ValueError):
        mbar(np.zeros((2, 5)), np.array([2, 2]))


def test_favourable_swaps_are_always_accepted_and_respect_parity():
    # Two replicate groups of three states. Each box is far lower in energy at
    # its right-hand neighbour's state, so every attempted swap is downhill.
    u = np.array([[5.0, 0.0, 9.0], [0.0, 5.0, 0.0], [9.0, 0.0, 5.0]] * 2)
    state_of = np.array([0, 1, 2, 0, 1, 2])
    even, accepted, attempted = exchange_neighbours(u, state_of, 3, 0, np.random.default_rng(0))
    assert (accepted, attempted) == (2, 2)
    np.testing.assert_array_equal(even, [1, 0, 2, 1, 0, 2])
    odd, accepted, attempted = exchange_neighbours(u, state_of, 3, 1, np.random.default_rng(0))
    assert (accepted, attempted) == (2, 2)
    np.testing.assert_array_equal(odd, [0, 2, 1, 0, 2, 1])
    np.testing.assert_array_equal(state_of, [0, 1, 2, 0, 1, 2])


def test_swap_acceptance_follows_the_metropolis_ratio():
    delta = 1.2
    u = np.array([[0.0, delta], [0.0, 0.0]])
    rng = np.random.default_rng(3)
    trials = 20000
    accepted = sum(exchange_neighbours(u, np.array([0, 1]), 2, 0, rng)[1] for _ in range(trials))
    assert accepted / trials == pytest.approx(np.exp(-delta), abs=0.01)


def test_exchange_requires_every_state_in_each_group():
    with pytest.raises(ValueError):
        exchange_neighbours(np.zeros((2, 2)), np.array([0, 0]), 2, 0, np.random.default_rng(0))


def _solvated_atom(epsilon, replicates, lam_s, lam_e):
    """One Lennard-Jones solute atom among seven solvent atoms on a lattice."""
    n, side = 8, 3.0
    data = {
        "box": np.diag([side] * 3),
        "q": np.zeros(n),
        "sigma": np.full(n, 0.3),
        "eps": np.full(n, epsilon),
        "masses": np.full(n, 16.0),
        "constraints": np.empty((0, 3)),
        "bond_idx": np.empty((0, 2), dtype=np.int32), "bond_r0": np.empty(0), "bond_k": np.empty(0),
        "angle_idx": np.empty((0, 3), dtype=np.int32), "angle_t0": np.empty(0), "angle_k": np.empty(0),
        "tors_idx": np.empty((0, 4), dtype=np.int32), "tors_n": np.empty(0), "tors_phase": np.empty(0), "tors_k": np.empty(0),
        "exc_idx": np.empty((0, 2), dtype=np.int32), "exc_qq": np.empty(0), "exc_sigma": np.empty(0), "exc_eps": np.empty(0),
        "cutoff": 1.0, "switch": 0.9, "pme_alpha": 3.0, "pme_grid": [8, 8, 8], "e_disp": 0.0,
    }
    topology = Topology.from_npz(data)
    alchemy = Alchemy(topology, 1, 0.0, 0.0, np.array([side] * 3))
    states = np.tile(np.arange(len(lam_s)), replicates)
    dynamics = AlchemicalDynamics(topology, data, alchemy, lam_s, lam_e, states, dt_ps=0.002, nlist_every=5, seed=1)
    positions = (np.stack(np.meshgrid(*[np.arange(2)] * 3, indexing="ij"), -1).reshape(-1, 3) + 0.5) * 0.5
    return dynamics, positions, np.array([side] * 3)


def test_hrex_returns_zero_free_energy_without_interactions():
    lam_s, lam_e = decoupling_ladder([1.0, 0.0], [1.0, 0.5, 0.0])
    dynamics, positions, box = _solvated_atom(0.0, 2, lam_s, lam_e)
    result = run_hrex(dynamics, positions, box, iterations=4, equilibration_iterations=1, steps_per_iteration=10, seed=5)
    assert result.reduced_energies.shape == (4, 8, 4)
    assert result.states.shape == result.volumes.shape == (4, 8)
    np.testing.assert_allclose(result.free_energies, np.zeros((2, 4)), atol=1e-9)
    np.testing.assert_allclose(result.decoupling_free_energy, [0.0, 0.0], atol=1e-9)
    assert result.swap_acceptance == 1.0
    np.testing.assert_allclose(result.volumes, 27.0, rtol=1e-6)


def test_hrex_keeps_one_box_per_state_in_every_replicate():
    lam_s, lam_e = decoupling_ladder([1.0, 0.0], [1.0, 0.5, 0.0])
    dynamics, positions, box = _solvated_atom(0.6, 2, lam_s, lam_e)
    result = run_hrex(dynamics, positions, box, iterations=6, steps_per_iteration=10, seed=6)
    assert np.all(np.isfinite(result.reduced_energies))
    for group in (slice(0, 4), slice(4, 8)):
        np.testing.assert_array_equal(np.sort(result.states[:, group], axis=1), np.tile(np.arange(4), (6, 1)))
        np.testing.assert_array_equal(np.sort(dynamics.state_of[group]), np.arange(4))
    np.testing.assert_array_equal(result.free_energies[:, 0], [0.0, 0.0])
    assert 0.0 <= result.swap_acceptance <= 1.0


def test_all_state_energies_match_each_state_evaluated_alone():
    lam_s, lam_e = decoupling_ladder([1.0, 0.0], [1.0, 0.5, 0.0])
    dynamics, positions, box = _solvated_atom(0.6, 2, lam_s, lam_e)
    n_boxes, n_states = dynamics.B, len(lam_s)
    rng = np.random.default_rng(2)
    x = mx.array(positions[None] + rng.uniform(-0.03, 0.03, (n_boxes, *positions.shape)), dtype=mx.float32)
    lengths = mx.array(np.tile(box, (n_boxes, 1)), dtype=mx.float32)
    neighbours, counts, _ = dynamics.nlist(x, lengths)
    kt = 2.5
    u = np.asarray(dynamics.reduced_energies_all_states(x, lengths, neighbours, counts, kt))
    assert u.shape == (n_boxes, n_states)
    for k in range(n_states):
        dynamics.set_states(np.full(n_boxes, k))
        energy, _ = dynamics.forces(x, lengths, neighbours, counts)
        np.testing.assert_allclose(u[:, k], np.asarray(energy) / kt, rtol=1e-6, atol=1e-6)
    # Decoupling a solute that attracts its neighbours changes the energy from state to state.
    assert np.abs(u[:, 0] - u[:, -1]).max() > 1e-3


def test_hrex_requires_whole_replicates():
    lam_s, lam_e = decoupling_ladder([1.0, 0.0], [1.0, 0.5, 0.0])
    dynamics, positions, box = _solvated_atom(0.0, 2, lam_s, lam_e)
    dynamics.B = 7
    with pytest.raises(ValueError):
        run_hrex(dynamics, positions, box, iterations=1)
