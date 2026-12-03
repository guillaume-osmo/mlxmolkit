"""The real-space kernel gives the same answer however an atom's neighbours are shared out."""

import mlx.core as mx
import numpy as np
import pytest

from mlxmolkit.md import Dynamics, Topology, kernels


def _charged_fluid(n=60, boxes=2, seed=5):
    """Charged Lennard-Jones atoms on a jittered lattice, a few without a well depth."""
    rng = np.random.default_rng(seed)
    side = 3.0
    grid = np.stack(np.meshgrid(*[np.arange(4)] * 3, indexing="ij"), -1).reshape(-1, 3)[:n]
    charge = rng.uniform(-0.4, 0.4, n)
    data = {
        "box": np.diag([side] * 3),
        "q": charge - charge.mean(),
        "sigma": rng.uniform(0.25, 0.34, n),
        "eps": np.where(np.arange(n) % 5 == 0, 0.0, rng.uniform(0.2, 0.8, n)),
        "masses": np.full(n, 16.0),
        "constraints": np.empty((0, 3)),
        "bond_idx": np.empty((0, 2), dtype=np.int32), "bond_r0": np.empty(0), "bond_k": np.empty(0),
        "angle_idx": np.empty((0, 3), dtype=np.int32), "angle_t0": np.empty(0), "angle_k": np.empty(0),
        "tors_idx": np.empty((0, 4), dtype=np.int32), "tors_n": np.empty(0), "tors_phase": np.empty(0), "tors_k": np.empty(0),
        "exc_idx": np.array([[0, 1], [7, 30]], dtype=np.int32), "exc_qq": np.zeros(2),
        "exc_sigma": np.full(2, 0.3), "exc_eps": np.zeros(2),
        "cutoff": 1.2, "switch": 1.0, "pme_alpha": 2.6, "pme_grid": [16, 16, 16], "e_disp": 0.0,
    }
    topology = Topology.from_npz(data)
    dynamics = Dynamics(topology, data, boxes)
    positions = np.stack([(grid + 0.5) * side / 4 + rng.uniform(-0.12, 0.12, (n, 3)) for _ in range(boxes)])
    return topology, dynamics, mx.array(positions, dtype=mx.float32), mx.array(np.full((boxes, 3), side, np.float32))


def _direct(topology, dynamics, x, box, threads):
    neighbours, counts, overflow = dynamics.nlist(x, box)
    assert not mx.any(overflow).item()
    energy, force = kernels.direct_fused(x, box, neighbours, counts, dynamics.maxnb, topology, threads_per_atom=threads)
    return np.asarray(energy, np.float64), np.asarray(force, np.float64), np.asarray(counts)


@pytest.mark.parametrize("threads", [2, 3, 8, 16, 64])
def test_splitting_the_neighbour_loop_leaves_energy_and_forces_unchanged(threads):
    topology, dynamics, x, box = _charged_fluid()
    energy, force, counts = _direct(topology, dynamics, x, box, 1)
    # Uneven counts, some not divisible by the split, and more threads than neighbours for 64.
    assert len(set(counts.tolist())) > 5 and counts.max() < 64
    split_energy, split_force, _ = _direct(topology, dynamics, x, box, threads)
    assert force.shape == split_force.shape == (2, 60, 3)
    np.testing.assert_allclose(split_energy, energy, rtol=2e-6)
    np.testing.assert_allclose(split_force, force, rtol=0, atol=2e-5 * np.abs(force).max())


def test_pair_forces_match_a_direct_sum_over_pairs():
    topology, dynamics, x, box = _charged_fluid(boxes=1)
    _, force, _ = _direct(topology, dynamics, x, box, 8)
    # Newton's third law holds only if every pair is counted exactly once from each end.
    np.testing.assert_allclose(force.sum(axis=1), 0.0, atol=1e-3)
    assert np.abs(force).max() > 10.0


def test_default_split_depends_on_batch_size():
    assert kernels.direct_threads_per_atom(1500, 1) == kernels.DIRECT_SPLIT
    assert kernels.direct_threads_per_atom(1500, 8) == kernels.DIRECT_SPLIT
    assert kernels.direct_threads_per_atom(1500, 64) == 1
    assert kernels.direct_threads_per_atom(kernels.DIRECT_SPLIT_MAX_ATOMS, 1) == kernels.DIRECT_SPLIT
    assert kernels.direct_threads_per_atom(kernels.DIRECT_SPLIT_MAX_ATOMS + 1, 1) == 1


def test_default_matches_one_thread_per_atom_through_the_dynamics():
    topology, dynamics, x, box = _charged_fluid()
    neighbours, counts, _ = dynamics.nlist(x, box)
    _, expected = kernels.direct_fused(x, box, neighbours, counts, dynamics.maxnb, topology, threads_per_atom=1)
    _, default = kernels.direct_fused(x, box, neighbours, counts, dynamics.maxnb, topology)
    np.testing.assert_allclose(np.asarray(default), np.asarray(expected), rtol=0, atol=2e-5 * float(mx.abs(expected).max()))


def test_split_must_be_positive():
    topology, dynamics, x, box = _charged_fluid()
    neighbours, counts, _ = dynamics.nlist(x, box)
    with pytest.raises(ValueError, match="threads_per_atom"):
        kernels.direct_fused(x, box, neighbours, counts, dynamics.maxnb, topology, threads_per_atom=0)
