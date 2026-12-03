"""Constant-pressure sampling checked against the ideal-gas volume distribution."""

import numpy as np
import pytest

from mlxmolkit.md import Dynamics, Topology
from mlxmolkit.md.barostat import BAR_TO_KJ_MOL_NM3, KB, MonteCarloBarostat
from mlxmolkit.md.npt import density_kg_m3, run_npt


def _ideal_gas(n, boxes, **kwargs):
    data = {
        "box": np.diag([5.0, 5.0, 5.0]),
        "q": np.zeros(n),
        "sigma": np.full(n, 0.3),
        "eps": np.zeros(n),
        "masses": np.full(n, 20.0),
        "constraints": np.empty((0, 3)),
        "bond_idx": np.empty((0, 2), dtype=np.int32), "bond_r0": np.empty(0), "bond_k": np.empty(0),
        "angle_idx": np.empty((0, 3), dtype=np.int32), "angle_t0": np.empty(0), "angle_k": np.empty(0),
        "tors_idx": np.empty((0, 4), dtype=np.int32), "tors_n": np.empty(0), "tors_phase": np.empty(0), "tors_k": np.empty(0),
        "exc_idx": np.empty((0, 2), dtype=np.int32), "exc_qq": np.empty(0), "exc_sigma": np.empty(0), "exc_eps": np.empty(0),
        "cutoff": 1.0, "switch": 0.9, "pme_alpha": 3.0, "pme_grid": [8, 8, 8], "e_disp": 0.0,
    }
    return data, Dynamics(Topology.from_npz(data), data, boxes, **kwargs)


def test_density_of_liquid_water_box():
    # 1000 water molecules (18.015 g/mol) in 29.915 nm^3 is 1000 kg/m^3.
    assert density_kg_m3(np.full(1000, 18.015), 29.915) == pytest.approx(1000.0, rel=1e-4)
    np.testing.assert_allclose(density_kg_m3([18.015], [[0.029915, 0.05983]]), [[1000.0, 500.0]], rtol=1e-4)


def test_ideal_gas_volume_matches_the_isobaric_ensemble():
    # With no interactions the barostat samples p(V) ~ V^N exp(-P V / kT),
    # whose mean is (N + 1) kT / P and variance (N + 1) (kT / P)^2. Fifty
    # molecules keep the fluctuations small against the volume, where the
    # barostat's adaptive step size leaves the distribution unbiased.
    n, boxes, temperature = 50, 64, 298.0
    kt = KB * temperature
    target = 125.0
    pressure_bar = (n + 1) * kt / target / BAR_TO_KJ_MOL_NM3
    data, dynamics = _ideal_gas(n, boxes, dt_ps=0.002, temperature=temperature, nlist_every=5, seed=2)
    barostat = MonteCarloBarostat(dynamics, data, pressure_bar=pressure_bar, frequency=1, seed=3)
    assert barostat.n_mol == n
    rng = np.random.default_rng(4)
    x = rng.uniform(0.0, 5.0, (boxes, n, 3))
    v = rng.normal(0.0, np.sqrt(kt / 20.0), (boxes, n, 3))

    warm = run_npt(dynamics, barostat, x, v, [5.0, 5.0, 5.0], steps=500, sample_every=500)
    run = run_npt(dynamics, barostat, warm.positions, warm.velocities, warm.box, steps=1500, sample_every=5)

    assert run.steps[0] == 5 and run.steps[-1] == 1500
    assert run.volumes.shape == run.potential_energies.shape == run.temperatures.shape == (300, boxes)
    np.testing.assert_array_equal(run.potential_energies, 0.0)
    assert run.volumes.mean() == pytest.approx(target, rel=0.03)
    assert run.volumes.std() == pytest.approx(np.sqrt(n + 1) * kt / (pressure_bar * BAR_TO_KJ_MOL_NM3), rel=0.1)
    assert np.all((run.move_acceptance > 0.2) & (run.move_acceptance < 0.9))
    # Box edges stay cubic under isotropic scaling.
    np.testing.assert_allclose(run.box_lengths[..., 0], run.box_lengths[..., 2], rtol=1e-5)


def test_run_npt_validates_inputs():
    data, dynamics = _ideal_gas(2, 1)
    barostat = MonteCarloBarostat(dynamics, data)
    x = np.zeros((1, 2, 3))
    with pytest.raises(ValueError):
        run_npt(dynamics, barostat, x, x, [5.0, 5.0, 5.0], steps=0)
    with pytest.raises(ValueError):
        run_npt(dynamics, barostat, x[0], x, [5.0, 5.0, 5.0], steps=1)
    with pytest.raises(ValueError):
        run_npt(dynamics, barostat, x, x, [5.0, 5.0], steps=1)
