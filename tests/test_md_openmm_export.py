"""Export an OpenMM System and reproduce its energies, forces and tail corrections."""

import mlx.core as mx
import numpy as np
import pytest

from mlxmolkit.md import Dynamics, Topology
from mlxmolkit.md import openmm_export

openmm = pytest.importorskip("openmm")


def _butane_like_system(dispersion=True):
    """Two four-atom chains (bonds, angles, a torsion, 1-4 exceptions, one
    constrained bond each) with PME and a switched Lennard-Jones cutoff."""
    system = openmm.System()
    system.setDefaultPeriodicBoxVectors(openmm.Vec3(3, 0, 0), openmm.Vec3(0, 3, 0), openmm.Vec3(0, 0, 3))
    bonds, angles, torsions = openmm.HarmonicBondForce(), openmm.HarmonicAngleForce(), openmm.PeriodicTorsionForce()
    nonbonded = openmm.NonbondedForce()
    nonbonded.setNonbondedMethod(openmm.NonbondedForce.PME)
    nonbonded.setCutoffDistance(0.9)
    nonbonded.setUseSwitchingFunction(True)
    nonbonded.setSwitchingDistance(0.8)
    nonbonded.setUseDispersionCorrection(dispersion)
    nonbonded.setPMEParameters(3.8, 20, 20, 20)
    charges = [-0.2, 0.1, 0.3, -0.2]
    sigmas = [0.34, 0.33, 0.30, 0.25]
    epsilons = [0.40, 0.35, 0.60, 0.10]
    masses = [12.0, 12.0, 16.0, 3.0]
    for chain in range(2):
        base = 4 * chain
        for k in range(4):
            system.addParticle(masses[k])
            nonbonded.addParticle(charges[k], sigmas[k], epsilons[k])
        bonds.addBond(base, base + 1, 0.153, 250000.0)
        bonds.addBond(base + 1, base + 2, 0.143, 270000.0)
        system.addConstraint(base + 2, base + 3, 0.097)
        angles.addAngle(base, base + 1, base + 2, 1.91, 400.0)
        angles.addAngle(base + 1, base + 2, base + 3, 1.89, 380.0)
        torsions.addTorsion(base, base + 1, base + 2, base + 3, 3, 0.2, 1.5)
        for i, j in ((0, 1), (1, 2), (2, 3), (0, 2), (1, 3)):
            nonbonded.addException(base + i, base + j, 0.0, 0.1, 0.0)
        nonbonded.addException(base, base + 3, 0.5 * charges[0] * charges[3], 0.29, 0.1)
    for force in (bonds, angles, torsions, nonbonded):
        system.addForce(force)
    system.addForce(openmm.CMMotionRemover())
    chain = np.array([[0.0, 0.0, 0.0], [0.153, 0.0, 0.0], [0.20, 0.135, 0.0], [0.29, 0.14, 0.03]])
    positions = np.concatenate([chain + [0.6, 0.7, 0.8], chain[:, ::-1] + [1.1, 1.0, 0.9]])
    return system, positions, np.diag([3.0, 3.0, 3.0])


def test_exported_arrays_reproduce_openmm_energy_and_forces():
    system, positions, box = _butane_like_system()
    data = openmm_export.system_arrays(system, positions, box)

    assert data["bond_idx"].shape == (4, 2) and data["angle_idx"].shape == (4, 3)
    assert data["tors_idx"].shape == (2, 4) and data["exc_idx"].shape == (12, 2)
    np.testing.assert_allclose(data["constraints"], [[2, 3, 0.097], [6, 7, 0.097]])
    np.testing.assert_array_equal(data["pme_grid"], [20, 20, 20])
    assert data["pme_alpha"] == pytest.approx(3.8)
    assert data["switch"] == pytest.approx(0.8) and data["cutoff"] == pytest.approx(0.9)

    dynamics = Dynamics(Topology.from_npz(data), data, B=1)
    x = mx.array(positions[None], dtype=mx.float32)
    lengths = mx.array(np.diag(box)[None], dtype=mx.float32)
    nbr, counts, overflow = dynamics.nlist(x, lengths)
    energy, force = dynamics.forces(x, lengths, nbr, counts)
    assert not mx.any(overflow).item()
    assert float(energy[0]) == pytest.approx(data["E_total"], abs=5e-3)
    np.testing.assert_allclose(np.asarray(force[0]), data["F_total"], atol=2e-2)
    terms = [key for key in data if key.startswith("E_") and key != "E_total"]
    assert sum(data[key] for key in terms) == pytest.approx(data["E_total"], abs=1e-6)


def test_export_without_reference_values_has_no_energies():
    system, positions, box = _butane_like_system()
    data = openmm_export.system_arrays(system, positions, box, reference=False)
    assert not [key for key in data if key.startswith(("E_", "F_"))]
    Topology.from_npz(data)


def test_dispersion_correction_matches_the_nonbonded_force():
    system, positions, box = _butane_like_system()
    without, _, _ = _butane_like_system(dispersion=False)

    def energy(sys_):
        context = openmm.Context(sys_, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference"))
        context.setPositions(positions)
        return context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(openmm.unit.kilojoule_per_mole)

    expected = energy(system) - energy(without)
    assert expected < 0
    assert openmm_export.dispersion_correction(system, box) == pytest.approx(expected, rel=1e-5)
    assert openmm_export.system_arrays(system, positions, box, reference=False)["e_disp"] == pytest.approx(expected, rel=1e-5)


def test_dispersion_correction_splits_into_groups_and_their_cross_term():
    system, _, box = _butane_like_system()
    solute = range(4)
    total = openmm_export.dispersion_correction(system, box)
    inside = openmm_export.dispersion_correction(system, box, solute)
    solvent, cross = openmm_export.alchemical_tails(system, box, 4)
    assert solvent == pytest.approx(openmm_export.dispersion_correction(system, box, range(4, 8)), rel=1e-12)
    assert inside + solvent + cross == pytest.approx(total, rel=1e-5)


def test_export_rejects_unsupported_systems():
    system, positions, box = _butane_like_system()
    system.addForce(openmm.CustomExternalForce("x"))
    with pytest.raises(ValueError, match="unsupported force"):
        openmm_export.system_arrays(system, positions, box)
    system, positions, box = _butane_like_system()
    with pytest.raises(ValueError, match="orthorhombic"):
        openmm_export.system_arrays(system, positions, box + 0.1)
