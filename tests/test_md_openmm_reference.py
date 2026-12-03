"""Parity checks against OpenMM Reference using a small periodic system."""
import numpy as np
import pytest

from mlxmolkit.md import Dynamics, Topology, run_nvt


def _fixture():
    data = {
        "box": np.diag([3.0, 3.0, 3.0]),
        "masses": np.array([12.0, 16.0, 14.0, 12.0]),
        "constraints": np.empty((0, 3)),
        "bond_idx": np.array([[0, 1]], dtype=np.int32),
        "bond_r0": np.array([0.16]),
        "bond_k": np.array([800.0]),
        "angle_idx": np.empty((0, 3), dtype=np.int32),
        "angle_t0": np.empty(0),
        "angle_k": np.empty(0),
        "tors_idx": np.empty((0, 4), dtype=np.int32),
        "tors_n": np.empty(0),
        "tors_phase": np.empty(0),
        "tors_k": np.empty(0),
        "q": np.array([0.1, -0.1, 0.12, -0.12]),
        "sigma": np.array([0.28, 0.27, 0.30, 0.29]),
        "eps": np.array([0.3, 0.2, 0.35, 0.25]),
        "exc_idx": np.array([[0, 1]], dtype=np.int32),
        "exc_qq": np.array([0.0]),
        "exc_sigma": np.array([0.1]),
        "exc_eps": np.array([0.0]),
        "cutoff": 0.9,
        "switch": 0.7,
        "pme_alpha": 3.8,
        "pme_grid": np.array([16, 16, 16]),
        "e_disp": 0.0,
    }
    x = np.array(
        [[0.5, 0.5, 0.5], [0.675, 0.52, 0.5], [1.19, 0.68, 0.57], [1.50, 0.79, 0.65]],
    )
    second = x.copy()
    second[1, 0] -= 0.02
    second[2, 1] += 0.07
    return data, np.stack((x, second))


def _openmm_system(openmm, data):
    system = openmm.System()
    system.setDefaultPeriodicBoxVectors(*(openmm.Vec3(*row) for row in data["box"]))
    for mass in data["masses"]:
        system.addParticle(mass)
    bonds = openmm.HarmonicBondForce()
    for (i, j), r0, k in zip(data["bond_idx"], data["bond_r0"], data["bond_k"]):
        bonds.addBond(int(i), int(j), r0, k)
    system.addForce(bonds)
    nonbonded = openmm.NonbondedForce()
    nonbonded.setNonbondedMethod(openmm.NonbondedForce.PME)
    nonbonded.setCutoffDistance(data["cutoff"])
    nonbonded.setUseSwitchingFunction(True)
    nonbonded.setSwitchingDistance(data["switch"])
    nonbonded.setUseDispersionCorrection(False)
    nonbonded.setPMEParameters(data["pme_alpha"], *(int(n) for n in data["pme_grid"]))
    for charge, sigma, epsilon in zip(data["q"], data["sigma"], data["eps"]):
        nonbonded.addParticle(charge, sigma, epsilon)
    for (i, j), qq, sigma, epsilon in zip(
        data["exc_idx"], data["exc_qq"], data["exc_sigma"], data["exc_eps"],
    ):
        nonbonded.addException(int(i), int(j), qq, sigma, epsilon)
    system.addForce(nonbonded)
    return system


def test_nvt_deterministic_trajectory_matches_openmm_reference():
    openmm = pytest.importorskip("openmm")
    from openmm import unit

    data, positions = _fixture()
    step_ps = 0.001
    frames = (0, 2, 4, 5)
    velocities = np.zeros_like(positions)
    velocities[:, :, 1] = [0.02, -0.01, 0.0, -0.01]
    dynamics = Dynamics(Topology.from_npz(data), data, B=len(positions), dt_ps=step_ps, friction=0)
    trajectory = run_nvt(dynamics, positions, velocities, data["box"].diagonal(), steps=5, sample_every=2)
    np.testing.assert_array_equal(trajectory.steps, frames)

    reference = openmm.Platform.getPlatformByName("Reference")
    system = _openmm_system(openmm, data)
    total = unit.kilojoules_per_mole
    for i, (initial_x, initial_v) in enumerate(zip(positions, velocities)):
        integrator = openmm.LangevinMiddleIntegrator(298.0, 0.0, step_ps)
        context = openmm.Context(system, integrator, reference)
        context.setPositions(initial_x)
        context.setVelocities(initial_v)
        previous = 0
        for frame, step in enumerate(frames):
            if step != previous:
                integrator.step(step - previous)
            state = context.getState(getPositions=True, getForces=True, getEnergy=True)
            expected_x = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
            expected_energy = state.getPotentialEnergy().value_in_unit(total)
            np.testing.assert_allclose(np.asarray(trajectory.positions[frame, i]), expected_x, rtol=0, atol=1e-5)
            assert float(trajectory.potential_energies[frame, i].item()) == pytest.approx(expected_energy, abs=5e-3)
            previous = step
        expected_forces = state.getForces(asNumpy=True).value_in_unit(total / unit.nanometer)
        np.testing.assert_allclose(np.asarray(trajectory.final_state.forces[i]), expected_forces, rtol=0, atol=2e-2)
        del context
