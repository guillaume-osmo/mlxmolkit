"""Rigid three-site water: the two O-H bonds and the H-H distance stay fixed."""

import mlx.core as mx
import numpy as np
import pytest

from mlxmolkit.md import Dynamics, Topology, run_nvt

OH, HH = 0.09572, 0.15139  # nm, the TIP3P geometry
MASSES = [15.999, 1.008, 1.008]
PAIRS = ((0, 1, OH), (0, 2, OH), (1, 2, HH))


def _water_positions(origin=(0.0, 0.0, 0.0)):
    half = 0.5 * HH
    height = np.sqrt(OH**2 - half**2)
    return np.array([[0.0, 0.0, 0.0], [half, height, 0.0], [-half, height, 0.0]]) + np.asarray(origin)


def _dynamics(masses, constraints, *, boxes=1, **kwargs):
    n = len(masses)
    constraints = np.asarray(constraints, dtype=np.float64).reshape(-1, 3)
    exceptions = constraints[:, :2].astype(np.int32)
    data = {
        "box": np.diag([5.0, 5.0, 5.0]),
        "q": np.zeros(n), "sigma": np.full(n, 0.3), "eps": np.zeros(n),
        "masses": np.asarray(masses, dtype=np.float64),
        "constraints": constraints,
        "bond_idx": np.empty((0, 2), dtype=np.int32), "bond_r0": np.empty(0), "bond_k": np.empty(0),
        "angle_idx": np.empty((0, 3), dtype=np.int32), "angle_t0": np.empty(0), "angle_k": np.empty(0),
        "tors_idx": np.empty((0, 4), dtype=np.int32), "tors_n": np.empty(0), "tors_phase": np.empty(0), "tors_k": np.empty(0),
        "exc_idx": exceptions, "exc_qq": np.zeros(len(exceptions)),
        "exc_sigma": np.zeros(len(exceptions)), "exc_eps": np.zeros(len(exceptions)),
        "cutoff": 1.0, "switch": 0.9, "pme_alpha": 3.0, "pme_grid": [8, 8, 8], "e_disp": 0.0,
    }
    return Dynamics(Topology.from_npz(data), data, boxes, **kwargs)


def _distances(x, pairs):
    x = np.asarray(x, np.float64)
    return np.stack([np.linalg.norm(x[..., i, :] - x[..., j, :], axis=-1) for i, j, _ in pairs], -1)


def _relative_velocity_along(x, v, pairs):
    x, v = np.asarray(x, np.float64), np.asarray(v, np.float64)
    return np.stack([np.sum((x[..., i, :] - x[..., j, :]) * (v[..., i, :] - v[..., j, :]), -1) for i, j, _ in pairs], -1)


def test_thermostatted_water_keeps_its_geometry():
    boxes = 16
    dyn = _dynamics(MASSES, PAIRS, boxes=boxes, dt_ps=0.004, temperature=298.0, friction=1.0, seed=11)
    assert dyn.n_constraints == 3
    x = np.repeat(_water_positions((1.0, 1.0, 1.0))[None], boxes, 0)
    v = dyn.rattle_v(mx.array(x, dtype=mx.float32), dyn.sqrt_kt_m * mx.random.normal((boxes, 3, 3), key=mx.random.key(5)))
    trajectory = run_nvt(dyn, x, v, [5, 5, 5], steps=500, sample_every=50)
    lengths = _distances(trajectory.positions, PAIRS)
    np.testing.assert_allclose(lengths, np.broadcast_to([OH, OH, HH], lengths.shape), atol=3e-7)
    final = trajectory.final_state
    np.testing.assert_allclose(_relative_velocity_along(final.positions, final.velocities, PAIRS), 0.0, atol=2e-6)
    # Three atoms with three constraints leave six degrees of freedom, three after the
    # centre-of-mass convention of kinetic_temperature: the molecules must still move.
    assert float(mx.mean(dyn.kinetic_temperature(final.velocities))) > 50.0


def test_free_rigid_rotor_conserves_kinetic_energy_and_angular_momentum():
    # No forces, no thermostat: a spinning water keeps its kinetic energy and angular
    # momentum. The molecule sits 2 nm from the origin on every axis, where absolute
    # single-precision coordinates resolve only 2.4e-7 nm: the integrator works relative
    # to each cluster, so the result does not depend on where the molecule is.
    dyn = _dynamics(MASSES, PAIRS, dt_ps=0.002, temperature=0.0, friction=0.0)
    x0 = _water_positions((2.0, 2.0, 2.0))
    masses = np.asarray(MASSES)
    centre = (masses[:, None] * x0).sum(0) / masses.sum()
    omega = np.array([3.0, -5.0, 8.0])  # rad/ps, about an arbitrary axis: three turns in 2 ps
    v0 = np.cross(omega, x0 - centre)

    def invariants(x, v):
        x, v = np.asarray(x, np.float64), np.asarray(v, np.float64)
        com = (masses[:, None] * x).sum(0) / masses.sum()
        kinetic = 0.5 * (masses[:, None] * v * v).sum()
        angular = (masses[:, None] * np.cross(x - com, v)).sum(0)
        return kinetic, angular, com

    k0, l0, c0 = invariants(x0, v0)
    trajectory = run_nvt(dyn, x0[None], v0[None], [5, 5, 5], steps=1000, sample_every=250)
    final = trajectory.final_state
    k1, l1, c1 = invariants(final.positions[0], final.velocities[0])
    assert k1 == pytest.approx(k0, rel=5e-4)
    np.testing.assert_allclose(l1, l0, rtol=0, atol=5e-4 * np.linalg.norm(l0))
    np.testing.assert_allclose(c1, c0, atol=5e-5)  # the centre of mass stays put
    lengths = _distances(trajectory.positions, PAIRS)
    np.testing.assert_allclose(lengths, np.broadcast_to([OH, OH, HH], lengths.shape), atol=3e-7)
    # The hydrogens have moved by more than a bond length, so the geometry was held dynamically.
    assert np.abs(np.asarray(trajectory.positions[1, 0]) - x0).max() > 0.05


def test_water_and_bond_constraints_share_a_batch():
    # A water, a constrained X-H pair and a free atom in one topology.
    masses = MASSES + [12.011, 1.008, 39.9]
    pairs = PAIRS + ((3, 4, 0.109),)
    dyn = _dynamics(masses, pairs, boxes=2, dt_ps=0.004, temperature=298.0, seed=3)
    x = np.concatenate([_water_positions((1.0, 1.0, 1.0)), [[3.0, 3.0, 3.0], [3.109, 3.0, 3.0]], [[4.0, 1.0, 2.0]]])
    x = np.repeat(x[None], 2, 0)
    v = dyn.rattle_v(mx.array(x, dtype=mx.float32), dyn.sqrt_kt_m * mx.random.normal((2, 6, 3), key=mx.random.key(8)))
    trajectory = run_nvt(dyn, x, v, [5, 5, 5], steps=300, sample_every=30)
    lengths = _distances(trajectory.positions, pairs)
    np.testing.assert_allclose(lengths, np.broadcast_to([OH, OH, HH, 0.109], lengths.shape), atol=3e-7)
    moved = np.asarray(trajectory.positions[-1, :, 5]) - x[:, 5]
    assert np.all(np.linalg.norm(moved, axis=-1) > 1e-3)


def test_water_cluster_is_centred_on_the_heaviest_atom_whatever_the_order():
    # Hydrogens first, constraints listed in another order.
    dyn = _dynamics([1.008, 15.999, 1.008], [(0, 2, HH), (1, 0, OH), (2, 1, OH)])
    centre, count, partners, distances, n_clusters = dyn.cl
    assert n_clusters == 1 and centre.tolist() == [1] and count.tolist() == [2]
    assert partners.tolist()[:2] == [0, 2]
    np.testing.assert_allclose(np.asarray(distances)[:2], [OH, OH], rtol=1e-6)
    np.testing.assert_allclose(np.asarray(dyn.cl_hh), [HH], rtol=1e-6)


def test_bond_clusters_have_no_partner_constraint():
    dyn = _dynamics([12.011, 1.008, 1.008], [(0, 1, 0.109), (0, 2, 0.109)])
    np.testing.assert_array_equal(np.asarray(dyn.cl_hh), [0.0])


@pytest.mark.parametrize("constraints", [
    [(0, 1, 0.1), (1, 2, 0.1), (2, 3, 0.1), (3, 0, 0.1)],            # four-membered ring
    [(0, 1, 0.1), (0, 2, 0.1), (1, 2, 0.15), (2, 3, 0.1)],           # triangle with a fourth atom attached
])
def test_other_coupled_constraints_are_rejected(constraints):
    with pytest.raises(ValueError, match="disjoint X-H constraint clusters or rigid three-site molecules"):
        _dynamics([16.0, 1.0, 12.0, 1.0], constraints)


def test_tip3p_box_matches_openmm_energies_forces_and_trajectory():
    openmm = pytest.importorskip("openmm")
    from openmm import app, unit

    from mlxmolkit.md import openmm_export

    side, step_ps = 2.0, 0.002
    forcefield = app.ForceField("tip3p.xml")
    model = app.Modeller(app.Topology(), [] * unit.nanometer)
    model.addSolvent(forcefield, model="tip3p", boxSize=openmm.Vec3(side, side, side) * unit.nanometer, neutralize=False)
    system = forcefield.createSystem(
        model.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * unit.nanometer,
        switchDistance=0.8 * unit.nanometer, rigidWater=True, removeCMMotion=False,
    )
    box = np.array(model.topology.getPeriodicBoxVectors().value_in_unit(unit.nanometer))
    n_water = system.getNumParticles() // 3
    assert n_water > 200 and system.getNumConstraints() == 3 * n_water

    # Relax the packed box and give it thermal velocities that satisfy the constraints.
    integrator = openmm.LangevinMiddleIntegrator(298.0, 0.0, step_ps)
    integrator.setConstraintTolerance(1e-9)
    context = openmm.Context(system, integrator, openmm.Platform.getPlatformByName("Reference"))
    context.setPeriodicBoxVectors(*box)
    context.setPositions(model.positions)
    openmm.LocalEnergyMinimizer.minimize(context, 10.0, 200)
    context.setVelocitiesToTemperature(298.0, 7)
    context.applyVelocityConstraints(1e-9)
    state = context.getState(getPositions=True, getVelocities=True)
    positions = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    velocities = state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond)

    data = openmm_export.system_arrays(system, positions, box)
    dynamics = Dynamics(Topology.from_npz(data), data, B=1, dt_ps=step_ps, friction=0.0)
    assert np.count_nonzero(np.asarray(dynamics.cl_hh)) == n_water

    steps = 20
    trajectory = run_nvt(dynamics, positions[None], velocities[None], np.diag(box), steps=steps, sample_every=steps)
    magnitude = sum(abs(float(data[key])) for key in data if key.startswith("E_") and key != "E_total")
    assert abs(float(trajectory.potential_energies[0, 0]) - data["E_total"]) < 1e-6 * magnitude

    lengths = mx.array(np.diag(box)[None], dtype=mx.float32)
    x = mx.array(positions[None], dtype=mx.float32)
    neighbours, counts, overflow = dynamics.nlist(x, lengths)
    assert not mx.any(overflow).item()
    _, force = dynamics.forces(x, lengths, neighbours, counts)
    error = np.asarray(force[0], np.float64) - data["F_total"]
    assert np.sqrt((error**2).sum() / (data["F_total"] ** 2).sum()) < 1e-5

    integrator.step(steps)
    reference = context.getState(getPositions=True, getEnergy=True)
    expected = reference.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    final = np.asarray(trajectory.positions[-1, 0], np.float64)
    # Single-precision coordinates limit how closely a chaotic trajectory tracks the reference.
    np.testing.assert_allclose(final, expected, rtol=0, atol=1e-3)
    assert np.sqrt(((final - expected) ** 2).mean()) < 1e-4
    expected_energy = reference.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    assert float(trajectory.potential_energies[-1, 0]) == pytest.approx(expected_energy, abs=2e-5 * magnitude)
    water = final.reshape(n_water, 3, 3)
    np.testing.assert_allclose(np.linalg.norm(water[:, 1:] - water[:, :1], axis=-1), OH, atol=5e-7)
    np.testing.assert_allclose(np.linalg.norm(water[:, 1] - water[:, 2], axis=-1), HH, atol=5e-7)
