"""Convert an OpenMM System into the arrays read by `Topology.from_npz`.

OpenMM is optional and imported only when these functions run. The exported
PME splitting parameter and mesh are the ones OpenMM selects for the system,
so both engines use the same Ewald split.

Command line:
    python -m mlxmolkit.md.openmm_export system.xml state.xml out.npz
"""

from __future__ import annotations

import copy
import sys

import numpy as np

RECIPROCAL_GROUP = 31


def _openmm():
    import openmm
    from openmm import unit

    return openmm, unit


def _nonbonded(openmm, system):
    forces = [f for f in system.getForces() if isinstance(f, openmm.NonbondedForce)]
    if len(forces) != 1:
        raise ValueError("the system must contain exactly one NonbondedForce")
    return forces[0]


def _context(openmm, unit, system, positions, box, platform):
    context = openmm.Context(system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName(platform))
    context.setPeriodicBoxVectors(*[openmm.Vec3(*row) * unit.nanometer for row in np.asarray(box, float)])
    context.setPositions(np.asarray(positions, float) * unit.nanometer)
    return context


def _potential(unit, context, **kwargs):
    return context.getState(getEnergy=True, **kwargs).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)


def system_arrays(system, positions, box, *, reference: bool = True, platform: str = "Reference") -> dict:
    """Topology arrays, geometry and (optionally) OpenMM energies and forces.

    positions is [atoms, 3] in nm and box a 3x3 matrix of orthorhombic box
    vectors in nm. Supported forces are HarmonicBondForce, HarmonicAngleForce,
    PeriodicTorsionForce and one PME NonbondedForce; barostats and
    centre-of-mass removers are dropped. With `reference`, the result also
    holds `E_<term>` and `F_<term>` for every force, the reciprocal-space part
    of PME and the total, evaluated on the given platform.
    """
    openmm, unit = _openmm()
    kj, nm, rad = unit.kilojoule_per_mole, unit.nanometer, unit.radian
    positions, box = np.asarray(positions, float), np.asarray(box, float)
    if box.shape != (3, 3) or np.any(box != np.diag(np.diag(box))):
        raise ValueError("box must be a 3x3 matrix of orthorhombic box vectors")
    sys_ = copy.deepcopy(system)
    for i in reversed(range(sys_.getNumForces())):
        if isinstance(sys_.getForce(i), (openmm.MonteCarloBarostat, openmm.CMMotionRemover)):
            sys_.removeForce(i)
    supported = (openmm.HarmonicBondForce, openmm.HarmonicAngleForce, openmm.PeriodicTorsionForce, openmm.NonbondedForce)
    names = {}
    for i, force in enumerate(sys_.getForces()):
        if not isinstance(force, supported):
            raise ValueError(f"unsupported force: {type(force).__name__}")
        force.setForceGroup(i)
        names[i] = type(force).__name__
    nonbonded = _nonbonded(openmm, sys_)
    if nonbonded.getNonbondedMethod() != openmm.NonbondedForce.PME:
        raise ValueError("the NonbondedForce must use PME")
    nonbonded.setReciprocalSpaceForceGroup(RECIPROCAL_GROUP)
    nonbonded_group = nonbonded.getForceGroup()

    n = sys_.getNumParticles()
    out = {
        "positions": positions,
        "box": box,
        "masses": np.array([sys_.getParticleMass(i).value_in_unit(unit.dalton) for i in range(n)]),
        "bond_idx": np.empty((0, 2), np.int32), "bond_r0": np.empty(0), "bond_k": np.empty(0),
        "angle_idx": np.empty((0, 3), np.int32), "angle_t0": np.empty(0), "angle_k": np.empty(0),
        "tors_idx": np.empty((0, 4), np.int32), "tors_n": np.empty(0), "tors_phase": np.empty(0), "tors_k": np.empty(0),
    }
    for force in sys_.getForces():
        if isinstance(force, openmm.HarmonicBondForce) and force.getNumBonds():
            rows = [force.getBondParameters(k) for k in range(force.getNumBonds())]
            out["bond_idx"] = np.array([[r[0], r[1]] for r in rows], np.int32)
            out["bond_r0"] = np.array([r[2].value_in_unit(nm) for r in rows])
            out["bond_k"] = np.array([r[3].value_in_unit(kj / nm**2) for r in rows])
        elif isinstance(force, openmm.HarmonicAngleForce) and force.getNumAngles():
            rows = [force.getAngleParameters(k) for k in range(force.getNumAngles())]
            out["angle_idx"] = np.array([[r[0], r[1], r[2]] for r in rows], np.int32)
            out["angle_t0"] = np.array([r[3].value_in_unit(rad) for r in rows])
            out["angle_k"] = np.array([r[4].value_in_unit(kj / rad**2) for r in rows])
        elif isinstance(force, openmm.PeriodicTorsionForce) and force.getNumTorsions():
            rows = [force.getTorsionParameters(k) for k in range(force.getNumTorsions())]
            out["tors_idx"] = np.array([[r[0], r[1], r[2], r[3]] for r in rows], np.int32)
            out["tors_n"] = np.array([r[4] for r in rows])
            out["tors_phase"] = np.array([r[5].value_in_unit(rad) for r in rows])
            out["tors_k"] = np.array([r[6].value_in_unit(kj) for r in rows])
        elif isinstance(force, openmm.NonbondedForce):
            rows = [force.getParticleParameters(k) for k in range(n)]
            out["q"] = np.array([r[0].value_in_unit(unit.elementary_charge) for r in rows])
            out["sigma"] = np.array([r[1].value_in_unit(nm) for r in rows])
            out["eps"] = np.array([r[2].value_in_unit(kj) for r in rows])
            rows = [force.getExceptionParameters(k) for k in range(force.getNumExceptions())]
            out["exc_idx"] = np.array([[r[0], r[1]] for r in rows], np.int32).reshape(-1, 2)
            out["exc_qq"] = np.array([r[2].value_in_unit(unit.elementary_charge**2) for r in rows])
            out["exc_sigma"] = np.array([r[3].value_in_unit(nm) for r in rows])
            out["exc_eps"] = np.array([r[4].value_in_unit(kj) for r in rows])
            out["cutoff"] = force.getCutoffDistance().value_in_unit(nm)
            out["switch"] = force.getSwitchingDistance().value_in_unit(nm) if force.getUseSwitchingFunction() else -1.0
            out["ewald_tol"] = force.getEwaldErrorTolerance()
    rows = [sys_.getConstraintParameters(k) for k in range(sys_.getNumConstraints())]
    out["constraints"] = np.array([[r[0], r[1], r[2].value_in_unit(nm)] for r in rows], float).reshape(-1, 3)

    context = _context(openmm, unit, sys_, positions, box, platform)
    alpha, nx, ny, nz = nonbonded.getPMEParametersInContext(context)
    out["pme_alpha"], out["pme_grid"] = alpha, np.array([nx, ny, nz])
    out["e_disp"] = dispersion_correction(sys_, box)
    if reference:
        groups = {i: name for i, name in names.items()}
        groups[RECIPROCAL_GROUP] = "PME_reciprocal"
        groups[nonbonded_group] = "NonbondedForce_direct_incl_disp"
        for group, name in groups.items():
            state = context.getState(getEnergy=True, getForces=True, groups={group})
            out[f"E_{name}"] = state.getPotentialEnergy().value_in_unit(kj)
            out[f"F_{name}"] = state.getForces(asNumpy=True).value_in_unit(kj / nm)
        state = context.getState(getEnergy=True, getForces=True)
        out["E_total"] = state.getPotentialEnergy().value_in_unit(kj)
        out["F_total"] = state.getForces(asNumpy=True).value_in_unit(kj / nm)
    return out


def _lennard_jones_only(openmm, system, keep=None):
    """A system holding only the Lennard-Jones particles of `system`'s
    NonbondedForce (charges and exceptions removed, reaction-field cutoff), so
    its energy changes with the dispersion correction alone. Atoms outside
    `keep` get zero well depth."""
    source = _nonbonded(openmm, system)
    out = openmm.System()
    force = openmm.NonbondedForce()
    force.setNonbondedMethod(openmm.NonbondedForce.CutoffPeriodic)
    force.setCutoffDistance(source.getCutoffDistance())
    force.setUseSwitchingFunction(source.getUseSwitchingFunction())
    force.setSwitchingDistance(source.getSwitchingDistance())
    for i in range(system.getNumParticles()):
        out.addParticle(1.0)
        _, sigma, epsilon = source.getParticleParameters(i)
        force.addParticle(0.0, sigma, epsilon if keep is None or i in keep else 0.0 * epsilon)
    out.addForce(force)
    return out, force


def dispersion_correction(system, box, atoms=None) -> float:
    """Long-range Lennard-Jones correction (kJ/mol) of the NonbondedForce at
    this box, counting only pairs among `atoms` (default: every atom)."""
    openmm, unit = _openmm()
    box = np.asarray(box, float)
    keep = None if atoms is None else {int(a) for a in atoms}
    positions = _spread(system.getNumParticles(), box)
    energies = []
    for use in (True, False):
        lj, force = _lennard_jones_only(openmm, system, keep)
        force.setUseDispersionCorrection(use)
        energies.append(_potential(unit, _context(openmm, unit, lj, positions, box, "Reference")))
    return energies[0] - energies[1]


def cross_dispersion_correction(system, box, atoms) -> float:
    """Long-range Lennard-Jones correction (kJ/mol) for pairs between `atoms`
    and all other atoms, using Lorentz-Berthelot mixing and the
    NonbondedForce's cutoff and switching function."""
    openmm, unit = _openmm()
    box = np.asarray(box, float)
    source = _nonbonded(openmm, system)
    inside = sorted({int(a) for a in atoms})
    outside = [i for i in range(system.getNumParticles()) if i not in set(inside)]
    if not inside or not outside:
        raise ValueError("atoms must name some but not all atoms")
    energies = []
    for use in (True, False):
        pair = openmm.System()
        force = openmm.CustomNonbondedForce(
            "4*epsilon*x*(x-1); x=(sigma/r)^6; sigma=0.5*(sigma1+sigma2); epsilon=sqrt(epsilon1*epsilon2)"
        )
        force.addPerParticleParameter("sigma")
        force.addPerParticleParameter("epsilon")
        force.setNonbondedMethod(openmm.CustomNonbondedForce.CutoffPeriodic)
        force.setCutoffDistance(source.getCutoffDistance())
        force.setUseSwitchingFunction(source.getUseSwitchingFunction())
        force.setSwitchingDistance(source.getSwitchingDistance())
        force.setUseLongRangeCorrection(use)
        for i in range(system.getNumParticles()):
            pair.addParticle(1.0)
            _, sigma, epsilon = source.getParticleParameters(i)
            force.addParticle([sigma.value_in_unit(unit.nanometer), epsilon.value_in_unit(unit.kilojoule_per_mole)])
        force.addInteractionGroup(inside, outside)
        pair.addForce(force)
        positions = _spread(system.getNumParticles(), box)
        energies.append(_potential(unit, _context(openmm, unit, pair, positions, box, "Reference")))
    return energies[0] - energies[1]


def _spread(n, box):
    """Lattice positions for n atoms: the corrections do not depend on
    positions, but both evaluations must see the same finite pair energies."""
    side = int(np.ceil(n ** (1.0 / 3.0)))
    grid = np.stack(np.meshgrid(*[np.arange(side)] * 3, indexing="ij"), -1).reshape(-1, 3)[:n]
    return (grid + 0.5) / side * np.diag(box)


def alchemical_tails(system, box, n_solute: int) -> tuple[float, float]:
    """Dispersion-tail inputs of `Alchemy` for a solute stored as the first
    `n_solute` atoms: (solvent-solvent correction, solute-solvent correction),
    both in kJ/mol at this box."""
    n = system.getNumParticles()
    if not 0 < n_solute < n:
        raise ValueError("n_solute must be between 1 and the number of atoms - 1")
    solvent = range(n_solute, n)
    return dispersion_correction(system, box, solvent), cross_dispersion_correction(system, box, range(n_solute))


def save(path, system, positions, box, **kwargs) -> dict:
    """Write `system_arrays(...)` to a NumPy archive and return the arrays."""
    arrays = system_arrays(system, positions, box, **kwargs)
    np.savez(path, **arrays)
    return arrays


def _main(argv):
    if len(argv) != 3:
        raise SystemExit("usage: python -m mlxmolkit.md.openmm_export system.xml state.xml out.npz")
    openmm, unit = _openmm()
    with open(argv[0]) as handle:
        system = openmm.XmlSerializer.deserialize(handle.read())
    with open(argv[1]) as handle:
        state = openmm.XmlSerializer.deserialize(handle.read())
    positions = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    box = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
    arrays = save(argv[2], system, positions, box)
    print(f"saved {argv[2]}: {len(arrays['q'])} atoms, PME mesh {tuple(int(n) for n in arrays['pme_grid'])}")


if __name__ == "__main__":
    _main(sys.argv[1:])
