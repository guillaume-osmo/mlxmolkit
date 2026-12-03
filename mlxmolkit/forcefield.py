"""Constrained batch optimization with RDKit force fields and optional FIRE."""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np


@dataclass(frozen=True)
class ForcefieldJob:
    molecule: object
    conf_id: int = -1
    # Each record is (atom_i, atom_j, relative, lower, upper, force_constant).
    distances: tuple[tuple[int, int, bool, float, float, float], ...] = ()
    # Each record is (atom, maximum_displacement, force_constant).
    positions: tuple[tuple[int, float, float], ...] = ()


@dataclass(frozen=True)
class ForcefieldResult:
    coordinates: np.ndarray
    energy: float
    converged: bool


def _fire(field, max_iters: int, force_tol: float) -> ForcefieldResult:
    # The RDKit field evaluates one CPU coordinate vector per step. Keep
    # integration on the same device to avoid GPU synchronization per step.
    current = field.Positions()
    coordinates = np.asarray(current, dtype=np.float64)
    velocity = np.zeros_like(coordinates)
    best = coordinates
    best_energy = field.CalcEnergy(current)
    step, mixing = 0.003, 0.1
    positive = 0
    energy = best_energy
    for iteration in range(max_iters + 1):
        force = -np.asarray(field.CalcGrad(current))
        norm = np.abs(force).max()
        if not np.isfinite(energy) or not np.isfinite(norm):
            break
        if energy <= best_energy:
            best, best_energy = coordinates, energy
        if norm <= force_tol:
            return ForcefieldResult(coordinates.reshape(-1, 3), energy, True)
        if iteration == max_iters:
            break
        velocity += step * force
        if velocity @ force > 0:
            positive += 1
            speed_ratio = np.sqrt((velocity @ velocity) / (force @ force))
            velocity *= 1 - mixing
            velocity += (mixing * speed_ratio) * force
            if positive > 5:
                step = min(step * 1.1, 0.02)
                mixing *= 0.99
            by_atom = velocity.reshape(-1, 3)
            max_speed = np.sqrt(np.einsum("ij,ij->i", by_atom, by_atom).max())
            stride = min(step, 0.10 / max(max_speed, 1e-12))
            coordinates = coordinates + stride * velocity
            current = tuple(coordinates)
            energy = field.CalcEnergy(current)
        else:
            step *= 0.5
            mixing, positive = 0.1, 0
            velocity.fill(0)
    return ForcefieldResult(best.reshape(-1, 3), best_energy, False)


def optimize_forcefield_batch(jobs, *, model: str = "MMFF94", minimizer: str = "rdkit",
                              max_iters: int = 200, force_tol: float = 1e-4,
                              energy_tol: float = 1e-6,
                              ignore_interfragment_interactions: bool = True) -> list[ForcefieldResult]:
    """Optimize job copies in input order, leaving caller conformers intact.

    RDKit supplies MMFF94/MMFF94s/UFF energies, gradients, and constraint
    semantics. FIRE integrates directly alongside RDKit's CPU gradients.
    """
    from rdkit import Chem
    from rdkit.Chem import rdForceFieldHelpers as ff

    if model not in ("MMFF94", "MMFF94s", "UFF"):
        raise ValueError("model must be MMFF94, MMFF94s, or UFF")
    if minimizer not in ("rdkit", "fire"):
        raise ValueError("minimizer must be rdkit or fire")
    if isinstance(max_iters, bool) or not isinstance(max_iters, Integral) or max_iters < 0:
        raise ValueError("max_iters must be a non-negative integer")
    if not (np.isfinite(force_tol) and force_tol > 0 and np.isfinite(energy_tol) and energy_tol > 0):
        raise ValueError("force_tol and energy_tol must be finite and positive")

    results = []
    for i, job in enumerate(jobs):
        mol = Chem.Mol(job.molecule)
        if not mol.GetNumAtoms() or not mol.GetNumConformers():
            raise ValueError(f"job {i} requires at least one atom and a conformer")
        options = dict(confId=job.conf_id, ignoreInterfragInteractions=ignore_interfragment_interactions)
        if model == "UFF":
            if not ff.UFFHasAllMoleculeParams(mol):
                raise ValueError(f"job {i} has unsupported UFF atom types")
            field = ff.UFFGetMoleculeForceField(mol, **options)
            distance, position = field.UFFAddDistanceConstraint, field.UFFAddPositionConstraint
        else:
            properties = ff.MMFFGetMoleculeProperties(mol, mmffVariant=model)
            if properties is None:
                raise ValueError(f"job {i} has unsupported MMFF atom types")
            field = ff.MMFFGetMoleculeForceField(mol, properties, **options)
            distance, position = field.MMFFAddDistanceConstraint, field.MMFFAddPositionConstraint
        for constraint in job.distances:
            distance(*constraint)
        for constraint in job.positions:
            position(*constraint)
        field.Initialize()
        if minimizer == "fire":
            results.append(_fire(field, max_iters, force_tol))
        else:
            status = field.Minimize(maxIts=max_iters, forceTol=force_tol, energyTol=energy_tol)
            results.append(ForcefieldResult(mol.GetConformer(job.conf_id).GetPositions(),
                                            field.CalcEnergy(), status == 0))
    return results
