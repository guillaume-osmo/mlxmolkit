"""Molecular-mechanics terms that MOPAC adds to the heat of formation.

Port of OpenMOPAC src/compfg.F90, src/moldat.F90 (setup_nhco) and
src/corrections/set_up_dentate.F90 (Apache 2.0). They change the heat only, never the
density or the charges:

* every method: a penalty for twisting an amide O=C-N-H away from planar;
* PM6: +12 kcal/mol for each carbon-carbon triple bond;
* PM6: up to -0.5 kcal/mol for each planar nitrogen with three neighbours, at most one of them H.
"""
from __future__ import annotations

import math

import numpy as np

# Barrier (kcal/mol) of the amide penalty. The refitted *_STAR methods are not in MOPAC.
AMIDE_BARRIER_KCAL = {"AM1": 3.3191, "PM3": 7.1853, "RM1": 2.4127, "PM6": 2.5, "PM6_D": 2.5}

# Covalent radii (Angstrom) of MOPAC's bond search, src/chemistry/atomradii_C.F90 (H to Bi).
_COVALENT_RADIUS = np.array([
    0.0, 0.37, 0.32,
    1.34, 0.90, 0.82, 0.77, 0.75, 0.73, 0.71, 0.69,
    1.54, 1.30, 1.18, 1.11, 1.06, 1.02, 0.99, 0.97,
    1.96, 1.74, 1.44, 1.36, 1.25, 1.27, 1.39, 1.25, 1.26, 1.21, 1.38, 1.31,
    1.26, 1.22, 1.19, 1.16, 1.14, 1.10,
    2.11, 1.92, 1.62, 1.48, 1.37, 1.45, 1.56, 1.26, 1.35, 1.31, 1.53, 1.48,
    1.44, 1.41, 1.38, 1.35, 1.33, 1.30,
    2.25, 1.98, 1.69, *[1.0] * 13, 1.60, 1.50, 1.38, 1.46, 1.59, 1.28, 1.37, 1.28, 1.44, 1.49,
    1.48, 1.47, 1.46,
])


def _bonded(atoms: np.ndarray, distance: np.ndarray, i: int) -> list[int]:
    """Neighbours of atom i under MOPAC's distance rule."""
    found = []
    for j in range(len(atoms)):
        if j == i:
            continue
        low, high = sorted((int(atoms[i]), int(atoms[j])))
        if low == 1 and high == 6:
            scale = 1.25
        elif low == 5 and high == 7:
            scale = 1.0
        elif (low == 6 and high < 8) or low == high == 16:
            scale = 1.2
        else:
            scale = 1.1
        if distance[i, j] < scale * (_COVALENT_RADIUS[low] + _COVALENT_RADIUS[high]):
            found.append(j)
    return found


def _sin2_dihedral(a, b, c, d) -> float:
    axis = (c - b) / np.linalg.norm(c - b)
    u = (a - b) - np.dot(a - b, axis) * axis
    v = (d - c) - np.dot(d - c, axis) * axis
    norm = np.dot(u, u) * np.dot(v, v)
    return 1.0 - np.dot(u, v) ** 2 / norm if norm > 1e-12 else 0.0


def _amide_twist(atoms: np.ndarray, coords: np.ndarray, distance: np.ndarray) -> float:
    """Sum of sin^2 of the O=C-N-X and O=C-N-H angles, one amide per carbon and per nitrogen."""
    total, used = 0.0, set()
    n = range(len(atoms))
    for c in np.flatnonzero(atoms == 6):
        match = next((
            (o, k, h, x)
            for o in np.flatnonzero(atoms == 8) if distance[o, c] <= 1.3
            for k in np.flatnonzero(atoms == 7) if distance[k, c] <= 1.6 and k not in used
            for h in np.flatnonzero(atoms == 1) if distance[k, h] <= 1.3
            for x in n if x not in (k, h, c) and distance[x, k] <= 1.7
        ), None)
        if match is not None:
            o, k, h, x = match
            used.add(k)
            total += sum(_sin2_dihedral(coords[o], coords[c], coords[k], coords[e]) for e in (x, h))
    return total


def _triple_bonds(atoms: np.ndarray, distance: np.ndarray) -> float:
    """Number of C-C triple bonds; MOPAC fades it out smoothly from 1.21 to 1.33 Angstrom."""
    total = 0.0
    carbons = np.flatnonzero(atoms == 6)
    for a, i in enumerate(carbons):
        for j in carbons[:a]:
            if distance[i, j] < 1.21:
                total += 1.0
            elif distance[i, j] < 1.33:
                x = (distance[i, j] - 1.21) / 0.12
                total += (1.0 - 10.0 * x**3 + 15.0 * x**4 - 6.0 * x**5
                          + (25.0 * x - 5.0) * (x**3 - 3.0 * x**4 + 3.0 * x**5 - x**6))
    return total


def _planar_nitrogens(atoms: np.ndarray, coords: np.ndarray, distance: np.ndarray) -> float:
    """Sum over three-coordinate N of exp(-10 (360 degrees - its three bond angles))."""
    total = 0.0
    for i in np.flatnonzero(atoms == 7):
        near = _bonded(atoms, distance, i)
        if len(near) != 3 or sum(atoms[j] == 1 for j in near) > 1:
            continue
        a, b, c = ((coords[j] - coords[i]) / distance[i, j] for j in near)
        angles = sum(math.acos(max(-1.0, min(1.0, float(np.dot(u, v))))) for u, v in ((b, c), (a, c), (a, b)))
        total += math.exp(-10.0 * (2.0 * math.pi - angles))
    return total


def heat_correction_kcal(atoms, coords, method: str) -> float:
    """MOPAC's molecular-mechanics part of the heat of formation (kcal/mol)."""
    method = method.upper().replace("-", "_").replace("*", "_STAR")
    barrier = AMIDE_BARRIER_KCAL.get(method)
    if barrier is None:
        return 0.0
    atoms = np.asarray(atoms, dtype=np.int64)
    coords = np.asarray(coords, dtype=np.float64)
    distance = np.linalg.norm(coords[:, None] - coords[None], axis=-1)
    heat = barrier * _amide_twist(atoms, coords, distance)
    if method in ("PM6", "PM6_D"):
        heat += 12.0 * _triple_bonds(atoms, distance)
        heat -= 0.5 * _planar_nitrogens(atoms, coords, distance)
    return heat
