"""Find the lowest closed-shell state when an SCF has several solutions.

A partly filled d shell gives several self-consistent densities, and the one an SCF reaches may
be an excited state or a saddle point. Two tools, used for molecules with a transition metal:

* annealed_density: a start that does not favour one filling of the d shell;
* lower_density: tests whether a converged density is a true minimum and, if not, walks downhill.

NDDO orbitals are orthonormal, and the Fock matrix is linear in the density: F(P) = H + G(P).
"""
from __future__ import annotations

import numpy as np


def annealed_density(fock, P: np.ndarray, n_occ: int, hot: float = 2.0, cold: float = 0.05,
                     steps: int = 40) -> np.ndarray:
    """Density after cooling the electrons from ``hot`` to ``cold`` (eV), starting from P."""
    for temperature in np.geomspace(hot, cold, steps):
        energies, C = np.linalg.eigh(fock(P))
        low, high = energies[0] - 40.0 * hot, energies[-1] + 40.0 * hot
        for _ in range(60):
            mu = 0.5 * (low + high)
            filling = 1.0 / (1.0 + np.exp(np.clip((energies - mu) / temperature, -500.0, 500.0)))
            low, high = (mu, high) if filling.sum() < n_occ else (low, mu)
        P = 0.5 * P + (C * filling) @ C.T
    return P


def _canonical(F: np.ndarray, occupied: np.ndarray, virtual: np.ndarray):
    """Diagonalize F within the occupied and within the virtual orbitals. Returns the rotations too."""
    e_occ, U = np.linalg.eigh(occupied.T @ F @ occupied)
    e_vir, V = np.linalg.eigh(virtual.T @ F @ virtual)
    return occupied @ U, virtual @ V, e_vir[:, None] - e_occ[None, :], U, V


def _curvature(response, occupied, virtual, gap, x):
    """Energy Hessian times the orbital rotation x (virtual x occupied), in eV."""
    dP = virtual @ x @ occupied.T
    return gap * x + virtual.T @ response(2.0 * (dP + dP.T)) @ occupied


def _softest_rotation(response, occupied, virtual, gap, max_iter: int = 40):
    """Lowest eigenvalue and eigenvector of the orbital Hessian (Davidson)."""
    # The noise contains every symmetry, so a symmetry-breaking rotation is not missed.
    x = np.random.default_rng(0).normal(size=gap.shape) / (np.maximum(gap, 0.0) + 1.0)
    basis, images = [], []
    for _ in range(min(max_iter, gap.size)):
        for _ in range(2):
            for b in basis:
                x = x - np.sum(b * x) * b
        norm = np.linalg.norm(x)
        if norm < 1e-10:
            break
        basis.append(x / norm)
        images.append(_curvature(response, occupied, virtual, gap, basis[-1]))
        small = np.array([[np.sum(b * w) for w in images] for b in basis])
        values, vectors = np.linalg.eigh(0.5 * (small + small.T))
        value = values[0]
        rotation = sum(c * b for c, b in zip(vectors[:, 0], basis))
        residual = sum(c * w for c, w in zip(vectors[:, 0], images)) - value * rotation
        if np.linalg.norm(residual) < 0.02:
            break
        shift = gap - value
        x = -residual / np.where(np.abs(shift) < 0.1, 0.1, shift)
    return value, rotation


def _rotated(occupied, virtual, x):
    """Orbitals after the rotation x, orthonormal again."""
    Q, _ = np.linalg.qr(np.hstack([occupied + virtual @ x, virtual - occupied @ x.T]))
    n = occupied.shape[1]
    return Q[:, :n], Q[:, n:]


def lower_density(fock, response, P: np.ndarray, n_occ: int, max_iter: int = 150):
    """A density of lower energy than the converged P, or None if P is a minimum.

    ``fock(P)`` is H + G(P) and ``response(P)`` is G(P).
    """
    n = len(P)
    if n_occ == 0 or n_occ == n:
        return None
    _, C = np.linalg.eigh(-P)
    H = fock(np.zeros_like(P))

    def evaluate(occupied):
        density = 2.0 * occupied @ occupied.T
        F = fock(density)
        return 0.5 * np.sum(density * (H + F)), F

    occupied, virtual = C[:, :n_occ], C[:, n_occ:]
    energy, F = evaluate(occupied)
    occupied, virtual, gap, _, _ = _canonical(F, occupied, virtual)
    value, rotation = _softest_rotation(response, occupied, virtual, gap)
    if value > -0.01:
        return None

    # Leave the saddle point along the softest rotation, by the best of a few step lengths ...
    start = energy
    energy, occupied, virtual, F = min(
        ((e, o, v, f) for t in (0.1, 0.3, 0.6, 1.0, -0.1, -0.3, -0.6, -1.0)
         for o, v in [_rotated(occupied, virtual, t * rotation)] for e, f in [evaluate(o)]),
        key=lambda state: state[0])
    if energy > start - 1e-7:
        return None

    # ... then go down by preconditioned conjugate gradients on the orbital rotations.
    direction = previous = None
    for _ in range(max_iter):
        occupied, virtual, gap, U, V = _canonical(F, occupied, virtual)
        gradient = virtual.T @ F @ occupied
        if np.abs(gradient).max() < 1e-4:
            break
        scaled = gradient / np.maximum(gap, 1.0)
        if direction is None:
            direction = -scaled
        else:
            old_gradient, old_scaled = (V.T @ g @ U for g in previous)
            beta = max(0.0, np.sum(gradient * (scaled - old_scaled)) / np.sum(old_gradient * old_scaled))
            direction = -scaled + beta * (V.T @ direction @ U)
            if np.sum(direction * gradient) >= 0.0:
                direction = -scaled
        slope = np.sum(direction * gradient)
        bend = np.sum(direction * _curvature(response, occupied, virtual, gap, direction))
        length = np.abs(direction).max()
        step = min(-slope / bend, 0.5 / length) if bend > 0.0 else 0.3 / length
        for _ in range(12):
            new_occupied, new_virtual = _rotated(occupied, virtual, step * direction)
            new_energy, new_F = evaluate(new_occupied)
            if new_energy < energy:
                break
            step *= 0.4
        else:
            break
        previous = (gradient, scaled)
        energy, occupied, virtual, F = new_energy, new_occupied, new_virtual, new_F
    return 2.0 * occupied @ occupied.T
