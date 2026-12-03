"""Hamiltonian replica exchange and MBAR for alchemical decoupling.

Every box of an `AlchemicalDynamics` batch samples one lambda state. `run_hrex`
advances all boxes together, evaluates each configuration at every state in one
batched call, swaps neighbouring states inside each replicate group, and
estimates the dimensionless free energy of every state with MBAR.

A solvation free energy combines two decoupling legs that use the same charges:
    dG_solv = kT * (df_vacuum - df_solvent)
where df is the free energy of the last (decoupled) state relative to the first.
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from .alchemy import AlchemicalDynamics
from .barostat import KB, MonteCarloBarostat

ELECTROSTATICS = (1.0, 0.75, 0.5, 0.25, 0.0)
STERICS = (1.0, 0.85, 0.7, 0.6, 0.5, 0.42, 0.35, 0.28, 0.2, 0.12, 0.05, 0.0)


def decoupling_ladder(electrostatics=ELECTROSTATICS, sterics=STERICS) -> tuple[np.ndarray, np.ndarray]:
    """Lambda schedule that removes charges first, then sterics.

    Both inputs run from 1 (fully interacting) to 0. Returns (lam_sterics,
    lam_electrostatics), one entry per state; the two stages share the state
    where the charges are off and the sterics are still on.
    """
    elec = np.asarray(electrostatics, np.float64)
    ster = np.asarray(sterics, np.float64)
    for name, lam in (("electrostatics", elec), ("sterics", ster)):
        if lam.ndim != 1 or len(lam) < 2 or lam[0] != 1.0 or lam[-1] != 0.0 or np.any(np.diff(lam) >= 0):
            raise ValueError(f"{name} must decrease strictly from 1 to 0")
    lam_e = np.concatenate([elec, np.zeros(len(ster) - 1)])
    lam_s = np.concatenate([np.ones(len(elec)), ster[1:]])
    return lam_s, lam_e


def _logsumexp(a: np.ndarray, axis: int) -> np.ndarray:
    peak = np.max(a, axis=axis, keepdims=True)
    return np.squeeze(peak, axis=axis) + np.log(np.sum(np.exp(a - peak), axis=axis))


def mbar(u_kn: np.ndarray, n_k: np.ndarray, max_iterations: int = 5000, tolerance: float = 1e-10) -> np.ndarray:
    """Dimensionless free energies f_k of K states, with f_0 = 0.

    u_kn has shape [K, N]: the reduced energy of each of the N pooled samples
    evaluated at each state. n_k counts the samples drawn from each state.
    Solves the MBAR equations by self-consistent iteration in log space.
    """
    u_kn = np.asarray(u_kn, np.float64)
    n_k = np.asarray(n_k, np.float64)
    if u_kn.ndim != 2 or n_k.shape != (u_kn.shape[0],) or n_k.sum() != u_kn.shape[1]:
        raise ValueError("u_kn must be [states, samples] and n_k must count every sample once")
    f = np.zeros(len(n_k))
    with np.errstate(divide="ignore"):
        log_n = np.log(n_k)  # a state with no samples contributes nothing to the mixture
    for _ in range(max_iterations):
        log_mixture = _logsumexp(log_n[:, None] + f[:, None] - u_kn, axis=0)
        f_new = -_logsumexp(-u_kn - log_mixture[None, :], axis=1)
        f_new -= f_new[0]
        if np.max(np.abs(f_new - f)) < tolerance:
            return f_new
        f = f_new
    return f


def exchange_neighbours(u: np.ndarray, state_of: np.ndarray, n_states: int, parity: int, rng) -> tuple[np.ndarray, int, int]:
    """One sweep of neighbour swaps inside each replicate group.

    u[b, k] is the reduced energy of box b at state k and state_of[b] the state
    box b samples. Boxes are grouped as consecutive blocks of `n_states`; each
    block holds every state once. Pairs (k, k + 1) with k of the given parity
    swap with the Metropolis probability min(1, exp(-delta)). Returns the new
    assignment and the number of accepted and attempted swaps.
    """
    state_of = np.asarray(state_of).copy()
    accepted = attempted = 0
    for start in range(0, len(state_of), n_states):
        boxes = np.arange(start, start + n_states)
        box_at = {int(state_of[b]): int(b) for b in boxes}
        if len(box_at) != n_states:
            raise ValueError("each replicate group must hold every state exactly once")
        for k in range(parity % 2, n_states - 1, 2):
            i, j = box_at[k], box_at[k + 1]
            delta = u[i, k + 1] + u[j, k] - u[i, k] - u[j, k + 1]
            attempted += 1
            if delta <= 0 or rng.random() < np.exp(-delta):
                state_of[i], state_of[j] = k + 1, k
                accepted += 1
    return state_of, accepted, attempted


@dataclass(frozen=True)
class HREXResult:
    """Samples and estimates of one replica-exchange run.

    reduced_energies: [iterations, boxes, states], states: [iterations, boxes]
    (the state each sample was drawn at), volumes: [iterations, boxes] in nm^3,
    free_energies: [replicates, states] in kT with the first state at zero.
    """

    reduced_energies: np.ndarray
    states: np.ndarray
    volumes: np.ndarray
    free_energies: np.ndarray
    swap_acceptance: float
    positions: mx.array
    box: mx.array

    @property
    def decoupling_free_energy(self) -> np.ndarray:
        """Free energy of the last state relative to the first, per replicate, in kT."""
        return self.free_energies[:, -1] - self.free_energies[:, 0]


def run_hrex(
    dynamics: AlchemicalDynamics,
    positions,
    box,
    *,
    iterations: int,
    equilibration_iterations: int = 0,
    steps_per_iteration: int = 250,
    barostat: MonteCarloBarostat | None = None,
    seed: int = 0,
) -> HREXResult:
    """Sample every lambda state with replica exchange and estimate free energies.

    The batch holds replicates x states boxes, grouped by replicate, and the
    dynamics' current `state_of` gives the starting assignment. positions is
    [boxes, atoms, 3] or one [atoms, 3] geometry shared by every box; box is
    [3] or [boxes, 3] orthorhombic lengths in nm. Velocities start from the
    Maxwell-Boltzmann distribution. Each iteration runs `steps_per_iteration`
    steps, then records the reduced energies and attempts swaps; the first
    `equilibration_iterations` are discarded. With a barostat, every box makes a
    volume move each `barostat.frequency` steps and keeps its volume when
    states swap.
    """
    n_states = int(dynamics.lam_s_ladder.shape[0])
    n_boxes = dynamics.B
    if n_boxes % n_states:
        raise ValueError("the batch must hold a whole number of replicates of every state")
    if iterations < 1 or equilibration_iterations < 0 or steps_per_iteration < 1:
        raise ValueError("iterations and steps_per_iteration must be positive")
    replicates = n_boxes // n_states
    kt = KB * dynamics.T

    x = mx.array(positions, dtype=mx.float32)
    if x.ndim == 2:
        x = mx.broadcast_to(x[None], (n_boxes, *x.shape))
    lengths = mx.array(box, dtype=mx.float32)
    if lengths.ndim == 1:
        lengths = mx.broadcast_to(lengths[None], (n_boxes, 3))
    if x.shape != (n_boxes, dynamics.t.n, 3) or lengths.shape != (n_boxes, 3):
        raise ValueError("positions and box do not match the batch")

    def build(at, cell):
        nbr, counts, overflow = dynamics.nlist(at, cell)
        return nbr, counts, mx.any(overflow)

    noise = mx.random.normal(x.shape, key=mx.random.key(seed))
    v = dynamics.rattle_v(x, dynamics.sqrt_kt_m * noise)
    nbr, counts, overflowed = build(x, lengths)
    energy, force = dynamics.forces(x, lengths, nbr, counts)
    rng = np.random.default_rng(seed)
    energies, states, volumes = [], [], []
    accepted = attempted = 0
    frequency = barostat.frequency if barostat is not None else 0
    for iteration in range(equilibration_iterations + iterations):
        for step in range(steps_per_iteration):
            if step % dynamics.nlist_every == 0:
                nbr, counts, flag = build(x, lengths)
                overflowed = overflowed | flag
            x, v, force, energy = dynamics.step(x, v, force, lengths, nbr, counts)
            if frequency and (step + 1) % frequency == 0:
                x, lengths, energy, force, nbr, counts, _ = barostat.step(x, lengths, energy, force, nbr, counts)
            if step % 10 == 9:
                mx.eval(x, v, force, energy)
        if (overflowed | barostat.overflow).item() if barostat is not None else overflowed.item():
            raise ValueError(f"neighbor list overflow with maxnb={dynamics.maxnb}; increase maxnb")
        u = np.asarray(dynamics.reduced_energies_all_states(x, lengths, nbr, counts, kt), np.float64)
        if not np.all(np.isfinite(u)):
            raise FloatingPointError(f"nonfinite reduced energies at iteration {iteration}")
        new_states, n_acc, n_try = exchange_neighbours(u, dynamics.state_of, n_states, iteration, rng)
        accepted += n_acc
        attempted += n_try
        if iteration >= equilibration_iterations:
            energies.append(u)
            states.append(dynamics.state_of.copy())
            volumes.append(np.asarray(lengths, np.float64).prod(axis=1))
        dynamics.set_states(new_states)
        energy, force = dynamics.forces(x, lengths, nbr, counts)

    energies, states = np.array(energies), np.array(states)
    free_energies = []
    for r in range(replicates):
        group = slice(r * n_states, (r + 1) * n_states)
        u_kn = energies[:, group, :].reshape(-1, n_states).T
        drawn = states[:, group].reshape(-1)
        free_energies.append(mbar(u_kn, np.bincount(drawn, minlength=n_states)))
    mx.eval(x, lengths)
    return HREXResult(
        energies, states, np.array(volumes), np.array(free_energies),
        accepted / max(attempted, 1), x, lengths,
    )
