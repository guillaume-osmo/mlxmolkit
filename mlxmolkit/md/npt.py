"""Constant-pressure trajectories: Langevin dynamics with Monte Carlo volume moves."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import mlx.core as mx
import numpy as np

from .barostat import MonteCarloBarostat
from .integrator import Dynamics

AVOGADRO = 6.02214076e23


@dataclass(frozen=True)
class NPTTrajectory:
    """Sampled box lengths [frames, boxes, 3] (nm), potential energies and
    kinetic temperatures [frames, boxes], and the final integration state."""

    steps: tuple[int, ...]
    box_lengths: np.ndarray
    potential_energies: np.ndarray
    temperatures: np.ndarray
    positions: mx.array
    velocities: mx.array
    box: mx.array
    move_acceptance: np.ndarray

    @property
    def volumes(self) -> np.ndarray:
        """Box volumes [frames, boxes] in nm^3."""
        return self.box_lengths.prod(axis=-1)


def density_kg_m3(masses, volumes) -> np.ndarray:
    """Mass density in kg/m^3 from atomic masses (daltons) and volumes (nm^3)."""
    total = float(np.asarray(masses, np.float64).sum())
    return total / AVOGADRO / np.asarray(volumes, np.float64) * 1e24


def run_npt(
    dynamics: Dynamics,
    barostat: MonteCarloBarostat,
    positions,
    velocities,
    box,
    *,
    steps: int,
    sample_every: int = 250,
) -> NPTTrajectory:
    """Run batched Langevin MD with one volume move per box every `barostat.frequency` steps.

    positions and velocities are [boxes, atoms, 3] in nm and nm/ps; box holds
    orthorhombic lengths as [3] or [boxes, 3]. Every box changes volume
    independently, so the batch gives independent replicas of one system.
    The first frame is recorded after `sample_every` steps. To continue a run,
    pass the returned positions, velocities and box with the same dynamics and
    barostat.
    """
    if isinstance(steps, bool) or not isinstance(steps, Integral) or steps < 1:
        raise ValueError("steps must be a positive integer")
    if isinstance(sample_every, bool) or not isinstance(sample_every, Integral) or sample_every < 1:
        raise ValueError("sample_every must be a positive integer")
    shape = (dynamics.B, dynamics.t.n, 3)
    x = mx.array(positions, dtype=mx.float32)
    v = mx.array(velocities, dtype=mx.float32)
    lengths = mx.array(box, dtype=mx.float32)
    if lengths.shape == (3,):
        lengths = mx.broadcast_to(lengths, (dynamics.B, 3))
    if x.shape != shape or v.shape != shape or lengths.shape != (dynamics.B, 3):
        raise ValueError(f"positions and velocities must have shape {shape} and box (3,) or (boxes, 3)")

    def build(at, cell):
        nbr, counts, overflow = dynamics.nlist(at, cell)
        return nbr, counts, mx.any(overflow)

    nbr, counts, overflowed = build(x, lengths)
    energy, force = dynamics.forces(x, lengths, nbr, counts)
    frames, boxes, energies, temperatures = [], [], [], []
    for step in range(1, steps + 1):
        if step % dynamics.nlist_every == 0:
            nbr, counts, flag = build(x, lengths)
            overflowed = overflowed | flag
        x, v, force, energy = dynamics.step(x, v, force, lengths, nbr, counts)
        if step % barostat.frequency == 0:
            x, lengths, energy, force, nbr, counts, _ = barostat.step(x, lengths, energy, force, nbr, counts)
        if step % sample_every == 0 or step == steps:
            temperature = dynamics.kinetic_temperature(v)
            mx.eval(x, v, force, energy, lengths, temperature)
            if (overflowed | barostat.overflow).item():
                raise ValueError(f"neighbor list overflow with maxnb={dynamics.maxnb}; increase maxnb")
            if not (mx.all(mx.isfinite(energy)) & mx.all(mx.isfinite(x))).item():
                raise FloatingPointError(f"nonfinite energies or positions at MD step {step}")
            frames.append(step)
            boxes.append(np.asarray(lengths, np.float64))
            energies.append(np.asarray(energy, np.float64))
            temperatures.append(np.asarray(temperature, np.float64))
        elif step % 10 == 0:
            mx.eval(x, v, force)
    return NPTTrajectory(
        tuple(frames), np.array(boxes), np.array(energies), np.array(temperatures),
        x, v, lengths, barostat.acceptance(),
    )
