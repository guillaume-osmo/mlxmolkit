"""Fixed-volume trajectories for the batched Langevin integrator."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import mlx.core as mx
import numpy as np

from .integrator import Dynamics


@dataclass(frozen=True)
class NVTState:
    """One complete integration state with arrays ordered by box and atom."""

    positions: mx.array
    velocities: mx.array
    forces: mx.array
    potential_energy: mx.array


@dataclass(frozen=True)
class NVTTrajectory:
    """Sampled positions [frames, boxes, atoms, 3] and energies [frames, boxes]."""

    steps: tuple[int, ...]
    positions: mx.array
    potential_energies: mx.array
    final_state: NVTState
    neighbor_list_rebuilds: int


def run_nvt(
    dynamics: Dynamics,
    positions,
    velocities,
    box,
    *,
    steps: int,
    sample_every: int = 1,
) -> NVTTrajectory:
    """Run batched Langevin MD in fixed orthorhombic boxes.

    Input positions and velocities have shape [boxes, atoms, 3] and use nm
    and nm/ps. Energies are in kJ/mol and forces in kJ/mol/nm. The box takes a
    shared [3] vector of side lengths or separate [boxes, 3] lengths.
    Coordinates stay unwrapped. The initial
    and final states are always sampled. Steps use the supplied dynamics'
    timestep, thermostat, and random stream. To continue a run, pass its
    final positions and velocities with the same Dynamics instance.

    The neighbor list is rebuilt at least every `dynamics.nlist_every`
    steps and sooner if an atom moves by half the skin since the last build.
    Checking displacement and overflow synchronizes the device.
    """
    if isinstance(steps, bool) or not isinstance(steps, Integral) or steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    if isinstance(sample_every, bool) or not isinstance(sample_every, Integral) or sample_every < 1:
        raise ValueError("sample_every must be a positive integer")
    cadence = dynamics.nlist_every
    if isinstance(cadence, bool) or not isinstance(cadence, Integral) or cadence < 1:
        raise ValueError("dynamics.nlist_every must be a positive integer")
    if not np.isfinite(dynamics.skin) or dynamics.skin < 0:
        raise ValueError("dynamics.skin must be finite and nonnegative")
    if isinstance(dynamics.maxnb, bool) or not isinstance(dynamics.maxnb, Integral) or dynamics.maxnb < 1:
        raise ValueError("dynamics.maxnb must be a positive integer")
    if not np.isfinite(dynamics.dt) or dynamics.dt <= 0:
        raise ValueError("dynamics timestep must be finite and positive")
    if not np.isfinite(dynamics.t.cutoff) or dynamics.t.cutoff <= 0:
        raise ValueError("force cutoff must be finite and positive")

    shape = (dynamics.B, dynamics.t.n, 3)
    x = mx.array(positions, dtype=mx.float32)
    v = mx.array(velocities, dtype=mx.float32)
    lengths = mx.array(box, dtype=mx.float32)
    if x.shape != shape or v.shape != shape or not all(shape):
        raise ValueError(f"positions and velocities must have shape {shape} with nonempty boxes")
    if lengths.shape == (3,):
        lengths = mx.broadcast_to(lengths, (dynamics.B, 3))
    if lengths.shape != (dynamics.B, 3):
        raise ValueError("box must contain orthorhombic side lengths with shape (3,) or (boxes, 3)")
    if not (mx.all(mx.isfinite(lengths)) & mx.all(lengths > 0)
            & mx.all(lengths >= 2 * dynamics.t.cutoff)).item():
        raise ValueError("box lengths must be finite, positive, and at least twice the force cutoff")
    if not (mx.all(mx.isfinite(x)) & mx.all(mx.isfinite(v))).item():
        raise ValueError("positions and velocities must be finite")

    def build(at):
        nbr, counts, overflow = dynamics.nlist(at, lengths)
        if mx.any(overflow).item():
            raise ValueError(f"neighbor list overflow with maxnb={dynamics.maxnb}; increase maxnb")
        return nbr, counts

    nbr, counts = build(x)
    energy, force = dynamics.forces(x, lengths, nbr, counts)
    positions_out = [x]
    energies_out = [energy]
    sampled_steps = [0]
    ref = x
    rebuilt_at = 0
    rebuilds = 1
    limit2 = (dynamics.skin / 2) ** 2
    initial_key = dynamics.key
    try:
        for i in range(1, steps + 1):
            x, v = dynamics._advance(x, v, force)
            finite = mx.all(mx.isfinite(x)) & mx.all(mx.isfinite(v))
            due = i - rebuilt_at >= cadence or not dynamics.skin
            if due:
                if not finite.item():
                    raise ValueError(f"nonfinite positions or velocities at MD step {i}")
            else:
                displacement = x - ref
                # The distance between two particles can shrink by at most
                # the sum of their individual displacements from the build.
                within_skin = mx.all(mx.sum(displacement * displacement, axis=-1) < limit2)
                # Keep finite and skin checks in one device synchronization.
                if not (finite & within_skin).item():
                    if not finite.item():
                        raise ValueError(f"nonfinite positions or velocities at MD step {i}")
                    due = True
            if due:
                nbr, counts = build(x)
                ref = x
                rebuilt_at = i
                rebuilds += 1
            energy, force = dynamics.forces(x, lengths, nbr, counts)
            if i % sample_every == 0 or i == steps:
                positions_out.append(x)
                energies_out.append(energy)
                sampled_steps.append(i)
        trajectory = NVTTrajectory(
            tuple(sampled_steps), mx.stack(positions_out), mx.stack(energies_out),
            NVTState(x, v, force, energy), rebuilds,
        )
        if not (mx.all(mx.isfinite(trajectory.potential_energies)) & mx.all(mx.isfinite(force))).item():
            raise ValueError("MD produced nonfinite potential energies or final forces")
        mx.eval(trajectory.positions, x, v, dynamics.key)
        return trajectory
    except Exception:
        dynamics.key = initial_key
        raise
