# Molecular dynamics on Apple Silicon

`mlxmolkit.md.run_nvt` runs fixed-volume Langevin dynamics with the existing
Metal PME, real-space, and bonded force kernels. Each box in the batch has
its own coordinates and velocities and shares the same atom order, masses,
and force-field topology. A box is represented by its three orthorhombic
edge lengths.

## Run a trajectory

Prepare the topology and initial geometry before starting the simulation.
The input below is a NumPy archive containing the arrays read by
`Topology.from_npz`, plus initial positions and velocities.

```python
import numpy as np

from mlxmolkit.md import Dynamics, Topology, run_nvt

with np.load("prepared_system.npz") as data:
    positions = data["positions"]       # [replicas, atoms, 3], nm
    velocities = data["velocities"]     # [replicas, atoms, 3], nm/ps
    box = data["box"].diagonal()        # [3], nm
    topology = Topology.from_npz(data)
    dynamics = Dynamics(
        topology, data, B=positions.shape[0], dt_ps=0.002,
        temperature=298.0, friction=1.0, seed=37,
    )

trajectory = run_nvt(dynamics, positions, velocities, box, steps=1000, sample_every=100)
print(trajectory.steps)
print(trajectory.positions.shape)         # [frames, replicas, atoms, 3]
print(trajectory.potential_energies.shape) # [frames, replicas]
```

Energy is in kJ/mol and force is in kJ/mol/nm. Mass is in daltons, friction
is in inverse picoseconds, and temperature is in kelvin. The runner records
the starting and final frames and retains the final velocities and forces
for continuing a simulation. Increase `sample_every` to reduce retained
trajectory memory. Reuse the same `Dynamics` instance to continue its
Langevin random stream.

## Prepare a topology

| Input | Contents |
| --- | --- |
| `box`, `masses`, `constraints` | A diagonal 3×3 reference box, one mass per atom, and an array of constrained atom pairs with target distances. Use shape `(0, 3)` for an unconstrained system. |
| `bond_idx`, `bond_r0`, `bond_k` | Atom pairs and harmonic bond parameters. |
| `angle_idx`, `angle_t0`, `angle_k` | Atom triples and harmonic angle parameters, with angles in radians. |
| `tors_idx`, `tors_n`, `tors_phase`, `tors_k` | Atom quadruples and periodic torsion parameters, with phase in radians. |
| `q`, `sigma`, `eps` | Per-atom charge in elementary-charge units, Lennard-Jones size in nm, and well depth in kJ/mol. |
| `exc_idx`, `exc_qq`, `exc_sigma`, `exc_eps` | Nonbonded exception pairs and their interaction parameters. |
| `cutoff`, `switch`, `pme_alpha`, `pme_grid`, `e_disp` | Real-space cutoff and switching distance in nm, PME splitting parameter in inverse nm, three PME mesh dimensions, and the dispersion correction at the reference volume. |

Use zero-based atom indices. Empty index arrays must retain their column
count. Prepare the parameterized system and any required solvent before
running NVT. Constraints use the engine's X–H cluster layout, and starting
positions should already satisfy them. Choose a timestep appropriate to
the topology and constraint setup.

## Validate the workflow

```sh
python -m pytest -q tests/test_md_trajectory.py tests/test_md_barostat.py
python -m pytest -q tests/test_md_openmm_reference.py
```

The optional OpenMM test compares potential energies, forces and a
deterministic zero-friction trajectory with OpenMM's Reference platform.
The runner's stochastic trajectory uses MLX's random stream.
