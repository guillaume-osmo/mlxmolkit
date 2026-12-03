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
running NVT. Constraints use the engine's cluster layout (a heavy atom with
its hydrogens, or a rigid three-site molecule), and starting positions
should already satisfy them. Choose a timestep appropriate to
the topology and constraint setup.

## Export a system from OpenMM

`mlxmolkit.md.openmm_export` converts a parameterized OpenMM `System` into
the arrays above. It reads the PME splitting parameter and mesh that OpenMM
selects, so both engines use the same Ewald split, and it can store OpenMM's
energies and forces per term for comparison. OpenMM is needed only for this
step.

```python
from mlxmolkit.md import openmm_export

data = openmm_export.save("prepared_system.npz", system, positions, box_vectors)
```

```sh
python -m mlxmolkit.md.openmm_export system.xml state.xml prepared_system.npz
```

Supported forces are harmonic bonds and angles, periodic torsions and one
PME `NonbondedForce` in an orthorhombic box. Barostats and centre-of-mass
removers are dropped. Constraints must form groups of one heavy atom and its
hydrogens, or rigid three-site molecules such as TIP3P, SPC/E and OPC3
water, where the two O–H bonds and the H–H distance are all fixed. Water
models with virtual sites (four- and five-site models) are not supported.

## Sample at constant pressure

`run_npt` adds Monte Carlo volume moves to the Langevin integrator. Every
box changes volume independently, so a batch gives independent replicas of
one liquid.

```python
from mlxmolkit.md import MonteCarloBarostat, density_kg_m3, run_npt

barostat = MonteCarloBarostat(dynamics, data, pressure_bar=1.0, frequency=25)
run = run_npt(dynamics, barostat, positions, velocities, box, steps=125_000, sample_every=250)
density = density_kg_m3(data["masses"], run.volumes.mean(axis=0))  # one value per replica
```

The result keeps the final positions, velocities and box for continuing the
run. A volume move rescales each molecule about its centre, so constrained
bonds keep their lengths.

## Compute a decoupling free energy

`run_hrex` samples an alchemical path with Hamiltonian replica exchange.
Each box holds one lambda state; the solute is the first `n_solute` atoms.
Charges are scaled away first, then the solute–solvent Lennard-Jones
interaction is removed through a soft core. After every sampling interval
each configuration is evaluated at all states in one batched call,
neighbouring states swap, and MBAR estimates the free energy of every state.

```python
from mlxmolkit.md import Alchemy, AlchemicalDynamics, decoupling_ladder, run_hrex
from mlxmolkit.md import openmm_export

solvent_tail, solute_tail = openmm_export.alchemical_tails(system, box_vectors, n_solute)
alchemy = Alchemy(topology, n_solute, solvent_tail, solute_tail, box)
lam_sterics, lam_electrostatics = decoupling_ladder()
states = np.tile(np.arange(len(lam_sterics)), replicates)
dynamics = AlchemicalDynamics(
    topology, data, alchemy, lam_sterics, lam_electrostatics, states,
    dt_ps=0.004, temperature=298.0, seed=7,
)
result = run_hrex(dynamics, positions, box, iterations=1000, equilibration_iterations=100)
print(result.decoupling_free_energy)  # kT, one value per replicate
```

Pass a `MonteCarloBarostat` built on the same dynamics to sample at constant
pressure. A solvation free energy is the difference between the vacuum and
solvent legs computed with the same charges:
`kT * (vacuum - solvent)`. The replicates of one run start from the same
geometry, so their spread measures sampling noise from that start only.

## Validate the workflow

```sh
python -m pytest -q tests/test_md_trajectory.py tests/test_md_barostat.py
python -m pytest -q tests/test_md_npt.py tests/test_md_free_energy.py tests/test_md_water.py
python -m pytest -q tests/test_md_pair_kernel.py
python -m pytest -q tests/test_md_openmm_reference.py tests/test_md_openmm_export.py
```

The optional OpenMM test compares potential energies, forces and a
deterministic zero-friction trajectory with OpenMM's Reference platform.
The runner's stochastic trajectory uses MLX's random stream.

The constant-pressure test compares an ideal gas with the exact isobaric
volume distribution. The free-energy tests recover analytic harmonic
free energies with MBAR and check the exchange acceptance rule. The export
test rebuilds an OpenMM system holding every supported term, including a
torsion whose phase is neither 0 nor π, and compares energies, forces and
dispersion corrections.
The water tests hold a rigid three-site molecule through thermostatted and
free rotation, and compare a TIP3P box with OpenMM: energy, forces, a short
deterministic trajectory and the constrained geometry. Coordinates are
stored in single precision, but the integrator solves each constraint
cluster relative to its first atom, so a free rigid rotor conserves kinetic
energy to about 0.01 % over three turns wherever it sits in the box.
The pair-kernel test checks that energies and forces do not depend on how
many threads share an atom's neighbour loop.

## Choose a batch size

Every box of a batch advances in the same kernel launches, so throughput
grows with the batch until the device is full. For one small box the cost
of a step is set by how long single threads run, and the real-space kernel
then splits each atom's neighbour loop over eight threads.

Measured on an M4 Pro for 501 TIP3P water molecules (1,503 atoms) at fixed
volume, with a 2 fs step, a 0.9 nm cutoff and PME:

| Boxes | Step (ms) | Simulated time, all boxes (ns/day) |
| ---: | ---: | ---: |
| 1 | 0.33 | 528 |
| 8 | 0.76 | 1,818 |
| 64 | 4.09 | 2,702 |

At 298 K and 1 bar the same box gives a density of 985.5 ± 0.2 kg/m³ from
eight replicas of 1 ns, against 985.7 ± 0.5 kg/m³ from four OpenMM 8.6
replicas of the same system and length. The uncertainties are standard
errors over replicas started from one equilibrated structure.

Two further systems built with OpenFF Sage 2.2 were compared with OpenMM in
the same way. For 250 ethanol molecules (2,250 atoms) the density at 298 K
and 1 bar is 781.9 ± 0.3 kg/m³ from eight replicas, against 782.0 ± 0.5
kg/m³ from four OpenMM replicas. For one ethanol in 500 TIP3P water
molecules, decoupling the ethanol costs 10.31 ± 0.01 kT with `run_hrex`
(four replicates of 16 states, 1 ns per state, at 1 bar) and 10.28 ± 0.05 kT
with OpenMM and openmmtools (four replicates of 16 independent windows of
the same length). With the vacuum leg from OpenMM, 4.19 kT, the hydration
free energy is -15.15 ± 0.03 kJ/mol against -15.08 ± 0.13 kJ/mol. The
energies of both end states and of every Lennard-Jones state agree between
the two codes to 0.02 kJ/mol. At intermediate charge states they scale the
solute's own 1-4 charge terms differently, which changes those energies
but not the free energy between the end states.
