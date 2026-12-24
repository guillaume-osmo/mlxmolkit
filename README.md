# mlxmolkit

**GPU-accelerated molecular toolkit for Apple Silicon** — a port of
[nvMolKit](https://github.com/NVIDIA-Digital-Bio/nvMolKit) (CUDA) to Apple Metal
via [MLX](https://github.com/ml-explore/mlx), extended with semi-empirical
quantum chemistry.

## What's in the box

| Area | What it does | Entry point |
|---|---|---|
| **Conformers** | ETKDG on Metal: DG (4D) → ETK (3D) → MMFF94, 8 ETKDG variants, N×k parallel. Every returned conformer passed RDKit's embedding checks (chirality, E/Z, tetrahedral centres, linear double bonds) on its final coordinates; rejected attempts are resampled like `EmbedMultipleConfs`. Not bit-identical to RDKit (own random streams, float32 minimisers) | `generate_conformers_nk` |
| **Clustering** | Morgan FP → Tanimoto → Butina, at 150k+ molecules with divide-and-conquer memory | `butina_tanimoto_mlx` |
| **Molecular dynamics** | Batched Langevin trajectories at fixed volume or pressure, alchemical free energies by replica exchange, and import of OpenMM systems | [`mlxmolkit.md`](docs/MOLECULAR_DYNAMICS.md) |
| **NDDO semi-empirical** | MNDO, RM1, AM1, PM3, PM6, PM7 and corrected variants; scalar and batched SCF, gradients/geometry optimization | `mlxmolkit.nddo` |
| **xTB** | GFN0/1/2 and g-xTB energies, analytical gradients, ANCOPT geometry optimization, ALPB water solvation | `mlxmolkit.xtb` |
| **COSMO / COSMO-RS** | σ-profiles, σ-potentials, activity coefficients, solubility in solvent mixtures | `mlxmolkit.xtb` (σ), `mlxmolkit.cosmo` (ddCOSMO) |
| **Similarity & descriptors** | ERG fingerprints, dense cosine, openCHEESE-like overlays and embeddings, Connolly surfaces, dipole atom features | top-level exports |

Measured tables — throughput, memory scaling, quality vs RDKit — are in
**[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

### openCHEESE-like similarity

MLXMolKit draws on ideas from the CHEESE papers for 3D similarity and for
learning embeddings from shape and electrostatic scores. This independent
implementation makes no claim to reproduce the original CHEESE software,
models or scores exactly. The rigid overlay uses Gaussian shape overlap,
ESP-Sim electrostatics and principal-axis starts familiar from ROCS and
Roshambo. The embedding model is a separate component.

The [GPU overlay benchmark](SPEED_AUDIT.md) measures rigid alignment of
supplied conformers. It excludes conformer generation and embedding inference.
`align_cheese_batch` defaults to `fused_state`, which keeps the original
pose arithmetic and uses Metal for solver state updates. Pass
`backend="fused"` to use the previous default. The more aggressive
`fused_metal` remains opt-in because it can select different poses.

## Install

```bash
pip install mlxmolkit-rdkit
```

RDKit is needed for molecular input:

```bash
conda install -c conda-forge rdkit
pip install mlxmolkit-rdkit
```

**Requirements:** macOS on Apple Silicon (M1–M4).

## Quick start

```python
from mlxmolkit import generate_conformers_nk, butina_tanimoto_mlx
import mlx.core as mx

# 3D conformers — N molecules x k conformers, one GPU batch
result = generate_conformers_nk(
    smiles_list=["c1ccccc1", "CC(=O)O", "CC(=O)Oc1ccccc1C(=O)O"],
    n_confs_per_mol=10,
    run_mmff=True,
)

# Clustering — 150k+ molecules
clusters = butina_tanimoto_mlx(mx.array(fp_bytes), cutoff=0.4)

# Semi-empirical SCF
from mlxmolkit.nddo import nddo_energy
e = nddo_energy(atoms=[8, 1, 1], coords=[[0,0,0], [0.97,0,0.93], [-0.97,0,0.93]],
                method="PM6_D")

# xTB
from mlxmolkit.xtb import gfn2_energy, ancopt
e = gfn2_energy(atoms, coords)
```

---

## Read this before you benchmark it

### Packed Metal MMFF and RDKit

For 2,500 identical ETKDG starts on an M3 Max, packed Metal BFGS took
**300 ms** versus **550 ms** for RDKit on 14 threads. Independent RDKit
rescoring found **2,441 of 2,500** Metal endpoints within 0.1 kcal/mol of
RDKit's energy. RDKit reached lower residual gradients.

The [benchmark and reproduction command](docs/BENCHMARKS.md#packed-metal-mmff-vs-rdkit)
include both accuracy measures and preserve the earlier fused gradient-descent
results as a separate historical comparison.

### Three ways to measure this wrong

1. **`mmff_optimize_batch(mol, conf_ids)` batches the conformers of *one*
   molecule** — batch width ~10, which measures kernel dispatch overhead rather
   than throughput. The packed benchmark calls `mmff_minimize_nk` on all
   starting conformers in one batch.
2. **`MMFFOptimizeMoleculeConfs` optimizes in place.** Reusing molecules across
   methods measures "re-converge something already at a minimum", which inflates
   whichever method runs second *and* its apparent accuracy. Always take a fresh
   `Chem.Mol(m)` per method.
3. **Benchmark on a quiet box.** A loaded machine flatters the GPU path against
   a 14-thread CPU baseline.

### Other choices that matter

| Choice | Use | Because |
|---|---|---|
| BFGS vs L-BFGS | **BFGS** below ~150 atoms (with H) | Better curvature ⇒ fewer iterations. Memory is O(n²) in the dense Hessian, so L-BFGS only wins when that exceeds ~1 MB/conformer. The pipeline auto-switches at 150+ (`mmff_use_lbfgs=None`) |
| Explicit hydrogens | **Always** — the pipeline calls `AddHs` for you | DG constraints are more complete and the bond/angle/torsion terms are fully defined; convergence is materially better |
| Batch size | Largest that fits (auto-sized by default) | Fewer kernel launches: 1,610 conf/s at batch 100 → 4,442 at batch 1000+ |
| Iterations | Auto (`dg_max_iters=0`) | Scales as `base + scale · max(n_atoms, √n_constraints)`; small molecules exit early via in-kernel TOLX/gradient checks |
| MMFF variant | `MMFF94s` for conjugated/aromatic | Softer torsion barriers |

---

## Semi-empirical NDDO

Native SCF has no external MOPAC, PYSEQM, or PyTorch runtime dependency.
See [MOPAC port status](docs/MOPAC_PORT_STATUS.md) for validation and remaining ports.

| Method | Current parameter coverage / behavior |
|---|---|
| MNDO | H, C, N, O, F, Si, P, S, Cl, Br, I; scalar and MLX batch |
| RM1 | H, C, N, O, F, P, S, Cl, Br, I |
| AM1 | H, C, N, O, F, Si, P, S, Cl, Br, I |
| PM3 | 25 elements in `get_params('PM3')` |
| PM7 | 40 elements, including Sc–Cu; closed-shell scalar and MLX batch, complete correction energy/gradient |
| PM6 | 60 elements: the main group, Zn, Cd, Hg and the transition metals Sc–Cu, Y–Ag, La and Lu–Au; closed-shell. Molecules with transition metals are solved one at a time on the CPU, with a search for the lowest SCF state |
| PM6_D | Alias for PM6; `PM6_SP` is not a registered method |
| PM6-ORG | Its own 18 elements: H, C, N, O, F, Na, Mg, P, S, Cl, K, Ca, Fe, Co, Zn, Se, Br, I; core repulsion, dispersion, hydrogen bonds and gradient of OpenMOPAC. Molecules with Fe or Co are solved one at a time on the CPU, like the metals of PM6 |
| AM1\* / RM1\* | H, C, N, O geometry-corrected variants |
| PM6-D3 / PM6-D3H4 / PM6-D3H4X | PM6 SCF with post-SCF energy corrections |

Parameter coverage does not imply equal validation across all elements.
Native NDDO uses current OpenMOPAC CODATA physical constants. PM7 and PM6-ORG
include their point-charge transition, dispersion, hydrogen bonding and geometry
corrections in both `energy_eV` and the optimization gradient.

PM5 is unavailable: OpenMOPAC does not ship its proprietary implementation.
The geometry-dependent heat corrections of PM6 and its D3/H4/X variants still need
their matching optimization gradients; the current optimizer differentiates `energy_eV`.

- **Full d-orbital support** — P, S, Cl (qn=3) and Br (qn=4) via the 22-integral
  local frame, rotated to the molecular frame with Wigner D-matrices. Covers YH,
  YX and YY pair types.
- **Current MOPAC constants** — all NDDO integral paths share CODATA values.
  Energy, charge, correction, and gradient comparisons against MOPAC are tested;
  see [PM7 validation](docs/PM7_PORT.md) for scope and numerical limits.
- **DIIS + adaptive damping** — converges on hard cases (CCl₄, SF₆, DMSO) where
  plain mixing freezes in the wrong basin.

```python
from mlxmolkit.nddo import (
    nddo_energy, nddo_energy_batch,            # SCF
    nddo_gradient, nddo_optimize, nddo_optimize_batch,   # forces + geometry
    pm6_d3h4_correction, d3_energy, h4_energy, hh_repulsion,
    METHOD_PARAMS, get_params, ElementParams,
)
```

Bit-exact primitives vendored from PYSEQM live in
`mlxmolkit.nddo._pyseqm_port` (`diatom_overlap_matrixD`,
`two_elec_two_center_int`, `qn_int`, `qnD_int`).

## xTB and COSMO-RS

`mlxmolkit.xtb` exposes 51 public functions. The main groups:

| Group | Functions |
|---|---|
| Energies | `gfn0_energy`, `gfn1_energy`, `gfn2_energy`, `gxtb_energy` |
| Gradients | `gfn0_gradient`, `gfn1_gradient(_analytical)`, `gfn2_gradient(_analytical)`, `gxtb_energy_gradient` |
| Geometry optimization | `ancopt`, `gxtb_optimize_geometry`, `gfn2_alpb_water_optimize(_batch)` |
| Water solvation (ALPB) | `gfn2_energy_alpb_water`, `alpb_water_correction(_native)`, `gfn2_alpb_water_singlepoint` |
| σ-profiles | `sigma_profile_histogram`, `sigma_profile_klamt`, `klamt_average_sigmas`, `CosmoSegments`, `parse_xtb_cosmo`, `write_cosmo_file` |
| σ-potentials | `sigma_potential`, `sigma_potential_from_arrays`, `sigma_potential_ensemble`, `cosmors_sigma_potential_auto` |
| COSMO-RS | `make_cosmors`, `activity_coefficients`, `ActivityResult`, `OPENCOSMORS25A_PARAMS` |
| Solubility | `ideal_solid_solubility_ln_x`, `solubility_in_solvent_mixture`, `solute_solvent_mixture_x`, `estimate_delta_h_fusion_walden` |
| Tiered / hybrid | `hybrid_gxtb_gfn2_cosmo(_from_smiles)`, `tiered_gxtb_orca_cosmors(_from_smiles)`, `tiered_multiconformer_gxtb_orca`, `orca_cosmors_singlepoint` |

`mlxmolkit.cosmo` holds the ddCOSMO implementation itself (cavity construction,
Lebedev grids, spherical harmonics, σ-profiles). It exports no `__all__` — treat
it as internal to the σ-profile path rather than a stable API.

## Conformers and clustering

```python
from mlxmolkit.conformer_pipeline_v2 import generate_conformers_nk

result = generate_conformers_nk(
    smiles_list=[...],
    n_confs_per_mol=50,
    variant="ETKDGv3",          # DG, KDG, ETDG, ETDGv2, ETKDG, ETKDGv2, ETKDGv3, srETKDGv3
    run_mmff=True,
    mmff_variant="MMFF94",      # or MMFF94s
    mmff_use_lbfgs=False,       # None = auto-switch at 150+ atoms
    max_confs_per_batch=500,    # divide-and-conquer; auto-sized by default (result unchanged)
    seed=42,                    # same seed -> same conformers, whatever the batching
)
m = result.molecules[0]
m.positions_3d                  # up to k accepted conformers; none if the stereo is impossible
m.n_attempted, m.n_failed_by_cause   # e.g. 4, {"CHECK_TETRAHEDRAL_CENTERS": 1}
m.mmff_applied, m.mmff_error         # MMFF is skipped per molecule it cannot type
```

An attempt is accepted only if it passes RDKit's embedding checks
(`mlxmolkit.conformer_gate`): after the DG minimisation, after ETK, and again
after MMFF, which runs after RDKit's last check and can still invert a centre.
Three checks are added that RDKit does not need: the configuration perceived
from the 3D coordinates must be the specified one, no bond angle above 175°
at an sp2/sp3 atom, and no bond far
outside its bounds-matrix window. Molecules short of k get new attempts from
fresh random starts, in bounded rounds (`max_attempts`, default RDKit's
10 × atoms per conformer; `max_rounds`). `return_failed=True` also returns the
rejected attempts with their `fail_cause`, for debugging.

To require a converged MMFF minimum, set a maximum absolute force component
in kcal/mol/Å. The limit uses the unscaled float32 gradient at the returned
coordinates. An independent double-precision evaluation can differ slightly.

```python
result = generate_conformers_nk(
    ["CCO", "COc1ccccc1"], n_confs_per_mol=4,
    variant="ETKDGv3", run_mmff=True, mmff_max_force=0.005, seed=42,
)
for mol in result.molecules:
    print(mol.max_abs_force, mol.n_failed_by_cause, mol.mmff_error)
```

This option requires convergence through DG, fourth-dimension collapse, ETK
when enabled, and MMFF. MMFF may repair intermediate bond lengths and bent
centres that became nearly linear. All final geometry checks still apply.
Failed attempts use the existing bounded MLX retries. Check the returned
count against `mol.n_requested`. Missing MMFF parameters yield no conformers
for that molecule and a reason in `mmff_error`.

Omitting `mmff_max_force` keeps geometry-based acceptance and the scaled
solver tolerance. With either policy, the low-level `mmff_minimize_nk` can
return final unscaled gradients via `return_gradients=True`. Its corresponding
absolute tolerance argument is `max_force_tol`.

Use RDKit ≥ 2026.03.5 for conformer generation with stereospecified ring double bonds. Earlier releases give the cis
1-4 pairs across a stereo double bond in a ring (humulene-type terpenes,
macrocycles) the trans bounds window, so those molecules embed with the wrong
E/Z almost every time and are resampled at length — RDKit's own embedder
included; `generate_conformers_nk` warns when that applies.

Clustering, low-level:

```python
from mlxmolkit import (
    fp_uint8_to_uint32, fused_neighbor_list_metal,
    tanimoto_neighbors_blockwise, butina_from_neighbor_list_csr,
)

fp_u32 = fp_uint8_to_uint32(mx.array(fp_bytes))
offsets, indices = fused_neighbor_list_metal(fp_u32, cutoff=0.4)   # N <= 100k
offsets, indices = tanimoto_neighbors_blockwise(fp_u32, cutoff=0.4)  # 150k+
result = butina_from_neighbor_list_csr(offsets, indices, N, cutoff=0.4)
```

Example scripts:

```bash
python examples/conf3d_example.py --n-mols 1000 --n-confs 10 --mmff
python examples/conf3d_example.py --smiles "c1ccccc1" "CC(=O)O" --n-confs 50 --mmff
```

## Architecture

### Conformer generation (N × k parallel)

```
SMILES x N
    |
[RDKit CPU] Extract params ONCE per molecule
    |
[Pack] SharedConstraintBatch (conf_to_mol indirection, ~50% memory saved)
    |
+-- Stage 1: DG minimize (4D, Metal TPM=32) ----------+
|   One threadgroup per conformer                      |
|   L-BFGS in-kernel, GPU-parallel line search         |
+-------------------------------------------------------+
    |
[Checks] RDKit DG-stage checks (energy, tetrahedral centres, chirality)
    |
[Collapse 4D -> 3D] re-minimise with a heavy 4th-dim penalty, drop 4th coordinate
    |
+-- Stage 2: ETK minimize (3D, Metal TPM=32) ---------+
|   CSD torsion + improper + 1-2/1-3/1-4 distance      |
|   1-2/1-3 restrained to each conformer's own DG     |
+-------------------------------------------------------+
    |
[Checks] RDKit final checks + perceived stereo, linear angles, bond lengths
    |
+-- Stage 3: MMFF94 optimize (Metal, in-kernel) ------+
|   7 terms: bond, angle, stretch-bend, OOP,           |
|   torsion, vdW, electrostatic. BFGS or L-BFGS        |
+-------------------------------------------------------+
    |
[Checks] final checks again on the MMFF minimum
    |
Accepted conformers; molecules still short of k -> new attempts, next round
```

DG constraints are shared across the conformers of a molecule via `conf_to_mol`
indirection, which is where the ~50% memory saving comes from. ETK carries one
constraint set per conformer, because its 1-2 and 1-3 references are that
conformer's own DG distances.

### Clustering (divide-and-conquer for 150k+)

```
Morgan FP (RDKit CPU) -> uint8 -> uint32 packing
        |
+-- N <= 100k: fused Metal kernel, single dispatch, no NxN matrix
+-- N >  100k: blockwise D&C, tile both dims (auto-sized),
|              mx.eval() between tiles to free GPU
        |
Butina greedy (CPU, numpy CSR) -> clusters
```

## Tests

```bash
pip install -e .
python setup.py build_ext --inplace   # C++ extensions used by g-xTB
(cd metal && xcrun -sdk macosx metal -c fused_tanimoto.metal -o fused_tanimoto.air \
  && xcrun -sdk macosx metallib fused_tanimoto.air -o fused_tanimoto.metallib \
  && clang++ -O2 -std=c++17 -shared -framework Metal -framework Foundation \
     -o libfused_metal.dylib fused_pipeline.mm)   # native Metal Butina pipeline
pytest tests/ -v
```

1,604 tests across 119 files. Without the two build steps, the g-xTB tests that
need the C++ extension and the native-Metal Butina test fail; everything else
runs from a plain install.

## References

- [nvMolKit](https://github.com/NVIDIA-Digital-Bio/nvMolKit) — NVIDIA's CUDA implementation (Apache 2.0)
- [PYSEQM](https://github.com/lanl/PYSEQM) — LANL semi-empirical reference (BSD-3); the NumPy port in `mlxmolkit/nddo/_pyseqm_port/` is a mechanical torch→numpy translation of selected modules
- [RDKit blog: Butina clustering with nvMolKit](https://greglandrum.github.io/rdkit-blog/posts/2026-02-28-nvmolkit-clustering.html)
- [MLX](https://github.com/ml-explore/mlx) — Apple's ML framework with Metal kernel support
- [MMFF94](https://doi.org/10.1002/(SICI)1096-987X(199604)17:5/6<490::AID-JCC1>3.0.CO;2-P) — Halgren, *J. Comput. Chem.* 1996
- [Butina, D. (1999)](https://doi.org/10.1021/ci9803381)

## Acknowledgements

Portions of the PM6_D / SCF / TETCI development were assisted by Claude
(Anthropic). All commits are authored by the maintainer; Claude was used as a
research and refactoring aide.
