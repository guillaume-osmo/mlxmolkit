# nvMolKit release bug audit

Reviewed the nine releases from v0.1.0 through v0.8.0 against MLXMolKit
public `main` at `7ffafa7`. CUDA-only behavior and APIs absent from this
checkout have no direct patch here. Existing RDKit-compatible numerical and
stereochemistry paths are the reference for shared features.
[NVIDIA release history](https://github.com/NVIDIA-BioNeMo/nvMolKit/releases)

| Release | Evaluation on MLXMolKit |
| --- | --- |
| v0.1.0 | Initial release. It lists no separate bug fixes. |
| v0.2.0 | Fixed host packing of strided arrays, similarity indexing width, and oversized fingerprint handling in tiled neighbor search. RDKit owns Morgan fingerprint calculation and its CPU exception behavior. |
| v0.3.0 | Preserved existing Metal batch execution and tested seeded retries. Native Metal now checks completion before consuming a result. CUDA stream and host-buffer ownership reports concern the CUDA backend. |
| v0.4.0 | The CUDA stream race and CUDA target detection have no shared implementation. This checkout uses RDKit for molecule input and does not ship nvMolKit's SMARTS backend. |
| v0.5.0 | Fixed CSR overflow and ignored Butina tiling overrides. Added empty-input handling. The CUDA graph, substructure, and UFF fixes have no counterpart here. |
| v0.5.1 | Morgan remains RDKit-based, so CUDA molecule buckets and multi-round GPU fingerprint workers are absent. Fixed the ignored chirality argument in MLXMolKit's RDKit generator branch. TFD and the NVIDIA wheel path are absent. |
| v0.6.0 | The existing Butina implementation already handles both RDKit ordering modes. Existing ETK high-fold torsion gradient and RDKit field tests verify the shared numerical behavior. Seeded conformers already isolate untypable MMFF molecules. The CUDA MMFF race is not a shared code path. |
| v0.7.0 | Preserved the existing conformer retry and stereochemistry logic. Corrected the RDKit patch-level warning and test gate for the ring double-bond bounds fix. A 10,000-ratio MLX Metal division probe matched NumPy float32 rounding on the test Mac. |
| v0.8.0 | Widened similarity and neighbor buffer indexing, added guarded native allocation and command completion, and made failed native initialization retryable. Existing tests verify seeded conformer generation and results in input order. CUDA-specific memory and stream failures, UFF inversion, TFD, force-field constraints, and the upstream device descriptor API have no corresponding implementation in this checkout. |

The legacy Tanimoto API continues to return zero for two empty fingerprints,
matching the RDKit build used to validate this checkout. The wide-offset test
exercises the transition across `INT32_MAX` without allocating billions of
neighbors. CUDA-specific wheel details and GPU throughput claims require
their respective runtime environments.

## Applicable open reports checked separately

- Empty cross-similarity and dimension-aware Metal dispatch received direct
  fixes. Fingerprint widths, empty tiles, and rectangular outputs are checked
  in the regression suite. [nvMolKit #463](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/463) ·
  [#464](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/464)
- A one-atom and two-atom conformer smoke test passed with the existing
  coordinate projection. Seeded retry and final stereochemistry checks were
  exercised with RDKit 2026.03.5. [nvMolKit #467](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/467)
- MMFF stretch-bend uses RDKit's unit conversion in the CPU, MLX, and Metal
  paths. The existing Metal electrostatic gradient guards zero separation,
  and a non-finite optimization result now keeps the input conformer's
  coordinates and reports the failure. [RDKit stretch-bend source](https://github.com/rdkit/rdkit/blob/Release_2026_03_5/Code/ForceField/MMFF/StretchBend.cpp) ·
  [nvMolKit #470](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/470) ·
  [#436](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/436)
- MMFF workspace sizes and conformer controls now fail explicitly before
  invalid inputs or oversized Hessian offsets reach Metal. [nvMolKit #471](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/471) ·
  [#473](https://github.com/NVIDIA-BioNeMo/nvMolKit/issues/473)

## Feature gaps in this branch

| Area | nvMolKit capabilities still missing from public MLXMolKit |
| --- | --- |
| Fingerprints and retrieval | GPU Morgan fingerprint generation, packed-bit cosine and Atom-Atom Path similarity, and the exact top-k fingerprint index with popcount pruning. MLXMolKit provides RDKit Morgan generation, Metal Tanimoto, and dense-vector cosine. |
| Clustering and diversity | BitBIRCH, fingerprint k-means, directed sphere exclusion, Leader and MaxMin selection, and GPU-resident cluster assignment. MLXMolKit computes Butina neighbors on Metal and assigns clusters on CPU. |
| Molecular graph search | Batched GPU SMARTS matching, the persistent GPU substructure library, and batched maximum common substructure (MCS) search. |
| Conformer and force-field workflows | Native ETKDGv4 Gaussian torsions and RDKit's all-in-one refinement path, device-side conformer results and pruning, batched TFD and conformer RMSD, GPU UFF, FIRE minimization, and the constrained, per-molecule batch force-field API. The xTB-side RDKit conformer helper already supports CPU RMSD pruning. |
| Descriptors and execution | The fused 3D descriptor batch API, including DCLV and legacy RDKit EEM, plus the unified autotuner and execution controls. The GPU eEEM and ePEOP models added here use the published extended parameterizations. |

[NVIDIA release history](https://github.com/NVIDIA-BioNeMo/nvMolKit/releases)
