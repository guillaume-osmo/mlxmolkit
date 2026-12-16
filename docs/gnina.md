# GNINA CrossDock CNN on MLX

This experimental port supports two GNINA 1.3 checkpoints with the same
architecture and input channels. Choose one for each inference run.
Use precomputed grids or build them on CPU from pretyped GNINA records.
Raw PDB/SDF atom typing, pose generation, docking search and GNINA's full
default ensemble remain outside this port.
Weights are downloaded separately. See the [upstream repository](https://github.com/gnina/gnina/tree/b2f76126541660cbf8ff7730fe47638049659574) for terms.

## CrossDock and distilled fast weights

GNINA's [`--cnn fast` selector](https://github.com/gnina/gnina/blob/b2f76126541660cbf8ff7730fe47638049659574/gninasrc/lib/cnn_torch_scorer.cpp)
uses `all_default_to_default_1.3_1.pt`. This is a student distilled from the
Default2018 ensemble. Both variants run the same amount of computation in
MLX. The name `fast` refers to the upstream alternative to ensemble scoring.

From the repository root, with PyTorch installed for conversion and verification,
run the commands for the checkpoint of interest or both for the full comparison.

```sh
models=https://raw.githubusercontent.com/gnina/gnina/b2f76126541660cbf8ff7730fe47638049659574/gninasrc/lib/models
curl -fL "$models/crossdock_default2018_1.3.pt" -o crossdock.pt
python tools/convert_gnina.py crossdock.pt crossdock.npz --variant crossdock
curl -fL "$models/all_default_to_default_1.3_1.pt" -o fast.pt
python tools/convert_gnina.py fast.pt fast.npz --variant fast
GNINA_PT=crossdock.pt GNINA_FAST_PT=fast.pt python -m pytest tests/test_gnina.py
```

The converter verifies the pinned SHA-256 before loading TorchScript.
Omitting `--variant` accepts either pinned checkpoint. The reference tests run
for whichever checkpoint environment variables are set. After conversion only
MLX is needed for the forward pass.

```python
import mlx.core as mx
from mlxmolkit.gnina import CrossDock2018

model = CrossDock2018("crossdock.npz")  # or CrossDock2018("fast.npz")
grids = mx.load("grids.npy")
result = model(grids)
print(result.cnn_score, result.affinity)
```

Use float32 tensors in (batch, 28, 48, 48, 48) order, 0.5 Å spacing,
23.5 Å extent. Match the 14 receptor and 14 ligand channels in the
checkpoint's embedded metadata (inspect with `unzip -p crossdock.pt '*/extra/metadata'`).
The two log probabilities and raw affinity are returned per example.
CNN score is the exponentiated positive-class log probability.

The reference test compares zero, dense random and sparse synthetic grids
against the upstream CPU TorchScript model. These check implementation
agreement only. For measured results on real precomputed poses, see the
[CrossDocked pilot](gnina-pilot.md) and the
[independent Runs N' Poses evaluation](gnina-external.md). The latter
includes a benchmark-only atom preparation script. End-to-end docking
remains untested. A [direct pose ranking follow-up](gnina-rank.md)
compares a frozen pairwise ranker with fast on the same external poses.
The [last convolution experiment](gnina-conv.md) trains on 10,333
complexes and reports both first-pose accuracy and changes to affinity.
The [joint training comparison](gnina-joint.md) evaluates both components
together against fast and each earlier checkpoint on the same systems.
The [training diversity study](gnina-diverse.md) expands coverage to 320
Pfam families and 2,163 ligand scaffolds and tests docked-only training.
The [DecoyDB study](gnina-decoy.md) compares hard-negative training and
probability calibration against a calibration-only control on fast.
The [joint CrossDocked and DecoyDB study](gnina-mix.md) expands the
DecoyDB training set from 535 to 2,854 complexes and compares two
training mixtures on the same validation sets.
The [shared GNINA ensemble](gnina-ensemble.md) combines the two
rankers in one MLX pass and measures its accuracy, probability
calibration and latency against both members and GNINA fast.
The [post-June 2025 validation](gnina-post.md) evaluates whether frozen
GNINA rankers can improve pose selection on newly released complexes.

For pretyped inputs, use the GNINA 1.3 channel maps and the default ligand
centroid with no random rotation. The grid builder accepts paths or bytes.

```python
import mlx.core as mx
from mlxmolkit.gnina_grid import gnina_grid

grid = gnina_grid("receptor.gninatypes", "ligand.gninatypes")
result = model(mx.array(grid[None]))
```

## Uni-Mol follow-up

[Uni-Mol Docking V2](https://github.com/deepmodeling/Uni-Mol/tree/90f52c41299a1a582da0f9765e9f87aa21faa16a/unimol_docking_v2)
predicts poses. A ligand-only student would assign identical predictions
to different poses of the same molecule in different pockets. Distillation
would therefore require different inputs and validation from ligand-only
property prediction. No new student or Uni-Mol weights are included here.

## Metal pooling

The default GPU inference path pools eight voxels in MLX reduction order,
transposes the first pooled grid in threadgroup memory, and compiles bias
plus ReLU together. Use `model(grids, metal=False)` for the original MLX
operations, including when differentiating through the model. The custom
Metal kernel is for forward inference only.

Run `python -m tools.benchmark_gnina crossdock.npz` from the repository root.
On an M3 Max with MLX 0.31.2, the two paths returned identical float32
log probabilities and affinities for these synthetic sparse grids. Times are
medians of 40 synchronized calls per path in alternating order after three
warm-ups, with grids already on device. Small differences can vary between runs.

| Batch | Original ms | Optimized ms | Speedup |
| ---: | ---: | ---: | ---: |
| 1 | 1.125 | 1.050 | 1.072× |
| 4 | 1.522 | 1.487 | 1.023× |
| 8 | 2.332 | 2.149 | 1.085× |
| 16 | 3.960 | 3.575 | 1.108× |
| 32 | 9.444 | 8.042 | 1.174× |
| 64 | 18.203 | 15.100 | 1.206× |

## First 3D convolution

On MLX 0.31.2 the first 3D convolution pads the 28 input channels to 32.
The Metal pooling kernel now writes four trailing zeros per voxel during
the transpose. The model pads the first filter once. This avoids a separate
copy of the pooled batch and retains MLX's native convolution arithmetic.
The table above describes the earlier pooling change at d9e21c8.

Compared with d9e21c8 on the same M3 Max, four independent runs of the
benchmark protocol above used the previous Metal scorer as the baseline.
Each run checked exact equality of both output arrays against that version.
The ranges below are the minimum and maximum ratios of median call times
across the four runs. Small batches were sensitive to run-to-run noise.

| Batch | Throughput change vs d9e21c8 |
| ---: | ---: |
| 1 | +0.2% to +6.7% |
| 4 | −3.5% to +8.0% |
| 8 | −4.4% to +10.0% |
| 16 | +1.7% to +7.6% |
| 32 | +6.9% to +9.2% |
| 64 | +5.3% to +9.9% |

The standard benchmark still compares against the original plain MLX
path (`metal=False`). These are forward-pass measurements on synthetic
grids and exclude file I/O, grid construction and docking search.
