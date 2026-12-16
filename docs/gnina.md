# GNINA CrossDock CNN on MLX

This experimental port evaluates **one** upstream network, crossdock_default2018_1.3.
It takes prepared GNINA density grids. It does not read structures, assign atom
types, generate grids, search poses or reproduce GNINA's default ensemble.
Weights are downloaded separately. See the [upstream repository](https://github.com/gnina/gnina/tree/b2f76126541660cbf8ff7730fe47638049659574) for terms.

From the repository root, with PyTorch installed for conversion and verification:

```sh
curl -fL https://raw.githubusercontent.com/gnina/gnina/b2f76126541660cbf8ff7730fe47638049659574/gninasrc/lib/models/crossdock_default2018_1.3.pt -o crossdock.pt
python tools/convert_gnina.py crossdock.pt crossdock.npz
GNINA_PT=crossdock.pt python -m pytest tests/test_gnina.py
```

The converter verifies the pinned SHA-256 before loading TorchScript. After
conversion only MLX is needed for the forward pass.

```python
import mlx.core as mx
from mlxmolkit.gnina import CrossDock2018

model = CrossDock2018("crossdock.npz")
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
agreement only. Real complex benchmarks and end-to-end docking remain untested.

## Uni-Mol follow-up

[Uni-Mol Docking V2](https://github.com/deepmodeling/Uni-Mol/tree/90f52c41299a1a582da0f9765e9f87aa21faa16a/unimol_docking_v2)
predicts poses. A ligand-only student would assign identical predictions
to different poses of the same molecule in different pockets. Distillation
would therefore require different inputs and validation from ligand-only
property prediction. No student or Uni-Mol weights are included here.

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
