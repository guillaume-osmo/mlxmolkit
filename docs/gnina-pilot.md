# GNINA pose scoring pilot

This pilot compares two public GNINA 1.3 networks with a small update to
the distilled fast pose head. The task is to rank existing poses of each
receptor–ligand pair. It does not generate new poses or measure enrichment
in a virtual screen.

## Reproduce

Use the [two verified conversions](gnina.md#crossdock-and-distilled-fast-weights)
from the repository root. The commands below expect Python 3.11, NumPy,
MLX, PyTorch, pytest and scikit-learn. Use an empty directory for a fresh run.

```sh
python -m tools.fetch_gnina_pilot pilot
cp fast.pt crossdock.pt fast.npz crossdock.npz pilot/
python -m tools.gnina_pilot pilot --audit-only
GNINA_PILOT=pilot GNINA_PT=crossdock.pt GNINA_FAST_PT=fast.pt python -m pytest tests/test_gnina*.py
python -m tools.gnina_pilot pilot
python -m tools.train_gnina_head pilot --device cpu
```

The fetcher reads about 304 MiB from the [Pitt archive](https://bits.csb.pitt.edu/files/crossdock2020/).
It verifies the manifest archive and selected coordinate windows plus the
indices. The resulting sparse cache files contain only these windows.
They are **not complete caches** and should only be used with this pilot.
Use the [source data documentation](https://github.com/gnina/models/blob/master/data/CrossDocked2020/README.md)
for the full data and terms.

The feature extractor uses the Mac GPU. The final fit is a 129-parameter
logistic correction and also runs on Linux with `--device cuda` using
only train.npz, valid.npz, test.npz and fast.npz. The output is results.json,
head.npz and a separate candidate.npz loadable by CrossDock2018. The
upstream checkpoint files are unchanged.

## Sampling and validation

The sample uses fixed data windows chosen for pocket coverage in the
downsampled CrossDocked2020 v1.3 collection. Only human, mouse, rat,
bovine and horse entries are eligible. The official test0 manifest supplies
test poses. The train0 manifest supplies training and validation poses
partitioned by pocket membership in test2 and test1 respectively. We exclude
shared gene/species identifiers, PDB IDs in either role and ligand component
codes, reserving identifiers in test, validation, training order.

We require complete groups containing both positive and negative poses
in the downsampled manifest. Each group is one receptor and source ligand
within a pocket. We keep up to 12 groups per pocket ordered by SHA-256.
Labels come directly from the manifest. This is a small, selected subset.
Pretraining exposure, similar proteins and shared chemical scaffolds are
possible. The test split is held out from head fitting only.

| Split | Pockets | Groups | Poses | Positive poses |
| --- | ---: | ---: | ---: | ---: |
| Training | 47 | 361 | 2,280 | 609 |
| Validation | 26 | 157 | 1,139 | 268 |
| Test | 57 | 367 | 2,448 | 592 |

The first 16 training grids yielded a maximum absolute pose-probability
difference below 3e-7 between MLX and the official TorchScript checkpoints
on the same NumPy grids. This checks the CNN implementations. An optional
test compares grids to libmolgrid when installed.

## Model selection

Freeze the fast CNN and average its 128 final feature maps spatially.
Standardize using training statistics. Fit a linear adjustment to the
positive pose logit with L-BFGS. Compare original labels with a 50/50
mixture of labels and the mean probabilities of both checkpoints, each
with L2 penalties 1, 0.1 and 0.01. Select the minimum validation log loss.
The channel coefficients fold directly into the existing classifier by
repeating them across 216 spatial positions and dividing by 216. This adds
no inference layers and does not modify the affinity head.

The label-only fit with penalty 0.1 won on validation (0.2916 log loss
versus 0.3621 for fast and 0.3143 for the best soft-target fit). The
two-checkpoint probability mean is a comparison baseline, distinct from
GNINA's default ensemble. No Uni-Mol model is part of this experiment.

## Held-out pilot results

On the M3 Max, MLX generated the frozen activations and PyTorch on CPU
fit the six heads. Pose AUC and natural-log loss use all 2,448 test poses.
For Top-1, choose the highest pose score in each group, average correctness
within each pocket, then average across 57 pockets. Uniform selection within
each group would yield 23.97% by this measure. This conditional ranking
task excludes groups without a correct pose and cannot be compared directly
with docking success on PoseBusters or in the GNINA paper.

| Scorer | Pose ROC AUC ↑ | Log loss ↓ | Pocket-averaged Top-1 ↑ |
| --- | ---: | ---: | ---: |
| GNINA fast | 0.8699 | 0.4648 | 70.43% |
| CrossDock | 0.8760 | 0.4952 | 70.60% |
| Mean of both | **0.8800** | 0.4684 | 70.90% |
| Updated fast head | 0.8724 | **0.3678** | **72.33%** |

The candidate reduced test log loss by 20.9% relative to fast. The
Top-1 difference was +1.90 percentage points, with a paired 95% percentile
bootstrap interval of −0.29 to +5.71 points across 5,000 pocket resamples.
The ranking improvement is inconclusive. On 32 evenly spaced test poses the
exported model agreed with the explicit correction within 1.44e-6 in logit
difference and gave identical affinity outputs to fast. The
[independent Runs N' Poses evaluation](gnina-external.md) also found lower
log loss, while the Top-1 gain did not carry over. Keep the candidate
experimental.
