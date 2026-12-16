# Direct pose ranking with the frozen GNINA fast CNN

**Keep fast as the reference for first-pose selection.** The new ranker
tied fast on the primary GNINA panel and gained two correct first choices
on strict Vina. All paired Top-1 intervals include zero. The ranker is
an opt-in experiment.

See [fine-tuning the last convolution](gnina-conv.md) for a follow-up
using an expanded training set and hard negative poses.

## External results

We reused the [Runs N' Poses evaluation](gnina-external.md), including
its release-date and overlap filters, source-specific exclusions,
five poses per system, RMSD ≤ 2 Å threshold and paired 10,000-draw
cluster bootstrap. The new model had no access to this panel during
training or model selection. Prior results on this panel motivated the
experiment, so this is a follow-up on a previously examined benchmark.
The six rows overlap and cover 2,195 poses from 302 distinct systems.
The source data are [Runs N' Poses](https://zenodo.org/records/18366081)
and the [Xu et al. docking benchmark](https://zenodo.org/records/19560204).

| Source | Cohort | Systems | Fast Top-1 | Ranker Top-1 | Gains / losses | Change in points [95% interval] |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| GNINA | Strict | 137 | 83.94% | 83.94% | 2 / 2 | 0.00 [−2.84, +3.05] |
| GNINA | Broad | 301 | 83.39% | 83.39% | 4 / 4 | 0.00 [−2.22, +2.20] |
| GNINA | New scaffold | 120 | 84.17% | 83.33% | 1 / 2 | −0.83 [−3.62, +1.90] |
| Vina | Strict | 73 | 31.51% | 34.25% | 2 / 0 | +2.74 [0.00, +6.94] |
| Vina | Broad | 138 | 44.20% | 44.93% | 3 / 2 | +0.72 [−2.65, +3.87] |
| Vina | New scaffold | 63 | 30.16% | 33.33% | 2 / 0 | +3.17 [0.00, +8.20] |

On strict GNINA, 9 first choices changed. Two errors were corrected,
two correct choices became errors and five outcomes were unchanged.
Both models had 115 hits. On strict Vina, 17 first choices changed,
with 23 fast hits and 25 ranker hits. Only 29 of the 73 systems had
any correct pose. The Vina results cover a smaller complete-case subset.

The training objective suggests a secondary diagnostic. For each system
with both labels, count the fraction of correct–incorrect pairs ordered
correctly, giving half credit for ties. Average across systems. On 128
strict GNINA systems this rose from 87.04% to 88.80% (paired interval for
the change +0.29 to +3.48 points). On 29 strict Vina systems it rose from
94.54% to 96.26% (0.00 to +4.31 points). These exploratory comparisons
use the same cluster bootstrap on the mixed systems. They include lower
ranks, where better ordering can leave the first choice unchanged.

| Strict cohort | Scorer | Log loss ↓ | Pooled pose ROC AUC ↑ |
| --- | --- | ---: | ---: |
| GNINA | Fast | 0.8167 | 0.7966 |
| GNINA | Previous classification head | 0.6462 | 0.7857 |
| GNINA | Pairwise ranker | 0.6526 | 0.7949 |
| Vina | Fast | 0.3279 | 0.9341 |
| Vina | Previous classification head | 0.2314 | 0.9148 |
| Vina | Pairwise ranker | 0.1715 | 0.9450 |

The ranker includes a training-only intercept adjustment, which also
affects log loss. See the [aggregate CSV](gnina-rank-results.csv) for
the six cohorts. Pair accuracy was evaluated for the broad and strict
cohorts only. System lists, RMSDs, cluster assignments, strict flags,
and all fast, CrossDock and blend scores were checked against the first
evaluation. The new-scaffold cohort hashes matched for both sources.

## Training and selection

The [CrossDocked2020 pilot](gnina-pilot.md) provided the original
train, validation and test partitions. Features were recomputed on MLX.
The 5,867 pose identifiers, labels, global features, fast log probabilities
and affinity predictions matched their cached values exactly.

Freeze the fast CNN and add a linear correction to the positive pose
logit. Each trial uses one of two feature sets from the last 128 feature
maps on the 6 × 6 × 6 grid.

* Global pooling gives 128 means.
* Radial pooling gives 384 means. Using coordinates −5, −3, −1, 1, 3, 5
  on each axis, squared radii up to 19, from 19 exclusive to 35 inclusive,
  and above 35 give shells of 56, 80 and 80 voxels. The pooling regions are
  invariant to quarter turns of the grid. The CNN itself need not be.

Each pocket receives equal weight, divided equally among its complexes.
For **pairwise** training, average `softplus(score_negative - score_positive)`
over every correct–incorrect pair within the same complex. For **listwise**
training, minimize the negative log of the sum of softmax probability
assigned to all correct poses in the complex. Both use logit differences
as scores. A constant offset cannot affect these objectives. After fitting,
choose that offset to match the mean predicted probability to the training
positive rate. This step preserves ordering.

Only the trainer and training and validation caches went to the CUDA host.
Fit on 2,280 poses from 361 complexes in 47 pockets (3,287 pairs).
Standardize with training statistics and use double-precision full-batch
L-BFGS on an RTX 5070 Ti with PyTorch 2.13.0+cu132. Compare L2 penalties
3, 0.3 and 0.03 for both objectives and both feature sets. Select by
pocket-averaged Top-1 on 157 validation complexes from 26 pockets, breaking
ties by lower listwise loss. Freeze one model before test or external
scoring. No refit or ensemble.

| Validation Top-1 | L2 = 3 | L2 = 0.3 | L2 = 0.03 |
| --- | ---: | ---: | ---: |
| Global, pairwise | 83.10% | 83.75% | 83.10% |
| Global, listwise | 83.10% | 82.78% | 83.10% |
| Radial, pairwise | 83.10% | **84.07%** | 82.69% |
| Radial, listwise | 82.14% | 81.82% | 82.05% |

Fast scored 82.78% on validation. On the 57 held-out pilot pockets,
the selected ranker scored 70.72% versus 70.43% for fast, a change of
+0.29 percentage points (95% paired interval −0.58 to +1.02). The
previous classification head reached 72.33% on that pilot. Its
conditional, pocket-averaged Top-1 differs from system-weighted Top-1
on the external panel.

The coefficients fold into the original positive-class weight row and
bias. This uses the same MLX forward pass. On 32 evenly spaced test poses,
exported logit differences agreed with the explicit residual within 1e-5.
Affinity outputs matched fast exactly on all 2,195 external poses.

## Reproduction

Use the [pilot](gnina-pilot.md#reproduce) and [original external run](gnina-external.md#reproduce)
in `pilot` and `external`. Keep their files unchanged. The first command
runs on the Mac. The second can run on a CUDA host with only Python,
NumPy, PyTorch, the trainer and `rank/train.npz` and `rank/valid.npz`.
The CPU option is `--device cpu`.

```sh
python -m tools.gnina_radial pilot rank
python tools/train_gnina_rank.py rank --device cuda
```

Bring `selection.json` and `rank_head.npz` back into `rank` before
export. The exporter verifies the feature and checkpoint hashes, split
separation and validation metrics before reporting test results. Choose
a new output directory for the external run. It uses symlinks to the
original inputs and stores the new scorer as `candidate` in its own
results. The final command verifies an existing pair of runs offline.

```sh
python -m tools.export_gnina_rank rank pilot/fast.npz
GNINA_RANK=rank GNINA_PILOT=pilot python -m pytest tests/test_gnina_rank.py
python -m tools.gnina_rank_eval external rank_external --pilot pilot --ranker rank/ranker.npz --workers 7
python -m tools.gnina_rank_eval external rank_external
```

The exported file loads with `CrossDock2018("rank/ranker.npz")`. The
measured run used SHA-256
`a9940e56e00549ad09c22f3ff7d30192a1329eb844b32571ed14d7abd165ee17`.
