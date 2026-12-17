# GNINA ensemble with shared convolutions

**The ensemble beat GNINA fast on four Top-1 comparisons, tied one
and lost one.** It improved probability estimates over unmodified fast
on all six. The [previous DecoyDB model](gnina-decoy.md) had lower
log loss on every panel and the [joint model](gnina-mix.md) matched
or beat the ensemble on every Top-1 comparison. The ensemble remains
an optional checkpoint.

## Matched external results

We scored the same 2,195 docked poses across 302 distinct systems in
[Runs N’ Poses](gnina-external.md). A hit means the first of five
poses selected by the scorer had published RMSD ≤ 2 Å. The GNINA and
Vina sets share 137 systems. New scaffold is a subset of strict, which
is a subset of broad. We reused these external panels from earlier
experiments. They played no role in fitting the weight or calibration.

| Source | Cohort | Systems | Fast hits | Previous hits | Joint hits | Ensemble hits | Ensemble Top-1 | Change vs fast in points [95% interval] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GNINA | Strict | 137 | 115 | 116 | 115 | 114 | 83.21% | −0.73 [−4.51, +3.13] |
| GNINA | Broad | 301 | 251 | 251 | 253 | 252 | 83.72% | +0.33 [−2.17, +3.38] |
| GNINA | New scaffold | 120 | 101 | 102 | 102 | 101 | 84.17% | 0.00 [−3.96, +4.17] |
| Vina | Strict | 73 | 23 | 26 | 25 | 25 | 34.25% | +2.74 [0.00, +7.14] |
| Vina | Broad | 138 | 61 | 65 | 64 | 64 | 46.38% | +2.17 [0.00, +4.96] |
| Vina | New scaffold | 63 | 19 | 22 | 21 | 21 | 33.33% | +3.17 [0.00, +8.62] |

All paired Top-1 intervals from 10,000 cluster bootstrap samples include
zero. On strict GNINA the ensemble corrected three fast errors and
introduced four. The three extra hits on broad Vina came with no new
misses, with an exact two-sided cluster sign-flip p-value of 0.25.
Only 69 of the 138 broad Vina systems contained a correct pose.

The members have few complementary successes. They picked different poses
in 11 of 301 broad GNINA systems. Only the previous model was right on
three and only the joint model was right on five. On broad Vina, 25 picks
differed but only one changed correctness, in favour of the previous
model. Across both sources, the ensemble never recovered a system missed
by both members.

## Probability calibration

The table shows per-pose log loss in natural log units. Lower is better.
The two member columns use the calibrated versions from their original
experiments. The [complete comparison](gnina-ensemble-results.csv)
includes Brier scores, ten-bin expected calibration errors, AUC, paired
intervals and cluster tests.

| Source | Cohort | Fast | Calibrated fast | Previous | Joint | Raw ensemble | Calibrated ensemble |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GNINA | Strict | 0.8167 | 0.5444 | 0.5613 | 0.6067 | 0.9238 | 0.5955 |
| GNINA | Broad | 0.8001 | 0.5547 | 0.5868 | 0.6211 | 0.9368 | 0.6127 |
| GNINA | New scaffold | 0.8162 | 0.5351 | 0.5561 | 0.6080 | 0.9395 | 0.5959 |
| Vina | Strict | 0.3279 | 0.2114 | 0.1831 | 0.2069 | 0.2895 | 0.1924 |
| Vina | Broad | 0.3819 | 0.2724 | 0.2248 | 0.2451 | 0.3848 | 0.2333 |
| Vina | New scaffold | 0.3279 | 0.1977 | 0.1650 | 0.1920 | 0.2948 | 0.1769 |

The calibrated ensemble reduced log loss by 23.4–46.0% against
unmodified fast. All six paired 95% intervals for that difference
were below zero. The calibrated fast control remained strongest on
GNINA poses and the calibrated previous model was strongest on Vina.
Calibration preserved every first choice and every affinity prediction
of the raw ensemble. The mean absolute affinity shift relative to fast
was 0.01245 and the largest was 0.07448. These values measure agreement
with fast, with no experimental affinity labels.

On the [CrossDocked pilot](gnina-pilot.md), pocket Top-1 rose from
70.43% to 71.96% (+1.53 points, paired 95% interval −0.32 to +3.92)
and log loss fell from 0.4648 to 0.4174. The earlier radial initialization
has a known [ancillary-chain match](gnina-diverse.md#split-and-limitations)
to that pilot test.

## Selection and export

On an RTX 5070 Ti with PyTorch 2.13.0+cu132 we rescored both raw
checkpoints and fast on 761 CrossDocked validation poses and 16,342
DecoyDB validation poses. GPU inference supplied the logits. NumPy
evaluated the weights and fit the calibration map. No CNN weights
were retrained.

We evaluated nine convex blends of the two raw pose logits, increasing
the joint fraction from 10% to 90% in 10-point steps. The standalone
models were controls. As in the [joint experiment](gnina-mix.md), we
averaged CrossDocked pocket Top-1 over 105 groups and DecoyDB Top-1
over 352 fixed shortlists from 176 complexes, giving both sources equal
weight. At 80% and 90% the scores tied at 62.77%, with 97 CrossDocked
hits and 114 DecoyDB hits. Mean list loss broke the tie in favour of
80% (0.62778 vs 0.63438). The best single score was 62.59%.
See the [validation history](gnina-ensemble-validation.csv).

We combined the raw calibration logits saved by the two CUDA jobs.
The archives used the same 1,720 pose occurrences from the 172 reserved
DecoyDB complexes. We checked both member manifests, pose indices and
labels before accepting the result. A single monotonic Platt transform
was fit after selection.

```text
z = 0.2 × previous_logit + 0.8 × joint_logit
p = sigmoid(0.9971110800449422 × z − 1.5325019270476363)
```

The first four convolutional blocks are identical. We concatenate the
two final convolutions, keeping each member’s ReLU, then weight the
readouts and fold calibration into the pose projection. The affinity
output uses the same 20/80 blend without calibration. The resulting
2,777,002-byte file loads through `CrossDock2018` in one pass.
Its SHA-256 is `e4ac7dba97d63ca688ffc4f336dc22a824b6b83dbb2cb349efb93ed445dac999`.

## MLX inference cost

Median latency in milliseconds on an Apple M3 Max with MLX 0.31.2.
The [timing results](gnina-ensemble-speed.csv) use real pilot grids
already on the GPU. We excluded grid building, used three warmups
per method, rotated all six execution orders over 18 repetitions and
synchronized every result. Separate passes include blending and calibration.

| Batch | Fast | Two separate passes | Shared ensemble | Speedup vs separate |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.883 | 1.225 | 0.899 | 1.36× |
| 16 | 3.282 | 6.276 | 3.494 | 1.80× |
| 32 | 6.376 | 12.226 | 6.721 | 1.82× |
| 64 | 12.427 | 24.669 | 13.114 | 1.88× |

At batch 64 the ensemble processed 4,880 grids per second with 5.5%
more latency than fast. Across the measured batches the largest absolute
differences from two passes were 0.00000644 in logit, 0.00000155 in
probability and 0.00000143 in affinity. Float32 accumulation order changes
when the two output projections are combined.

## Reproduce

Use the original pilot and external inputs, the [DecoyDB](gnina-decoy.md)
directory as `decoy` and the [joint](gnina-mix.md) directory as `mix`.
Keep the previous calibrated and control evaluations. Create a fresh
ensemble directory on the Mac.

```sh
mkdir ensemble
cp mix/fast.npz ensemble/
cp decoy/raw.npz ensemble/previous.npz
cp decoy/calibration.npz ensemble/previous_cal.npz
cp decoy/selection.json ensemble/previous.json
cp mix/raw.npz ensemble/joint.npz
cp mix/calibration.npz ensemble/joint_cal.npz
cp mix/selection.json ensemble/joint.json
cp mix/cross/valid.npz ensemble/cross.npz
cp decoy/train.npz ensemble/decoy.npz
```

On the CUDA host use the same files and the repository’s `tools`
directory. The DecoyDB archive contains all three original splits.
Only validation rows are sent through the network. The calibration
archives are used after selecting the weight.

```sh
python -m tools.gnina_ensemble_scores ensemble --batch 24
python -m tools.fit_gnina_ensemble ensemble
```

Return `validation.npz`, `selection.json`, `raw.npz` and `tuned.npz` to the
Mac. Verify the export before scoring. Run timings without other GPU work.

```sh
python -m tools.fit_gnina_ensemble ensemble --verify-only
python -m tools.benchmark_gnina_ensemble pilot ensemble --batches 1 16 32 64 --repeats 18
python -m tools.gnina_rank_eval external ensemble_raw_external --pilot pilot --ranker ensemble/raw.npz --measure-affinity-drift --workers 5
python -m tools.gnina_rank_eval external ensemble_cal_external --pilot pilot --ranker ensemble/tuned.npz --measure-affinity-drift --workers 5
python -m tools.gnina_ensemble_compare external calibrated_external mix_cal_external ensemble_raw_external ensemble_cal_external --pilot pilot --control control_external --csv ensemble/results.csv
python -c 'from pathlib import Path; from tools.gnina_tune_test import evaluate_tuned; print(evaluate_tuned(Path("pilot"), Path("ensemble")))'
```
