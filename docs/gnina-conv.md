# Fine-tuning GNINA fast with hard negatives

**Keep the original fast checkpoint for general use.** Updating the last
convolution improved the number of correct first choices on broad GNINA
and all three Vina subsets. It tied the primary strict GNINA result, and
every paired Top-1 interval includes zero. The model remains experimental.

The [joint training follow-up](gnina-joint.md) starts from this convolution
and the previous radial head, then updates both on the same training data.

## Matched external results

The same [Runs N' Poses systems](gnina-external.md) were rescored on MLX.
All original system IDs, memberships, cluster IDs, RMSDs and baseline
scores matched. There are 302 distinct systems and 2,195 poses. The rows
overlap. Each system counts once per row and has five poses. A correct
first choice has RMSD ≤ 2 Å. The last column compares the tuned model
with fast using 10,000 paired cluster resamples. The previous ranker is
the [frozen CNN with a pairwise head](gnina-rank.md).

| Source | Cohort | Systems | Fast | Previous ranker | Tuned | Gains / losses vs fast | Change in points [95% interval] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GNINA | Strict | 137 | 83.94% | 83.94% | 83.94% | 1 / 1 | 0.00 [−2.03, +2.22] |
| GNINA | Broad | 301 | 83.39% | 83.39% | 84.05% | 3 / 1 | +0.66 [−0.59, +2.28] |
| GNINA | New scaffold | 120 | 84.17% | 83.33% | 84.17% | 1 / 1 | 0.00 [−2.31, +2.54] |
| Vina | Strict | 73 | 31.51% | 34.25% | 32.88% | 1 / 0 | +1.37 [0.00, +4.48] |
| Vina | Broad | 138 | 44.20% | 44.93% | 44.93% | 2 / 1 | +0.72 [0.00, +2.54] |
| Vina | New scaffold | 63 | 30.16% | 33.33% | 31.75% | 1 / 0 | +1.59 [0.00, +5.26] |

On strict GNINA, four first choices changed. The model corrected one
error, lost one correct choice and preserved the outcome in two cases.
Both scored 115/137. Broad GNINA improved from 251 to 253 hits. Strict
Vina improved from 23 to 24 hits, one fewer than the previous ranker.
Vina has fewer complete cases and these numbers do not measure pose
generation or screening performance.

**Probability and affinity checks.** Strict GNINA log loss increased
from 0.8167 to 0.8272, while strict Vina log loss decreased from 0.3279
to 0.2972. The previous ranker had lower log loss on both. Over all
2,195 poses, absolute affinity differences from fast averaged 0.01160
and reached 0.04916. Pearson correlation was 0.99996. This measures
agreement with fast. Experimental affinity accuracy remains untested.
The [aggregate results](gnina-conv-results.csv) include pose AUC, log
loss, pair accuracy on mixed groups and affinity changes.

## Checkpoint and pilot

Epoch 8 of the conservative run tied fast at 82.78% pocket-averaged
Top-1 on validation and lowered listwise loss from 0.6850 to 0.6439.
The [validation history](gnina-conv-validation.csv) lists all 20 epochs.
On the separate pilot test (2,448 poses, 367 complexes, 57 pockets),
pocket-averaged Top-1 rose from 70.43% to 71.46% (+1.04 points, paired
95% interval −0.74 to +3.26) and log loss fell from 0.4648 to 0.4400.
The pilot scores only mixed groups, so its Top-1 level is not directly
comparable with external Top-1.

The exporter preserves the MLX parameter layout. Only
`unit5_conv.weight` and `unit5_conv.bias` changed. On 32 evenly spaced
pilot test poses, the largest absolute differences between PyTorch CPU
and MLX were 1.44e-6 in logit difference, 2.99e-7 in probability and
9.54e-7 in affinity. A stress test with dense synthetic grids produced
a 1.83e-4 logit difference at magnitude 228, within the upstream test's
relative tolerance. The two MLX inference paths agreed exactly on both
checks. The evaluated checkpoint's SHA-256 is
`138f1f5131b9da1ba91355490d0d16ac72c8257df6762fc8d8a3a64878612340`.

## Data and independence

Start from the mammalian training fold of the [CrossDocked2020 pilot](gnina-pilot.md).
Remove its twelve-complex cap and use all available complete mixed-label
complexes from the [downsampled v1.3 files](https://bits.csb.pitt.edu/files/crossdock2020/).
A complex is one receptor and ligand source within a pocket. This gives
18,869 candidate complexes (72,006 poses). Keep the original validation
and test folds separate by gene/species, PDB ID in either role and ligand
component, with identical membership for the scored validation and test sets.

Use metadata from the [external benchmark](gnina-external.md) before
excluding any systems for incomplete pose files. Reject training entries
sharing a PDB ID, ligand component or UniProt ID with the 308 eligible
systems. Also reject known Pfam or 30% RCSB sequence cluster matches to
the 140 strict systems and nonempty Murcko scaffold matches to the
123 systems eligible for the new-scaffold check. Check both receptor
and ligand-source PDB entries. Exclude unresolved entries and incomplete
protein annotations. RCSB clusters do not guarantee a pairwise sequence
identity bound. Upstream pretraining may include related examples.

| Training set | Pockets | Complexes | Poses | Positive | Negative |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original pilot | 47 | 361 | 2,280 | 609 | 1,671 |
| Expanded | 230 | 10,333 | 40,731 | 12,668 | 28,063 |

The larger set uses 2,066 PDB entries and 1,420 ligand components. The
selected groups yield 38,819 positive–negative pairs. The original
validation set has 157 complexes in 26 pockets. No external scores or
labels enter training or checkpoint selection. This is a follow-up
analysis on a panel whose earlier results were known.

## Training protocol

The CUDA host receives only the packed training and validation splits,
fast weights and training scripts. A Triton kernel deposits the same
atom channels and radii as the NumPy grid builder. Cache the input of
the fifth convolution after the final pooling operation. Across 1,139
validation poses, the largest absolute difference between fast on CUDA
and the saved MLX predictions was 3.10e-6 in logit difference and 1.91e-6
in affinity. Atomic additions may differ slightly across runs.

Only the final 3D convolution and its bias are trainable. The pose and
affinity readouts stay frozen, but both use the updated activations.
Group complete complexes into batches of 64. Give each complex weight
proportional to the inverse square root of its pocket's group count.

* Average the logistic loss over all correct–incorrect pairs within
  each complex. Give this term half the ranking weight.
* For the other half, find the current highest scoring incorrect and
  correct poses in that complex and minimize
  `softplus(negative − positive + 0.5)`. Recompute the choice at every
  visit. 7,623 complexes have at least two negatives to choose from.
* Add a per-complex mean of pose binary cross entropy (weight 0.15)
  and squared deviations from fast affinity and pose logit difference.

Use Adam for ten epochs starting from fast in each run (seed 28).
The conservative run uses learning rate 0.00004 and affinity and logit
penalties 4 and 0.08. The standard run uses 0.0001, 1 and 0.02. Choose
one epoch across both runs by validation pocket-averaged Top-1, with
lower listwise loss as the tie-breaker. The chosen weights run through
the original MLX architecture without adding layers.

## Reproduction

Use the original [pilot](gnina-pilot.md#reproduce) and
[Runs N' Poses evaluation](gnina-external.md#reproduce) directories
as `pilot` and `external`. Run from the repository root with Python
3.11 or later. Use a new directory for this experiment.

```sh
python -m tools.gnina_tune_split pilot external tune --fetch-metadata
python -m tools.fetch_gnina_tune tune pilot
python -m tools.pack_gnina_tune tune pilot --split valid
python -m tools.pack_gnina_tune tune pilot --split train
```

Keep the cached RCSB snapshots. The split and downloader check the
external cohort, selected training manifest and selected raw records
against pinned digests. Updated metadata can change membership.
The two sparse caches in `tune` only cover the required records.

On the CUDA machine, place `train.npz`, `valid.npz`, `pilot/fast.npz`
(as `fast.npz`) and the three scripts `gnina_tune_grid.py`,
`gnina_tune_features.py`, `train_gnina_conv.py` from `tools` in one
directory. Use PyTorch with CUDA, Triton and NumPy. Run inside that
directory. The experiment used an RTX 5070 Ti and PyTorch 2.13.0+cu132.

```sh
python gnina_tune_features.py . valid
python gnina_tune_features.py . train
python train_gnina_conv.py .
```

Copy `selection.json` and `tuned.npz` into the original `tune`
directory. On the Mac, verify the weights and evaluate the two panels.

```sh
python -m tools.gnina_tune_test pilot tune
python -m tools.gnina_rank_eval external tune_external --pilot pilot --ranker tune/tuned.npz --measure-affinity-drift --workers 7
GNINA_TUNED=tune/tuned.npz python -m pytest -q tests/test_gnina_conv.py
```

Use an absent `tune_external` directory. The evaluator stores the
fine-tuned checkpoint in the candidate slot and reuses the original
archives and metadata via symlinks. Without `--measure-affinity-drift`
the evaluator still requires exact agreement on affinity. To reproduce
the comparison from two completed runs without inference, use
`python -m tools.gnina_rank_eval external tune_external`.
