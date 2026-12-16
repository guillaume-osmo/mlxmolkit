# Does more diverse pose training improve GNINA fast?

**The docked-only run picked one or two more correct poses than fast
in every external cohort.** The gains are small, all six paired Top-1
intervals include zero, and GNINA pose probabilities got worse. Keep
fast as the reference. The most promising signal is better ordering
of correct and incorrect poses within the same complex.

## Matched external benchmarks

The [Runs N' Poses benchmark](gnina-external.md) supplies five poses
per system and source. Count the top choice as correct at RMSD ≤ 2 Å.
The rows overlap across 302 distinct systems and 2,195 poses. The panel
has been examined in earlier experiments. Only the selected checkpoint
was scored externally in this round. The evaluator matched system IDs,
clusters, RMSDs, cohort hashes and reference scores to the original run.

| Source | Cohort | Systems | Fast hits | Previous joint | Docked hits | Docked Top-1 | Change vs fast in points [95% interval] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GNINA | Strict | 137 | 115 | 114 | 116 | 84.67% | +0.73 [−1.54, +3.48] |
| GNINA | Broad | 301 | 251 | 252 | 253 | 84.05% | +0.66 [−1.59, +3.23] |
| GNINA | New scaffold | 120 | 101 | 100 | 102 | 85.00% | +0.83 [−1.72, +3.92] |
| Vina | Strict | 73 | 23 | 23 | 25 | 34.25% | +2.74 [0.00, +7.14] |
| Vina | Broad | 138 | 61 | 61 | 62 | 44.93% | +0.72 [−1.56, +3.67] |
| Vina | New scaffold | 63 | 19 | 19 | 21 | 33.33% | +3.17 [0.00, +8.20] |

Intervals use 10,000 paired resamples of system clusters. On strict
GNINA the new scorer changed seven first choices, correcting two errors
and introducing one. On strict Vina it changed 17 choices, correcting
two errors without introducing any. Only 29 of 73 strict Vina systems
had a correct pose available, compared with 130 of 137 for GNINA.
See [all five scorers](gnina-diverse-results.csv) for the six cohorts.

**Pair ranking.** On the 128 strict GNINA systems with both classes,
the fraction of correct–incorrect pairs in the right order rose from
87.04% to 89.26% (+2.21 points, 95% interval +0.28 to +4.52). On
281 mixed broad GNINA systems it rose from 85.41% to 86.92%
(+1.51 points, +0.31 to +3.11). Ties count half and each mixed system
weighs equally. This secondary metric is exploratory. The intervals
are unadjusted for multiple comparisons. On strict Vina the corresponding
change was +0.86 points (−1.72 to +4.00) and on broad Vina it was
−0.24 points (−2.92 to +1.75).

**Probability quality.** On strict GNINA, log loss rose from 0.8167
to 0.9357 (difference +0.1190, 95% interval +0.0687 to +0.1723).
Pooled pose AUC fell from 0.7966 to 0.7919. Within-system ordering can
improve while probabilities become less reliable across systems.
On strict Vina, log loss fell from 0.3279 to 0.3184. Across all poses,
absolute affinity drift from fast averaged 0.01185 and peaked at
0.05935 (Pearson r = 0.99996). Experimental affinity was not evaluated.

**CrossDocked pilot test.** On the same 2,448 poses in 367 groups and
57 pockets, pocket Top-1 rose from 70.43% to 71.15% (+0.72 points,
95% interval −1.12 to +3.10). The previous joint run scored 73.64%.
Log loss improved from 0.4648 for fast to 0.4032 for the selected
checkpoint. The pilot includes only mixed groups and weights pockets
equally. Its absolute Top-1 level is not comparable to the external one.

## Training data

The task is to choose a pose for a fixed protein–ligand pair. We wanted
both near-native and incorrect docked poses for the **same** complex.
An affinity measurement alone cannot tell us which of five poses to pick.
We expanded [CrossDocked2020 v1.3](https://bits.csb.pitt.edu/files/crossdock2020/)
and tested whether dropping minimized crystal poses improves transfer.
The [GNINA 1.3 paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11874439/)
describes the use of CrossDocked in pretraining. Coverage here measures
what we added to **fine-tuning**. These complexes may be familiar to fast.

| Training set | Pockets | Complexes | Poses | Correct–incorrect pairs | UniProt IDs | Pfams | Scaffolds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous joint | 230 | 10,333 | 40,731 | 38,819 | 249 | 174 | 940 |
| Expanded | 490 | 22,506 | 90,359 | 87,956 | 556 | 320 | 2,163 |
| Docked only | 464 | 12,677 | 52,134 | 48,632 | 525 | 308 | 2,072 |

Count each complex once. Pfam and UniProt coverage includes every
annotated polymer in the receptor entry. These are entry-level
annotations, so a Pfam can belong to a chain outside the binding site.
Scaffolds are distinct nonempty Bemis–Murcko scaffolds of the largest
fragment, ignoring stereochemistry. Of 12,173 added complexes, 4,072
have both a new scaffold and no shared receptor Pfam with the previous
training set. The fraction of groups containing the most common Pfam
fell from 21.45% to 12.61%.

### Split and limitations

* Only the downsampled mammalian train0 manifest supplies poses. Keep
  the previous training set intact and recover unused train0 complexes,
  including 11,492 from pockets also listed in test1. The pilot used
  test1 as a source of validation **candidates**. Protect all actual
  validation and test groups by gene/species, PDB ID in either role,
  ligand component and known UniProt ID. Reserve every test0 pocket
  and the mammalian test0 identifiers before checking labels.
* Apply the [same external exclusions](gnina-conv.md#data-and-independence)
  before scoring. Exclude PDB, CCD and UniProt matches to all 308 eligible
  systems, known Pfam or RCSB 30% cluster matches to the 140 strict
  systems and nonempty scaffold matches to the 123 new-scaffold systems.
  Check both PDB roles. Reject missing annotations. Of 42,500 candidate
  complexes, 22,506 survive.
* The starting [radial head](gnina-rank.md) also saw 60 earlier pilot
  training groups with incomplete annotations outside this expansion.
  There were no known external violations under these rules. One ancillary
  chain UniProt ID (P03372) is shared with the pilot test via that earlier
  initialization. The pilot is a secondary check. Neither the pretraining
  history nor repeated use of the external benchmark supports a claim
  of completely unseen proteins across the whole pipeline.

## Training and selection

All three runs start from the same convolution and radial coefficients
as the [previous joint experiment](gnina-joint.md). Use its moderate
Adam rates (0.00002 and 0.0006), hard-negative ranking objective and
penalties, 64 complexes per batch, seed 28, eight epochs. Compute shell
statistics on each run's training poses. The host holds the feature
cache and sends batches to the CUDA device. Both trainable components
are exported in the original MLX layout.

1. **Full** uses the expanded training set, with inverse square root
   pocket-size weights as before.
2. **Docked** keeps only poses marked `_docked_` and removes groups
   without both classes. The same pocket rule applies to the remaining
   groups. Both branches start from weights trained with minimized poses.
3. **Balanced** uses those same docked groups. For each complex, average
   inverse group frequencies across its Pfams and take the geometric mean
   with the inverse scaffold frequency. Use the CCD code for acyclic
   compounds. Triple the weight for same-PDB pairs as a proxy for
   redocking. Cap weights at eight times their mean and renormalize to
   mean one. The 1,423 same-PDB groups receive 37.59% of the total
   weight. Each group still occurs once per epoch.

Choose one of the 24 checkpoints by pocket-averaged validation Top-1,
breaking ties with lower listwise loss. For this round use only the
761 docked validation poses in 105 mixed groups across 25 pockets.
Track the original 157 groups across 26 pockets separately. This changes
the selection criterion versus the earlier run, so a difference between
the two selected models cannot be attributed to diversity alone.

| Model or best epoch | Docked hits / 105 | Docked Top-1 | Docked list loss | Full Top-1 |
| --- | ---: | ---: | ---: | ---: |
| Fast | 92 | 90.51% | 0.6058 | 82.78% |
| Previous joint | 93 | 89.24% | 0.5452 | 83.42% |
| Initial convolution + radial head | 95 | 91.91% | 0.4130 | 82.78% |
| Full, epoch 2 | 92 | 88.88% | 0.5374 | 83.42% |
| Docked, epoch 8 | 94 | **91.98%** | 0.5102 | 84.71% |
| Balanced, epoch 5 | 93 | 90.98% | 0.5154 | 85.03% |

Each pocket carries equal weight regardless of how many groups it
contains. The selected model gets one fewer raw hit than the initial
combination and improves pocket Top-1 by only 0.07 percentage points.
The previous joint control was rescored on the same validation groups
on MLX. The [CUDA history](gnina-diverse-validation.csv) includes both
validation views for every epoch. The selected MLX checkpoint SHA-256 is
`5a6670024d924c683104e96969b59f9b87d448f01568e015dc28e6d305ee5aad`.
On 32 real grids, MLX and CPU PyTorch differed by at most 1.52e−6
in pose probability. The two MLX inference paths agreed exactly.

## Reproduction

Start with the [convolution data and checkpoints](gnina-conv.md#reproduction),
the [radial head](gnina-rank.md) and the previous matched external runs.
Use new output directories. Keep all cached metadata. Dataset membership
and sparse coordinate records are checked against pinned SHA-256 digests.

```sh
python -m tools.gnina_diverse_split pilot external tune diverse --fetch-metadata
python -m tools.fetch_gnina_diverse diverse tune
python -m tools.pack_gnina_tune diverse pilot --split train
python -m tools.gnina_diverse_weights external tune diverse
cp tune/valid.npz pilot/fast.npz rank/rank_head.npz diverse/
cp tune/tuned.npz diverse/conv.npz
```

Copy the six input NPZ files and the scripts `gnina_tune_grid.py`,
`gnina_tune_features.py`, `train_gnina_conv.py`, `train_gnina_joint.py`
and `train_gnina_diverse.py` from `tools` to one CUDA job directory.
Only training and validation data are required. Run there with NumPy,
Triton and PyTorch (here 2.13.0+cu132 on an RTX 5070 Ti).

```sh
python gnina_tune_features.py . valid
python gnina_tune_features.py . train --batch 6
python train_gnina_diverse.py .
```

Return `selection.json`, `tuned.npz` and `joint_head.npz` to `diverse`.
Verify model selection, file hashes, the radial fold and frozen weights
before evaluating on the Mac.

```sh
python -m tools.gnina_joint_test pilot diverse --verify-only
python -m tools.gnina_joint_test pilot diverse
python -m tools.gnina_rank_eval external diverse_external --pilot pilot --ranker diverse/tuned.npz --measure-affinity-drift --workers 7
python -m tools.gnina_joint_compare external rank_external tune_external joint_external --diverse diverse_external --csv diverse/results.csv
```
