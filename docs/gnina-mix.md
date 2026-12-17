# Joint GNINA training on CrossDocked and expanded DecoyDB

**Five Top-1 improvements and one tie against GNINA fast.** The new
model gained two hits on broad GNINA and three on broad Vina. Strict
GNINA tied. All six paired 95% intervals include zero. The previous
[DecoyDB model](gnina-decoy.md) still has lower pose log loss on all
six cohorts. We kept the inference default unchanged.

## External pose ranking

We reranked the original [Runs N’ Poses panel](gnina-external.md) of
302 distinct systems and 2,195 poses. GNINA and Vina share 137 systems.
Within each source, the new-scaffold cohort is nested in strict and
strict is nested in broad. These are six overlapping comparisons.
We used the same systems, candidates, published RMSDs and clusters for
every scorer. Earlier experiments also evaluated this panel. All model
selection and calibration for this run used separate development data.

A hit means the top-ranked pose has RMSD ≤ 2 Å. The “With correct pose”
column gives the maximum possible hits among the five supplied poses
per system. “Previous” denotes the calibrated DecoyDB model trained on
535 groups. “Joint” denotes the selected two-source fit.

| Source | Cohort | Systems | With correct pose | Fast hits | Previous hits | Joint hits | Joint Top-1 | Change vs fast in points [95% interval] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GNINA | Strict | 137 | 130 | 115 | 116 | 115 | 83.94% | 0.00 [−3.94, +4.23] |
| GNINA | Broad | 301 | 286 | 251 | 251 | 253 | 84.05% | +0.66 [−1.73, +3.43] |
| GNINA | New scaffold | 120 | 114 | 101 | 102 | 102 | 85.00% | +0.83 [−3.31, +5.26] |
| Vina | Strict | 73 | 29 | 23 | 26 | 25 | 34.25% | +2.74 [+0.00, +7.14] |
| Vina | Broad | 138 | 69 | 61 | 65 | 64 | 46.38% | +2.17 [+0.00, +4.96] |
| Vina | New scaffold | 63 | 25 | 19 | 22 | 21 | 33.33% | +3.17 [+0.00, +8.62] |

On strict GNINA, the model corrected four fast errors and introduced
four. On broad GNINA the corresponding counts were nine and seven.
On broad Vina it recovered three fast errors with no new misses,
bringing it to 64 of the 69 systems where reranking could succeed.
The remaining 69 systems lack a correct candidate. Only three clusters
changed hit counts in that comparison, giving an exact two-sided
cluster sign-flip p-value of 0.25. The intervals above use 10,000 paired
cluster bootstrap samples. All comparisons are exploratory.

## Pose probability quality

Calibration preserved the joint model’s top picks and affinity values.
The table gives per-pose log loss for five scorers and ten-bin expected
calibration error (ECE) for two of them. Lower values are better.
The [matched results](gnina-mix-results.csv) include Brier scores,
AUC, calibration errors, cohort hashes and paired uncertainty intervals.

| Source | Cohort | Fast | Calibrated fast | Previous | Joint | Calibrated joint | ECE, fast → calibrated joint |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GNINA | Strict | 0.8167 | 0.5444 | 0.5613 | 0.9618 | 0.6067 | 0.3074 → 0.1396 |
| GNINA | Broad | 0.8001 | 0.5547 | 0.5868 | 0.9705 | 0.6211 | 0.2959 → 0.1270 |
| GNINA | New scaffold | 0.8162 | 0.5351 | 0.5561 | 0.9768 | 0.6080 | 0.3079 → 0.1379 |
| Vina | Strict | 0.3279 | 0.2114 | 0.1831 | 0.3542 | 0.2069 | 0.1755 → 0.0312 |
| Vina | Broad | 0.3819 | 0.2724 | 0.2248 | 0.4407 | 0.2451 | 0.1929 → 0.0479 |
| Vina | New scaffold | 0.3279 | 0.1977 | 0.1650 | 0.3598 | 0.1920 | 0.1796 → 0.0384 |

The raw joint model had higher log loss than fast in all six comparisons.
Calibration brought it 22.4–41.4% below unmodified fast. The calibrated
fast control still had the lowest log loss on GNINA poses. The previous
calibrated DecoyDB model had the lowest log loss on Vina poses. Against
that previous model the joint fit gained two broad GNINA hits, tied on
new-scaffold GNINA and lost one hit in each other cohort. Its log loss
increased on all six, with every paired interval above zero.

**Additional checks.** On the CrossDocked pilot test, pocket-averaged
Top-1 went from 70.43% for fast to 71.23% for the joint model
(+0.80 points, paired 95% interval −1.35 to +3.33). Log loss fell from
0.4648 to 0.4119 and AUC fell from 0.8699 to 0.8616. The earlier
radial initialization has a known [ancillary-chain match](gnina-diverse.md#split-and-limitations)
to this pilot test. Across all 2,195 external poses the mean absolute
affinity shift from fast was 0.01263, with a maximum of 0.08230.
This measures agreement with fast. We used no experimental affinity labels.

## Training data

We used the same [DecoyDB release, split and ligand checks](gnina-decoy.md#an-additional-source-of-docked-poses).
We screened all 30,273 remaining candidates after the initial 7,200,
keeping the previous validation and calibration assignments fixed.
We excluded PDB, CCD and known UniProt matches to those reserved
complexes, including entries that failed geometry checks. We also kept
the [external exclusions](gnina-conv.md#data-and-independence) in force.
The strict cohort adds Pfam and 30% sequence-cluster exclusions and the
new-scaffold subset adds ligand scaffold exclusions. Development sets can
share protein families and ligand scaffolds. Upstream GNINA pretraining
may have seen some of these systems.

Of 3,202 eligible complexes, 186 had incomplete ligands and 16 had
connectivity errors. For the other 3,000, we recomputed symmetry-aware
heavy-atom RMSDs in the receptor frame. This changed the 2 Å class of
4,422 of 273,195 poses compared with the published table. We kept 2,319
complexes containing both correct and incorrect poses. The other 681
had no correct poses. The benchmark labels stayed unchanged.

| Training pool | Groups | Poses | Correct | Incorrect | UniProt IDs | Pfam families | Scaffolds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CrossDocked, docked only | 12,677 | 52,134 | 14,936 | 37,198 | 525 | 308 | 2,072 |
| Original DecoyDB | 535 | 47,627 | 1,134 | 46,493 | 158 | 129 | 413 |
| Additional DecoyDB | 2,319 | 206,120 | 4,844 | 201,276 | 454 | 345 | 1,437 |
| All DecoyDB | 2,854 | 253,747 | 5,978 | 247,769 | 474 | 358 | 1,700 |
| Combined | 15,531 | 305,881 | 20,914 | 284,967 | 807 | 509 | 3,614 |

We counted distinct nonempty Murcko scaffolds as in the
[diversity study](gnina-diverse.md). Before this expansion the union
of docked CrossDocked and DecoyDB covered 350 Pfam families and 2,422
scaffolds. Of the new groups, 150 have entirely new Pfam families, 1,396
have a new scaffold and 76 satisfy both conditions.

## Training and selection

Both runs started at the uncalibrated [previous DecoyDB checkpoint](gnina-decoy.md).
We updated the last 3D convolution and a residual radial pose head
with Adam at learning rates of 0.000002 and 0.00008 respectively.
The earlier convolution layers stayed frozen. Each run used seed 28 and
four epochs on an RTX 5070 Ti. Every update mixed both sources.
We normalized inverse square-root pocket weights within each source
so that CrossDocked contributed either 50% or 25% of the loss.

Every epoch rescored the pool and retained all CrossDocked poses, all
5,978 DecoyDB positives and up to 16 highest-scoring mistakes per DecoyDB
complex. That gave 45,497 DecoyDB negatives and 103,609 training poses
per epoch. Each group appeared exactly once per epoch. The [joint
loss](gnina-joint.md) also compares the current best correct and incorrect
pose within each group and penalizes drift from fast.

We selected one of eight checkpoints by the mean of two validation
metrics, breaking ties by lower mean list loss.

- CrossDocked contributed pocket-averaged Top-1 on 105 docked groups.
- DecoyDB contributed Top-1 on 352 five-pose lists from 176 complexes.
  One list used Vina order and one used GNINA fast order. All lists
  counted toward Top-1. Only lists containing a correct pose contributed
  to the DecoyDB list loss.

After selection we fit one positive-slope Platt transform on the
previously fixed 344 lists from 172 separate calibration complexes.
The lists can overlap, giving 1,720 pose occurrences. The calibrated fast
control uses the same indices and labels. Both transforms are folded
into their respective pose outputs.

The [validation history](gnina-mix-validation.csv) shows the 75% DecoyDB
run winning at epoch four. It visited 50,483 distinct DecoyDB negatives
over the four epochs. CrossDocked pocket Top-1 was 92.79% (96 of 105
groups correct before pocket averaging), matching the starting model.
DecoyDB improved from 110 to 114 of 352 hits. The mean Top-1 rose from
62.02% to 62.59%, while mean list loss worsened from 0.6164 to 0.6469.

The fitted probability is
`sigmoid(1.008190150334371 * raw_logit - 1.5682719477072855)`.
The calibrated checkpoint SHA-256 is
`924ee40f5a2b497ca59870ce838bf51434e2f1130afc74ef1a8e3a067745f4d0`.

## Numerical checks

On 32 real grids, the largest MLX vs CPU PyTorch errors were
0.00000787 in pose logit, 0.00000095 in affinity and 0.00000077 in pose
probability. The real-grid absolute tolerance remains 0.00001. Metal
and standard MLX outputs matched exactly in both grid tests.

The synthetic dense-grid test originally failed on a logit difference
of 0.00159. Large contributions to the radial readout cancel on these
random inputs. Their absolute sum exceeded the final score magnitude
by a factor of 810–889. An independent float64 calculation found maximum
logit deviations of 0.00183 for MLX and 0.00343 for PyTorch. The stress
test now checks each backend against float64 and against the other
backend. For poorly conditioned dense logits it allows one float32
epsilon times the sum of absolute projection terms in place of the
relative term. The maximum dense probability difference was under
2 × 10⁻²³. The inference code is unchanged.

## Reproduce the comparison

Use the cached [DecoyDB experiment](gnina-decoy.md#reproduce), the original
pilot, external, tune and diverse directories, and the same metadata snapshots.
Run the preparation commands at the repository root on the Mac. Use a fresh
`mix` directory. The score file and the three previous split manifests are
checked by SHA-256. The expected new split hash is
`09db6045ee4b005b4e35b52e7b7c0a4cf4ba6b09e1d15a140066dee541f8a874`.

```sh
mkdir -p mix/cross mix/decoy mix/extra
cp decoy/merged_decoy_scores.csv mix/extra/
cp pilot/fast.npz mix/
cp decoy/raw.npz mix/start.npz
cp decoy/joint_head.npz mix/start_head.npz
cp decoy/calibration.npz mix/reference.npz
cp diverse/train.npz diverse/valid.npz mix/cross/
cp decoy/train.npz mix/decoy/
python -m tools.gnina_mix_split pilot external tune diverse decoy mix/extra --fetch-metadata --fetch-structures
for part in mix/extra/shards/*; do
  python -m tools.pack_gnina_decoy external tune diverse "$part" --workers 6
done
python -m tools.gnina_mix_coverage external tune diverse decoy mix > mix/coverage.json
```

For CUDA training, copy the NPZ inputs with their relative paths to a new
job directory. Include the scripts from the [DecoyDB run](gnina-decoy.md#reproduce)
plus `train_gnina_diverse.py` and `train_gnina_mix.py`. From that directory,
run the following commands. Budget about 20 GiB of cache space and at least
40 GiB of available host memory. Each update transfers only its selected
poses to the GPU.

```sh
for part in cross decoy extra/shards/*; do
  cp fast.npz "$part/"
  python gnina_tune_features.py "$part" train --batch 6
done
python gnina_tune_features.py cross valid --batch 6
python train_gnina_mix.py . --shards 7
```

Return `selection.json`, `raw.npz`, `joint_head.npz`, `calibration.npz` and
`tuned.npz` to `mix`. On the Mac, verify the inputs, chosen epoch, radial
fold and calibration before evaluating. Reuse the previous calibrated
DecoyDB and calibrated fast output directories. The comparison checks
system identity, reference values, calibration invariants and cohort
membership before computing paired statistics.

```sh
python -m tools.gnina_mix_test pilot mix --verify-only
python -m tools.gnina_mix_test pilot mix
python -m tools.gnina_rank_eval external mix_raw_external --pilot pilot --ranker mix/raw.npz --measure-affinity-drift --workers 5
python -m tools.gnina_rank_eval external mix_cal_external --pilot pilot --ranker mix/tuned.npz --measure-affinity-drift --workers 5
python -m tools.gnina_mix_compare external calibrated_external mix_raw_external mix_cal_external --pilot pilot --control control_external --csv mix/results.csv
```
