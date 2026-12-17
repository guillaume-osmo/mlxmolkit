# GNINA pose ranking with DecoyDB and held-out calibration

**The strongest change was in probability quality.** Against unmodified
fast, the retrained and calibrated model reduced pose log loss by
26.7–49.7% across the six external cohorts. Top-1 improved on five and
tied on one. When we also calibrated fast on exactly the same examples,
it had the lowest log loss on GNINA-generated poses. Retraining plus
calibration was best on Vina poses. Keep both options experimental.

## Matched ranking results

We used the same [Runs N' Poses panel](gnina-external.md), covering
302 distinct systems and 2,195 poses. The two sources share 137 systems.
The strict and new-scaffold cohorts are nested within broad. A hit means
the top-ranked pose had published RMSD ≤ 2 Å. The original external labels
were kept fixed. The new labels described below apply only to DecoyDB.

| Pose source | Cohort | Systems | Fast hits | Previous hits | New hits | New Top-1 | Change vs fast in points [95% interval] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GNINA | Strict | 137 | 115 | 116 | 116 | 84.67% | +0.73 [−2.31, +4.14] |
| GNINA | Broad | 301 | 251 | 253 | 251 | 83.39% | 0.00 [−3.00, +3.31] |
| GNINA | New scaffold | 120 | 101 | 102 | 102 | 85.00% | +0.83 [−2.65, +4.76] |
| Vina | Strict | 73 | 23 | 25 | 26 | 35.62% | +4.11 [0.00, +9.21] |
| Vina | Broad | 138 | 61 | 62 | 65 | 47.10% | +2.90 [+0.63, +6.16] |
| Vina | New scaffold | 63 | 19 | 21 | 22 | 34.92% | +4.76 [0.00, +10.94] |

The previous scorer was the [docked-only joint fit](gnina-diverse.md).
The new scorer corrected four fast mistakes and introduced none on
broad Vina. On broad GNINA it corrected seven and introduced seven,
finishing two hits below the previous model. Calibration preserved
all first choices and all affinity outputs for each scorer.

Intervals use 10,000 paired cluster bootstrap samples. Interpret the
broad Vina interval cautiously. Only four clusters changed hit counts,
each by +1. An exact two-sided sign test on those four clusters gives
p = 0.125. All other Top-1 intervals include zero. The panel was
examined in earlier experiments and these are overlapping comparisons
without adjustment for multiple testing. This is encouraging evidence
for Vina reranking, with limited evidence for a general ranking advantage.

## Probability quality

Log loss below uses natural logs and all five poses per system. Lower
is better. The final column shows the ten-bin expected calibration error
for unmodified fast and the retrained calibrated scorer. The
[full comparison](gnina-decoy-results.csv) includes Brier scores, AUC,
mean probabilities, positive rates, paired intervals and cohort hashes.

| Source | Cohort | Fast | Fast calibrated | Retrained | Retrained calibrated | Calibration error, fast → retrained calibrated |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| GNINA | Strict | 0.8167 | **0.5444** | 0.7999 | 0.5613 | 0.3074 → 0.0939 |
| GNINA | Broad | 0.8001 | **0.5547** | 0.8276 | 0.5868 | 0.2959 → 0.0934 |
| GNINA | New scaffold | 0.8162 | **0.5351** | 0.8166 | 0.5561 | 0.3079 → 0.0999 |
| Vina | Strict | 0.3279 | 0.2114 | 0.2137 | **0.1831** | 0.1755 → 0.0280 |
| Vina | Broad | 0.3819 | 0.2724 | 0.2964 | **0.2248** | 0.1929 → 0.0264 |
| Vina | New scaffold | 0.3279 | 0.1977 | 0.2146 | **0.1650** | 0.1796 → 0.0170 |

On broad Vina, 15.22% of poses were correct. Fast predicted 34.39%
on average and the calibrated new model predicted 14.51%. On broad
GNINA the corresponding numbers were 38.94%, 68.53% and 43.70%.
The paired intervals for the new model's log-loss changes versus
unmodified fast were below zero in all six cohorts. Calibration
transfer depends on how the candidates were generated.

**Other checks.** On the CrossDocked pilot test, pocket Top-1 rose
from 70.43% to 71.69% (+1.27 points, paired 95% interval −0.63 to
+3.65) and log loss fell from 0.4648 to 0.4604. The earlier radial
initialization has a known [ancillary-chain match](gnina-diverse.md#split-and-limitations)
to that pilot test. Across all 2,195 external poses the mean absolute
affinity shift from fast was 0.01243 and the largest was 0.06839.
This measures agreement with fast. No experimental affinity labels
were used.

## An additional source of docked poses

The [previous experiment](gnina-diverse.md) improved the observed Top-1
counts, but its probabilities transferred poorly to GNINA poses. This
round keeps the prior checkpoint as the starting point. It adds Vina
redocking poses from [DecoyDB](https://huggingface.co/datasets/YupuZ/Decoy_DB/tree/c66362269e8740b6eb85db3fe618be1058f558c0)
([dataset paper](https://arxiv.org/abs/2507.06366)), with separate
training, checkpoint selection and probability calibration.

**Eligibility.** Use only complex IDs and pose counts from the merged
score index. Require at least ten poses and a three-character CCD.
Exclude PDB entries in the full CrossDocked receptor index, and PDB
and ligand component IDs in our pilot or expanded fine-tuning sets.
Take the first 7,200 remaining IDs in SHA-256 order. Apply the
[existing evaluation exclusions](gnina-conv.md#data-and-independence)
on the frozen panel before any missing pose exclusions. Check all
polymer entities for complete UniProt, Pfam and sequence cluster data
and restrict sources to human, mouse, rat, bovine or horse. Exclude
known UniProt matches to the pilot validation and test sets too.

**Split.** Of 1,249 eligible complexes, group entries transitively by
PDB and UniProt. Reserve validation and calibration groups with no
known UniProt match to previous fine-tuning. Remove 133 complexes to
keep ligand component IDs disjoint between splits. Before checking
coordinates, 725 complexes belong to training, 197 to validation and
194 to calibration. These three partitions share no PDB, CCD or UniProt
identifiers. Some families and scaffolds appear in multiple development
partitions. The stricter external exclusions are unchanged.

**Pose labels.** We found a mismatch in the public RMSDs. For example,
the first pose of 10GS-VWW gives 4.170 Å in heavy-atom serial order
versus 4.660 Å published. This example was outside the training set.
We verify every model index, Vina score and heavy-atom serial, name and
type against the archive. Map the RCSB ligand graph to the native
PDBQT coordinates by element and connectivity. Use RDKit `CalcRMS`
on each pose in the receptor frame with symmetry correction, without
alignment. Only the recomputed RMSDs define the labels (≤ 2 Å).
Exclude 89 incomplete ligand graphs and six connectivity mismatches.
Of the 93,504 remaining poses, 1,459 changed binary label relative to
the published table. This count includes differences in symmetry handling.
Open Babel assigns receptor types from PDBQT and ligand types from
the mapped template. This preparation differs from the external CIF/SDF
pipeline. It does not establish exact atom typing parity with GNINA.

| Split | Complexes | Poses | Correct | No correct pose |
| --- | ---: | ---: | ---: | ---: |
| Training before removing one-class groups | 673 | 61,108 | 1,134 | 138 |
| Training for ranking | 535 | 47,627 | 1,134 | 0 |
| Validation | 176 | 16,342 | 229 | 62 |
| Calibration | 172 | 16,054 | 250 | 60 |

The 535 training groups cover 158 UniProts, 129 Pfams and 413 nonempty
Murcko scaffolds. Of those, 41 Pfams and 349 scaffolds were absent from
the previous expanded pool. This measures diversity relative to the
previous fine-tuning set. We cannot rule out prior exposure during
upstream GNINA pretraining.

## Hard negatives and probability calibration

Keep every positive pose. At the start of each epoch rescore all 46,493
training negatives. The **hard** run keeps up to 16 highest-scoring
incorrect poses per complex. The **mixed** run keeps the eight hardest
and the first four Vina mistakes, then fills up to 16 from the rest
without replacement. Use the [joint objective](gnina-joint.md) and its
slow Adam rates of 0.000005 for convolution 5 and 0.0002 for the radial
update. Both fits start from the previous docked-only model, with a
zero initial radial increment. Use 12 groups per batch, seed 28 and
six epochs per run. Compute shell statistics on the ranking training
set only.

For every validation complex, freeze two five-pose lists, the first
five in Vina order and the top five by fast across all supplied poses.
These lists can overlap. Include systems with no correct pose.
Choose one of 12 checkpoints by total Top-1 hits across the 352 lists.
Break ties by mean list loss on lists containing a correct pose.
The fast shortlist approximates reranking. GNINA docking search is
outside this training protocol.

After selection, fit a single positive-slope Platt map on the
corresponding 344 lists from the separate calibration complexes.
A pose on both lists counts once per list. Use natural class
frequencies, with a unit quadratic penalty around scale one and
intercept zero. Fold the map into the positive pose readout and
leave the affinity head and the rest of the network unchanged.

**Selection.** The hard run at epoch 6 used 10,704 distinct negatives
over six epochs. It achieved 110/352 validation hits, matching fast
and improving on 98 for the initial model. List loss was 0.8002
versus 0.8822 for fast. The mixed run peaked at 108 hits. See the
[validation history](gnina-decoy-validation.csv). The calibration-only
control fits a separate map to unmodified fast on exactly the same
1,720 pose occurrences. It never contributes to checkpoint selection.

The input to each map is the positive minus negative logit. Apply
`sigmoid(scale * logit + intercept)`. The exported checkpoints already
include the map. Each fits the existing MLX scorer.

| Model | Scale | Intercept | Calibrated checkpoint SHA-256 |
| --- | ---: | ---: | --- |
| DecoyDB | 0.9247105399580523 | −1.4117610812477073 | `a56a33e8d579ecb2f7616e798f51c22777f0f4ee52512447eebba28883db60b7` |
| Fast | 0.8951145624313278 | −2.1200605506534926 | `7879320cca3c5dcb41ae4527670634d02e2bc075bff7c1877f9a47f610b0d90a` |

## Reproduce

Start with the original [pilot](gnina-pilot.md), external, tune and
[diverse](gnina-diverse.md) directories. Keep their cached RCSB
metadata. The commands below run from the repository root on macOS.
Use a new directory for the DecoyDB data. The selective downloader
uses the pinned ZIP directory and checks the CRC of every record.

```sh
mkdir decoy
repo=https://huggingface.co/datasets/YupuZ/Decoy_DB/resolve/c66362269e8740b6eb85db3fe618be1058f558c0
curl -fL "$repo/merged_decoy_scores.csv" -o decoy/merged_decoy_scores.csv
python -m tools.gnina_decoy_candidates pilot external diverse decoy
python -m tools.gnina_new_source pilot external tune diverse decoy --fetch-metadata
python -m tools.gnina_decoy_split pilot external tune diverse decoy
python -c 'import json; print(*json.load(open("decoy/split.json")),sep="\n")' > decoy/ids.txt
python -m tools.fetch_gnina_decoydb decoy --ids decoy/ids.txt
python -m tools.pack_gnina_decoy external tune diverse decoy
cp pilot/fast.npz decoy/
cp diverse/tuned.npz decoy/initial.npz
cp diverse/joint_head.npz decoy/initial_head.npz
```

Use the four resulting NPZ files in a new CUDA job directory. Include
`gnina_decoy_control.py`, `gnina_tune_grid.py`, `gnina_tune_features.py`, `train_gnina_conv.py`,
`train_gnina_joint.py`, `gnina_probability.py` and `train_gnina_decoy.py`
from `tools`. The packed file has an explicit partition per pose.
The GPU job uses no external benchmark or pilot test inputs. The
training run used PyTorch 2.13.0+cu132, Triton and an RTX 5070 Ti.

```sh
python gnina_tune_features.py . train --batch 6
python train_gnina_decoy.py .
python gnina_decoy_control.py .
```

Return `raw.npz`, `tuned.npz`, `fast_calibrated.npz`, `calibration.npz`, `joint_head.npz` and
`selection.json` to `decoy`. On the Mac, check the selected trial,
training hashes, frozen tensors and calibration before scoring.
The three external output folders must be new.

```sh
python -m tools.gnina_decoy_test pilot decoy --verify-only
python -m tools.gnina_decoy_test pilot decoy
python -m tools.gnina_rank_eval external raw_external --pilot pilot --ranker decoy/raw.npz --measure-affinity-drift --workers 5
python -m tools.gnina_rank_eval external calibrated_external --pilot pilot --ranker decoy/tuned.npz --measure-affinity-drift --workers 5
python -m tools.gnina_rank_eval external control_external --pilot pilot --ranker decoy/fast_calibrated.npz --measure-affinity-drift --workers 5
python -m tools.gnina_decoy_compare external diverse_external raw_external calibrated_external --pilot pilot --control control_external --csv decoy/results.csv
```
