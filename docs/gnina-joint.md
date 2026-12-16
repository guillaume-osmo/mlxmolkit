# Joint fine-tuning of the GNINA convolution and radial head

**Keep GNINA fast for general use.** The joint model improved the
CrossDocked pilot result but did not establish a Top-1 gain on the
external benchmark. On strict GNINA it corrected one error and introduced
two. On broad GNINA it improved by one hit. The convolution-only model
still got one more broad GNINA system right than the joint model.

## Same external systems

Each cell under a model is the number of correct first choices (RMSD ≤ 2 Å).
Each system has five supplied poses. The [original evaluation](gnina-external.md)
describes eligibility and exclusions. The rows overlap, covering 302
distinct systems and 2,195 poses. This panel has been examined in prior
experiments. We froze the checkpoint before this round of external scoring.

| Pose source | Cohort | Systems | Fast | Radial | Conv | Joint | Joint − fast in points [95% interval] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GNINA | Strict | 137 | 115 | 115 | 115 | 114 | −0.73 [−3.12, +1.63] |
| GNINA | Broad | 301 | 251 | 251 | 253 | 252 | +0.33 [−1.46, +2.14] |
| GNINA | New scaffold | 120 | 101 | 100 | 101 | 100 | −0.83 [−3.62, +1.91] |
| Vina | Strict | 73 | 23 | 25 | 24 | 23 | 0.00 [0.00, 0.00] |
| Vina | Broad | 138 | 61 | 62 | 62 | 61 | 0.00 [0.00, 0.00] |
| Vina | New scaffold | 63 | 19 | 21 | 20 | 19 | 0.00 [0.00, 0.00] |

Radial denotes the [pairwise head](gnina-rank.md) on fast activations.
Conv denotes the [last convolution only](gnina-conv.md). The runs
match on systems, cluster IDs, pose labels, strict membership and
baseline scores. All six cohort hashes match. The intervals use
10,000 paired cluster bootstrap resamples. The zero-width Vina intervals
reflect no net changes within any sampled cluster. Strict Vina changed
13 choices without changing any hit outcomes. In broad Vina one gain and
one loss occurred in the same cluster. These intervals do not prove
equivalence on future data.

**Other outcomes.** On strict GNINA, log loss increased from 0.8167 to
0.8498 and pose ROC AUC decreased from 0.7966 to 0.7949. On strict Vina,
log loss decreased from 0.3279 to 0.2829 and AUC increased from 0.9341 to
0.9352. Absolute affinity changes versus fast averaged 0.01250 and reached
0.07243 across 2,195 poses. Pearson correlation was 0.99995. This compares
predictions, without measuring experimental affinity accuracy. See the
[matched results](gnina-joint-results.csv) for all scorers and cohorts.

## Training and checkpoint selection

Reuse the [expanded training split](gnina-conv.md#data-and-independence).
It contains 40,731 poses in 10,333 complexes across 230 pockets, with
38,819 correct–incorrect pairs. The CUDA training job only used the
training and validation caches. Both starting checkpoints had previously
been selected on this validation split.

Initialize the fifth convolution with its previously selected weights
and bias. Initialize the 384 radial coefficients and scalar offset with
the previous rank head. Recompute the mean and standard deviation of
each shell feature on the training data using that initial convolution.
Optimize changes to the head in these standardized units, keeping those
statistics fixed. At each update, distribute each coefficient over its
shell and add the resulting weights to the original positive-class row.
Gradients flow through this operation to both the head and the convolution.
The negative-class row, affinity readout and earlier convolutions stay
frozen. The exported file uses the existing MLX inference path.

Use the [same grouped hard negatives](gnina-conv.md#training-protocol)
with binary cross entropy weight 0.15, affinity penalty 4 and pose logit
penalty 0.02 relative to fast. Two Adam runs start from the same inputs
with the same batch order (seed 28, 64 complexes per batch).

| Run | Convolution learning rate | Head learning rate | Epochs |
| --- | ---: | ---: | ---: |
| Slow | 0.000005 | 0.0002 | 8 |
| Moderate | 0.00002 | 0.0006 | 8 |

Select by pocket-averaged validation Top-1, breaking ties with lower
listwise loss. The four controls below were evaluated before fitting.
The chosen joint model was epoch 2 of the moderate run. See the
[validation history](gnina-joint-validation.csv).

| Validation on 26 pockets | Hits out of 157 | Top-1 | Listwise loss |
| --- | ---: | ---: | ---: |
| Fast | 137 | 82.78% | 0.6850 |
| Convolution only | 137 | 82.78% | 0.6439 |
| Radial only | 140 | 84.07% | 0.5827 |
| Combined before joint training | 139 | 82.78% | 0.6246 |
| Joint | 139 | 83.42% | 0.6131 |

The last two models have the same number of hits. Equal weighting of
pockets accounts for their different Top-1 results.

**Pilot test.** Across 2,448 poses in 367 complexes and 57 held-out
pockets, Top-1 rose from 70.43% to 73.64% (+3.21 points, paired 95%
interval −0.54 to +8.22). Log loss decreased from 0.4648 to 0.4309.
The pilot only includes groups with both labels and weights pockets
equally. The external benchmark includes all complete five-pose groups
and weights systems equally.

## Reproduction

Follow the [convolution setup](gnina-conv.md#reproduction) to obtain
`train.npz`, `valid.npz`, `fast.npz` and the frozen feature caches.
Use a separate job directory. Name the earlier convolution checkpoint
`conv.npz` and the previous radial coefficients `rank_head.npz`.
Keep the original results intact. Run alongside the three convolution
scripts on the CUDA host. This run used an RTX 5070 Ti, PyTorch
2.13.0+cu132 and Triton.

```sh
python gnina_tune_features.py . valid
python gnina_tune_features.py . train
python train_gnina_joint.py .
```

On the Mac, put the five input NPZ files and the three outputs
(`tuned.npz`, `joint_head.npz`, `selection.json`) in `joint`.
Run the following from the repository root with the earlier pilot and
external runs available. Use a fresh `joint_external` directory.

```sh
python -m tools.gnina_joint_test pilot joint
python -m tools.gnina_rank_eval external joint_external --pilot pilot --ranker joint/tuned.npz --measure-affinity-drift --workers 7
python -m tools.gnina_joint_compare external rank_external tune_external joint_external --csv joint/results.csv
GNINA_TUNED=joint/tuned.npz GNINA_PILOT=pilot python -m pytest tests/test_gnina_conv.py tests/test_gnina_joint*.py
```

The verifier checks file digests, the selected epoch, changes to both
learned components, frozen tensors and radial folding. On 32 real
pilot poses the maximum absolute probability difference between MLX
and CPU PyTorch was 7.75e-7. Metal and the reference MLX path agreed
exactly. The evaluated `tuned.npz` SHA-256 is
`cc34beffddb304957658eb77585c5e6fa65d26dd1bd996687ce599b0ce2426df`.
