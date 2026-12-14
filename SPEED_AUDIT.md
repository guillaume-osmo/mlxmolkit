# openCHEESE-like scoring and alignment in MLXMolKit

This audit measures an independent implementation inspired by the CHEESE
papers. The scores compare MLXMolKit backends against each other. They do
not establish equivalence to the original CHEESE implementation.

Measured on an M3 Max, 4,000 real drug-like conformers (LIT-PCBA ALDH1 SMILES, ETKDGv3 +
MMFF94, mean 24.0 heavy atoms), Gasteiger charges. Synthetic or low-density molecules score
about 2.2× cheaper than these, so every number here is on real input.

The headline: **scoring was already fast; pose-optimising alignment was the bottleneck**, by
three to four orders of magnitude, and it was also finding *worse* overlays than a proper
quasi-Newton search. Both are now fixed. What remains is the optimiser's bookkeeping, not the
chemistry.

---

## 1. Pose-fixed scoring — healthy

100,000 molecule pairs:

| Path | pairs/s |
|---|---:|
| `cheese_fused.cheese_similarity_matrix_metal`, shape only | **4,743,495** |
| fused Metal, shape + ESP | **4,379,378** |
| fused `cheese_max_similarity_metal` (screening reduction) | 3,797,498 |
| reference MLX, shape only | 1,051,601 |
| reference MLX, shape + ESP | 352,761 |

The fused kernel is **12.4× the reference MLX path** on shape + ESP. For calibration, the
fastest third-party GPU engine measured on the same hardware reaches roughly 6 M pairs/s, but
on a *cheaper* objective — type-matched single Gaussians for colour, against our six-term
ESP-Sim expansion of 1/r — so this is the right order of magnitude for a strictly harder
problem.

Nothing to do here.

## 2. Alignment — where the time went

`align_cheese_pair` refined each start by coordinate descent over a 12-point stencil (6
rotations ±, 6 translations ±), every candidate a full O(A²) NumPy overlap, up to 80 steps over
12 starts — some 11.5k evaluations per pair, single-threaded.

| | pairs/s |
|---|---:|
| `align_cheese_pair`, default (256 starts, top-12 refine, 80 steps) | 1.4 |
| `align_cheese_pair`, four starts, one refinement, 20 steps | 30.3 |

And it was losing on *quality*, not just speed. Against a reference 10-start f64 BFGS on 60
pairs, shape only:

```
reference BFGS   mean shape Tanimoto  0.6378
align_cheese_pair                     0.6137
pearson 0.9562   spearman 0.9465   reference higher on 51/60
```

Analytic gradients with a real quasi-Newton method beat a coarse rotation grid with a
step-shrinking local search. A tuning pass was never going to close this.

## 3. What replaced it

**`cheese_align_mlx`** — exact gradients and the existing batched L-BFGS, with `(pair, start)`
flattened into the batch dimension so every start of every pair is one independent
minimisation beside the others.

**`cheese_align_fused`** — the same value and gradient from one Metal kernel, because autodiff,
while exact, materialises every intermediate. One value-and-gradient cost 48.6 ms for 8.5 M
atom-pair terms on 16,000 poses of 23-atom molecules: **0.2 G terms/s**, some 570 times the
cost of one pass over the pair tensor for work that needs about three. `dist2`, `exp_sum`,
`mixed`, `pref`, the exponential, their products and every backward counterpart were each a
tensor written to memory and read back.

The kernel gives one thread one pose, walks both atom lists in registers and writes no atom
pair anywhere, taking the derivative in the same loop as the value from exponentials each term
already needed. It returns `dO/dM` and `dO/dT` rather than a torque, which leaves it with no
opinion about how a rotation is parametrised — Rodrigues is differentiated by MLX on 3×3
matrices, where no atom pair exists.

4,000 pairs, four starts, overlays identical to 1e-5 between the two backends:

| | autodiff | fused |
|---|---:|---:|
| shape | 1,080 pairs/s | **2,024** |
| shape + ESP | 511 pairs/s | **1,787** |

The electrostatic channel is nearly free now that its exponentials reuse the squared distance
already in registers; autodiff paid nine more pair tensors for it.

Against the original `align_cheese_pair`, that is **~1,400× on combined** and ~670× on shape,
while matching or beating its overlay quality (`octahedral24` starts: +0.0008 mean shape
Tanimoto, better on 56/60 pairs).

## 4. The bottleneck has moved

The kernel is no longer where the time goes. In isolation it runs **1.82 G atom-pair terms/s**
while producing the value *and* both gradients — within 1.4× of what `cheese_fused` reaches for
the value alone — which makes it about **18% of a solve** at 16,000 rows.

The other 82% is `batch_lbfgs` per-iteration bookkeeping and host synchronisation. Its `update`
is already `mx.compile`d, so this is line-search control flow and the per-iteration GPU→CPU
sync, not unfused arithmetic. That cost barely depends on batch size, so throughput still
climbs with the batch:

| pairs per call | pairs/s |
|---:|---:|
| 4,000 | 2,049 |
| 8,000 | 3,170 |
| 16,000 | 4,177 |
| 32,000 | 5,154 |

Two consequences: **use large chunks**, and the next real gain is in the optimiser rather than
the kernel. `batch_lbfgs` is shared with distance geometry, so reworking it is its own task with
its own regression surface.

A dead end worth recording: naming the 18 gradient accumulators as scalars instead of
`float[9]` made no measurable difference — the Metal compiler was already promoting them out of
thread-local memory.

## 5. Found along the way

`rdkit_proteins.gasteiger_charges` returned `None` for the whole of 5KIR because the 2 Co atoms
of the cobalt-protoporphyrin made 264 atoms non-finite, discarding 17,903 perfectly usable
charges. `CHARGE_SUBSTITUTIONS` covered Se→S but no transition metals. Fixed separately on
`feat/epop-extended-charges` in `rdkit-proteins`: zeroing a metal's parameters is not the fix
but the bug itself, since `ionX = a+b+c` is a denominator, so the atom's bonds have to be cut
out of the equalisation instead.

---

## Reproduction

The harness lives outside the repository, in a scratch directory, and is not committed:

- `audit/gen_confs.py` — builds the real conformer library from LIT-PCBA ALDH1
- `audit/bench_cheese.py` — the scoring and alignment benchmark reported above
- `audit/check_align_mlx.py` — batched aligner correctness and speed against the NumPy path
- `audit/lib4000.sdf` and the recorded hit tables

Gradient correctness is pinned in `tests/test_cheese_align_fused.py`, which cross-checks the
hand-derived kernel gradient against autodiff at random rotations and translations for both
channels.

## Follow-up to #22 — rigid-pose L-BFGS

Select `backend="fused_metal"` on `align_cheese_batch` to run the six-coordinate
L-BFGS recursion and line-search decisions on Metal. At existing completion
checks, batches with at least 1,024 poses drop finished rows once at least
two thirds have stopped. The solver restores original row order before
choosing a winning start. Dot products and safeguarded backtracking interpolation
stay in MLX on the GPU. Moving interpolation into the custom kernel changed
some winning starts in testing. The default at that point was `fused`.

The M3 Max rerun used the first ALDH1 molecule against all 4,000 conformers
including itself, four inertial starts, Gasteiger charges and electrostatic
weight 1.0. Median pairs/s over three timed calls after one warm-up, rotating
backend order and excluding input preparation, were as follows.

| Backend | Shape | Combined |
|---|---:|---:|
| fused (#22) | 1,797 | 1,796 |
| fused_compact | 2,837 | 2,834 |
| fused_metal | 3,276 | 2,858 |

All returned fields matched between compact and Metal. The extra combined
gain over compaction was only 0.8% in this run and may be timing noise.
Relative to #22 the maximum absolute objective differences were 7.46e-7
for shape and 4.18e-7 for combined, with different winning starts in
16 and 21 pairs respectively. A close score does not guarantee the same pose.
These checks measure agreement on one library, not enrichment or docking accuracy.

Run `PYTHONPATH=. python tools/benchmark_pose_metal.py 4000 lib4000.sdf 3`
with the audit SDF. Each row lists objective, trial (zero is warm-up), backend,
pairs/s, evaluation count, changed fields, maximum objective difference and
number of changed starts relative to the compact warm-up.

## openCHEESE-like rigid overlay at 4k to 32k pairs

Use `fused` as the reference for pose reproducibility. Select `fused_metal`
explicitly for throughput when occasional differences in pose are acceptable.
This is a backend comparison, with no external ground truth for binding poses.

The M3 Max timing sweep repeats the same 4,000 ALDH1 conformers and first
probe to isolate batch size. Each call uses four inertial starts per pair,
the default solver tolerances and electrostatic weight 1.0. Values are median
pairs/s over three calls, alternating order, including the first call and
excluding RDKit and batch preparation.

| Pairs | Shape fused | Shape Metal | Combined fused | Combined Metal |
|---:|---:|---:|---:|---:|
| 4,000 | 1,745 | 3,184 | 1,726 | 2,922 |
| 8,000 | 2,817 | 4,585 | 2,650 | 4,565 |
| 16,000 | 3,480 | 5,463 | 3,492 | 6,316 |
| 32,000 | 4,411 | 6,265 | 4,322 | 8,371 |

The repeated probe hid outliers. A second experiment paired each of the
first eight probes with all 4,000 references. Both runs reproduced the
same discrepancies. All 32,000 pairs converged with both backends and
the global top 100 sets matched in each mode.

| Diagnostic vs fused | Shape | Combined |
|---|---:|---:|
| Objective lower by more than 1e-5 | 2 | 2 |
| Objective higher by more than 1e-5 | 2 | 1 |
| Largest objective loss | 0.004584 | 0.002163 |
| Worst probe / reference (zero-based) | 4 / 1646 | 5 / 2745 |
| Different winning start | 829 | 766 |
| Pose RMSD above 0.1 Å | 3 | 6 |
| Maximum pose RMSD (Å) | 3.48 | 8.19 |

RMSD compares the transformed probe atoms in the reference frame, with
fixed atom indices and no second alignment or symmetry correction. An
alternative orientation can therefore have a large RMSD and a similar score.
The 1e-5 threshold is a diagnostic for this comparison.

Run from the checkout with the original audit SDF. The first command repeats
probe 0 and the references. The second varies the probes.

```sh
PYTHONPATH=. python tools/benchmark_opencheese_scale.py lib4000.sdf
PYTHONPATH=. python tools/benchmark_opencheese_scale.py lib4000.sdf --sizes 32000 --probes 0 1 2 3 4 5 6 7 --runs 2
```

### An alternative that keeps the original direction calculation

With the original L-BFGS direction, the combined discrepancies disappeared
but one shape loss over 1e-5 remained. Keeping the original uncompiled
pose function as well eliminated that last discrepancy on these inputs.
The `fused_state` backend makes both choices while retaining active
compaction and Metal state updates.

In one paired run on the eight-probe batch, `fused_state` reached 6,619
shape pairs/s versus 4,143 for `fused`, and 6,433 combined pairs/s versus
3,958. All objective, shape and ESP differences and pose RMSDs were zero.
The winning starts, convergence flags and iteration counts also matched.
This result on one library and GPU does not guarantee parity on other
workloads. To repeat this check, add `--candidate fused_state` to the
eight-probe command above.

The audit SDF SHA-256 is
`a0b037982e7783182c0489824f08174ae1a463264fa2627a20083cf786d9888b`.

## Default backend validation on four additional LIT-PCBA targets

The default for `align_cheese_batch` is now `fused_state`. The previous
`fused` backend remains available explicitly. Both returned exactly equal
values for all 12 fields, including scores, rotations, translations, starts,
iteration counts, convergence and evaluation counts on the following inputs.
This checks numerical agreement on the tested inputs, not binding accuracy.

Each target contributed 8 distinct active probes × 4,000 disjoint inactive
references from the LIT-PCBA validation split. The harness checks canonical
isomeric SMILES and rejects repeated unordered pairs even across targets.
Both objectives use the same 128,000 pairs, four starts and ESP weight 1.
We used cached RDKit conformers and recomputed Gasteiger charges. Throughput
is pairs/s for one call per backend and objective on M3 Max (MLX 0.31.2,
RDKit 2026.03.2). Backend order alternated by target. Input preparation and
result comparison were excluded. Timings can vary.

| Target | Shape fused | Shape fused_state | Combined fused | Combined fused_state |
|---|---:|---:|---:|---:|
| FEN1 | 3,808 | 6,531 | 3,893 | 6,232 |
| GBA | 4,052 | 6,608 | 4,242 | 6,488 |
| VDR | 4,166 | 6,725 | 4,197 | 6,504 |
| PKM2 | 4,264 | 5,694 | 4,318 | 6,179 |

To run the comparison, provide one SDF per target with an integer
`active` property (1 for active, 0 for inactive). The harness takes the
first eligible molecules in file order, prints the SHA-256 of each ordered
list of molecular identities, and exits unsuccessfully on any discrepancy.

```sh
PYTHONPATH=. python tools/benchmark_opencheese_parity.py FEN1.sdf GBA.sdf VDR.sdf PKM2.sdf
```

## Profiling the fused_state default after #25

The 32,000-pair workload contains 128,000 starting poses. Pairwise score
evaluations dominate the iterative solver, but substantial work happens
before and after it. On FEN1 the synchronized profile below includes explicit
MLX evaluation barriers after setup, each trial evaluation, each update and
final rescoring. These barriers inhibit CPU/GPU overlap. The numbers identify
costly phases and are separate from the paired wall-clock benchmark.

The implementation reuses self overlaps within a call when at least half
the rows repeat, matching exact bytes of coordinates, exponents, amplitudes
and charges. Gaussian shape factors are shared across starts. Six different
ESP widths require six reductions, still accumulated in the original nine-term
order. Shape-only refinement skips ESP exponentials in the gradient kernel
and computes the reported ESP scores during final rescoring. At 32,768 or
more live solver rows, a 40% drop now triggers compaction. On FEN1 shape,
the batch first shrank at evaluation 15 instead of 20.

### Paired wall time

Measured on the same four validation sets and order hashes as above. Each
backend ran once per target and objective on the same inputs in the same
process, alternating order by target. Both sides used `fused_state`. The
baseline loaded the unmodified alignment, Metal gradient and L-BFGS modules
from #25 under separate module names. Input preparation was excluded.

| Target | Shape #25 | Shape updated | Combined #25 | Combined updated |
|---|---:|---:|---:|---:|
| FEN1 | 4,788 | 6,837 | 4,796 | 6,709 |
| GBA | 5,179 | 7,040 | 5,230 | 6,611 |
| VDR | 5,060 | 6,420 | 4,869 | 6,709 |
| PKM2 | 4,473 | 5,640 | 4,813 | 6,273 |

Rates are pairs/s. The total time implied by these rounded rates fell from
52.35 s to 39.37 s, about 33% higher throughput. Use the paired rates for
this comparison because absolute rates vary across sessions. Workloads
with few repeated structures may benefit less.

All 12 result fields matched by shape, dtype and exact value across all
eight comparisons. The 128,000 unique pairs converged in both modes with
70 batched evaluations per call. This result is specific to the tested
inputs, hardware and software.

### FEN1 synchronized profile in seconds

| Phase | Shape #25 | Shape updated | Combined #25 | Combined updated |
|---|---:|---:|---:|---:|
| Input setup and self overlaps | 1.44 | 0.52 | 1.43 | 0.50 |
| Initial state | 0.12 | 0.13 | 0.12 | 0.11 |
| Trial scoring and gradients, including checkpoint work | 2.89 | 2.42 | 2.58 | 2.52 |
| Optimizer state and directions | 1.50 | 1.51 | 1.45 | 1.45 |
| Restore solver order | 0.03 | 0.04 | 0.05 | 0.05 |
| Final rescoring and pose selection | 1.59 | 0.78 | 1.70 | 0.72 |

Trial scoring and gradients remain the largest phase. The next useful
profile would separate overlap-kernel time from pose construction and the
rotation derivative inside that phase. Preserve the reduction order when
investigating changes to the L-BFGS direction, given the pose differences
in the earlier eight-probe experiment.

## Separating rotation and overlap costs after #26

On the M3 Max the rotation derivative was the most expensive part of a
trial. The profile below uses FEN1 with 32,000 pairs and four starts. It
sums elapsed seconds across 70 evaluations, including the smaller batches
after compaction. Separate MLX evaluation barriers surround construction
of the rotation and translation, the packed overlap kernel, metric weights
and the rotation vector-Jacobian product (VJP). The VJP includes the pose
work MLX repeats during differentiation. Timings include dispatch and
synchronization overhead, so they cannot be summed to predict throughput.

| Phase | Shape #26 | Shape updated | Combined #26 | Combined updated |
|---|---:|---:|---:|---:|
| Pose construction | 0.82 | 0.42 | 0.89 | 0.42 |
| Overlap and atom gradients | 0.55 | 0.43 | 0.66 | 0.58 |
| Score weights and cotangents | 0.46 | 0.46 | 0.52 | 0.49 |
| Rotation VJP | 1.95 | 0.91 | 1.88 | 0.95 |
| Optimizer update | 1.63 | 1.30 | 1.63 | 1.42 |

Only the pose matrix products changed. Variation in the other phases,
including overlap and optimizer updates, should not be attributed to a
kernel change there. The largest single measured phase is now the optimizer
update, including the reference L-BFGS direction.

For at least 4,096 live poses, `fused_state` uses a Metal 3×3 matrix product
for the skew-matrix square and composition with the start frame. Its VJP
uses the same product for both transpose products. Explicit nested FMA
operations preserve the order observed for MLX 0.31.2 float32 matmul on
this machine. In a separate random 128,000-pose VJP microbenchmark the
average time over 25 calls dropped from 51.85 to 11.79 ms. At 1,000 rows
the custom dispatch was slower, so small batches retain MLX matmul.

### End-to-end paired checks

We used the four SDFs and exact identity-order hashes from the previous
experiment. The baseline loaded #26 under separate module names. Both
versions ran `fused_state` on the same prepared inputs without profiling
barriers, one call per mode and target, alternating order by target.

| Target | Shape #26 | Shape updated | Combined #26 | Combined updated |
|---|---:|---:|---:|---:|
| FEN1 | 6,276 | 8,127 | 6,275 | 8,568 |
| GBA | 7,281 | 9,299 | 6,841 | 8,991 |
| VDR | 7,147 | 9,263 | 7,031 | 8,959 |
| PKM2 | 7,138 | 9,233 | 6,536 | 8,469 |

Rates are pairs/s. Aggregate throughput rose by 30.2% (29.1% shape,
31.3% combined), based on the summed times implied by the rounded rates.
All 12 fields matched by shape, dtype and exact numerical value for all
128,000 unique pairs under each objective. All pairs converged and each
call took 70 evaluations. The observations apply to these workloads and
this MLX/device combination. Timings can vary between sessions.

## Ordered six-coordinate L-BFGS direction

The `fused_state` backend now computes the two-loop direction in a Metal
kernel. MLX 0.31.2 on M3 Max rounded each float32 product before summing
the six coordinates left to right in the reference calculation. Disabling
contraction and reassociation in this kernel keeps the reductions and
vector updates in that order. The other backends retain their prior math.

With 128,000 random directions and history lengths 0 through 10, the
compiled MLX recursion averaged 2.613 ms and the ordered Metal kernel
0.204 ms over 25 calls. Outputs matched exactly. This microbenchmark
isolates the direction calculation, excluding the objective and line search.

### Four-target results against d2f2fa5

Both versions used `fused_state` including the specialized rotation products.
The ordered kernel was the only solver change. We checked the same four
32,000-pair validation sets and their identity-order hashes. One warm-up per
backend, target and mode preceded four timed repetitions with alternating
backend order. These are median pairs/s excluding input preparation.

| Target | Shape previous | Shape ordered | Combined previous | Combined ordered |
|---|---:|---:|---:|---:|
| FEN1 | 44,086 | 49,545 | 42,960 | 46,978 |
| GBA | 45,837 | 51,723 | 45,630 | 51,885 |
| VDR | 44,969 | 51,391 | 43,772 | 48,792 |
| PKM2 | 44,890 | 50,837 | 43,577 | 49,134 |

Summed timed calls took 23.083 s before and 20.493 s after. Throughput
improved 13.4% for shape, 11.9% for combined and 12.6% overall. Both versions
ran faster than in the earlier session. Compare only paired measurements
from this run. All 32 timed comparisons and eight warm-up comparisons
matched exactly on all 12 fields, including dtype and shape. This covers
128,000 unique molecular pairs evaluated under both objectives. The results
are specific to this MLX version and device.
