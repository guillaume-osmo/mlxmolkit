# Can GNINA select better cofolded poses?

This independent time split tests two questions. How often does a generator put
a close pose among five predictions? When it does, can a frozen GNINA ranker
pick it more often than the generator's own confidence score? Only the second
question measures ranking. The earlier 12-system hardware and parsing check
and all five of its proteins are excluded.

**What is the ensemble?** It is a single MLX checkpoint combining two
GNINA-based pose rankers. The first was fine-tuned on 535 DecoyDB
complexes. The second continued training on CrossDocked and an expanded
2,854-complex DecoyDB set. We combine their raw pose logits with weights
of 20% and 80%, respectively, then apply a calibration learned on separate
data. Both members share four convolutional blocks and run in one pass.
The three cofolding models supply candidate structures. None of their
confidence scores enter this ensemble. See the [training and export
details](gnina-ensemble.md).

## Primary results with the query sequence alone

We attempted 126 cases with each generator. OpenBind‑0 and Preview 2
returned five predictions for every input. SimpleFold2 returned five
predictions for 125. Its ligand preprocessing failed on 9SZO because it
could not preserve stereochemistry. The table compares those same 125
complexes across 79 proteins and 44 linked groups. We scored 1,885 poses
in this condition and 1,585 in the separate alignment comparison below.

| Generator | Own Top-1 | GNINA fast | Ensemble | Any of five | Mixed sets | Ensemble gains / losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SimpleFold2 | 70 (56.0%) | 71 | 75 | 85 | 34 | 9 / 4 |
| OpenBind‑0 | 1 (0.8%) | 0 | 1 | 1 | 1 | 0 / 0 |
| OpenFold3 Preview 2 | 1 (0.8%) | 1 | 2 | 2 | 1 | 1 / 0 |

On SimpleFold2 poses the ensemble improved Top-1 by 4.0 percentage
points (95% paired interval −2.0 to +10.1, group sign-flip p = 0.313).
Counting the missing case as a miss gives 70/126 and 75/126 respectively.
The earlier DecoyDB checkpoint alone selected 76 of 125. These results
do not establish a consistent benefit from blending the two checkpoints.

Without homologs or templates, very few OpenFold3 predictions had a usable
ligand pose. The median of the best of five pocket Cα RMSDs was 11.16 Å
for OpenBind‑0 and 11.36 Å for Preview 2, versus 0.44 Å for SimpleFold2.
Only one candidate set per OpenFold3 checkpoint could distinguish rankers.
These are specific results for this restricted input mode and software.

### What the sequence alignments changed

Holding the 105 matched cases fixed, the number of correct native Top-1
predictions changed from **1 to 58** for OpenBind‑0, **1 to 54** for
Preview 2 and **64 to 67** for SimpleFold2. For the same cases SimpleFold2
plus the GNINA ensemble went from 69 to 67. The main difference here
is the sensitivity of OpenFold3 to input information. The comparison
cannot separate the effects of pretraining, architecture and preprocessing.

## Results with alignments

**SimpleFold2's own score selected the most correct poses on the matched
panel. GNINA made the largest difference for Preview 2.** The supplementary
alignment set contained 106 cases. We report the 105 complexes from 67
proteins and 36 linked groups that all three generators completed.
SimpleFold2 could not construct the input for 9SZO with the specified
stereochemistry. We kept the molecule unchanged and counted the failure
in end-to-end yield. Both OpenFold3 checkpoints succeeded on that case.

| Generator | Own Top-1 | GNINA fast | Ensemble | Any of five | Mixed sets | Ensemble gains / losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SimpleFold2 | 67 (63.8%) | 67 | 67 | 78 | 31 | 5 / 5 |
| OpenBind‑0 | 58 (55.2%) | 59 | 60 | 68 | 22 | 5 / 3 |
| OpenFold3 Preview 2 | 54 (51.4%) | 61 | 61 | 69 | 23 | 7 / 0 |

SimpleFold2's lead over OpenBind‑0 was 8.6 percentage points (95% paired
interval −5.2 to +17.0). Against Preview 2 it was 12.4 points (0.0 to
+24.4). On the 57 matched cases with no training, validation or calibration
protein or scaffold match, SimpleFold2 and OpenBind‑0 tied at 36. The lead
depends on which proteins and ligands are evaluated.

OpenBind‑0 led Preview 2 by four Top-1 hits, with 11 paired gains and
seven losses (+3.8 points, −3.7 to +17.7). The generators had very similar
five-pose coverage, 68 and 69. A common GNINA ensemble selected 60 and
61 correct poses respectively. We cannot attribute this difference to
training-set size, architecture or confidence tuning in isolation.

The ensemble changed Top-1 by 0.0 points on SimpleFold2 (−6.5 to +7.3),
+1.9 on OpenBind‑0 (−6.3 to +6.4) and +6.7 on Preview 2 (+1.2 to +10.8).
The seven Preview 2 improvements came from only four independent groups
(exact paired p = 0.125). The data do not justify making the ensemble
the default over fast. Median ligand RMSD for the generator's pick and
the ensemble's pick was 1.21 and 1.17 Å on SimpleFold2, 1.45 and 1.46 Å
on OpenBind‑0, and 1.83 and 1.45 Å on Preview 2.

### Can the generators complement each other?

These are **exploratory** comparisons made after seeing the results.
We pooled predictions for each complex, keeping each ligand with its own
predicted receptor. We ranked by frozen GNINA scores without fitting a
new calibration. Each row still selects a single pose for each of the
same 105 complexes.

| Candidate sources | Candidates | Fast hits | Ensemble hits | Any correct candidate |
| --- | ---: | ---: | ---: | ---: |
| SimpleFold2 | 5 | 67 | 67 | 78 |
| SimpleFold2 and OpenBind‑0 | 10 | 68 | 69 | 88 |
| All three generators | 15 | 73 | 76 | 92 |

OpenBind‑0 contributed ten cases that had no usable SimpleFold2 candidate.
Preview 2 added four more. With all 15 predictions the ensemble gained
15 cases and lost six relative to SimpleFold2 alone (+8.6 points,
interval 0.0 to +18.8, group sign-flip p = 0.109). Against fast on those
identical 15 predictions, the ensemble gained four and lost one (+2.9
points, interval −0.8 to +9.0, p = 0.375). The first comparison changes
the candidate generator and budget. Only the second isolates the ranker.

We also averaged over all 1,500 ways to take two samples from each of
two generators and one from the third. Each complex contributes one
expected outcome. With five candidates, the ensemble achieved 69.5%,
versus 68.1% for fast and 63.8% for SimpleFold2's original Top-1.
The ensemble difference from SimpleFold2 was +5.7 points (−2.7 to +13.3).
This controls the number of scored poses. It still requires three model
runs and does not control GPU time.

If two choices are useful, SimpleFold2's first two covered 69 cases.
Keeping its first choice and using the ensemble's highest-ranked other
sample covered 73. Returning the first choice of SimpleFold2 and the
first choice of OpenBind‑0 covered 79. These count a hit anywhere in the
shortlist. They cannot be compared directly to single-pose success.

The 15-pose pool still leaves 16 recoverable selection errors and 13
cases with no close candidate. This motivates testing a small selector
that combines native confidence, the gap to the runner-up, GNINA scores
and agreement between generators. Fit it on earlier, separately licensed
examples and test it once on new proteins and scaffolds. This panel has
already informed the design and should stay out of fitting and selection.

## Frozen test set

The [panel](gnina-post-panel.json) contains 126 X-ray complexes released
9 July 2025 through 9 December 2026. There are 121 human and five mouse
structures, 80 UniProt IDs, 54 Pfams, 126 distinct ligand graphs and 123
Murcko scaffolds. We froze the inputs before generating validation poses.
The experiment does not train, recalibrate or select a checkpoint.

The [RCSB search](https://search.rcsb.org/) covered structures released
from 1 July 2025 through 16 December 2026. We required one protein entity
of 40–400 residues, a nonpolymer, resolution at most 2.8 Å and a human,
mouse, rat, bovine or horse source. We screened 2,334 entries, retained
978 after initial metadata and chemistry checks, 816 after further target
and ligand exclusions, and 219 after coordinate checks. We required one
unambiguous organic ligand of 10–48 heavy atoms with a nonempty scaffold.
All ligand heavy atoms had to be observed with occupancy at least 0.90.
We excluded linked ligands, ambiguous sites, alternate ligand locations,
other chains or crystal mates within 4 Å, and sites with fewer than six
residues in contact within 5 Å.

We selected one site per entry. Within a UniProt ID we preferred higher
occupancy, better resolution, more contacts and then lexical PDB order.
We kept at most two distinct ligands, preferring different scaffolds.
This gives a restricted sample of well-resolved mammalian complexes.
It does not represent large assemblies or the whole PDB.

### How independent is it?

No PDB accession, CCD code or canonical ligand graph ignoring stereochemistry
matched the recorded local training, validation, calibration, test or pilot
records. Similar targets and scaffolds were more common. We report overlapping
subsets and retain the original 126 as the denominator for coverage.

| Exclusions applied | Systems | UniProt IDs | Linked groups |
| --- | ---: | ---: | ---: |
| Full time split | 126 | 80 | 45 |
| Training proteins | 90 | 58 | 37 |
| Training proteins and scaffolds | 83 | 56 | 35 |
| Training proteins, Pfams and scaffolds | 42 | 28 | 22 |
| Training, validation and calibration proteins and scaffolds | 71 | 47 | 30 |
| Also previous test panels and pilots | 26 | 20 | 18 |
| Also any recorded Pfam in those sources | 6 | 5 | 5 |

The last four rows are sensitivity analyses. A match in any listed category
excludes a case. The final row is too small to support a general conclusion.
Some older entries have no Pfam annotations. The audit covers local records
and cannot establish what every upstream model or language encoder has seen.

## Comparisons

Each model receives the same canonical protein sequence and isomeric ligand
SMILES, with no experimental coordinates, ligand template, supplied homologs,
server alignments or protein templates. Each generates five poses on a single
RTX 5070 Ti. Equal sample counts do not imply equal compute. Query-only
performance may differ substantially from runs with MSAs and templates.

In an initial run we incorrectly disabled the query MSA features as well
as the remote MSA server. Tensor checks on an excluded control revealed an
all-gap row and a zero profile across all 120 residues in both OpenFold3
versions. We excluded those predictions from both reported conditions. Enabling
the local query row with the server off restored all 120 residues, and
every MSA feature matched an explicit one-sequence file. This correction
uses the original panel, sequence, ligand, weights and sampling budget.

- [OpenBind‑0](https://openfold-3.readthedocs.io/en/latest/parameters_reference.html)
  uses the 174k checkpoint with a June 2025 training cutoff. It runs in
  OpenFold3 without steering or optional rollout acceleration.
- [OpenFold3 Preview 2](https://github.com/aqlaboratory/openfold-3/tree/0.4.5)
  uses the older 155k checkpoint with a 2021 cutoff and 0.4.5 software. Both
  OpenFold3 runs use three recycles and five samples at seed 42 with
  200 diffusion steps.
- [SimpleFold2-3B](https://github.com/apple-aiml-research/ml-simplefold/tree/79af3612c0aa8972e4133085bbca23434b0bfb29)
  uses the official confidence model, one sample per seed 42–46, 200 steps
  and the default step scale of 1.5. We streamed model weights through GPU
  memory and reused encoder outputs only for identical input rows. This
  standalone comparison is noncommercial research under the
  [Apple model terms](https://github.com/apple-aiml-research/ml-simplefold/blob/main/LICENSE_MODEL).
  No Apple weights or generated structures are distributed.

[OpenBind‑0](https://openbind.uk/news/blog-openbind-0-advancing-open-molecular-structure-prediction/)
is an OpenFold3 checkpoint selected for protein–ligand performance before
adding experimental OpenBind training data. Its [release notes](https://github.com/aqlaboratory/openfold-3/releases/tag/v0.5.0)
describe changes to training crops and normalization, as well as fixes
to alignment profiles, pairing, depth limits and template handling.

### Supplementary human alignment control

After diagnosing the input issue, we added a separate comparison with
precomputed alignments. We keep the same sequences, ligands and sampling
budget. The control covers 106 of the 126 systems, spanning 68 human
proteins and 37 linked groups. We report query-only results again on this
same subset when estimating the effect of adding alignments.

We projected existing columns from [LiteFold Inc.'s human proteome MSAs](https://huggingface.co/datasets/LiteFold/human-proteome-wide-msa/tree/632cfc87f567e429570897c3addd80665a697f3e)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) onto the
deposited query. Eligibility required a unique ungapped mapping with
at least 97% identity and 90% coverage. The first row always matches the
deposited sequence exactly. Uncovered ends have no homolog support.
We excluded five mouse cases, one missing accession, four internal indels,
six low-coverage and four low-identity mappings. Of the 106 admitted cases,
23 have an exact full match, 50 an exact core and 33 some substitutions
in the reference alignment query. The files contain 503–512 rows.
The models subsample differently, so identical files need not imply equal
effective alignment depth. Neither condition uses structural templates.

On a 324-residue input, both OpenFold3 loaders preserved all 512 supplied
rows plus the separate query row. Preview 2's computed profile differed
from independently counted amino-acid frequencies at all 324 positions.
OpenBind‑0 matched the counts. We kept the [released Preview 2 implementation](https://github.com/aqlaboratory/openfold-3/blob/0.4.5/openfold3/core/data/primitives/sequence/msa.py#L1214-L1216)
unchanged. We cannot separate the effect of preprocessing from other
model differences in this comparison.

### Scoring and uncertainty

The primary contrast is the [fixed 20/80 ensemble](gnina-ensemble.md)
against each model's highest overall ranking score. The first sample
wins ties. For each prediction we score its own predicted receptor and
ligand in their original frame with MLX. Only evaluation uses experimental
coordinates. The secondary controls include first sample, ipTM, GNINA fast
and both ensemble members. The best-of-five oracle uses the reference and
is an upper bound on what a selector can achieve.

A hit requires ligand heavy-atom RMSD ≤ 2 Å after least-squares fitting
the predicted protein to the experimental Cα atoms within 10 Å of the
native ligand. We use a proper rotation, minimize over element- and
connectivity-preserving ligand symmetries without bond order, and never
fit the ligand separately. A sensitivity analysis aligns the whole protein.
This is a geometric endpoint. It does not check physical validity or lDDT-PLI.

For each generator we keep systems with all five scores and labels and
record every failure separately. Cross-model comparisons use the common
complete systems. The end-to-end yield counts incomplete systems as misses.
The headline includes all-negative and all-positive sets. Only mixed sets
can change the ranking result. Macro rates give equal weight to each
UniProt. Comparisons use 10,000 paired bootstrap samples of whole connected
groups, joining shared UniProt, Pfam, 30% sequence cluster or ligand graph.
The largest group contains 33 systems. We also report the analysis without
it. Exact two-sided group sign-flip tests are unadjusted. Sparse discordant
groups limit precision. Zero observed differences cannot establish parity.

### What Apple's result means

On the [published OpenBind task](https://arxiv.org/html/2612.08478v2#S4.F5),
SimpleFold2 reached 42.1% and Preview 2 reached 35.5% under a top-25
criterion combining RMSD, interaction fidelity and PoseBusters validity.
This tests whether any of 25 samples passes. It cannot establish better
Top-1 ranking. Apple used step scale 1.0 for that task. The same paper's
separate ablations support contributions from combining two language
encoders and from training data. They do not isolate a cause of the gap
to Preview 2. Our five-sample, query-only study evaluates a different
question.

## Reproducing the analysis

The [binary outcomes](gnina-post-outcomes.csv) give a row per completed
system, generator and input condition. Each selector column records
whether its chosen pose was a hit. The `positive_poses` column counts hits
among the five. The [summary](gnina-post-results.csv) reports matched
fractions and paired differences for every cohort. A blank contrast
indicates the generator's own ranking, the reference for that comparison.
The [pooling report](gnina-post-pooled.json) covers separate post-hoc
analyses requiring all three generators. It uses full-precision scores
internally and resolves cross-generator ties in SimpleFold2, OpenBind‑0,
Preview 2 order. No system is counted more than once per estimate.

Run `python -m pytest -q tests/test_gnina_post_compare.py` to reproduce
the grouped analysis from the committed outcomes without any weights.

The panel records release dates, label asym IDs, identifiers, group labels
and overlap flags. The original full manifest SHA-256 is
`782749ee59815317880c0eea08c67a0dc4148ab0a49d1a33991cc25a33f53c88`.
The generation-only sequence and SMILES input digest is
`9d36615bab083a2cda24cc32be10d680a818fa68eeeead23538b64449a0f3f2a`.
Raw coordinates and checkpoints are separate.

1. `tools.gnina_post_eval` reads the full reference manifest, native and
   CCD mmCIFs and saved prediction paths. It checks file digests, atom
   correspondence and receptor sequence before writing separate labels
   and prediction-only inputs. The public panel alone is sufficient for
   grouping and comparing already scored poses.
2. `tools.gnina_post_score` types and grids only the generated structures
   and computes four scores. Use the four checkpoint paths in its CLI.
3. Concatenate the per-generator label files and the per-generator score
   files separately. The key is PDB ID, generator and sample number.
   Missing records appear in the coverage section.

```sh
python -m tools.gnina_post_compare docs/gnina-post-panel.json labels.jsonl scores.jsonl report.json --include-preview2
```
