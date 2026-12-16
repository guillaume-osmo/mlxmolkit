# Can GNINA select better cofolded poses?

This independent time split tests two questions. How often does a generator put
a close pose among five predictions? When it does, can a frozen GNINA ranker
pick it more often than the generator's own confidence score? Only the second
question measures ranking. The earlier 12-system hardware and parsing check
and all five of its proteins are excluded.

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
versions. We excluded those predictions from the main evaluation. Enabling
the local query row with the server off restored all 120 residues, and
every MSA feature matched an explicit one-sequence file. This correction
uses the original panel, sequence, ligand, weights and sampling budget.

- [OpenBind‑0](https://openfold-3.readthedocs.io/en/latest/parameters_reference.html)
  uses the 174k checkpoint with a June 2025 training cutoff. It runs in
  OpenFold3 without steering or optional rollout acceleration.
- [OpenFold3 Preview 2](https://github.com/aqlaboratory/openfold-3/tree/0.4.5)
  uses the older 155k checkpoint and the matching 0.4.5 software. Both
  OpenFold3 runs use three recycles and five samples at seed 42 with
  200 diffusion steps.
- [SimpleFold2-3B](https://github.com/apple-aiml-research/ml-simplefold/tree/79af3612c0aa8972e4133085bbca23434b0bfb29)
  uses the official confidence model, one sample per seed 42–46, 200 steps
  and the default step scale of 1.5. We streamed model weights through GPU
  memory and reused encoder outputs only for identical input rows. This
  standalone comparison is noncommercial research under the
  [Apple model terms](https://github.com/apple-aiml-research/ml-simplefold/blob/main/LICENSE_MODEL).
  No Apple weights or generated structures are distributed.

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
