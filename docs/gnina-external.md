# Independent GNINA pose ranking on Runs N' Poses

**Keep the original fast checkpoint for ranking.** The [pilot](gnina-pilot.md)
head reduced log loss on the external data. Its apparent Top-1 gain in
the pilot did not carry over. We froze the same three checkpoints before
scoring and used no external labels for fitting or model selection.

The [direct ranking follow-up](gnina-rank.md) reuses this panel with
a separately trained pairwise head and verifies the baseline scores.

## What changed

On 137 systems with no known Pfam overlap with the pilot, the new head
changed the first choice on just four systems. One became correct, two
became incorrect and one kept the same outcome. A correct choice has
published ligand RMSD ≤ 2 Å. The paired Top-1 difference was −0.73
percentage points (95% interval −3.15 to +1.61). These data establish
neither a ranking gain nor equivalence.

| Scorer on GNINA poses, strict cohort | Correct first choices | Top-1 ↑ | Pose ROC AUC ↑ | Log loss ↓ | Brier score ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fast | 115/137 | 83.94% | 0.7966 | 0.8167 | 0.2770 |
| Pilot head | 114/137 | 83.21% | 0.7857 | 0.6462 | 0.2148 |
| CrossDock | 111/137 | 81.02% | 0.7762 | 1.0914 | 0.3615 |
| Mean of fast and CrossDock probabilities | 115/137 | 83.94% | 0.7943 | 0.9163 | 0.3136 |

The original first pose was correct on 114 systems. At least one of the
five was correct on 130. Across all 685 poses, 37.7% were correct. Mean
predicted probability fell from 68.4% to 54.9%, so both heads still
overestimated the positive rate. Log loss fell by 20.9% (absolute change
−0.1705, paired 95% interval −0.2122 to −0.1277). Pose AUC decreased.

## Checks across cohorts and pose sources

| Source | Cohort | Systems | Clusters | Fast hits | Pilot hits | Top-1 change in points [95% interval] | Log loss, fast → pilot |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GNINA | Strict | 137 | 83 | 115 | 114 | −0.73 [−3.15, +1.61] | 0.8167 → 0.6462 |
| GNINA | Broad | 301 | 137 | 251 | 248 | −1.00 [−2.48, +0.41] | 0.8001 → 0.6264 |
| GNINA | New scaffold | 120 | 71 | 101 | 99 | −1.67 [−4.03, 0.00] | 0.8162 → 0.6442 |
| Vina | Strict | 73 | 51 | 23 | 23 | 0.00 [−4.11, +4.00] | 0.3279 → 0.2314 |
| Vina | Broad | 138 | 80 | 61 | 61 | 0.00 [−2.17, +2.10] | 0.3819 → 0.2765 |
| Vina | New scaffold | 63 | 44 | 19 | 20 | +1.59 [0.00, +5.17] | 0.3279 → 0.2300 |

The cohorts are nested. The two pose sources share 137 systems, giving
302 distinct systems and 2,195 poses overall. The Vina results apply
only to the complete cases. Only 29 of its 73 strict systems had a
correct pose available. The two sources differ in coverage and cannot
support a head-to-head comparison of docking engines.

We score five supplied poses per system, including groups with zero or
five correct poses. Each system has equal weight. The pilot instead
selected mixed groups and weighted pockets equally, so its Top-1 level
is not directly comparable. Intervals use 10,000 paired percentile
bootstrap draws of Runs N' Poses clusters (seed 28), retaining all
systems in each sampled cluster. One PDB entry contributes two systems
in different broad-cohort clusters. Log loss uses natural logs. The AUC,
Brier score and log loss pool all poses within each cohort.

## Overlap and input checks

We screened 2,579 systems in [Škrinjar et al., Runs N' Poses](https://zenodo.org/records/18366081)
before looking at predictions. The [Xu et al. docking benchmark](https://zenodo.org/records/19560204)
provides the GNINA and Vina poses, RMSDs and centroid distances.

* **Broad** — 308 single-ligand systems with matching release dates from
  January 2023 onward. All requested receptor chains must map to human,
  mouse, rat, bovine or horse and have UniProt annotations. Exclude
  matching PDB IDs, ligand component codes and UniProt IDs from any
  pilot partition, including both receptor and ligand-source PDBs. Also
  exclude all 23,820 PDB IDs in the full [CrossDocked2020 v1.3 receptor
  index](https://bits.csb.pitt.edu/files/crossdock2020/).
* **Strict** — 140 of those systems have Pfam assignments on every
  requested chain and no family shared with any annotated pilot polymer.
* **New scaffold** — among 137 scored strict systems, none shared a
  known [RCSB](https://data.rcsb.org/) 30% sequence cluster with the
  pilot. Exclude 15 shared scaffolds and two acyclic ligands. Compare
  nonempty RDKit Bemis–Murcko scaffolds without stereochemistry on the
  largest fragment against all 395 pilot ligand components.

Some pilot polymers lack family or sequence assignments. Cluster membership
does not bound pairwise sequence identity. Related proteins, similar
chemistry and overlap with other upstream pretraining data remain possible.

Match GNINA files by rank and score magnitude. Vina filenames repeat
pose numbers, so require a unique match by score magnitude. Check each
join against the published heavy-atom centroid distance within 0.001 Å.
The native ligand is used only for this check. GNINA lost five systems
to distance mismatches and two to receptor sanitization. Vina lost 133
to missing RMSDs, 32 to ambiguous matches, four to incomplete ranks
and one to receptor sanitization.

Use the supplied receptor CIF, remove alternate conformations and keep
ATOM records. Prepare bonds with RDKit and assign GNINA atom indices
with Open Babel. Grids are centred on each predicted ligand. All models
see the same grids. This preparation omits waters and cofactors and has
not been validated against full upstream receptor preparation. The
benchmark measures rescoring only. It does not test pose generation,
screening enrichment or affinity accuracy.

## Reproduce

Start with the frozen files from the [pilot](gnina-pilot.md#reproduce).
Use Python 3.11 or later for the archive digest checks. The run used
Python 3.11, MLX 0.31.2 on an M3 Max, scikit-learn 1.8.0, Gemmi 0.7.4,
RDKit 2026.3.1 and openbabel-wheel 3.1.1.23. We verified the results
with NumPy 2.4.6 and 1.26.4. The extra dependencies are confined to
the benchmark.

```sh
mkdir -p external
for file in ground_truth.tar.gz annotations.csv; do
  curl -fL --retry 3 -o "external/$file" "https://zenodo.org/records/18366081/files/$file"
done
for file in docking_poses_gnina.tar.gz docking_poses_vina.tar.gz results_tables.tar.gz; do
  curl -fL --retry 3 -o "external/$file" "https://zenodo.org/records/19560204/files/$file"
done
curl -fL --range 2207169552- -o external/full_rec_index.bin \
  https://bits.csb.pitt.edu/files/crossdock2020/crossdock2020_1.3_rec.molcache2
python -m tools.gnina_external_split external pilot --fetch-metadata
python -m tools.gnina_external external pilot --workers 7
python -m tools.gnina_novelty external pilot
```

The scripts check input archive, annotation and receptor-index hashes.
Keep the cached RCSB snapshots (`meta.json`, `seqmeta.json`, `ccd.json`)
to avoid annotation drift. The run writes per-system `scores.json`,
aggregate `report.json` and scaffold subset `novel.json`. Compare with
the [recorded results](gnina-external-results.json), including hashes
of the frozen checkpoints and sorted system IDs in each cohort.
Three full runs produced byte-identical score files. The candidate and
fast affinity outputs matched exactly on all 2,195 poses.
