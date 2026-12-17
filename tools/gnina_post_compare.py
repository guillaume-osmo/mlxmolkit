"""Compare fixed rankings on five predictions per system, without fitting.

    python -m tools.gnina_post_compare manifest.json labels.jsonl scores.jsonl report.json

Use --generator ob0 or --generator sf2 for an interim report. Add
--include-preview2 for an explicitly matched third arm. By default,
matched.all contains only systems with all five labels and scores from both
generators. Its generators.<name>.ensemble.vs_native is the primary comparison.
The coverage section lists missing records. With unequal coverage, available
also reports each generator separately. Rates and changes are fractions.
The strict subset excludes matches by either UniProt or scaffold. The
bootstrap preserves whole connected components and weights every protein
equally for macro results. One component cannot yield a meaningful interval.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from tools.gnina_mix_compare import signflip
from tools.gnina_post_pool import pool

GENERATORS = ("ob0", "sf2")
ALL_GENERATORS = (*GENERATORS, "p2")
MODELS = ("fast", "previous", "joint", "ensemble")
POSES = (1, 2, 3, 4, 5)
DRAWS = 10_000
SEED = 28


def metadata(manifest):
    """Freeze connected components before filtering on coverage or novelty."""
    records, owner, parent = {}, {}, {}

    def find(x):
        while x != parent[x]:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for row in manifest:
        pdb, protein, families = row["pdb"], row["uniprot"], row["pfam"]
        if (
            not isinstance(pdb, str)
            or not pdb
            or pdb != pdb.upper()
            or pdb in records
            or not isinstance(families, list)
            or any(
                not isinstance(s, str) or not s.strip() for s in [protein, *families]
            )
        ):
            raise ValueError(f"Invalid or duplicate manifest entry {pdb}")
        records[pdb] = row
        parent[pdb] = pdb
        clusters = row.get("cluster30", [])
        if not isinstance(clusters, list) or any(
            not isinstance(c, str) or not c.strip() for c in clusters
        ):
            raise ValueError("Invalid cluster30 identifiers")
        tokens = [("protein", protein), *(("family", f) for f in families)]
        tokens.extend(("cluster30", c) for c in clusters)
        if row.get("canonical"):
            tokens.append(("ligand", row["canonical"]))
        for token in tokens:
            a, b = find(pdb), find(owner.setdefault(token, pdb))
            parent[max(a, b)] = min(a, b)
    if not records:
        raise ValueError("Empty manifest")
    for field in (
        "uniprot_match",
        "scaffold_match",
        "pfam_match",
        "selection_match",
        "development_match",
        "development_family_match",
        "msa_eligible",
        "msa_exact_core",
        "msa_exact_construct",
    ):
        if any(field in r for r in manifest) and not all(
            type(r.get(field)) is bool for r in manifest
        ):
            raise ValueError(f"Missing or invalid {field} flags")
    return records, {pdb: find(pdb) for pdb in records}


def index(rows, records, *, scores):
    result = {}
    fields = MODELS if scores else ("native", "iptm", "rmsd", "global_rmsd")
    for row in rows:
        pdb, gen, pose = row["system"], row["generator"], row["pose"]
        key = (pdb, gen, pose)
        if (
            pdb not in records
            or gen not in ALL_GENERATORS
            or type(pose) is not int
            or pose not in POSES
            or key in result
        ):
            raise ValueError(f"Unknown or duplicate pose {key}")
        values = row["scores"] if scores else row
        for field in fields:
            v = values.get(field)
            if (
                type(v) not in (float, int)
                or not math.isfinite(v)
                or (scores and not 0 <= v <= 1)
                or (field.endswith("rmsd") and v < 0)
            ):
                raise ValueError(f"Invalid {field} for {key}")
        result[key] = {k: values[k] for k in fields}
    return result


def outcomes(group):
    """Pose order resolves exact score ties. Keep groups with no valid hit."""
    local = np.array([r["rmsd"] <= 2 for r in group])
    global_hits = np.array([r["global_rmsd"] <= 2 for r in group])
    picks = {m: np.argmax([r[m] for r in group]) for m in ("native", "iptm", *MODELS)}
    hits = {m: local[i] for m, i in picks.items()}
    hits.update(first=local[0], oracle5=local.any())
    return (
        hits,
        {m: global_hits[picks[m]] for m in ("native", "ensemble")},
        int(local.sum()),
    )


class Paired:
    """Resample entire components, preserving all systems within each draw."""

    def __init__(self, proteins, groups):
        _, idx, counts = np.unique(proteins, return_inverse=True, return_counts=True)
        self.proteins = len(counts)
        self.weights = 1 / counts[idx]
        names, self.cluster, sizes = np.unique(
            groups, return_inverse=True, return_counts=True
        )
        self.clusters = len(names)
        self.draws = np.random.default_rng(SEED).integers(
            self.clusters, size=(DRAWS, self.clusters)
        )
        self.denominator = sizes[self.draws].sum(axis=1)
        # All observations of one UniProt belong to the same component.
        protein_counts = np.bincount(self.cluster, weights=self.weights)
        self.protein_denominator = protein_counts[self.draws].sum(axis=1)

    def interval(self, sums, denominator):
        if self.clusters < 2:
            return None
        changes = sums[self.draws].sum(axis=1) / denominator
        return np.quantile(changes, [0.025, 0.975]).tolist()

    def compare(self, trial, reference):
        diff = trial - reference
        sums = np.bincount(self.cluster, weights=diff)
        macro_sums = np.bincount(self.cluster, weights=diff * self.weights)
        return {
            "wins": int((diff > 0).sum()),
            "losses": int((diff < 0).sum()),
            "ties": int((diff == 0).sum()),
            "nonzero_clusters": int(np.count_nonzero(sums)),
            "delta_top1": float(diff.mean()),
            "ci95": self.interval(sums, self.denominator),
            "delta_macro_top1": float(diff @ self.weights / self.proteins),
            "macro_ci95": self.interval(macro_sums, self.protein_denominator),
            "signflip_p": signflip(sums.astype(int).tolist()),
        }

    def summarize(self, methods):
        result = {}
        for name, hit in methods.items():
            result[name] = {
                "hits": int(hit.sum()),
                "top1": float(hit.mean()),
                "macro_top1": float(hit @ self.weights / self.proteins),
            }
            if name != "native":
                result[name]["vs_native"] = self.compare(hit, methods["native"])
        return result


def panel(subset, complete, records, clusters):
    ids = sorted(set(subset).intersection(*complete.values()))
    report = {
        "manifest": len(subset),
        "systems": len(ids),
        "pdb": ids,
        "proteins": 0,
        "clusters": 0,
        "generators": {},
        "global_rmsd": {},
    }
    if not ids:
        return report
    paired = Paired([records[p]["uniprot"] for p in ids], [clusters[p] for p in ids])
    report.update(proteins=paired.proteins, clusters=paired.clusters)
    local = {}
    for gen, data in complete.items():
        for endpoint, section in enumerate(("generators", "global_rmsd")):
            methods = {
                m: np.array([data[p][endpoint][m] for p in ids], dtype=int)
                for m in data[ids[0]][endpoint]
            }
            report[section][gen] = paired.summarize(methods)
            if endpoint == 0:
                local[gen] = methods
                report[section][gen]["no_positive"] = len(ids) - int(
                    methods["oracle5"].sum()
                )
                # All-positive and all-negative pools contribute to the headline
                # rate, but cannot distinguish one ranking from another.
                positives = np.array([data[p][2] for p in ids])
                selectable = (positives > 0) & (positives < len(POSES))
                report[section][gen]["positive_histogram"] = np.bincount(
                    positives, minlength=len(POSES) + 1
                ).tolist()
                report[section][gen]["mixed"] = {
                    "systems": int(selectable.sum()),
                    "clusters": len(np.unique(paired.cluster[selectable])),
                    "hits": {
                        name: int(hit[selectable].sum())
                        for name, hit in methods.items()
                    },
                }
    for left, right in [("sf2", "ob0"), ("sf2", "p2"), ("ob0", "p2")]:
        if left in local and right in local:
            report[f"{left}_minus_{right}"] = {
                m: paired.compare(local[left][m], local[right][m])
                for m in ("native", "oracle5", "ensemble")
            }
    return report


def subsets_for(records, clusters):
    """Use only the original membership flags and cluster sizes."""
    example = next(iter(records.values()))
    subsets = {"all": set(records)}
    if "uniprot_match" in example:
        unseen = {p for p, r in records.items() if not r["uniprot_match"]}
        subsets["unseen_uniprot"] = unseen
        if "scaffold_match" in example:
            subsets["strict"] = {p for p in unseen if not records[p]["scaffold_match"]}
            if "pfam_match" in example:
                subsets["unseen_pfam_scaffold"] = {
                    p for p in subsets["strict"] if not records[p]["pfam_match"]
                }
    for field in ("selection", "development", "development_family"):
        flag = field + "_match"
        if flag in example:
            subsets["unseen_" + field] = {p for p, r in records.items() if not r[flag]}
    for flag in ("msa_eligible", "msa_exact_core", "msa_exact_construct"):
        if flag in example:
            subsets[flag] = {p for p, row in records.items() if row[flag]}
    # Check the influence of a single large family without consulting outcomes.
    names, counts = np.unique(list(clusters.values()), return_counts=True)
    if len(names) > 1 and np.sum(counts == counts.max()) == 1:
        largest = names[counts.argmax()]
        subsets["without_largest_group"] = {
            p for p, group in clusters.items() if group != largest
        }
    return subsets


def compare(manifest, labels, scores, generator=None, *, include_preview2=False):
    records, clusters = metadata(manifest)
    labels = index(labels, records, scores=False)
    scores = index(scores, records, scores=True)
    if generator is not None and generator not in ALL_GENERATORS:
        raise ValueError("Unknown generator")
    requested = ALL_GENERATORS if include_preview2 else GENERATORS
    if generator is not None:
        if include_preview2:
            raise ValueError("Choose either one generator or the three-arm comparison")
        requested = (generator,)
    complete = {g: {} for g in requested}
    coverage = {"manifest": len(records)}
    for gen in requested:
        incomplete = {}
        for pdb in sorted(records):
            keys = [(pdb, gen, p) for p in POSES]
            missing = {
                name: [k[2] for k in keys if k not in source]
                for name, source in (("labels", labels), ("scores", scores))
            }
            if any(missing.values()):
                incomplete[pdb] = missing
            else:
                complete[gen][pdb] = outcomes([labels[k] | scores[k] for k in keys])
        coverage[gen] = {"systems": len(complete[gen]), "incomplete": incomplete}
        # Also show end-to-end success, counting any incomplete system as a miss.
        coverage[gen]["yield_per_manifest"] = {
            method: sum(int(row[0][method]) for row in complete[gen].values())
            / len(records)
            for method in ("native", "ensemble", "oracle5")
        }
    subsets = subsets_for(records, clusters)
    matched = {k: panel(ids, complete, records, clusters) for k, ids in subsets.items()}
    count = matched["all"]["systems"]
    coverage.update(matched=count, partial=count < len(records))
    result = {
        "requested": list(requested),
        "coverage": coverage,
        "bootstrap": {
            "draws": DRAWS,
            "seed": SEED,
            "unit": "transitive UniProt, Pfam, cluster30 or canonical ligand",
        },
        "matched": matched,
    }
    if any(len(g) > count for g in complete.values()):
        result["available"] = {
            g: panel(records, {g: data}, records, clusters)
            for g, data in complete.items()
        }
    if include_preview2 and count:
        ids = matched["all"]["pdb"]
        paired = Paired(
            [records[p]["uniprot"] for p in ids], [clusters[p] for p in ids]
        )
        result["exploratory"] = pool(ids, labels, scores, paired)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "labels", "scores", "output"):
        parser.add_argument(name, type=Path)
    arms = parser.add_mutually_exclusive_group()
    arms.add_argument("--generator", choices=ALL_GENERATORS)
    arms.add_argument("--include-preview2", action="store_true")
    args = parser.parse_args()
    if args.output.resolve() in {
        p.resolve() for p in (args.manifest, args.labels, args.scores)
    }:
        parser.error("Use a separate output path")
    manifest = json.loads(args.manifest.read_text())
    with args.labels.open() as labels, args.scores.open() as scores:
        result = compare(
            manifest,
            map(json.loads, labels),
            map(json.loads, scores),
            args.generator,
            include_preview2=args.include_preview2,
        )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        f"Matched {result['coverage']['matched']} of {len(manifest)} systems for {result['requested']}"
    )


if __name__ == "__main__":
    main()
