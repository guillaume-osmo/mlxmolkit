"""Measure coverage and prepare family/scaffold weights for docked training groups."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from tools.gnina_diversity import annotations, snapshots, summarize
from tools.gnina_split import Row, _keys


def docked_rows(rows):
    """Discard minimized crystals and groups with no remaining ranking contrast."""
    labels = defaultdict(set)
    for row in rows:
        if "_docked_" in row.ligand:
            labels[row.group].add(row.label)
    return [
        row for row in rows if "_docked_" in row.ligand and labels[row.group] == {0, 1}
    ]


def balance(groups, same_pdb):
    """Combine inverse group counts, treating acyclic compounds by CCD identity."""
    families = Counter(f for g in groups.values() for f in g["pfam"])
    keys = [
        ("ring", g["scaffold"]) if g["scaffold"] else ("ccd", g["ccd"])
        for g in groups.values()
    ]
    sizes = Counter(keys)
    weights = []
    for (name, group), key in zip(groups.items(), keys, strict=True):
        protein = np.mean([1 / families[f] for f in group["pfam"]])
        weight = np.sqrt(protein / sizes[key])
        weights.append(weight * (3 if name in same_pdb else 1))
    w = np.asarray(weights)
    w = np.minimum(w, 8 * w.mean())
    return w / w.mean()


def additions(meta, previous):
    """A new family here requires every receptor Pfam to be previously unseen."""
    families = {f for key in previous for f in meta[key]["pfam"]}
    scaffolds = {meta[key]["scaffold"] for key in previous}
    added = meta.keys() - previous
    protein = {k for k in added if families.isdisjoint(meta[k]["pfam"])}
    chemistry = {
        k for k in added if meta[k]["scaffold"] and meta[k]["scaffold"] not in scaffolds
    }
    return {
        "groups": len(added),
        "unseen_families": len(protein),
        "unseen_scaffold": len(chemistry),
        "both": len(protein & chemistry),
    }


def build(external, previous, root):
    rows = [Row(**r) for r in json.loads((root / "train.json").read_text())]
    prior = [Row(**r) for r in json.loads((previous / "train.json").read_text())]
    if rows[: len(prior)] != prior:
        raise ValueError("Previous training poses missing or reordered")
    meta = annotations(rows, *snapshots(external, previous, root))
    same_pdb = set()
    for row in rows:
        _, rec, source, _ = _keys(row)
        if rec == source:
            same_pdb.add(row.group)
    report = {"added": additions(meta, {r.group for r in prior})}
    for name, subset in (
        ("previous", prior),
        ("full", rows),
        ("docked", docked_rows(rows)),
    ):
        names = {r.group for r in subset}
        groups = {k: v for k, v in meta.items() if k in names}
        report[name] = dict(
            summarize(groups),
            poses=len(subset),
            positives=sum(r.label for r in subset),
            pockets=len({r.pocket for r in subset}),
            same_pdb=len(names & same_pdb),
        )
        if name == "docked":
            weights = balance(groups, same_pdb)
            np.savez_compressed(
                root / "sampling.npz",
                group_name=np.asarray(list(groups)),
                weight=weights,
            )
            report[name]["weighted_same_pdb_fraction"] = float(
                weights[[k in same_pdb for k in groups]].sum() / weights.sum()
            )
            report[name]["effective_groups"] = float(
                weights.sum() ** 2 / (weights @ weights)
            )
    (root / "coverage.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("external", "previous", "root"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    build(args.external, args.previous, args.root)
