"""Partition screened DecoyDB complexes without reading poses or labels."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from tools.fetch_gnina_diverse import ELIGIBLE_SHA256
from tools.gnina_diversity import snapshots
from tools.gnina_external_split import _uniprot
from tools.gnina_split import Row
from tools.gnina_tune_split import _PANEL_SHA256, _identifiers

HOLDOUTS = ("valid", "calibration")


def prior_training(pilot, external, tune, diverse):
    """Collect all known polymer IDs from both PDB roles of the two earlier fits."""
    raw = (diverse / "train.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != ELIGIBLE_SHA256:
        raise ValueError("Expanded training manifest mismatch")
    pdb, ccd = _identifiers(Row(**r) for r in json.loads(raw))
    with np.load(pilot / "train.npz", allow_pickle=False) as archive:
        groups = set(archive["group"])
    if not groups:
        raise ValueError("Empty pilot training set")
    ids, codes = _identifiers(Row(0, "", "", g, g.split("/")[0]) for g in groups)
    pdb.update(ids)
    ccd.update(codes)
    meta, _ = snapshots(external, tune, diverse)
    proteins = {
        u for p in pdb for e in meta[p]["polymer_entities"] for u in _uniprot(e)
    }
    return pdb, ccd, proteins


def components(records):
    """Form transitive groups via shared PDB or any shared UniProt ID."""
    members = defaultdict(set)
    for key, row in records.items():
        if not row["uniprot"] or not all(row["uniprot"]):
            raise ValueError(f"Missing UniProt ID for {key}")
        members["pdb", row["pdb"]].add(key)
        for u in row["uniprot"]:
            members["uniprot", u].add(key)
    remaining = set(records)
    groups = []
    for first in sorted(records):
        if first not in remaining:
            continue
        pending = {first}
        group = set()
        while pending:
            key = pending.pop()
            row = records[key]
            group.add(key)
            adjacent = members.pop(("pdb", row["pdb"]), set())
            for u in row["uniprot"]:
                adjacent.update(members.pop(("uniprot", u), set()))
            pending.update(adjacent - group)
        remaining.difference_update(group)
        groups.append(sorted(group))
    return sorted(groups, key=lambda g: hashlib.sha256("\n".join(g).encode()).digest())


def partition(rows, prior):
    records = {r["pdb"] + "-" + r["ccd"]: r for r in rows}
    if not records or len(records) != len(rows):
        raise ValueError("Empty or duplicate DecoyDB complexes")
    groups = components(records)
    unseen = [
        group
        for group in groups
        if prior.isdisjoint(u for key in group for u in records[key]["uniprot"])
    ]
    n = sum(map(len, unseen))
    target = max(1, min(round(0.15 * len(rows)), round(0.30 * n)))
    assigned, owners, counts = {}, {}, Counter()
    for group in unseen:
        split = min(HOLDOUTS, key=lambda name: counts[name])
        if counts[split] >= target:
            break
        # Keep each component together. A CCD's first holdout takes priority
        # over the other holdout and all remaining training complexes.
        for key in group:
            if owners.setdefault(records[key]["ccd"], split) == split:
                assigned[key] = split
                counts[split] += 1
    for key, row in records.items():
        if row["ccd"] not in owners:
            assigned[key] = "train"
    if set(assigned.values()) != {"train", *HOLDOUTS}:
        raise ValueError("Insufficient distinct proteins and ligands for three splits")
    audit = {
        "eligible": len(records),
        "components": len(groups),
        "prior_uniprot_count": len(prior),
        "unseen_component_pairs": n,
        "target_per_holdout": target,
        "excluded_shared_ccd": len(records) - len(assigned),
        "splits": {},
    }
    for split in ("train", *HOLDOUTS):
        entries = [records[k] for k, s in assigned.items() if s == split]
        proteins = {u for row in entries for u in row["uniprot"]}
        audit["splits"][split] = {
            "pairs": len(entries),
            "pdb": len({r["pdb"] for r in entries}),
            "ccd": len({r["ccd"] for r in entries}),
            "uniprot": len(proteins),
            "prior_uniprot": len(proteins & prior),
        }
    return assigned, audit


def build(pilot, external, tune, diverse, root):
    raw = (root / "eligible.json").read_bytes()
    source = json.loads((root / "eligible_audit.json").read_text())
    if (
        hashlib.sha256(raw).hexdigest() != source["eligible_sha256"]
        or source["panel_sha256"] != _PANEL_SHA256
    ):
        raise ValueError("DecoyDB eligibility or external panel mismatch")
    rows = json.loads(raw)
    pdb, ccd, proteins = prior_training(pilot, external, tune, diverse)
    if any(r["pdb"] in pdb or r["ccd"] in ccd for r in rows):
        raise ValueError("Unexpected PDB or CCD overlap with prior training")
    assignment, audit = partition(rows, proteins)
    data = json.dumps(assignment, sort_keys=True, indent=2).encode() + b"\n"
    audit["eligible_sha256"] = source["eligible_sha256"]
    audit["split_sha256"] = hashlib.sha256(data).hexdigest()
    (root / "split.json").write_bytes(data)
    (root / "split_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pilot", "external", "tune", "diverse", "root"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            build(args.pilot, args.external, args.tune, args.diverse, args.root),
            indent=2,
        )
    )
