"""Audit the joint training pool before dynamic hard-negative selection.

Count each receptor–ligand group once for coverage. Pairs are all possible
within-group positive–negative contrasts. Novelty uses receptor-entry Pfams
and nonempty largest-fragment Murcko scaffolds, as in gnina_diverse_weights.
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import numpy as np

from tools.fetch_gnina_diverse import ELIGIBLE_SHA256
from tools.gnina_diverse_weights import additions, docked_rows
from tools.gnina_diversity import annotations, snapshots, summarize
from tools.gnina_mix_split import PREVIOUS, checked, protect_development
from tools.gnina_split import Row


class Pool(NamedTuple):
    records: dict
    positive: Counter
    negative: Counter

    def merge(self, other):
        if not self.records.keys().isdisjoint(other.records):
            raise ValueError("Repeated training group across sources or shards")
        return Pool(
            self.records | other.records,
            self.positive + other.positive,
            self.negative + other.negative,
        )

    def summary(self):
        pos, neg = self.positive, self.negative
        return {
            **summarize(self.records),
            "poses": pos.total() + neg.total(),
            "positive": pos.total(),
            "negative": neg.total(),
            "pairs": sum(pos[k] * neg[k] for k in self.records),
        }


def pool(meta, groups, labels):
    """Require every packed training group to support pose ranking."""
    if not len(groups) or len(groups) != len(labels) or set(labels) != {0, 1}:
        raise ValueError("Empty or invalid group labels")
    pos, neg = Counter(), Counter()
    for group, label in zip(groups, labels, strict=True):
        (pos if label else neg)[group] += 1
    if pos.keys() != neg.keys() or not pos.keys() <= meta.keys():
        raise ValueError("Unannotated or single-class training group")
    return Pool({k: meta[k] for k in pos}, pos, neg)


def cross_docked(external, tune, diverse, root):
    rows = [Row(**r) for r in checked(diverse / "train.json", ELIGIBLE_SHA256)]
    with np.load(root / "cross" / "train.npz", allow_pickle=False) as packed:
        if (
            [r.group for r in rows] != packed["group_name"].tolist()
            or [r.ligand for r in rows] != packed["pose"].tolist()
            or [r.label for r in rows] != packed["label"].tolist()
        ):
            raise ValueError("CrossDocked cache differs from training manifest")
    meta = annotations(rows, *snapshots(external, tune, diverse))
    docked = docked_rows(rows)
    return pool(meta, [r.group for r in docked], [r.label for r in docked]), meta


def decoy(folder, archive, records, split):
    with np.load(archive, allow_pickle=False) as packed:
        roles = packed["role"]
        groups = packed["group_name"]
        poses = packed["pose"]
        labels = packed["label"]
        if (
            len(set(poses)) != len(poses)
            or not (groups.shape == roles.shape == labels.shape == poses.shape)
            or any(split.get(g) != r for g, r in zip(groups, roles, strict=True))
        ):
            raise ValueError(
                f"Duplicate pose or inconsistent DecoyDB split in {folder}"
            )
        keep = roles == "train"
        data = pool(records, groups[keep], labels[keep])
    report = json.loads((folder / "packing.json").read_text())
    stats = report["counts"]["train"]
    summary = data.summary()
    if any(stats["packed_" + k] != summary[k] for k in ("groups", "poses", "positive")):
        raise ValueError(f"Packed counts differ from packing report in {folder}")
    return data, stats, report["rejected"]


def expansion(extra, veto):
    audit = json.loads((extra / "split_audit.json").read_text())
    expected = checked(extra / "split.json", audit["split_sha256"])
    rows = checked(extra / "eligible.json", audit["eligible_sha256"])
    meta = {r["pdb"] + "-" + r["ccd"]: r for r in rows}
    if (
        len(meta) != len(rows)
        or expected.keys() != meta.keys()
        or set(expected.values()) != {"train"}
    ):
        raise ValueError("Invalid training-only expansion manifest")
    for r in rows:
        if (
            r["pdb"] in veto["pdb"]
            or r["ccd"] in veto["ccd"]
            or not veto["uniprot"].isdisjoint(r["uniprot"])
        ):
            raise ValueError("Expansion overlaps a reserved DecoyDB split")
    combined = Pool({}, Counter(), Counter())
    packing, rejected = Counter(), Counter()
    sizes, seen = [], set()
    for folder in sorted((extra / "shards").glob("[0-9]*")):
        ready = folder / ".ready"
        if not ready.is_file():
            raise ValueError(f"Incomplete DecoyDB shard {folder.name}")
        split = checked(folder / "split.json", ready.read_text().strip())
        if not seen.isdisjoint(split) or not split.items() <= expected.items():
            raise ValueError("Repeated or unexpected DecoyDB shard member")
        seen.update(split)
        part, stats, errors = decoy(folder, folder / "train.npz", meta, split)
        if stats["complexes"] + sum(errors.values()) != len(split):
            raise ValueError(f"Incomplete packing report for shard {folder.name}")
        sizes.append(len(part.records))
        combined = combined.merge(part)
        packing.update(stats)
        rejected.update(errors)
    if seen != expected.keys():
        raise ValueError("Missing DecoyDB shard members")
    return combined, {
        "shards": sizes,
        "new_packing": packing,
        "new_rejections": rejected,
    }


def audit(external, tune, diverse, previous, root):
    cross, full = cross_docked(external, tune, diverse, root)
    rows = checked(previous / "eligible.json", PREVIOUS["eligible.json"])
    split = checked(previous / "split.json", PREVIOUS["split.json"])
    veto = {"pdb": set(), "ccd": set(), "uniprot": set()}
    protect_development(veto, rows, split)
    meta = {r["pdb"] + "-" + r["ccd"]: r for r in rows}
    first, _, _ = decoy(previous, root / "decoy" / "train.npz", meta, split)
    new, report = expansion(root / "extra", veto)
    all_decoy = first.merge(new)
    before = cross.merge(first)
    train = before.merge(new)
    return {
        **report,
        "cross": cross.summary(),
        "first": first.summary(),
        "new": new.summary(),
        "all_decoy": all_decoy.summary(),
        "before": before.summary(),
        "train": train.summary(),
        "new_vs_before": additions(train.records, before.records.keys()),
        "new_vs_first": additions(all_decoy.records, first.records.keys()),
        "all_decoy_vs_cross": additions(train.records, cross.records.keys()),
        "new_vs_full_cross_and_first": additions(
            full | all_decoy.records, full.keys() | first.records.keys()
        ),
        "all_decoy_vs_full_cross": additions(full | all_decoy.records, full.keys()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("external", "tune", "diverse", "previous", "root"):
        parser.add_argument(name, type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
