"""Expand DecoyDB training, preserving both previous development partitions.

Use the same candidate ordering, RCSB metadata screen and external exclusions
as the original DecoyDB study. Only consider previously unexamined IDs.
"""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tools.fetch_gnina_decoydb import fetch
from tools.fetch_gnina_diverse import ELIGIBLE_SHA256
from tools.gnina_decoy_candidates import build as candidate_list
from tools.gnina_diversity import snapshots
from tools.gnina_new_source import _PROTEIN, candidates, protect_pilot, screen
from tools.gnina_split import Row
from tools.gnina_tune_split import (
    _LIGAND,
    _PANEL_SHA256,
    _identifiers,
    _supplement,
    _veto,
)

# Pin the exact earlier partitions, including entries later rejected at packing.
PREVIOUS = {
    "candidates.json": "5165d9c714a14554b6e620d78d38a12cb5777ece7b0c3036e0812afa73c3c06a",
    "eligible.json": "2482c6299937ad35faa91561fca7c366026c0951e744ca234f198c661923ff44",
    "split.json": "77e79330540e583e933a7a0e98cd4b3914a4d23b3baef9632c76ccf2a55d9ea3",
}


def checked(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Changed prior manifest {path.name}")
    return json.loads(raw)


def remaining(all_pairs, old):
    if not old or all_pairs[: len(old)] != old:
        raise ValueError("Changed earlier candidate selection")
    previous = set(map(tuple, old))
    return [pair for pair in candidates(all_pairs) if pair not in previous]


def protect_development(veto, records, split):
    """Reserve every polymer of each validation and calibration complex."""
    by_id = {r["pdb"] + "-" + r["ccd"]: r for r in records}
    if not set(split) <= by_id.keys() or set(split.values()) != {
        "train",
        "valid",
        "calibration",
    }:
        raise ValueError("Invalid earlier DecoyDB split")
    for key, part in split.items():
        if part != "train":
            row = by_id[key]
            veto["pdb"].add(row["pdb"])
            veto["ccd"].add(row["ccd"])
            veto["uniprot"].update(row["uniprot"])


def load_metadata(root, pairs, external, tune, diverse, previous, download):
    meta = json.loads((external / "meta.json").read_text())
    seq = json.loads((external / "seqmeta.json").read_text())
    _, ccd = snapshots(external, tune, diverse, previous)
    for p in sorted(previous.glob("protein-*.json")):
        batch = json.loads(p.read_text())
        meta.update(batch)
        seq.update(batch)
    jobs = []
    for ids, kind, fields in (
        ({p for p, _ in pairs} - (meta.keys() & seq.keys()), "protein", _PROTEIN),
        ({c for _, c in pairs} - ccd.keys(), "ligand", _LIGAND),
    ):
        ordered = sorted(ids)
        for first in range(0, len(ordered), 100):
            jobs.append((ordered[first : first + 100], kind, fields))
    with ThreadPoolExecutor(max_workers=6) as pool:
        tasks = [
            pool.submit(_supplement, root, ids, kind, fields, download)
            for ids, kind, fields in jobs
        ]
        for (_, kind, _), task in zip(jobs, tasks, strict=True):
            batch = task.result()
            if kind == "protein":
                meta.update(batch)
                seq.update(batch)
            else:
                ccd.update(batch)
    return meta, seq, ccd


def manifest(root, rows, ccd):
    root.mkdir(exist_ok=True, parents=True)
    ids = {r["pdb"] + "-" + r["ccd"]: "train" for r in rows}
    if not ids or len(ids) != len(rows):
        raise ValueError("Empty or duplicate expanded complexes")
    data = json.dumps(rows, separators=(",", ":")).encode()
    assignment = json.dumps(ids, sort_keys=True, indent=2).encode() + b"\n"
    stats = {
        "eligible": len(ids),
        "eligible_sha256": hashlib.sha256(data).hexdigest(),
        "split_sha256": hashlib.sha256(assignment).hexdigest(),
        "splits": {
            "train": {
                "pairs": len(ids),
                "pdb": len({r["pdb"] for r in rows}),
                "ccd": len({r["ccd"] for r in rows}),
                "uniprot": len({u for r in rows for u in r["uniprot"]}),
            }
        },
    }
    (root / "eligible.json").write_bytes(data)
    (root / "split.json").write_bytes(assignment)
    (root / "split_audit.json").write_text(json.dumps(stats, indent=2) + "\n")
    # Include earlier CCDs in this directory as well, so pack_gnina_decoy
    # does not need an extra metadata search path.
    descriptors = {r["ccd"]: ccd[r["ccd"]] for r in rows}
    (root / "ligand-selected.json").write_text(
        json.dumps(descriptors, sort_keys=True) + "\n"
    )
    return stats


def shards(root, rows, ccd, size, workers):
    if size < 1 or workers < 1:
        raise ValueError("Invalid shard size or worker count")
    parts = [rows[i : i + size] for i in range(0, len(rows), size)]
    print("Shards", len(parts), [len(block) for block in parts], flush=True)
    for index, block in enumerate(parts):
        folder = root / "shards" / f"{index:03d}"
        ready = folder / ".ready"
        ready.unlink(missing_ok=True)
        part = manifest(folder, block, ccd)
        link = folder / "structures"
        if not link.is_symlink():
            link.symlink_to("../../structures", target_is_directory=True)
        elif link.resolve() != (root / "structures").resolve():
            raise ValueError("Unexpected structure source")
        fetch(root, [r["pdb"] + "-" + r["ccd"] for r in block], workers)
        staged = folder / ".pending"
        staged.write_text(part["split_sha256"] + "\n")
        staged.replace(ready)
        print("Ready", index, len(block), flush=True)


def build(pilot, external, tune, diverse, previous, root, download=False):
    if root.resolve() in {
        p.resolve() for p in (pilot, external, tune, diverse, previous)
    }:
        raise ValueError("Use a separate directory for the expansion")
    root.mkdir(exist_ok=True, parents=True)
    old, eligible, split = [checked(previous / k, h) for k, h in PREVIOUS.items()]
    prior = _identifiers(
        Row(**r) for r in checked(diverse / "train.json", ELIGIBLE_SHA256)
    )
    candidate_list(pilot, external, diverse, root, limit=None)
    all_pairs = json.loads((root / "candidates.json").read_text())
    pairs = remaining(all_pairs, old)
    raw = json.dumps(pairs).encode() + b"\n"
    (root / "candidates.json").write_bytes(raw)
    meta, seq, ccd = load_metadata(
        root, pairs, external, tune, diverse, previous, download
    )
    veto = _veto(external, pilot, seq, ccd)
    protect_pilot(veto, pilot, meta)
    protect_development(veto, eligible, split)
    kept, rejected = screen(pairs, meta, seq, ccd, veto, prior)
    if any(r["prior_pdb"] or r["prior_ccd"] for r in kept):
        raise ValueError("Prior CrossDocked overlap")
    counts = manifest(root, kept, ccd)
    audit = {
        "all_candidates": len(all_pairs),
        "previous_candidates": len(old),
        "candidates": len(pairs),
        "first_rejection": dict(rejected),
        "candidates_sha256": hashlib.sha256(raw).hexdigest(),
        "panel_sha256": _PANEL_SHA256,
        "previous_sha256": PREVIOUS,
        **counts,
    }
    (root / "eligible_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2), flush=True)
    return kept, ccd


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "external", "tune", "diverse", "previous", "root"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--fetch-metadata", action="store_true")
    parser.add_argument("--fetch-structures", action="store_true")
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--shard-size", type=int, default=500)
    p = parser.parse_args()
    rows, ccd = build(
        p.pilot, p.external, p.tune, p.diverse, p.previous, p.root, p.fetch_metadata
    )
    if p.fetch_structures:
        shards(p.root, rows, ccd, p.shard_size, p.workers)
