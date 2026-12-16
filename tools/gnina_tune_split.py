"""Expand the mammalian training fold without changing the held-out panels."""

import argparse
import hashlib
import json
import time
import urllib.error
from collections import Counter
from pathlib import Path

import numpy as np

from tools.gnina_external_split import (
    _annotations,
    _chains,
    _pfam,
    _pilot_ids,
    _uniprot,
    select_external,
)
from tools.gnina_novelty import _MLR, _clusters, _fetch, scaffold
from tools.gnina_split import _keys, select

_PROTEIN = """polymer_entities {
    rcsb_polymer_entity_container_identifiers { asym_ids uniprot_ids }
    pfams { rcsb_pfam_accession }
    rcsb_polymer_entity_group_membership { aggregation_method group_id }
}"""
_LIGAND = "rcsb_chem_comp_descriptor{SMILES_stereo SMILES}"
# System IDs before any input, pose or score exclusions: 308 broad, 140 strict,
# 123 with a new nonempty scaffold and no known pilot sequence cluster match.
_PANEL_SHA256 = "4384fc8bdead13e50ca55fcf0cc7491accc140dfa6f1eecf49ee446140190038"


def _supplement(root, ids, kind, fields, fetch):
    """Fetch RCSB metadata for new accessions only, preserving completed batches."""
    ids = sorted(ids)
    items = {}
    for first in range(0, len(ids), 100):
        batch = ids[first : first + 100]
        tag = hashlib.sha256(json.dumps([fields, batch]).encode()).hexdigest()[:20]
        file = root / f"{kind}-{tag}.json"
        if not file.exists() and not fetch:
            raise FileNotFoundError(f"Missing metadata {file}, use --fetch-metadata")
        for attempt in range(4):
            try:
                result = _fetch(file, batch, kind, fields)
                break
            except (urllib.error.URLError, TimeoutError):
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
        if not set(result) <= set(batch):
            raise ValueError(f"Unexpected RCSB IDs in {file}")
        items.update(result)
        if fetch:
            print(
                kind, first + len(batch), "/", len(ids), "found", len(items), flush=True
            )
    return items


def _identifiers(rows):
    keys = {_keys(row) for row in rows}
    return (
        {code.upper() for key in keys for code in key[1:3]},
        {key[3].upper() for key in keys},
    )


def _additional(root, pilot, rows, fetch):
    prior, previous = _pilot_ids(pilot)
    pdb, ccd = _identifiers(rows)
    proteins = _supplement(root, pdb - prior, "protein", _PROTEIN, fetch)
    ligands = _supplement(root, ccd - previous, "ligand", _LIGAND, fetch)
    return proteins, ligands


def _check_holdout(pilot, folds):
    """Check the full folds and the actual pilot validation/test caches."""
    train = folds["train"]
    train_pdb, train_ccd = _identifiers(train)
    train_proteins = {_keys(r)[0] for r in train}
    for split in ("valid", "test"):
        held = folds[split]
        pdb, ccd = _identifiers(held)
        if (
            train_pdb & pdb
            or train_ccd & ccd
            or train_proteins & {_keys(r)[0] for r in held}
        ):
            raise ValueError(f"Training overlaps the {split} fold")
        with np.load(pilot / f"{split}.npz", allow_pickle=False) as cache:
            expected = set(zip(cache["group"], cache["pose"], strict=True))
        if not expected or expected - {(r.group, r.ligand) for r in held}:
            raise ValueError(f"Unrecognised {split} cache")


def _veto(external, pilot, seq, ccd):
    """Use only metadata available before pose quality checks or scoring."""
    selected = select_external(external, pilot)
    strict = {k for k, v in selected.items() if v["strict"]}
    prior, codes = _pilot_ids(pilot)
    previous = {scaffold(ccd[c]["SMILES"]) for c in codes}
    prior_seq = set.union(
        *(_clusters(seq[pdb]["polymer_entities"], require_all=False) for pdb in prior)
    )
    smiles = {row["system_id"]: row["ligand_smiles"] for row in _annotations(external)}
    clusters, chemistry, novel = set(), set(), set()
    for system in strict:
        chains = _chains(seq[system[:4].upper()], system)
        groups = _clusters(chains)
        clusters.update(groups)
        sc = scaffold(smiles[system])
        if sc and sc not in previous and not groups & prior_seq:
            chemistry.add(sc)
            novel.add(system)
    scopes = [sorted(s) for s in (selected, strict, novel)]
    if hashlib.sha256(json.dumps(scopes).encode()).hexdigest() != _PANEL_SHA256:
        raise ValueError("External selection drift")
    veto = {
        "pdb": {k[:4].upper() for k in selected},
        "ccd": {v["ccd"] for v in selected.values()},
        "uniprot": {u for v in selected.values() for u in v["uniprot"].split(";")},
        "pfam": {f for k in strict for f in selected[k]["pfam"].split(";")},
        "clusters": clusters,
        "scaffolds": chemistry,
    }
    return veto


def _protein_rejection(pdb, meta, seq, veto):
    if pdb in veto["pdb"]:
        return "PDB"
    entry = meta.get(pdb) or {}
    chains = entry.get("polymer_entities")
    sequence = seq.get(pdb) or {}
    if entry.get("rcsb_id") != pdb or sequence.get("rcsb_id") != pdb or not chains:
        return "unresolved protein"
    if not all(_uniprot(e) and _pfam(e) for e in chains):
        return "incomplete UniProt or Pfam"
    if any(_uniprot(e) & veto["uniprot"] for e in chains):
        return "UniProt"
    if any(_pfam(e) & veto["pfam"] for e in chains):
        return "Pfam"
    try:
        clusters = _clusters(sequence.get("polymer_entities"))
    except ValueError:
        return "incomplete cluster"
    if clusters & veto["clusters"]:
        return "sequence cluster"
    return None


def _ligand_rejection(code, ccd, veto):
    if code in veto["ccd"]:
        return "CCD"
    smiles = (ccd.get(code) or {}).get("SMILES")
    if not smiles:
        return "unresolved ligand"
    try:
        sc = scaffold(smiles)
    except ValueError:
        return "invalid ligand"
    if sc and sc in veto["scaffolds"]:
        return "scaffold"
    return None


def _filter(rows, meta, seq, ccd, veto):
    """Eliminate whole groups before choosing any pose within them."""
    proteins, codes = _identifiers(rows)
    denied_pdb = {p: _protein_rejection(p, meta, seq, veto) for p in proteins}
    denied_ccd = {c: _ligand_rejection(c, ccd, veto) for c in codes}
    rejected = Counter()
    seen = set()
    result = []
    for row in rows:
        _, rec, source, code = _keys(row)
        reason = (
            denied_pdb[rec.upper()]
            or denied_pdb[source.upper()]
            or denied_ccd[code.upper()]
        )
        if reason:
            if row.group not in seen:
                rejected[reason] += 1
                seen.add(row.group)
        else:
            result.append(row)
    return result, rejected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("external", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fetch-metadata", action="store_true")
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    folds = select(args.pilot / "types", lambda _r, _l: True, max_groups=10**7)
    _check_holdout(args.pilot, folds)
    rows = folds["train"]
    meta, seq, ccd = [
        json.loads((args.external / (name + ".json")).read_text())
        for name in ("meta", "seqmeta", "ccd")
    ]
    ccd.setdefault("MLR", {"SMILES": _MLR})
    veto = _veto(args.external, args.pilot, seq, ccd)
    new_proteins, new_codes = _additional(root, args.pilot, rows, args.fetch_metadata)
    meta.update(new_proteins)
    seq.update(new_proteins)
    ccd.update(new_codes)
    kept, rejected = _filter(rows, meta, seq, ccd, veto)
    if not kept or len({r.ligand for r in kept}) != len(kept):
        raise ValueError("Empty split or duplicate poses")
    data = json.dumps([r._asdict() for r in kept], separators=(",", ":")).encode()
    pdb, codes = _identifiers(kept)
    audit = {
        "candidate_groups": len({r.group for r in rows}),
        "candidate_poses": len(rows),
        "first_rejection_by_group": dict(rejected),
        "pockets": len({r.pocket for r in kept}),
        "groups": len({r.group for r in kept}),
        "poses": len(kept),
        "positive": sum(r.label for r in kept),
        "pdb": len(pdb),
        "ccd": len(codes),
        "manifest_sha256": hashlib.sha256(data).hexdigest(),
    }
    text = json.dumps(audit, indent=2)
    (root / "train.json").write_bytes(data)
    (root / "split.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
