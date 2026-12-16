"""Recover additional train0 mammalian complexes while protecting both evaluations.

The pilot used only test2-member pockets within train0 for training. Here
we also consider its unused test1-member pockets. All official test0 pockets
and the mammalian test0 manifest keys remain reserved, as do both actual
pilot held-out caches. Never consult predictions to decide eligibility.
"""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from tools.fetch_gnina_tune import TRAIN_SHA256
from tools.gnina_external_split import _pilot_ids, _uniprot
from tools.gnina_novelty import _MLR
from tools.gnina_split import _PREFIX, Row, _keys, _order, _pockets, _rows, select
from tools.gnina_tune_split import (
    _LIGAND,
    _PROTEIN,
    _additional,
    _check_holdout,
    _filter,
    _identifiers,
    _supplement,
    _veto,
)


def _candidates(train, reserved, test_pockets):
    """Reserve identities including single-class groups before filtering train0."""
    pdb, codes = _identifiers(reserved)
    genes = {_keys(r)[0] for r in reserved}
    groups = defaultdict(list)
    for row in train:
        gene, rec, ligand, code = _keys(row)
        if (
            row.pocket in test_pockets
            or gene in genes
            or rec.upper() in pdb
            or ligand.upper() in pdb
            or code.upper() in codes
        ):
            continue
        groups[row.group].append(row)
    return [
        row
        for group in sorted(groups, key=_order)
        if len({r.label for r in groups[group]}) == 2
        for row in sorted(groups[group], key=lambda r: r.ligand)
    ]


def _actual(pilot, folds):
    """Get only pilot complexes used for validation and test from verified folds."""
    _check_holdout(pilot, folds)
    result = []
    for split in ("valid", "test"):
        with np.load(pilot / f"{split}.npz", allow_pickle=False) as cache:
            groups = set(cache["group"])
        result.extend(r for r in folds[split] if r.group in groups)
    return result


def _held_uniprot(held, meta):
    pdb, _ = _identifiers(held)
    return {u for p in pdb for e in meta[p]["polymer_entities"] for u in _uniprot(e)}


def _ordered(kept, original):
    """Append only new groups and require exact recovery of all original poses."""
    prior = {r.group for r in original}
    if [r for r in kept if r.group in prior] != original:
        raise ValueError("Changed or missing original training groups")
    if not original or len({r.ligand for r in kept}) != len(kept):
        raise ValueError("Empty original or duplicate poses")
    return original + [r for r in kept if r.group not in prior]


def build(pilot, external, tune, root, fetch=False):
    if root.resolve() in {path.resolve() for path in (pilot, external, tune)}:
        raise ValueError("Use a separate directory for the expanded training set")
    raw = (tune / "train.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != TRAIN_SHA256:
        raise ValueError("Original training manifest mismatch")
    original = [Row(**r) for r in json.loads(raw)]
    types = pilot / "types"
    folds = select(types, lambda _r, _l: True, max_groups=10**7)
    held = _actual(pilot, folds)
    test = types / f"{_PREFIX}test0.types"
    rows = _candidates(
        _rows(types / f"{_PREFIX}train0.types"),
        held + list(_rows(test)),
        _pockets(test),
    )
    meta, seq, ccd = [
        json.loads((external / f"{name}.json").read_text())
        for name in ("meta", "seqmeta", "ccd")
    ]
    ccd.setdefault("MLR", {"SMILES": _MLR})
    veto = _veto(external, pilot, seq, ccd)
    veto["uniprot"].update(_held_uniprot(held, meta))

    # Reuse the previous study's supplemental snapshots. Fetch only new IDs.
    proteins, ligands = _additional(tune, pilot, folds["train"], False)
    previous, codes = _pilot_ids(pilot)
    pdb, compounds = _identifiers(rows)
    root.mkdir(parents=True, exist_ok=True)
    proteins.update(
        _supplement(root, pdb - previous - proteins.keys(), "protein", _PROTEIN, fetch)
    )
    ligands.update(
        _supplement(root, compounds - codes - ligands.keys(), "ligand", _LIGAND, fetch)
    )
    meta.update(proteins)
    seq.update(proteins)
    ccd.update(ligands)
    kept, rejected = _filter(rows, meta, seq, ccd, veto)
    kept = _ordered(kept, original)
    data = json.dumps([r._asdict() for r in kept], separators=(",", ":")).encode()
    pdb, compounds = _identifiers(kept)
    audit = {
        "candidate_groups": len({r.group for r in rows}),
        "candidate_poses": len(rows),
        "first_rejection_by_group": dict(rejected),
        "original_groups": len({r.group for r in original}),
        "groups": len({r.group for r in kept}),
        "pockets": len({r.pocket for r in kept}),
        "poses": len(kept),
        "positive": sum(r.label for r in kept),
        "pdb": len(pdb),
        "ccd": len(compounds),
        "manifest_sha256": hashlib.sha256(data).hexdigest(),
    }
    (root / "train.json").write_bytes(data)
    (root / "eligible_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "external", "tune", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--fetch-metadata", action="store_true")
    args = parser.parse_args()
    audit = build(
        args.pilot, args.external, args.tune, args.output, args.fetch_metadata
    )
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
