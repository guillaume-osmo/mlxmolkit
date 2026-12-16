"""Screen a new cognate pose source against the frozen GNINA evaluation panels.

Read candidates.json as a list of unique [PDB, CCD] pairs. Only identifiers
and RCSB annotations are used. Prior training overlap is recorded separately.
"""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from tools.fetch_gnina_diverse import ELIGIBLE_SHA256
from tools.gnina_diverse_split import _held_uniprot
from tools.gnina_external_split import _MAMMALS, _pfam, _uniprot
from tools.gnina_novelty import _MLR, _clusters, scaffold
from tools.gnina_split import Row
from tools.gnina_tune_split import (
    _LIGAND,
    _PANEL_SHA256,
    _identifiers,
    _ligand_rejection,
    _protein_rejection,
    _supplement,
    _veto,
)

_PROTEIN = """polymer_entities {
    rcsb_entity_source_organism { ncbi_taxonomy_id }
    rcsb_polymer_entity_container_identifiers { asym_ids uniprot_ids }
    pfams { rcsb_pfam_accession }
    rcsb_polymer_entity_group_membership { aggregation_method group_id }
}"""


def candidates(data):
    if not isinstance(data, list) or not data:
        raise ValueError("Expected a nonempty list of PDB and CCD pairs")
    pairs = set()
    for pair in data:
        if not (
            isinstance(pair, list)
            and len(pair) == 2
            and all(isinstance(s, str) for s in pair)
            and re.fullmatch("[0-9][A-Z0-9]{3}", pair[0])
            and re.fullmatch("[A-Z0-9]{1,5}", pair[1])
        ):
            raise ValueError(f"Invalid PDB and CCD pair: {pair!r}")
        if tuple(pair) in pairs:
            raise ValueError(f"Duplicate PDB and CCD pair: {pair!r}")
        pairs.add(tuple(pair))
    return sorted(pairs)


def protect_pilot(veto, pilot, meta):
    """Use both PDB roles from all scored validation and test groups."""
    rows = []
    for split in ("valid", "test"):
        with np.load(pilot / f"{split}.npz", allow_pickle=False) as cache:
            groups = set(cache["group"])
        if not groups:
            raise ValueError(f"Empty pilot split: {split}")
        rows.extend(Row(0, "", "", g, g.split("/")[0]) for g in groups)
    pdb, codes = _identifiers(rows)
    veto["pdb"].update(pdb)
    veto["ccd"].update(codes)
    veto["uniprot"].update(_held_uniprot(rows, meta))


def _protein(pdb, meta, seq, veto):
    reason = _protein_rejection(pdb, meta, seq, veto)
    if reason:
        return reason
    entities = meta[pdb]["polymer_entities"]
    for entity in entities:
        sources = entity.get("rcsb_entity_source_organism")
        if not sources or any(
            (src or {}).get("ncbi_taxonomy_id") not in _MAMMALS for src in sources
        ):
            return "missing or out-of-scope source"
    return None


def screen(pairs, meta, seq, ccd, veto, prior):
    """Return per-complex annotations and counts by first rejection reason."""
    prior_pdb, prior_ccd = prior
    accepted = []
    rejected = Counter()
    proteins = {p: _protein(p, meta, seq, veto) for p in {p for p, _ in pairs}}
    ligands = {c: _ligand_rejection(c, ccd, veto) for c in {c for _, c in pairs}}
    for pdb, code in pairs:
        reason = proteins[pdb] or ligands[code]
        if reason:
            rejected[reason] += 1
            continue
        entities = meta[pdb]["polymer_entities"]
        accepted.append(
            {
                "pdb": pdb,
                "ccd": code,
                "uniprot": sorted(set.union(*map(_uniprot, entities))),
                "pfam": sorted(set.union(*map(_pfam, entities))),
                "clusters": sorted(_clusters(seq[pdb]["polymer_entities"])),
                "scaffold": scaffold(ccd[code]["SMILES"]),
                "prior_pdb": pdb in prior_pdb,
                "prior_ccd": code in prior_ccd,
            }
        )
    return accepted, rejected


def build(pilot, external, tune, diverse, root, fetch=False):
    if root.resolve() in {p.resolve() for p in (pilot, external, tune, diverse)}:
        raise ValueError("Use a separate directory for the new source")
    raw = (root / "candidates.json").read_bytes()
    pairs = candidates(json.loads(raw))
    prior_data = (diverse / "train.json").read_bytes()
    if hashlib.sha256(prior_data).hexdigest() != ELIGIBLE_SHA256:
        raise ValueError("Expanded training manifest mismatch")
    prior = _identifiers(Row(**r) for r in json.loads(prior_data))
    meta, seq, ccd = [
        json.loads((external / f"{name}.json").read_text())
        for name in ("meta", "seqmeta", "ccd")
    ]
    ccd.setdefault("MLR", {"SMILES": _MLR})
    veto = _veto(external, pilot, seq, ccd)
    protect_pilot(veto, pilot, meta)
    # Older supplemental protein queries omitted source organisms. Reuse only
    # the external snapshot and fetch all missing protein fields together.
    for directory in (tune, diverse):
        for path in sorted(directory.glob("ligand-*.json")):
            for code, item in json.loads(path.read_text()).items():
                ccd.setdefault(code, item)
    ids = {p for p, _ in pairs} - veto["pdb"] - (meta.keys() & seq.keys())
    proteins = _supplement(root, ids, "protein", _PROTEIN, fetch)
    meta.update(proteins)
    seq.update(proteins)
    codes = {c for _, c in pairs} - veto["ccd"] - ccd.keys()
    ccd.update(_supplement(root, codes, "ligand", _LIGAND, fetch))
    kept, rejected = screen(pairs, meta, seq, ccd, veto, prior)
    data = json.dumps(kept, separators=(",", ":")).encode()
    audit = {
        "candidates": len(pairs),
        "first_rejection": dict(rejected),
        "eligible": len(kept),
        "prior_pdb": sum(r["prior_pdb"] for r in kept),
        "prior_ccd": sum(r["prior_ccd"] for r in kept),
        "neither_prior_id": sum(not (r["prior_pdb"] or r["prior_ccd"]) for r in kept),
        "candidates_sha256": hashlib.sha256(raw).hexdigest(),
        "panel_sha256": _PANEL_SHA256,
        "eligible_sha256": hashlib.sha256(data).hexdigest(),
    }
    (root / "eligible.json").write_bytes(data)
    (root / "eligible_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "external", "tune", "diverse", "root"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--fetch-metadata", action="store_true")
    args = parser.parse_args()
    result = build(
        args.pilot,
        args.external,
        args.tune,
        args.diverse,
        args.root,
        args.fetch_metadata,
    )
    print(json.dumps(result, indent=2))
