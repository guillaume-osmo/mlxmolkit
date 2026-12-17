"""Audit the training manifest using only cached RCSB annotations.

Count each receptor–ligand group once, regardless of pose count. As in
gnina_tune_split, use every polymer entity in the receptor PDB entry. A
Pfam assignment indicates presence in the entry, not a binding-site label.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from tools.gnina_external_split import _pfam, _uniprot
from tools.gnina_novelty import _MLR, scaffold
from tools.gnina_split import Row, _keys


def snapshots(external, *roots):
    """Read base snapshots and supplemental metadata batches, oldest first."""
    meta = json.loads((external / "meta.json").read_text())
    ccd = json.loads((external / "ccd.json").read_text())
    ccd.setdefault("MLR", {"SMILES": _MLR})
    for root in roots:
        for prefix, dest in (("protein", meta), ("ligand", ccd)):
            for path in sorted(root.glob(f"{prefix}-*.json")):
                dest.update(json.loads(path.read_text()))
    return meta, ccd


def annotations(rows, meta, ccd):
    """Return one receptor annotation and largest-fragment scaffold per group."""
    result, chemistry, proteins = {}, {}, {}
    for row in rows:
        if row.group in result:
            continue
        _, rec, _, ligand = _keys(row)
        pdb, code = rec.upper(), ligand.upper()
        if pdb not in proteins:
            entry = meta.get(pdb) or {}
            entities = entry.get("polymer_entities")
            if (
                entry.get("rcsb_id") != pdb
                or not entities
                or not all(_pfam(e) and _uniprot(e) for e in entities)
            ):
                raise ValueError(f"Missing receptor annotations for {pdb}")
            proteins[pdb] = {
                "pdb": pdb,
                "pfam": sorted(set.union(*map(_pfam, entities))),
                "uniprot": sorted(set.union(*map(_uniprot, entities))),
            }
        if code not in chemistry:
            smiles = (ccd.get(code) or {}).get("SMILES")
            if not smiles:
                raise ValueError(f"Missing ligand SMILES for {code}")
            chemistry[code] = scaffold(smiles)
        result[row.group] = {
            **proteins[pdb],
            "ccd": code,
            "scaffold": chemistry[code],
        }
    return result


def summarize(groups):
    """Report concentration as the fraction of all groups covered at least once."""
    n = len(groups)
    if not n:
        raise ValueError("Empty training set")
    records = groups.values()
    pfam = Counter(family for r in records for family in r["pfam"])
    scaffolds = Counter(r["scaffold"] for r in records if r["scaffold"])
    # Count a multi-family group once even if several of its Pfams are common.
    top = set(sorted(pfam, key=lambda f: (-pfam[f], f))[:10])
    return {
        "groups": n,
        "receptor_pdb": len({r["pdb"] for r in records}),
        "uniprot": len({u for r in records for u in r["uniprot"]}),
        "pfam": len(pfam),
        "ccd": len({r["ccd"] for r in records}),
        "scaffolds": len(scaffolds),
        "acyclic_ccd": len({r["ccd"] for r in records if not r["scaffold"]}),
        "acyclic_groups": n - sum(scaffolds.values()),
        "top_pfam_fraction": max(pfam.values()) / n,
        "top10_pfam_fraction": sum(not top.isdisjoint(r["pfam"]) for r in records) / n,
        "top_scaffold_fraction": max(scaffolds.values(), default=0) / n,
        "top10_scaffold_fraction": sum(v for _, v in scaffolds.most_common(10)) / n,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("external", type=Path)
    parser.add_argument("training", type=Path, help="Directory containing train.json")
    parser.add_argument(
        "supplements", type=Path, nargs="*", help="Earlier metadata directories"
    )
    args = parser.parse_args()
    rows = [Row(**r) for r in json.loads((args.training / "train.json").read_text())]
    meta, ccd = snapshots(args.external, *args.supplements, args.training)
    stats = summarize(annotations(rows, meta, ccd))
    stats["pdb_either_role"] = len({p for r in rows for p in _keys(r)[1:3]})
    stats["pockets"] = len({r.pocket for r in rows})
    stats["poses"] = len(rows)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
