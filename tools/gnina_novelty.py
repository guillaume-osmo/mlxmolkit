"""Sensitivity analysis for sequence clusters and exact chemical scaffolds."""

import argparse
import json
import urllib.parse
import urllib.request
from pathlib import Path

from tools.gnina_external import report
from tools.gnina_external_split import _annotations, _chains, _pilot_ids

# Maltotriose (MLR) was missing in the RCSB GraphQL response. Use
# the ACDLabs descriptor from https://files.rcsb.org/ligands/download/MLR.cif
_MLR = "O(C1C(OC(O)C(O)C1O)CO)C3OC(C(OC2OC(CO)C(O)C(O)C2O)C(O)C3O)CO"


def _fetch(path, ids, kind, fields):
    if path.exists():
        return json.loads(path.read_text())
    items = {}
    ids = sorted(ids)
    collection, argument = (
        ("entries", "entry_ids") if kind == "protein" else ("chem_comps", "comp_ids")
    )
    for i in range(0, len(ids), 100):
        chunk = json.dumps(ids[i : i + 100], separators=(",", ":"))
        query = (
            "{"
            + collection
            + "("
            + argument
            + ":"
            + chunk
            + "){rcsb_id "
            + fields
            + "}}"
        )
        url = "https://data.rcsb.org/graphql?" + urllib.parse.urlencode(
            {"query": query}
        )
        with urllib.request.urlopen(url, timeout=45) as stream:
            response = json.load(stream)
        if response.get("errors"):
            raise ValueError(response["errors"])
        for row in response["data"][collection]:
            if row:
                items[row["rcsb_id"]] = (
                    row if kind == "protein" else row["rcsb_chem_comp_descriptor"]
                )
    with path.open("x") as target:
        json.dump(items, target, sort_keys=True)
    return items


def _clusters(entities, *, require_all=True):
    values = set()
    if not entities:
        raise ValueError("Missing polymer metadata")
    for entity in entities:
        groups = {
            row["group_id"]
            for row in entity["rcsb_polymer_entity_group_membership"] or []
            if row["aggregation_method"] == "sequence_identity"
            and row["group_id"].endswith("_30")
        }
        if require_all and not groups:
            raise ValueError("No RCSB sequence cluster")
        values.update(groups)
    if not values:
        raise ValueError("No RCSB sequence cluster for this structure")
    return values


def scaffold(smiles):
    from rdkit import Chem
    from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Invalid ligand SMILES")
    largest = max(
        Chem.GetMolFrags(mol, asMols=True), key=lambda frag: frag.GetNumHeavyAtoms()
    )
    return MurckoScaffoldSmiles(mol=largest, includeChirality=False)


def novel_systems(root, prior, codes, strict, ccd, meta):
    """Resolve the novel cohort using supplied metadata without network calls."""
    ccd = {"MLR": {"SMILES": _MLR}, **ccd}
    previous = {scaffold(ccd[code]["SMILES"]) for code in codes}
    seq = set()
    for pdb in prior:
        seq.update(_clusters(meta[pdb]["polymer_entities"], require_all=False))
    smiles = {row["system_id"]: row["ligand_smiles"] for row in _annotations(root)}
    novel = set()
    overlap = 0
    for system in strict:
        chains = _chains(meta[system[:4].upper()], system)
        if _clusters(chains) & seq:
            overlap += 1
            continue
        sc = scaffold(smiles[system])
        if sc and sc not in previous:
            novel.add(system)
    return novel, overlap


def audit(root, pilot):
    records = json.loads((root / "scores.json").read_text())
    prior, codes = _pilot_ids(pilot)
    ccd = _fetch(
        root / "ccd.json",
        codes,
        "ligand",
        "rcsb_chem_comp_descriptor{SMILES_stereo SMILES}",
    )
    strict = {row["system"] for row in records if row["strict"]}
    meta = _fetch(
        root / "seqmeta.json",
        prior | {k[:4].upper() for k in strict},
        "protein",
        "polymer_entities{rcsb_polymer_entity_container_identifiers{asym_ids} rcsb_polymer_entity_group_membership {aggregation_method group_id}}",
    )
    novel, overlap = novel_systems(root, prior, codes, strict, ccd, meta)
    print(
        len(strict),
        "strict systems;",
        overlap,
        "sequence cluster matches;",
        len(novel),
        "retained",
    )
    subset = [row for row in records if row["system"] in novel]
    # Every remaining row is strict, so report just a single estimate per source.
    result = {method: groups["strict"] for method, groups in report(subset).items()}
    (root / "novel.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("pilot", type=Path)
    args = parser.parse_args()
    audit(args.root, args.pilot)
