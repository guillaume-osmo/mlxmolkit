"""Select a frozen Runs N' Poses benchmark without inspecting pose scores.

Use the PDB accession date and polymer annotations from RCSB, joined by
PLINDER label asym ID. Conservatively veto annotated matches against *all*
polymers from both PDB roles in the pilot, including its test partition.
Missing family assignments never establish family independence.
"""

import argparse
import csv
import hashlib
import json
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np

_INDEX_SHA256 = "415fc98a0b3c4ef6becfca79ad158c6a9a3761de7bdaa2581edf8faa387bc319"
_ANNOTATIONS_SHA256 = "259aa0a8f5ea6008d4036886f1ad5ae255689c223eb839fa1a2e7cb54adae609"
_MAMMALS = {9606, 10090, 10116, 9913, 9796}
_CUTOFF = date(2023, 1, 1)
_FIELDS = """{
  rcsb_id
  rcsb_accession_info { initial_release_date }
  polymer_entities {
    rcsb_entity_source_organism { ncbi_taxonomy_id ncbi_scientific_name }
    rcsb_polymer_entity_container_identifiers { asym_ids auth_asym_ids uniprot_ids }
    pfams { rcsb_pfam_accession }
  }
}"""


def _receptors(path):
    """Read the trailing index only, starting at byte 2207169552 of the full cache."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != _INDEX_SHA256:
        raise ValueError("Unexpected full CrossDocked2020 v1.3 receptor index")
    i = 0
    ids = set()
    while i < len(data):
        length = data[i]
        name = data[i + 1 : i + 1 + length].decode()
        ids.add(name.rsplit("/", 1)[1][:4].upper())
        i += 1 + length + 8
    return ids


def _pilot_ids(pilot):
    pdb, ccd = set(), set()
    for split in ("train", "valid", "test"):
        with np.load(pilot / f"{split}.npz", allow_pickle=False) as src:
            groups = set(src["group"])
        if not groups:
            raise ValueError(f"Empty pilot {split} split")
        for group in groups:
            receptor, ligand = group.split("/")[1].split("_rec_")
            source, component = ligand.split("_", 1)
            pdb.update((receptor[:4].upper(), source.upper()))
            ccd.add(component.upper())
    return pdb, ccd


def _annotations(root):
    path = root / "annotations.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != _ANNOTATIONS_SHA256:
        raise ValueError("Unexpected Runs N' Poses annotations")
    with path.open(newline="") as f:
        yield from csv.DictReader(f)


def fetch_metadata(root: Path, pilot: Path):
    """Fetch only entry identifiers and polymer metadata. Never overwrite a snapshot."""
    path = root / "meta.json"
    if path.exists():
        return
    ids, _ = _pilot_ids(pilot)
    ids.update(row["entry_pdb_id"].upper() for row in _annotations(root))
    ids = sorted(ids)
    snapshot = {}
    for first in range(0, len(ids), 160):
        chunk = json.dumps(ids[first : first + 160], separators=(",", ":"))
        query = "{entries(entry_ids:" + chunk + ")" + _FIELDS + "}"
        url = "https://data.rcsb.org/graphql?" + urllib.parse.urlencode(
            {"query": query}
        )
        with urllib.request.urlopen(url, timeout=45) as response:
            data = json.load(response)
        if data.get("errors"):
            raise ValueError(f"RCSB query failed: {data['errors']}")
        for entry in data["data"]["entries"]:
            if entry:
                snapshot[entry["rcsb_id"]] = entry
        time.sleep(0.3)
    with path.open("x") as f:
        json.dump(snapshot, f, sort_keys=True)


def _uniprot(entity):
    return set(entity["rcsb_polymer_entity_container_identifiers"]["uniprot_ids"] or [])


def _pfam(entity):
    return {
        f["rcsb_pfam_accession"]
        for f in entity["pfams"] or []
        if f["rcsb_pfam_accession"]
    }


def _chains(record, system):
    requested = {part.split(".", 1)[1] for part in system.split("__")[2].split("_")}
    matched = set()
    selected = []
    for entity in record["polymer_entities"] or []:
        asym = set(
            entity["rcsb_polymer_entity_container_identifiers"]["asym_ids"] or []
        )
        if requested & asym:
            selected.append(entity)
            matched.update(asym)
    return selected if requested <= matched else []


def select_external(root: Path, pilot: Path) -> dict[str, dict]:
    """Return broad eligible systems with a separate strict Pfam-disjoint flag."""
    full = _receptors(root / "full_rec_index.bin")
    prior, ccd = _pilot_ids(pilot)
    meta = json.loads((root / "meta.json").read_text())
    uniprot, pfam = set(), set()
    for pdb in prior:
        if not meta.get(pdb, {}).get("polymer_entities"):
            raise ValueError(f"Missing RCSB metadata for pilot PDB {pdb}")
        for entity in meta[pdb]["polymer_entities"]:
            uniprot.update(_uniprot(entity))
            pfam.update(_pfam(entity))

    grouped = defaultdict(list)
    for row in _annotations(root):
        grouped[row["system_id"]].append(row)

    selected = {}
    for system, rows in sorted(grouped.items()):
        row = rows[0]
        if len(rows) != 1 or int(row["num_ligand_chains"]) != 1:
            continue
        code, pdb = row["ligand_ccd_code"].upper(), row["entry_pdb_id"].upper()
        if not code or code in ccd or pdb in prior or pdb in full or pdb not in meta:
            continue
        record = meta[pdb]
        released = record["rcsb_accession_info"]["initial_release_date"][:10]
        if (
            released != row["release_date"]
            or date.fromisoformat(released) < _CUTOFF
            or record["rcsb_id"] != pdb
            or system.split("__")[0].upper() != pdb
        ):
            continue
        chains = _chains(record, system)
        if not chains or not all(_uniprot(e) for e in chains):
            continue
        taxonomy = {
            src.get("ncbi_taxonomy_id")
            for e in chains
            for src in e["rcsb_entity_source_organism"] or [{}]
        }
        ids = set.union(*map(_uniprot, chains))
        if not taxonomy <= _MAMMALS or ids & uniprot:
            continue
        families = set.union(*map(_pfam, chains))
        selected[system] = {
            "cluster": row["cluster"],
            "date": released,
            "strict": all(_pfam(e) for e in chains) and not families & pfam,
            "pfam": ";".join(sorted(families)),
            "uniprot": ";".join(sorted(ids)),
            "ccd": code,
        }
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("--fetch-metadata", action="store_true")
    args = parser.parse_args()
    if args.fetch_metadata:
        fetch_metadata(args.root, args.pilot)
    selected = select_external(args.root, args.pilot)
    print("Broad", len(selected), "strict", sum(r["strict"] for r in selected.values()))


if __name__ == "__main__":
    main()
