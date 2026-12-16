"""Deterministic three-way pilot from CrossDocked2020 v1.3 downsampled folds.

Only test0 and train0 provide poses. The independently sampled test1 and
test2 files supply pocket membership only. In test, valid, train priority
order, reject overlaps in protein prefix (gene_species), PDB ID in either
role, and ligand component code. Reserve these keys before checking data
availability so extending a partial download cannot change a group's split.

These identifiers cannot exclude similar sequences or chemical scaffolds,
and pretrained teachers may already have seen the held-out complexes.
"""

import hashlib
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

_HOSTS = {"HUMAN", "MOUSE", "RAT", "BOVIN", "HORSE"}
_PREFIX = "it2_tt_v1.3_10p20n_"


class Row(NamedTuple):
    label: int
    receptor: str
    ligand: str
    group: str
    pocket: str


def _rows(path):
    with path.open() as file:
        for line in file:
            fields = line.partition("#")[0].split()
            if not fields:
                continue
            label, _, _, receptor, ligand = fields
            pocket = receptor.partition("/")[0]
            if pocket.split("_", 2)[1] not in _HOSTS:
                continue
            group, sep, _ = ligand.partition("_lig_")
            if not sep or not group.startswith(receptor.rsplit("_", 1)[0] + "_"):
                raise ValueError(
                    f"Inconsistent receptor/ligand paths in {path}: {line}"
                )
            if label not in ("0", "1"):
                raise ValueError(f"Invalid pose label in {path}: {label}")
            yield Row(int(label), receptor, ligand, group, pocket)


def _pockets(path):
    with path.open() as file:
        return {
            line.split(None, 4)[3].partition("/")[0]
            for line in file
            if line.strip() and not line.lstrip().startswith("#")
        }


def _keys(row):
    gene, species, _ = row.pocket.split("_", 2)
    rec, source = row.group.split("/")[1].split("_rec_")
    pdb, component = source.split("_")
    return (gene, species), rec[:4].lower(), pdb.lower(), component.lower()


def _order(group):
    return hashlib.sha256(group.encode()).digest()


def select(
    types_dir: str | Path,
    available: Callable[[str, str], bool],
    *,
    max_groups: int = 40,
) -> dict[str, list[Row]]:
    """Return complete mixed-label groups, capped per pocket in hash order.

    Paths passed to available and returned in Row are unchanged manifest keys.
    Completeness refers to the downsampled manifest, not all original poses.
    Restrict the pilot to human, mouse, rat, bovine and horse pockets.
    """
    if max_groups <= 0:
        raise ValueError("max_groups must be positive")
    root = Path(types_dir)
    valid = _pockets(root / f"{_PREFIX}test1.types")
    train = _pockets(root / f"{_PREFIX}test2.types")
    if valid & train:
        raise ValueError("Overlapping test1/test2 pocket sets")

    groups = {key: defaultdict(list) for key in ("test", "valid", "train")}
    for row in _rows(root / f"{_PREFIX}test0.types"):
        groups["test"][row.group].append(row)
    for row in _rows(root / f"{_PREFIX}train0.types"):
        if row.pocket in valid:
            split = "valid"
        elif row.pocket in train:
            split = "train"
        else:
            raise ValueError(f"Unassigned train0 pocket: {row.pocket}")
        groups[split][row.group].append(row)

    result = {}
    proteins, pdb_ids, ligands = set(), set(), set()
    for split, candidates in groups.items():
        selected = []
        per_pocket = defaultdict(int)
        reserved = []
        for group in sorted(candidates, key=_order):
            poses = candidates[group]
            protein, rec, source, ligand = _keys(poses[0])
            if (
                protein in proteins
                or rec in pdb_ids
                or source in pdb_ids
                or ligand in ligands
            ):
                continue
            reserved.append((protein, rec, source, ligand))
            pocket = poses[0].pocket
            if per_pocket[pocket] >= max_groups or len({r.label for r in poses}) != 2:
                continue
            if not all(available(r.receptor, r.ligand) for r in poses):
                continue
            selected.extend(sorted(poses, key=lambda r: r.ligand))
            per_pocket[pocket] += 1
        result[split] = selected
        for protein, rec, source, ligand in reserved:
            proteins.add(protein)
            pdb_ids.update((rec, source))
            ligands.add(ligand)
    return {key: result[key] for key in ("train", "valid", "test")}
