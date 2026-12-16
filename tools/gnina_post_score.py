"""Rescore held-out mammalian protein–ligand predictions on the Mac.

Run from the repository root with the sibling benchmark directories present.

    python -m tools.gnina_post_score poses.jsonl scores.jsonl --batch-size 16

Supply a pre-screened manifest of ordinary mammalian proteins. Each line needs
system, generator, pose (integer), prediction (absolute PDB or mmCIF path),
smiles (isomeric CCD SMILES) and ligand_xyz (Å, RDKit SMILES atom order, in
the predicted receptor frame). Only the predicted protein ATOM records and
supplied pose enter the grid. No alignment or reference coordinates are used.
Output lines preserve the three identifiers and add four pose probabilities.
"""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import gemmi
import numpy as np
from rdkit import Chem

from mlxmolkit.gnina_grid import _ATOM, gnina_grid
from tools.gnina_benchmark_types import sdf_atoms

WEIGHTS = {
    "fast": "../gnina_pilot/fast.npz",
    "previous": "../gnina_new/tuned.npz",
    "joint": "../gnina_mix/tuned.npz",
    "ensemble": "../gnina_ensemble/tuned.npz",
}


@lru_cache(maxsize=80)
def residue_types(name, first, last):
    """Type a standard residue in its peptide context, independently of geometry."""
    info = gemmi.find_tabulated_residue(name)
    if not info.is_amino_acid() or info.one_letter_code not in "ACDEFGHIKLMNPQRSTVWY":
        raise ValueError(f"Unsupported protein residue {name}")
    # Glycine on each connected side supplies the peptide bond for donor
    # typing. Neither flank nor any missing atom enters the receptor grid.
    seq = ("" if first else "G") + info.one_letter_code + ("" if last else "G")
    mol = Chem.MolFromSequence(seq)
    mol.AddConformer(Chem.Conformer(mol.GetNumAtoms()))
    template = sdf_atoms(Chem.MolToMolBlock(mol, forceV3000=True).encode())
    result = {}
    for atom, kind in zip(mol.GetAtoms(), template["type"], strict=True):
        meta = atom.GetPDBResidueInfo()
        if meta.GetResidueNumber() == (1 if first else 2):
            result[meta.GetName().strip()] = (atom.GetAtomicNum(), kind)
    return result


def consecutive(a, b):
    if a.subchain != b.subchain:
        return False
    if a.label_seq is not None and b.label_seq is not None:
        return b.label_seq == a.label_seq + 1
    return b.seqid.num == a.seqid.num + 1 or (
        b.seqid.num == a.seqid.num and b.seqid.icode > a.seqid.icode
    )


def receptor_atoms(path):
    structure = gemmi.read_structure(str(path))
    if len(structure) != 1:
        raise ValueError("Expected a single predicted model")
    structure.remove_alternative_conformations()
    atoms = []
    for chain in structure[0]:
        residues = [r for r in chain if r.het_flag == "A"]
        for i, residue in enumerate(residues):
            first = i == 0 or not consecutive(residues[i - 1], residue)
            last = i + 1 == len(residues) or not consecutive(residue, residues[i + 1])
            types = residue_types(residue.name, first, last)
            seen = set()
            for atom in residue:
                if atom.element.is_hydrogen:
                    continue
                name = atom.name.strip()
                if (
                    name in seen
                    or name not in types
                    or atom.element.atomic_number != types[name][0]
                ):
                    raise ValueError(f"Unexpected atom {chain.name}/{residue}/{name}")
                seen.add(name)
                atoms.append((atom.pos.tolist(), types[name][1]))
    if not atoms:
        raise ValueError("No predicted protein ATOM records")
    return np.array(atoms, dtype=_ATOM)


def ligand_atoms(smiles, xyz):
    mol = Chem.MolFromSmiles(smiles)
    points = np.asarray(xyz, dtype=float)
    if (
        mol is None
        or not mol.GetNumHeavyAtoms()
        or points.shape != (mol.GetNumAtoms(), 3)
        or not np.isfinite(points).all()
    ):
        raise ValueError("Expected finite coordinates in RDKit SMILES atom order")
    conf = Chem.Conformer(mol.GetNumAtoms())
    conf.SetPositions(points)
    mol.AddConformer(conf)
    atoms = sdf_atoms(Chem.MolToMolBlock(mol, forceV3000=True).encode())
    # Preserve supplied coordinates without mol block rounding.
    atoms["xyz"] = points[[a.GetAtomicNum() > 1 for a in mol.GetAtoms()]]
    return atoms


def score(lines, predict, batch_size):
    """Fail on the first invalid row and preserve input order across batches."""
    if batch_size < 1:
        raise ValueError("Expected a positive batch size")
    rows, grids, seen = [], [], set()

    def flush():
        values = predict(np.stack(grids))
        if set(values) != WEIGHTS.keys():
            raise ValueError("Incorrect set of GNINA models")
        for name, v in values.items():
            if v.shape != (len(grids),) or not ((0 <= v) & (v <= 1)).all():
                raise ValueError(
                    f"Invalid {name} probabilities in batch ending at line {len(rows)}"
                )
        for i, row in enumerate(rows[-len(grids) :]):
            row["scores"] = {name: float(v[i]) for name, v in values.items()}
        grids.clear()

    for number, line in enumerate(lines, 1):
        try:
            data = json.loads(line)
            ids = {k: data[k] for k in ("system", "generator", "pose")}
            key = tuple(ids.values())
            if (
                not all(isinstance(x, str) and x for x in key[:2])
                or type(key[2]) is not int
            ):
                raise ValueError("Incorrect system, generator or pose identifier")
            if key in seen:
                raise ValueError(f"Duplicate pose {key}")
            seen.add(key)
            path = Path(data["prediction"])
            if not path.is_absolute():
                raise ValueError("Expected an absolute prediction path")
            ligand = ligand_atoms(data["smiles"], data["ligand_xyz"])
            grid = gnina_grid(receptor_atoms(path), ligand)
            if not np.isfinite(grid).all():
                raise ValueError("Nonfinite grid")
            grids.append(grid)
            rows.append(ids)
        except Exception as exc:
            raise ValueError(f"Input line {number}: {exc}") from exc
        if len(grids) == batch_size:
            flush()
    if grids:
        flush()
    if not rows:
        raise ValueError("Empty prediction manifest")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch-size", type=int, default=16)
    for name, default in WEIGHTS.items():
        parser.add_argument(f"--{name}", type=Path, default=default)
    args = parser.parse_args()
    if args.output.resolve() == args.manifest.resolve():
        parser.error("Use a separate output path")

    import mlx.core as mx

    from mlxmolkit.gnina import CrossDock2018

    models = {k: CrossDock2018(getattr(args, k)) for k in WEIGHTS}

    def predict(grids):
        x = mx.array(grids)
        scores = {k: model(x).cnn_score for k, model in models.items()}
        mx.eval(*scores.values())
        return {k: np.asarray(v) for k, v in scores.items()}

    with args.manifest.open() as stream:
        results = score(stream, predict, args.batch_size)
    with args.output.open("w") as stream:
        for row in results:
            print(json.dumps(row, allow_nan=False), file=stream)
    print(f"Scored {len(results)} poses")


if __name__ == "__main__":
    main()
