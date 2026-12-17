"""Evaluate held-out single-chain cofolds without giving native coordinates to the scorer."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import gemmi
import numpy as np
from rdkit import Chem


def fit_frame(mobile, target, probe):
    """Map probe into the reference frame by a proper rotation of matched CAs."""
    if mobile.shape != target.shape or len(mobile) < 3:
        raise ValueError("Too few corresponding CAs")
    x, y = mobile.mean(0), target.mean(0)
    u, s, v = np.linalg.svd((mobile - x).T @ (target - y))
    if s[1] < 1e-7:
        raise ValueError("Degenerate frame")
    u[:, 2] *= np.sign(np.linalg.det(u @ v))
    return (probe - x) @ (u @ v) + y


def topology(symbols, edges):
    """Heavy-atom adjacency for symmetry-aware RMSD, ignoring formal bond order."""
    mol = Chem.RWMol()
    for symbol in symbols:
        mol.AddAtom(Chem.Atom(str(symbol).capitalize()))
    for a, b in edges:
        mol.AddBond(int(a), int(b), Chem.BondType.SINGLE)
    return mol.GetMol()


def mappings(mol, ccd):
    atoms = {
        gemmi.cif.as_string(n): e
        for n, e in ccd.find("_chem_comp_atom.", ["atom_id", "type_symbol"])
        if e.upper() not in {"H", "D"}
    }
    idx = {name: i for i, name in enumerate(atoms)}
    edges = []
    for left, right in ccd.find("_chem_comp_bond.", ["atom_id_1", "atom_id_2"]):
        l, r = map(gemmi.cif.as_string, (left, right))
        if l in idx and r in idx:
            edges.append((idx[l], idx[r]))
    ref = topology(atoms.values(), edges)
    template = topology(
        [a.GetSymbol() for a in mol.GetAtoms()],
        [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()],
    )
    if len(idx) != mol.GetNumAtoms() or ref.GetNumBonds() != template.GetNumBonds():
        raise ValueError("Different heavy atom counts or bond counts")
    maps = ref.GetSubstructMatches(template, uniquify=False, maxMatches=4097)
    if not maps or len(maps) > 4096:
        raise ValueError("No full isomorphism or too many symmetries")
    return atoms, np.asarray(maps)


def structure(path):
    st = gemmi.read_structure(str(path))
    if len(st) != 1:
        raise ValueError("Expected one model")
    st.remove_alternative_conformations()
    return [res for chain in st[0] for res in chain if not res.is_water()]


def protein(residues, sequence, asym=None):
    coords = {}
    for res in residues:
        if asym is not None and res.subchain != asym:
            continue
        if res.het_flag != "A":
            continue
        ca = res.get_ca()
        if ca is None:
            continue
        i = res.label_seq if res.label_seq is not None else res.seqid.num
        if (
            i in coords
            or not 1 <= i <= len(sequence)
            or gemmi.find_tabulated_residue(res.name).one_letter_code.upper()
            != sequence[i - 1]
        ):
            raise ValueError(f"Incorrect residue mapping at {res.name} {i}")
        coords[i] = np.array(ca.pos.tolist())
    if not coords or not np.isfinite(list(coords.values())).all():
        raise ValueError("Invalid or missing CAs")
    return coords


def ligand(residue, names, elements):
    heavy = [a for a in residue if not a.is_hydrogen()]
    atoms = {a.name: a for a in heavy}
    if set(atoms) != set(names) or len(atoms) != len(names) or len(atoms) != len(heavy):
        raise ValueError("Ligand names differ")
    for n, e in zip(names, elements, strict=True):
        if atoms[n].element.name.upper() != e.upper():
            raise ValueError("Ligand element mismatch")
    xyz = np.array([atoms[n].pos.tolist() for n in names])
    if not np.isfinite(xyz).all():
        raise ValueError("Nonfinite ligand")
    return xyz


def verify_bonds(block, residue, names, mol):
    """Catch same-element atom misassignments in OpenFold3 mmCIF outputs."""
    bonds = {
        tuple(sorted((gemmi.cif.as_string(left), gemmi.cif.as_string(right))))
        for comp, left, right in block.find(
            "_chem_comp_bond.", ["comp_id", "atom_id_1", "atom_id_2"]
        )
        if gemmi.cif.as_string(comp) == residue
        and gemmi.cif.as_string(left) in names
        and gemmi.cif.as_string(right) in names
    }
    expected = {
        tuple(sorted((names[b.GetBeginAtomIdx()], names[b.GetEndAtomIdx()])))
        for b in mol.GetBonds()
    }
    if not bonds or bonds != expected:
        raise ValueError("Predicted ligand connectivity differs from input")


def reference(panel, row):
    path = panel / "native" / (row["pdb"] + ".cif")
    dictionary = panel / "ccd" / (row["ccd"] + ".cif")
    for f, key in ((path, "native_sha256"), (dictionary, "ccd_sha256")):
        if hashlib.sha256(f.read_bytes()).hexdigest() != row[key]:
            raise ValueError(f"Digest mismatch for {f.name}")
    residues = structure(path)
    mol = Chem.MolFromSmiles(row["smiles"])
    names, perm = mappings(mol, gemmi.cif.read_file(str(dictionary)).sole_block())
    (native,) = [
        r for r in residues if r.subchain == row["ligand_asym"] and r.name == row["ccd"]
    ]
    xyz = ligand(native, list(names), list(names.values()))
    ca = protein(residues, row["sequence"], row["protein_asym"])
    near = sorted(
        i for i, c in ca.items() if np.min(np.linalg.norm(xyz - c, axis=1)) <= 10
    )
    if len(near) < 3:
        raise ValueError("Insufficient pocket CAs")
    return ca, near, xyz[perm]


def distance(target, mobile, xyz):
    """Pocket and whole-protein alignment. Never superpose ligand on ligand."""
    ca, near, ref = target
    result = {}
    for k, sites in (("rmsd", near), ("global_rmsd", sorted(ca))):
        if not set(sites) <= mobile.keys():
            raise ValueError("Missing predicted CAs")
        pred = fit_frame(
            np.stack([mobile[i] for i in sites]), np.stack([ca[i] for i in sites]), xyz
        )
        result[k] = float(
            np.sqrt(np.min(np.mean(np.sum((ref - pred) ** 2, axis=-1), axis=-1)))
        )
    return result


def prediction(row, path, generator, order=None):
    residues = structure(path)
    ca = protein(residues, row["sequence"])
    mol = Chem.MolFromSmiles(row["smiles"])
    elements = [a.GetSymbol().upper() for a in mol.GetAtoms()]
    if generator in ("ob0", "p2"):
        counts = Counter()
        names = []
        for e in elements:
            counts[e] += 1
            names.append(e + str(counts[e]))
        residue = "LIG0"
        verify_bonds(gemmi.cif.read_file(str(path)).sole_block(), residue, names, mol)
    elif generator == "sf2":
        if not order or order["smiles"] != row["smiles"]:
            raise ValueError("SF2 mapping is for a different input")
        ids = order["input_to_sf2"]
        if sorted(ids) != list(range(len(elements))):
            raise ValueError("Incorrect SF2 atom map")
        names = [order["atom_names"][i] for i in ids]
        residue = order["residue"]
    else:
        raise ValueError("Unknown generator")
    (lig,) = [r for r in residues if r.name == residue]
    points = ligand(lig, names, elements)
    return ca, points


def evaluate(panel, predictions, generator, output):
    """Split prediction-only inputs from the reference labels for later joins."""
    systems = {r["pdb"]: r for r in json.loads((panel / "manifest.json").read_text())}
    targets = {}
    seen = set()
    labels = []
    features = []
    for line in predictions.read_text().splitlines():
        record = json.loads(line)
        system = record["system"]
        pose = record["pose"]
        if (system, pose) in seen or type(pose) is not int or pose not in range(1, 6):
            raise ValueError("Duplicate prediction or unexpected sample number")
        seen.add((system, pose))
        row = systems[system]
        if system not in targets:
            targets[system] = reference(panel, row)
        path = (predictions.parent / record["prediction"]).resolve(strict=True)
        if not np.isfinite([record["native"], record["iptm"]]).all():
            raise ValueError("Invalid confidence scores")
        ca, points = prediction(row, path, generator, record.get("order"))
        ids = {"system": system, "generator": generator, "pose": pose}
        labels.append(
            dict(
                ids,
                native=record["native"],
                iptm=record["iptm"],
                **distance(targets[system], ca, points),
            )
        )
        features.append(
            dict(
                ids,
                prediction=str(path),
                smiles=row["smiles"],
                ligand_xyz=points.tolist(),
            )
        )
    if not labels:
        raise ValueError("Empty evaluation")
    output.mkdir(parents=True, exist_ok=True)
    for key, rows in (("labels", labels), ("inputs", features)):
        (output / f"{generator}_{key}.jsonl").write_text(
            "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows)
        )
    print(len(labels), "poses from", len(targets), "systems")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("generator", choices=("ob0", "sf2", "p2"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evaluate(args.panel, args.predictions, args.generator, args.output)


if __name__ == "__main__":
    main()
