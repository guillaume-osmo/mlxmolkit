"""Verify DecoyDB atom correspondence and remeasure poses in the receptor frame."""

import numpy as np

ELEMENTS = {
    "A": "C",
    "C": "C",
    "NA": "N",
    "N": "N",
    "OA": "O",
    "O": "O",
    "SA": "S",
    "S": "S",
    "P": "P",
    "F": "F",
    "Cl": "Cl",
    "CL": "Cl",
    "Br": "Br",
    "BR": "Br",
    "I": "I",
    "B": "B",
}


def atoms(text):
    keys, positions = [], []
    for line in text.splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        kind = line.split()[-1]
        if kind in {"HD", "H", "HS"}:
            continue
        if kind not in ELEMENTS:
            raise ValueError("unrecognized ligand type")
        keys.append((int(line[6:11]), line[12:16].strip(), kind))
        positions.append([float(line[i : i + 8]) for i in (30, 38, 46)])
    if (
        not keys
        or len({k[0] for k in keys}) != len(keys)
        or not np.isfinite(positions).all()
    ):
        raise ValueError("invalid ligand atoms")
    return keys, np.asarray(positions)


def poses(native, decoys, scores):
    keys, ref = atoms(native)
    blocks = decoys.split("ENDMDL")
    if (
        blocks[-1].strip()
        or len(blocks) != len(scores) + 1
        or not np.isfinite(scores).all()
    ):
        raise ValueError("incomplete pose table")
    xyz = []
    for i, (block, (score, _)) in enumerate(zip(blocks[:-1], scores, strict=True)):
        lines = block.strip().splitlines()
        if (
            len(lines) < 2
            or lines[0].split() != ["MODEL", str(i + 1)]
            or not lines[1].startswith("REMARK VINA RESULT:")
            or abs(float(lines[1].split()[3]) - score) > 1e-5
        ):
            raise ValueError("inconsistent pose order")
        identity, coordinates = atoms(block)
        if identity != keys:
            raise ValueError("atom identity mismatch")
        xyz.append(coordinates)
    return [ELEMENTS[k[-1]] for k in keys], ref, np.stack(xyz)


def reference(elements, xyz, smiles):
    """Map the CCD graph onto native positions by element and connectivity."""
    from rdkit import Chem
    from rdkit.Chem import rdDetermineBonds

    template = Chem.MolFromSmiles(smiles)
    if (
        template is None
        or template.GetNumAtoms() != len(elements)
        or len(Chem.GetMolFrags(template)) != 1
    ):
        raise ValueError("incomplete CCD ligand")
    native = Chem.RWMol()
    for symbol in elements:
        native.AddAtom(Chem.Atom(symbol))
    conf = Chem.Conformer(len(elements))
    conf.SetPositions(np.ascontiguousarray(xyz, dtype=float))
    native.AddConformer(conf)
    rdDetermineBonds.DetermineConnectivity(native)
    # Check connectivity independently of charge, aromaticity and bond order.
    graph = Chem.RWMol()
    for atom in template.GetAtoms():
        graph.AddAtom(Chem.Atom(atom.GetAtomicNum()))
    for bond in template.GetBonds():
        graph.AddBond(
            bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), Chem.BondType.SINGLE
        )
    match = graph.GetSubstructMatch(native)
    if graph.GetNumBonds() != native.GetNumBonds() or not match:
        raise ValueError("CCD connectivity mismatch")
    mapped = Chem.RenumberAtoms(template, list(match))
    mapped.AddConformer(conf)
    if len(mapped.GetSubstructMatches(mapped, uniquify=False, maxMatches=4097)) > 4096:
        raise ValueError("excessive ligand symmetry")
    return mapped


def rmsds(mol, coordinates):
    """Symmetry-aware heavy-atom RMSD. Never rotate or translate either ligand."""
    from rdkit import Chem
    from rdkit.Chem import rdMolAlign

    probe = Chem.Mol(mol)
    conf = probe.GetConformer()
    values = []
    for xyz in coordinates:
        conf.SetPositions(np.ascontiguousarray(xyz, dtype=float))
        values.append(
            rdMolAlign.CalcRMS(
                probe, mol, maxMatches=4096, symmetrizeConjugatedTerminalGroups=True
            )
        )
    return np.array(values)


def read(folder, smiles):
    from rdkit import Chem

    from tools.gnina_benchmark_types import pdbqt_atoms, sdf_atoms

    def file(suffix):
        return folder / f"{folder.name}_{suffix}"

    scores = np.loadtxt(file("decoy_scores.csv"), delimiter=",", ndmin=2)
    elements, native, xyz = poses(
        file("ligand.pdbqt").read_text(), file("decoys.pdbqt").read_text(), scores
    )
    mol = reference(elements, native, smiles)
    error = rmsds(mol, xyz)
    ligand = sdf_atoms(Chem.MolToMolBlock(mol).encode())
    if ligand.size != len(native) or not np.allclose(
        ligand["xyz"], native, atol=1e-4, rtol=0
    ):
        raise ValueError("typing reordered native atoms")
    receptor = pdbqt_atoms(file("target.pdbqt"))
    if not np.isfinite(error).all():
        raise ValueError("invalid RMSD")
    return receptor, ligand, xyz, error, scores
