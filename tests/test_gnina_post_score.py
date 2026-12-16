"""Offline CPU checks of pose preparation and model-output joins."""

import json

import numpy as np
import pytest

gemmi = pytest.importorskip("gemmi")
Chem = pytest.importorskip("rdkit.Chem")
pytest.importorskip("openbabel.openbabel")
from tools import gnina_post_score as post

# The overlapping CB and oxygen would induce an incorrect proximity bond.
PDB = """ATOM      1  N   ALA A   1       1.000   2.000   3.000  1.00 20.00           N
ATOM      2  CA  ALA A   1       2.000   2.000   3.000  1.00 20.00           C
ATOM      3  C   ALA A   1       3.000   2.000   3.000  1.00 20.00           C
ATOM      4  O   ALA A   1       4.000   2.000   3.000  1.00 20.00           O
ATOM      5  CB  ALA A   1       4.000   3.300   3.000  1.00 20.00           C
ATOM      6  H   ALA A   1       1.000   3.000   3.000  1.00 20.00           H
ATOM      7  N   GLY A   2       7.000   2.000   3.000  1.00 20.00           N
ATOM      8  N   GLY B   3       7.000   2.000   3.000  1.00 20.00           N
HETATM    9  C1  LIG C   1      55.000   3.000   3.000  1.00 20.00           C
END
"""


@pytest.fixture
def row(tmp_path):
    path = tmp_path / "predicted.pdb"
    path.write_text(PDB)
    return {
        "system": "synthetic",
        "generator": "fixture",
        "pose": 0,
        "prediction": str(path),
        "smiles": "CO",
        "ligand_xyz": [[2, 3, 1.12345678], [3.5, 3, 1.2]],
        "ignored": 10,
    }


@pytest.mark.parametrize("cif", [False, True])
def test_template_types_only_observed_atoms(tmp_path, row, cif):
    path = row["prediction"]
    if cif:
        structure = gemmi.read_structure(path)
        path = tmp_path / "predicted.cif"
        structure.make_mmcif_document().write_file(str(path))
    protein = post.receptor_atoms(path)
    # Missing heavy atoms and HETATM coordinates are never imputed. The
    # second N is an amide despite the displaced backbone. Chain B starts anew.
    np.testing.assert_array_equal(protein["type"], [8, 3, 3, 13, 2, 7, 8])
    np.testing.assert_array_equal(protein["xyz"][:, 0], [1, 2, 3, 4, 4, 7, 7])


def test_ligand_order_and_precision(row):
    points = row["ligand_xyz"]
    atoms = post.ligand_atoms(row["smiles"], points)
    np.testing.assert_array_equal(atoms["type"], [3, 12])
    np.testing.assert_array_equal(atoms["xyz"], np.array(points, dtype=np.float32))
    with pytest.raises(ValueError, match="atom order"):
        post.ligand_atoms(row["smiles"], points[:1])
    with pytest.raises(ValueError, match="finite"):
        post.ligand_atoms(row["smiles"], np.full((2, 3), np.nan))


def test_cached_residue_types_match_complete_peptide():
    sequence = "ACDEFGHIKLMNPQRSTVWY"
    mol = Chem.MolFromSequence(sequence)
    mol.AddConformer(Chem.Conformer(mol.GetNumAtoms()))
    full = post.sdf_atoms(Chem.MolToMolBlock(mol, forceV3000=True).encode())
    for atom, kind in zip(mol.GetAtoms(), full["type"], strict=True):
        info = atom.GetPDBResidueInfo()
        i = info.GetResidueNumber()
        types = post.residue_types(info.GetResidueName(), i == 1, i == len(sequence))
        assert types[info.GetName().strip()] == (atom.GetAtomicNum(), kind)


def test_batched_pose_join(row):
    batches = []

    def predict(grids):
        batches.append(len(grids))
        assert grids[:, :14].any(axis=(1, 2, 3, 4)).all()
        assert grids[:, 14:].any(axis=(1, 2, 3, 4)).all()
        return {
            k: (np.arange(len(grids)) + i + len(batches)) / 10
            for i, k in enumerate(post.WEIGHTS)
        }

    lines = [json.dumps(dict(row, pose=p)) for p in (3, 1, 2)]
    result = post.score(lines, predict, 2)
    assert batches == [2, 1]
    assert [r["pose"] for r in result] == [3, 1, 2]
    assert all(set(r) == {"system", "generator", "pose", "scores"} for r in result)
    assert result[0]["scores"] == {
        "fast": 0.1,
        "previous": 0.2,
        "joint": 0.3,
        "ensemble": 0.4,
    }
    assert [r["scores"]["fast"] for r in result] == [0.1, 0.2, 0.2]


def test_reject_duplicates_and_bad_scores(row):
    line = json.dumps(row)
    with pytest.raises(ValueError, match="line 2: Duplicate"):
        post.score([line, line], None, 2)
    with pytest.raises(ValueError, match="line 2: Expected finite"):
        post.score([line, json.dumps(dict(row, pose=2, ligand_xyz=[]))], None, 2)
    with pytest.raises(ValueError, match="Invalid fast probabilities"):
        post.score([line], lambda x: {k: np.array([np.nan]) for k in post.WEIGHTS}, 1)


def test_reject_nonstandard_or_missing_protein(tmp_path):
    path = tmp_path / "bad.pdb"
    path.write_text(PDB.replace("ALA", "UNK"))
    with pytest.raises(ValueError, match="Unsupported protein residue"):
        post.receptor_atoms(path)
    path.write_text(PDB.replace("ATOM  ", "HETATM"))
    with pytest.raises(ValueError, match="No predicted protein"):
        post.receptor_atoms(path)
