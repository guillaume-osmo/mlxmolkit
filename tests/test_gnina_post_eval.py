"""Co-folding evaluation fixtures do not require generator checkpoints."""

import numpy as np
import pytest

gemmi = pytest.importorskip("gemmi")
Chem = pytest.importorskip("rdkit.Chem")
from tools.gnina_post_eval import distance, fit_frame, mappings, protein, verify_bonds


def test_pocket_transform_never_refits_ligand():
    xyz = np.array([[1.0, 1.0, 2.0], [0.0, 1.0, 2.0]])
    ca = np.array([[0.0, 0.0, 0.0], [3.0, 2.0, 1.0], [1.0, 1.0, 0.0], [0.0, 2.0, 3.0]])
    rot = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    offset = np.array([7.0, -6.0, 4.0])
    index = dict(enumerate(ca @ rot + offset, 1))
    reference = (dict(enumerate(ca, 1)), [1, 2, 3], xyz[None, ...])
    for delta in (0.0, 1.0, 5.0):
        points = (xyz + [delta, 0, 0]) @ rot + offset
        outcome = distance(reference, index, points)
        assert outcome == pytest.approx({"rmsd": delta, "global_rmsd": delta})
    # Moving only a distant CA has no effect on the site fit.
    index[4] = index[4] + [20.0, 20.0, 5.0]
    outcome = distance(reference, index, xyz @ rot + offset)
    assert outcome["rmsd"] < 1e-7 and outcome["global_rmsd"] > 1
    with pytest.raises(ValueError, match="Missing"):
        distance(reference, {1: index[1], 2: index[2]}, xyz)


def test_only_proper_rotation():
    ca = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    other = ca * [-1.0, 1.0, 1.0]
    assert np.linalg.norm(fit_frame(other, ca, other) - ca) > 0.2
    with pytest.raises(ValueError, match="Degenerate"):
        fit_frame(np.ones_like(ca), ca, other)
    with pytest.raises(ValueError, match="Too few"):
        fit_frame(ca[:2], ca[:2], other)


def test_connectivity_mapping_and_symmetric_rmsd():
    ccd = gemmi.cif.read_string("""data_demo
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
C2 C
H1 H
O O
C1 C
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
C1 O
C2 O
C1 H1
""").sole_block()
    names, perms = mappings(Chem.MolFromSmiles("COC"), ccd)
    assert list(names) == ["C2", "O", "C1"]
    assert sorted(perms.tolist()) == [[0, 1, 2], [2, 1, 0]]
    ref = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [2.0, 0.0, 1.0]])
    points = {1: np.eye(3)[0], 2: np.eye(3)[1], 3: np.eye(3)[2]}
    assert (
        distance((points, list(points), ref[perms]), points, ref[::-1])["rmsd"] < 1e-7
    )
    with pytest.raises(ValueError, match="isomorphism"):
        mappings(Chem.MolFromSmiles("CCO"), ccd)


def test_non_contiguous_label_ids():
    residues = []
    for i, name in [(1, "GLY"), (3, "ALA")]:
        res = gemmi.Residue()
        res.name = name
        res.het_flag = "A"
        res.label_seq = i
        res.seqid = gemmi.SeqId(i + 20, " ")
        atom = gemmi.Atom()
        atom.name = "CA"
        atom.element = gemmi.Element("C")
        atom.pos = gemmi.Position(i, 0, 0)
        res.add_atom(atom)
        residues.append(res)
    assert sorted(protein(residues, "GRA")) == [1, 3]
    with pytest.raises(ValueError, match="residue mapping"):
        protein(residues, "GAR")


def test_predicted_carbon_swap_detected():
    block = gemmi.cif.read_string("""data_prediction
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
LIG0 C1 C2
LIG0 O1 C2
LIG0 C1 H1
LEU C1 O1
""").sole_block()
    mol = Chem.MolFromSmiles("CCO")
    verify_bonds(block, "LIG0", ["C1", "C2", "O1"], mol)
    with pytest.raises(ValueError, match="connectivity"):
        verify_bonds(block, "LIG0", ["C2", "C1", "O1"], mol)
    with pytest.raises(ValueError, match="connectivity"):
        verify_bonds(block, "LIG1", ["C1", "C2", "O1"], mol)
