"""Check fixed-frame RMSD, native identity and DecoyDB pose selection."""

import numpy as np
import pytest

from tools.gnina_decoy_candidates import candidates
from tools.gnina_decoy_geometry import poses, reference, rmsds


def test_candidate_scope():
    counts = {"2AAA-A01": 20, "1BEE-A02": 50, "3CCC-ZZZ": 9, "2DDD-4W7": 10}
    assert candidates(counts, {"2AAA"}, {"A02"}, 100) == [["2DDD", "4W7"]]


def test_symmetry_and_no_alignment():
    pytest.importorskip("rdkit")
    native = np.array([[-1.52, 0, 0], [0, 0, 0], [0.7, 1.35, 0]])
    mol = reference(["C", "C", "C"], native, "CCC")
    xyz = np.stack((native, native[::-1], native + [0, 0, 3]))
    np.testing.assert_allclose(rmsds(mol, xyz), [0, 0, 3])
    with pytest.raises(ValueError, match="connectivity"):
        reference(["C", "C", "O"], native, "COC")
    with pytest.raises(ValueError, match="incomplete"):
        reference(["C", "C", "O"], native, "CO")


def test_pdbqt_published_rmsd_does_not_set_labels():
    a = "HETATM    1  CA1 VWW Y 210      10.472   6.967  27.934  1.00 24.20     0.197 C "
    b = "HETATM    2  CB1 VWW Y 210      10.726   5.484  28.206  1.00 26.79     0.092 C "
    native = a + "\n" + b
    decoy = "MODEL 1\nREMARK VINA RESULT: -4 0 0\n" + native + "\nENDMDL\n"
    scores = np.array([[-4, 123.0]])
    el, ref, xyz = poses(native, decoy, scores)
    assert el == ["C", "C"]
    np.testing.assert_equal(ref, xyz[0])
    with pytest.raises(ValueError, match="identity"):
        poses(native, decoy.replace(native, b + "\n" + a), scores)
    with pytest.raises(ValueError, match="order"):
        poses(native, decoy.replace("MODEL 1", "MODEL 2"), scores)
    with pytest.raises(ValueError, match="order"):
        poses(native, decoy, [[-5, 1]])
    with pytest.raises(ValueError, match="incomplete"):
        poses(native, decoy.replace("ENDMDL", ""), scores)
