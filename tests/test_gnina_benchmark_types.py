"""Optional Open Babel checks for the external GNINA pose evaluation."""

import numpy as np
import pytest

from mlxmolkit.gnina_grid import gnina_grid, read_gninatypes

ob = pytest.importorskip("openbabel.openbabel")
adapters = pytest.importorskip("tools.gnina_benchmark_types")

_MOL = b"""
  GNINA tests      3D

  2  1  0  0  0  0  0  0  0  0999 V2000
   11.3210   14.1210   20.2000 C   0  0  0  0  0  0  0  0  0  0  0  0
   12.5210   14.2000   20.8000 O   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
M  END
$$$$
"""

_PDBQT = b"""ATOM      1  N   GLY A   1      11.300  17.360  21.010  1.00 11.78    -0.418 N
ATOM      2  CA  GLY A   1      12.650  17.320  21.020  1.00 11.93     0.137 C
ATOM      3  C   GLY A   1      13.120  17.650  22.421  1.00 11.94     0.245 C
ATOM      4  O   GLY A   1      12.492  18.470  23.000  1.00 11.53    -0.272 OA
ATOM      5  H   GLY A   1      10.700  17.220  20.380  1.00 11.00     0.165 HD
END
"""


@pytest.mark.parametrize(
    ("smiles", "types"),
    [
        ("O=C(N)CO", [13, 3, 7, 3, 12]),
        ("Cc1ncccc1", [2, 5, 9, 5, 4, 4, 4]),
        ("CN", [3, 8]),
        ("C[NH3+]", [3, 7]),
        ("FC(Cl)(Br)I", [17, 3, 18, 19, 20]),
        ("C[Se]C", [3, 14, 3]),
        ("[Mg+2].[Mn+2].[Zn+2].[Ca+2].[Fe+2].[Na+].B", [21, 22, 23, 24, 25, 26, 27]),
    ],
)
def test_atom_indices(smiles, types):
    reader = ob.OBConversion()
    reader.SetInFormat("smi")
    mol = ob.OBMol()
    assert reader.ReadString(mol, smiles)
    before = mol.NumAtoms()
    typed = adapters.typed_atoms(mol)
    assert mol.NumAtoms() == before
    np.testing.assert_array_equal(typed["type"], types)
    np.testing.assert_array_equal(read_gninatypes(typed.tobytes()), typed)


def test_sdf_order(tmp_path):
    path = tmp_path / "poses.sdf"
    path.write_bytes(
        (_MOL + _MOL.replace(b"11.3210", b"11.9990")).replace(b"\n", b"\r\n")
    )
    a, b = adapters.iter_sdf_atoms(path)
    np.testing.assert_array_equal(a["type"], [3, 12])
    np.testing.assert_allclose(a["xyz"][0], [11.321, 14.121, 20.2])
    assert b["xyz"][0, 0] == pytest.approx(11.999)
    with pytest.raises(ValueError, match="one SDF pose"):
        adapters.sdf_atoms(path)
    with pytest.raises(ValueError):
        list(adapters.iter_sdf_atoms(_MOL + b"bad\n$$$$\n" + _MOL))


def test_receptor_and_grid():
    rec = adapters.pdbqt_atoms(_PDBQT)
    assert rec.shape == (4,)
    np.testing.assert_array_equal(rec["type"][1:], [3, 3, 13])
    np.testing.assert_allclose(rec["xyz"][0], [11.3, 17.36, 21.01])
    pdb = (
        b"\n".join(
            line[:66] + b"          " + line[13:14].rjust(2)
            for line in _PDBQT.splitlines()[:-1]
        )
        + b"\nEND\n"
    )
    typed = adapters.pdb_atoms(pdb)
    np.testing.assert_array_equal(typed["xyz"], rec["xyz"])
    grids = gnina_grid(rec, adapters.sdf_atoms(_MOL))
    assert grids[:14].max() > 0 and grids[14:].max() > 0
    with pytest.raises(ValueError, match="single receptor"):
        adapters.pdb_atoms(b"MODEL 1\n" + pdb + b"MODEL 2\n" + pdb)
    with pytest.raises(ValueError):
        adapters.pdbqt_atoms(b"")
