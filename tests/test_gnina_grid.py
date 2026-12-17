"""Grid geometry, atom typing and optional parity with libmolgrid."""

import struct

import numpy as np
import pytest

from mlxmolkit.gnina_grid import gnina_grid, read_gninatypes


def atom(t, x=0.0, y=0.0, z=0.0):
    return struct.pack("<fffi", x, y, z, t)


def test_read_and_center(tmp_path):
    ligand = tmp_path / "ligand.gninatypes"
    ligand.write_bytes(atom(2, -2) + atom(3, 4) + atom(1, 10))
    rec = atom(6, 2, 1, 2)
    parsed = read_gninatypes(ligand)
    np.testing.assert_array_equal(parsed["type"], [2, 3, 1])
    np.testing.assert_array_equal(parsed["xyz"][:, 0], [-2, 4, 10])
    # The polar H is absent from both the density and ligand centroid.
    actual = gnina_grid(rec, parsed)
    assert actual.dtype == np.float32
    assert actual.shape == (28, 48, 48, 48)
    assert actual.flags.c_contiguous
    expected = gnina_grid(rec, ligand.read_bytes()[:-16], center=[1, 0, 0])
    np.testing.assert_array_equal(actual, expected)
    assert np.count_nonzero(actual.max(axis=(1, 2, 3))) == 3


@pytest.mark.parametrize(
    "payload", [b"", b"123", atom(2) + b"x", atom(-1), atom(28), atom(3, np.nan)]
)
def test_invalid_input(payload):
    with pytest.raises(ValueError):
        read_gninatypes(payload)


def test_bad_center_and_unmapped_ligand():
    with pytest.raises(ValueError, match="center"):
        gnina_grid(atom(3), atom(2), center=[1, 2, np.inf])
    with pytest.raises(ValueError, match="ligand"):
        gnina_grid(atom(3), atom(1))


def test_channel_order_and_xyz():
    # Distinct coordinates put each atom on one voxel. Every pair is at
    # least 5 Å apart, beyond the largest atom's 3.3 Å density cutoff.
    indices = [(x, y, z) for x in (2, 12, 22) for y in (7, 17, 27) for z in (3, 13, 23)]
    data = b"".join(
        atom(t, x / 2, y / 2, z / 2) for t, (x, y, z) in enumerate(indices[:26], 2)
    )
    grid = gnina_grid(data, data, center=[11.75] * 3)
    receptor_groups = (
        (2,),
        (3,),
        (4,),
        (5,),
        (17, 18, 19, 20),
        (6, 9),
        (7, 8),
        (10, 13),
        (11, 12),
        (14, 15),
        (16,),
        (24,),
        (23,),
        (21, 22, 25, 26, 27),
    )
    ligand_groups = (
        (2,),
        (3,),
        (4,),
        (5,),
        (19, 20),
        (18,),
        (17,),
        (6, 9),
        (7, 8),
        (10, 13),
        (11, 12),
        (14, 15),
        (16,),
        (21, 22, 23, 24, 25, 26, 27),
    )
    for c, group in enumerate(receptor_groups + ligand_groups):
        for t in group:
            assert grid[(c, *indices[t - 2])] == pytest.approx(1.0)


def test_density_tail_and_overlap():
    # Sulfur radius = 2 Å. Center a receptor atom on a grid point and
    # verify the Gaussian core, quadratic taper, cutoff and additive overlap.
    sulfur = atom(14, 2, 3, 4)
    grid = gnina_grid(sulfur * 2 + atom(2, -1e3), atom(5), center=[11.75] * 3)
    row = grid[9, 4, 6, 8:]
    expected = [2, 2 * np.exp(-0.5), 2 * np.exp(-2), 0.5 * np.exp(-2), 0, 0]
    np.testing.assert_allclose(row[[0, 2, 4, 5, 6, 7]], expected, atol=5e-7)
    assert not grid[0].any()
    # Ligand at (0,0,0) gets clipped at the box edge without wrapping.
    assert grid[17, 0, 0, 0] == 1
    assert grid[17, -1, 0, 0] == 0


def test_molgrid_parity(tmp_path):
    molgrid = pytest.importorskip("molgrid")
    rng = np.random.default_rng(8)
    rec = tmp_path / "r.gninatypes"
    lig = tmp_path / "l.gninatypes"
    for path in (rec, lig):
        path.write_bytes(b"".join(atom(t, *rng.uniform(-10, 10, 3)) for t in range(28)))
    manifest = tmp_path / "examples.types"
    manifest.write_text("1 r.gninatypes l.gninatypes\n")
    provider = molgrid.ExampleProvider(data_root=str(tmp_path))
    provider.populate(str(manifest))
    maker = molgrid.GridMaker(resolution=0.5, dimension=23.5)
    reference = molgrid.MGrid4f(28, 48, 48, 48)
    maker.forward(provider.next(), reference.cpu())
    np.testing.assert_allclose(
        gnina_grid(rec, lig), reference.tonumpy(), rtol=0, atol=5e-6
    )
