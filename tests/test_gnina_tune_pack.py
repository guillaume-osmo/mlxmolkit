"""Offline checks for packed GPU training inputs using synthetic coordinates."""

import json
import struct

import numpy as np
import pytest

from mlxmolkit.gnina_grid import _ATOM
from tools import pack_gnina_tune as packing
from tools.gnina_split import Row


def _cache(path, records):
    data = bytearray()
    index = bytearray()
    for key, atoms in records.items():
        index += bytes([len(key)]) + key.encode() + struct.pack("<Q", 12 + len(data))
        data += struct.pack("<I", len(atoms)) + np.array(atoms, dtype=_ATOM).tobytes()
    path.write_bytes(struct.pack("<iQ", -1, 12 + len(data)) + data + index)
    return packing.MolCache(path, [(0, path.stat().st_size)])


@pytest.fixture
def inputs(tmp_path):
    rows = [
        Row(1, "rb", "l1", "gb", "p1"),
        Row(0, "rb", "l2", "gb", "p1"),
        Row(0, "ra", "l3", "ga", "p2"),
    ]
    rec = _cache(
        tmp_path / "rec.molcache2",
        {
            "ra": [((7, 8, 9), 2)],
            "rb": [((0, 0, 0), 0), ((1, 1, 1), 17), ((2, 2, 2), 20)],
        },
    )
    lig = _cache(
        tmp_path / "lig.molcache2",
        {
            "l1": [((100, 0, 0), 1), ((2, 4, 6), 2), ((4, 4, 6), 27)],
            "l2": [((9, 9, 9), 12)],
            "l3": [((1, 1, 1), 24)],
        },
    )
    return rows, rec, lig


def test_train_layout(inputs, tmp_path):
    rows, _, _ = inputs
    (tmp_path / "train.json").write_text(json.dumps([r._asdict() for r in rows]))
    packing.build(tmp_path, tmp_path / "pilot", "train")
    with np.load(tmp_path / "train.npz", allow_pickle=False) as f:
        data = dict(f)
    assert "fast_logit" not in data and "fast_affinity" not in data
    for name in ("group", "pocket", "rec_id", "rec_offsets", "lig_offsets", "label"):
        assert data[name].dtype == np.int64
    for name in ("recs", "ligs", "center"):
        assert data[name].dtype == np.float32
    np.testing.assert_array_equal(data["rec_offsets"], [0, 2, 3])
    np.testing.assert_array_equal(data["lig_offsets"], [0, 2, 3, 4])
    for name in ("group", "pocket", "rec_id"):
        np.testing.assert_array_equal(data[name], [0, 0, 1])
    np.testing.assert_array_equal(data["group_name"], ["gb", "gb", "ga"])
    np.testing.assert_array_equal(data["pocket_name"], ["p1", "p1", "p2"])
    np.testing.assert_array_equal(data["pose"], ["l1", "l2", "l3"])
    np.testing.assert_array_equal(data["label"], [1, 0, 0])
    # The common receptor channel for F and I still uses distinct XS radii.
    np.testing.assert_allclose(data["recs"][:, 3:], [[4, 1.5], [4, 2.2], [0, 1.9]])
    np.testing.assert_array_equal(data["ligs"][:, 3], [14, 27, 24, 27])
    np.testing.assert_array_equal(data["center"], [[3, 4, 6], [9, 9, 9], [1, 1, 1]])


def test_validation_alignment(inputs, tmp_path, monkeypatch):
    rows, rec, lig = inputs
    pilot = tmp_path / "pilot"
    pilot.mkdir()

    def sample(root, n):
        assert root == pilot and n == 12
        return {"valid": rows}, rec, lig

    monkeypatch.setattr(packing, "sample", sample)
    np.savez(
        pilot / "valid.npz",
        group=["gb", "gb", "ga"],
        pose=["l1", "l2", "l3"],
        label=[1, 0, 0],
        pocket=["p1", "p1", "p2"],
        fast=[[-2, -1], [-1, -3], [-5, -1]],
        fast_affinity=[1, 2, 3],
    )
    packing.build(tmp_path, pilot, "valid")
    with np.load(tmp_path / "valid.npz") as data:
        np.testing.assert_array_equal(data["fast_logit"], [1, -2, 4])
        np.testing.assert_array_equal(data["fast_affinity"], [1, 2, 3])
        assert data["fast_logit"].dtype == data["fast_affinity"].dtype == np.float32
    rows.reverse()
    with pytest.raises(ValueError, match="mismatch"):
        packing.build(tmp_path, pilot, "valid")
    with pytest.raises(ValueError, match="separate"):
        packing.build(pilot, pilot, "valid")


def test_invalid_pose(inputs, tmp_path):
    rows, rec, lig = inputs
    with pytest.raises(ValueError, match="unique"):
        packing.pack(rows * 2, rec, lig)
    with pytest.raises(ValueError, match="binary"):
        packing.pack([rows[0]._replace(label=2)], rec, lig)
    hydrogen = _cache(tmp_path / "hydrogen", {"l1": [((1, 2, 3), 1)]})
    with pytest.raises(ValueError, match="No mapped"):
        packing.pack(rows[:1], rec, hydrogen)
