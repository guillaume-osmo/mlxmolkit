"""Small offline checks for joint training counts and split preservation."""

import json

import numpy as np
import pytest

from tools import gnina_mix_coverage as coverage
from tools.gnina_mix_split import manifest


def record(i):
    return {
        "pdb": f"{i}ABC",
        "ccd": f"L0{i}",
        "uniprot": [f"U{i}"],
        "pfam": [f"P{i}"],
        "scaffold": "C1CC1",
    }


def test_pool_counts_all_pairs_and_nonempty_scaffolds():
    rows = {"a": record(1), "b": record(2) | {"scaffold": ""}}
    a = coverage.pool(rows, list("aaaaa"), [1, 0, 1, 0, 0])
    b = coverage.pool(rows, list("bb"), [0, 1])
    stats = a.merge(b).summary()
    assert (stats["groups"], stats["poses"], stats["positive"]) == (2, 7, 3)
    assert stats["pairs"] == 2 * 3 + 1
    assert stats["pfam"] == 2 and stats["scaffolds"] == 1
    with pytest.raises(ValueError, match="Repeated"):
        a.merge(a)
    with pytest.raises(ValueError, match="single-class"):
        coverage.pool(rows, list("aab"), [1, 0, 1])
    with pytest.raises(ValueError, match="labels"):
        coverage.pool(rows, list("aa"), [1, 2])


def packed(folder, names, roles, count=2):
    np.savez(
        folder / "train.npz",
        group_name=names,
        role=roles,
        pose=[f"pose{i}" for i in range(len(names))],
        label=np.arange(len(names)) % 2,
    )
    stats = {
        "packed_poses": count,
        "packed_positive": 1,
        "packed_groups": 1,
        "complexes": 1,
    }
    report = {"counts": {"train": stats}, "rejected": {}}
    (folder / "packing.json").write_text(json.dumps(report))


def test_decoy_excludes_development_and_verifies_counts(tmp_path):
    names = ["a", "a", "b", "c"]
    roles = ["train", "train", "valid", "calibration"]
    split = dict(zip(names, roles, strict=True))
    args = (tmp_path, tmp_path / "train.npz", {"a": record(1)}, split)
    packed(tmp_path, names, roles)
    data, _, _ = coverage.decoy(*args)
    assert set(data.records) == {"a"}
    assert data.summary()["poses"] == 2
    packed(tmp_path, names, roles, count=4)
    with pytest.raises(ValueError, match="Packed counts"):
        coverage.decoy(*args)
    packed(tmp_path, names, ["train"] * 4)
    with pytest.raises(ValueError, match="inconsistent DecoyDB split"):
        coverage.decoy(*args)


def test_complete_disjoint_shards_and_development_veto(tmp_path):
    rows = [record(1), record(2)]
    ccd = {r["ccd"]: {"SMILES": "C1CC1"} for r in rows}
    manifest(tmp_path, rows, ccd)
    veto = {"pdb": set(), "ccd": set(), "uniprot": set()}

    def shard(i):
        folder = tmp_path / "shards" / f"{i:03d}"
        row = rows[i]
        audit = manifest(folder, [row], ccd)
        (folder / ".ready").write_text(audit["split_sha256"])
        packed(folder, [row["pdb"] + "-" + row["ccd"]] * 2, ["train"] * 2)
        return folder

    shard(0)
    with pytest.raises(ValueError, match="Missing DecoyDB"):
        coverage.expansion(tmp_path, veto)
    second = shard(1)
    data, report = coverage.expansion(tmp_path, veto)
    assert report["shards"] == [1, 1] and data.summary()["positive"] == 2
    for field, held in [("pdb", "1ABC"), ("ccd", "L02"), ("uniprot", "U2")]:
        with pytest.raises(ValueError, match="reserved"):
            coverage.expansion(tmp_path, veto | {field: {held}})
    (second / "split.json").write_text("{}")
    with pytest.raises(ValueError, match="Changed prior manifest"):
        coverage.expansion(tmp_path, veto)
