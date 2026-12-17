"""Check DecoyDB split isolation without labels or network access."""

import hashlib
import json

import numpy as np
import pytest

from tools import gnina_decoy_split as split


def record(i, *proteins, ccd=None, pdb=None):
    return {
        "pdb": pdb or f"{1000 + i}",
        "ccd": ccd or f"{i:03}",
        "uniprot": list(proteins or [f"P{i}"]),
    }


def test_transitive_overlap_and_unknown_protein():
    rows = [
        record(1, "A"),
        record(2, "A", "B"),
        record(3, "B"),
        record(4, "C", pdb="1003"),
    ]
    data = {r["ccd"]: r for r in rows}
    assert split.components(data) == [["001", "002", "003", "004"]]
    data["004"]["uniprot"] = []
    with pytest.raises(ValueError, match="UniProt"):
        split.components(data)


def test_determinism_and_prior_training_protection():
    rows = [record(i) for i in range(100)]
    rows[0] = record(0, "P1", "P2")
    prior = {f"P{i}" for i in range(2, 40)}
    assignment, audit = split.partition(rows, prior)
    assert split.partition(rows[::-1], prior) == (assignment, audit)
    assert len(assignment) == 100
    assert {assignment[f"{1000 + i}-{i:03}"] for i in range(40)} == {"train"}
    assert audit["unseen_component_pairs"] == 60
    for name in split.HOLDOUTS:
        assert audit["splits"][name]["pairs"] == 15
        assert audit["splits"][name]["prior_uniprot"] == 0


def test_heldout_ccds_take_priority():
    rows = [record(1), record(2), record(3, ccd="001"), record(4, ccd="002"), record(5)]
    assignment, audit = split.partition(rows, {"P3", "P4", "P5"})
    assert {assignment["1001-001"], assignment["1002-002"]} == set(split.HOLDOUTS)
    assert assignment["1005-005"] == "train"
    assert audit["excluded_shared_ccd"] == 2
    with pytest.raises(ValueError, match="Insufficient"):
        split.partition([record(1), record(2, ccd="001"), record(3)], {"P3"})
    with pytest.raises(ValueError, match="duplicate"):
        split.partition(rows + rows, set())


def test_prior_training_both_pdb_roles_and_manifest(tmp_path, monkeypatch):
    root = tmp_path / "new"
    root.mkdir()
    manifest = json.dumps(
        [
            split.Row(
                0, "", "", "K_HUMAN_1_20/1aaa_A_rec_2bbb_xyz", "K_HUMAN_1_20"
            )._asdict()
        ]
    ).encode()
    (tmp_path / "train.json").write_bytes(manifest)
    monkeypatch.setattr(split, "ELIGIBLE_SHA256", hashlib.sha256(manifest).hexdigest())
    np.savez(tmp_path / "train.npz", group=["L_HUMAN_1_20/3ccc_A_rec_4ddd_def"])
    ids = {"1AAA", "2BBB", "3CCC", "4DDD"}
    meta = {
        p: {
            "polymer_entities": [
                {
                    "rcsb_polymer_entity_container_identifiers": {
                        "uniprot_ids": [f"P{p}"]
                    }
                }
            ]
        }
        for p in ids
    }
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    (tmp_path / "ccd.json").write_text("{}")
    prior = split.prior_training(tmp_path, tmp_path, tmp_path, tmp_path)
    assert prior == (ids, {"XYZ", "DEF"}, {f"P{p}" for p in ids})
    rows = [record(i) for i in range(20)]
    raw = json.dumps(rows).encode()
    (root / "eligible.json").write_bytes(raw)
    (root / "eligible_audit.json").write_text(
        json.dumps(
            {
                "eligible_sha256": hashlib.sha256(raw).hexdigest(),
                "panel_sha256": split._PANEL_SHA256,
            }
        )
    )
    audit = split.build(tmp_path, tmp_path, tmp_path, tmp_path, root)
    assert (
        hashlib.sha256((root / "split.json").read_bytes()).hexdigest()
        == audit["split_sha256"]
    )
    (root / "eligible.json").write_text("[]")
    with pytest.raises(ValueError, match="eligibility"):
        split.build(tmp_path, tmp_path, tmp_path, tmp_path, root)
