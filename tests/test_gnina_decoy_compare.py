"""Synthetic, offline panel checks for the raw and calibrated pose scorers."""

import csv
import json
import sys

import numpy as np
import pytest

from tools import gnina_decoy_compare as comparison
from tools import gnina_novelty
from tools.gnina_external import METHODS, report


def _save(root, records):
    novel = report([r for r in records if r["system"].startswith("1abc")])
    (root / "scores.json").write_text(json.dumps(records))
    (root / "report.json").write_text(json.dumps(report(records)))
    (root / "novel.json").write_text(
        json.dumps({m: novel[m]["strict"] for m in METHODS})
    )


@pytest.fixture
def runs(tmp_path, monkeypatch):
    pytest.importorskip("sklearn")
    roots = []
    systems = [f"{i}abc__1__1.A__1.L" for i in (1, 2, 3)]
    miss, hit = [1, 0, 0, 0, 0], [0, 1, 0, 0, 0]
    for name in ("original", "diverse", "raw", "calibrated"):
        root = tmp_path / name
        root.mkdir()
        roots.append(root)
        records = []
        for method in METHODS:
            for i, system in enumerate(systems):
                scores = {key: miss for key in ("fast", "crossdock", "blend")}
                scores["candidate"] = hit if name == "diverse" or i == 0 else miss
                if name == "calibrated":
                    scores["candidate"] = [0.1 + 0.7 * p for p in scores["candidate"]]
                records.append(
                    {
                        "method": method,
                        "system": system,
                        "strict": i < 2,
                        "cluster": str(i),
                        "scores": scores,
                        "rmsd": [3, 2, 4, 5, 6],
                        "affinity": {"fast": [1] * 5, "candidate": [i] * 5},
                    }
                )
        if name == "calibrated":
            records.reverse()
        _save(root, records)
    pilot = tmp_path / "pilot"
    pilot.mkdir()
    for split in ("train", "valid", "test"):
        np.savez(pilot / f"{split}.npz", group=["p/4abc_A_rec_4abc_LIG"])
    meta = {}
    for key in ("1ABC", "2ABC", "4ABC"):
        entity = {
            "rcsb_polymer_entity_container_identifiers": {"asym_ids": ["A"]},
            "rcsb_polymer_entity_group_membership": [
                {"aggregation_method": "sequence_identity", "group_id": key + "_30"}
            ],
        }
        meta[key] = {"polymer_entities": [entity]}
    (roots[0] / "ccd.json").write_text(json.dumps({"LIG": {"SMILES": "old"}}))
    (roots[0] / "seqmeta.json").write_text(json.dumps(meta))
    annotations = [
        {"system_id": key, "ligand_smiles": "new" if i == 0 else "old"}
        for i, key in enumerate(systems)
    ]
    monkeypatch.setattr(gnina_novelty, "_annotations", lambda root: annotations)
    monkeypatch.setattr(gnina_novelty, "scaffold", lambda smiles: smiles)
    monkeypatch.setattr(gnina_novelty, "_fetch", lambda *args: pytest.fail("fetch"))
    return roots


def test_fast_calibration_control(runs, tmp_path):
    control = tmp_path / "control"
    control.mkdir()
    records = json.loads((runs[0] / "scores.json").read_text())
    for row in records:
        row["scores"]["candidate"] = [0.6, 0.2, 0.1, 0.1, 0.1]
        row["affinity"]["candidate"] = row["affinity"]["fast"]
    _save(control, records)
    rows = comparison.matched_rows(*runs, control=control)
    assert all(r["fast_calibrated_hits"] == r["fast_hits"] for r in rows)
    records[0]["scores"]["candidate"].reverse()
    _save(control, records)
    with pytest.raises(ValueError, match="Control calibration"):
        comparison.matched_rows(*runs, control=control)


def test_csv_and_exact_endpoint_probabilities(runs, tmp_path, monkeypatch):
    path = tmp_path / "metrics.csv"
    monkeypatch.setattr(sys, "argv", ["compare", *map(str, runs), "--csv", str(path)])
    comparison.main()
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert [r["systems"] for r in rows] == ["2", "3", "1"] * 2
    novel = rows[2]
    assert novel["cohort"] == "novel"
    assert float(novel["positive_rate"]) == 0.2
    assert float(novel["fast_ece"]) == 0.4
    assert float(novel["raw_ece"]) == 0.0
    assert float(novel["calibrated_ece"]) == pytest.approx(0.12)
    assert float(novel["calibrated_brier"]) == pytest.approx(0.016)
    assert float(novel["calibrated_mean_probability"]) == pytest.approx(0.24)
    assert float(novel["calibrated_pose_auc"]) == 1
    broad = rows[1]
    assert [broad[f"{k}_hits"] for k in ("fast", "diverse", "raw", "calibrated")] == [
        "0",
        "3",
        "1",
        "1",
    ]
    result = json.loads((runs[3] / "report.json").read_text())["gnina"]["broad"]
    for key in ("delta_top1", "delta_logloss"):
        assert float(broad[key]) == result[key]["mean"]
        assert [
            float(broad[f"{key}_ci95_{side}"]) for side in ("low", "high")
        ] == result[key]["ci95"]


@pytest.mark.parametrize("change", ["first choice", "affinity", "fast"])
def test_reject_changed_scores(runs, change):
    root = runs[3]
    records = json.loads((root / "scores.json").read_text())
    if change == "first choice":
        records[0]["scores"]["candidate"] = [0, 1, 0, 0, 0]
    elif change == "affinity":
        records[0]["affinity"]["candidate"][0] += 0.01
    else:
        records[0]["scores"]["fast"][0] -= 0.1
    _save(root, records)
    with pytest.raises(ValueError, match=change):
        comparison.matched_rows(*runs)


def test_reject_stale_novel_subset(runs):
    path = runs[1] / "novel.json"
    data = json.loads(path.read_text())
    data["gnina"]["metrics"]["candidate"]["logloss"] += 1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Stale novel"):
        comparison.matched_rows(*runs)
