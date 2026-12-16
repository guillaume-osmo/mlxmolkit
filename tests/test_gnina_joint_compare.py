"""Offline comparisons of synthetic pose scores."""

import csv
import json
import sys

import pytest

from tools import gnina_joint_compare as joint
from tools.gnina_external import METHODS, report


@pytest.fixture
def runs(tmp_path):
    pytest.importorskip("sklearn")
    roots = []
    miss = [0.8, 0.3, 0.2, 0.1, 0.2]
    hit = [0.4, 0.7, 0.3, 0.1, 0.1]
    for name, hits in (
        ("original", 3),
        ("radial", 1),
        ("conv", 2),
        ("joint", 3),
        ("diverse", 1),
    ):
        root = tmp_path / name
        root.mkdir()
        roots.append(root)
        records = []
        for method in METHODS:
            for i in range(3):
                scores = {k: miss for k in ("fast", "crossdock", "blend")}
                index = 2 - i if name == "diverse" else i
                scores["candidate"] = hit if index < hits else miss
                row = {
                    "system": str(i),
                    "method": method,
                    "strict": i < 2,
                    "cluster": str(i),
                    "rmsd": [3, 1, 4, 5, 6],
                    "scores": scores,
                }
                if name in ("conv", "joint", "diverse"):
                    row["affinity"] = {"fast": [1] * 5, "candidate": [hits] * 5}
                records.append(row)
        novel = report([row for row in records if row["system"] == "0"])
        (root / "scores.json").write_text(json.dumps(records))
        (root / "report.json").write_text(json.dumps(report(records)))
        (root / "novel.json").write_text(
            json.dumps({method: novel[method]["strict"] for method in METHODS})
        )
    return roots


@pytest.mark.parametrize("diverse", [False, True])
def test_joint_csv(tmp_path, monkeypatch, runs, diverse):
    path = tmp_path / "results.csv"
    args = ["compare", *map(str, runs[:4]), "--csv", str(path)]
    if diverse:
        args.extend(["--diverse", str(runs[4])])
    monkeypatch.setattr(sys, "argv", args)
    joint.main()
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 6
    assert [r["systems"] for r in rows] == ["2", "3", "1"] * 2
    broad = rows[1]
    assert [broad[f"{k}_hits"] for k in ("fast", "radial", "conv", "joint")] == [
        "0",
        "1",
        "2",
        "3",
    ]
    if diverse:
        assert broad["diverse_hits"] == broad["changed_pick"] == broad["wins"] == "1"
        assert float(broad["delta_top1"]) == pytest.approx(1 / 3)
        reports = json.loads((runs[4] / "report.json").read_text())
        novel = json.loads((runs[4] / "novel.json").read_text())
        for row in rows:
            source, cohort = row["source"], row["cohort"]
            result = novel[source] if cohort == "novel" else reports[source][cohort]
            for metric in ("hits", "top1", "logloss", "pose_auc"):
                assert (
                    float(row[f"diverse_{metric}"])
                    == result["metrics"]["candidate"][metric]
                )
            assert [float(row["ci95_low"]), float(row["ci95_high"])] == result[
                "delta_top1"
            ]["ci95"]
            assert float(row["affinity_mae"]) == 0
    else:
        assert not any(key.startswith("diverse_") for key in broad)
        assert float(broad["affinity_mae"]) == 2
        assert broad["wins"] == "3" and broad["losses"] == "0"
        assert float(broad["delta_top1"]) == float(broad["ci95_low"]) == 1
    assert len(broad["systems_sha256"]) == 64


@pytest.mark.parametrize("run", [1, 2, 3, 4])
def test_reject_changed_baseline(runs, run):
    path = runs[run] / "scores.json"
    data = json.loads(path.read_text())
    data[0]["scores"]["fast"][0] -= 0.01
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Changed fast"):
        joint.matched_rows(*runs)
