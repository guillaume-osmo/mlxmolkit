"""Offline comparisons of four sets of synthetic pose scores."""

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
    for name, hits in (("original", 3), ("radial", 1), ("conv", 2), ("joint", 3)):
        root = tmp_path / name
        root.mkdir()
        roots.append(root)
        records = []
        for method in METHODS:
            for i in range(3):
                scores = {k: miss for k in ("fast", "crossdock", "blend")}
                scores["candidate"] = hit if i < hits else miss
                row = {
                    "system": str(i),
                    "method": method,
                    "strict": i < 2,
                    "cluster": str(i),
                    "rmsd": [3, 1, 4, 5, 6],
                    "scores": scores,
                }
                if name in ("conv", "joint"):
                    row["affinity"] = {"fast": [1] * 5, "candidate": [hits] * 5}
                records.append(row)
        novel = report([row for row in records if row["system"] == "0"])
        (root / "scores.json").write_text(json.dumps(records))
        (root / "report.json").write_text(json.dumps(report(records)))
        (root / "novel.json").write_text(
            json.dumps({method: novel[method]["strict"] for method in METHODS})
        )
    return roots


def test_joint_csv(tmp_path, monkeypatch, runs):
    path = tmp_path / "results.csv"
    monkeypatch.setattr(sys, "argv", ["compare", *map(str, runs), "--csv", str(path)])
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
    assert float(broad["affinity_mae"]) == 2
    assert broad["wins"] == "3" and broad["losses"] == "0"
    assert float(broad["delta_top1"]) == float(broad["ci95_low"]) == 1
    assert len(broad["systems_sha256"]) == 64


@pytest.mark.parametrize("run", [1, 2, 3])
def test_reject_changed_baseline(runs, run):
    path = runs[run] / "scores.json"
    data = json.loads(path.read_text())
    data[0]["scores"]["fast"][0] -= 0.01
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Changed fast"):
        joint.matched_rows(*runs)
