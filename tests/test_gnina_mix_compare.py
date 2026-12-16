"""Offline checks of paired comparisons on the same synthetic systems."""

import csv
import itertools
import json
import sys

import pytest

from tests import test_gnina_decoy_compare as decoy
from tools import gnina_mix_compare as mix

runs = decoy.runs


@pytest.mark.parametrize("changes", [[], [0], [1] * 4, [-3, 1, 1, 0], [-2, -1, 1, 2]])
def test_exact_cluster_sign_flips(changes):
    observed = abs(sum(changes))
    flips = itertools.product((-1, 1), repeat=len(changes))
    extreme = sum(
        abs(sum(x * y for x, y in zip(signs, changes, strict=True))) >= observed
        for signs in flips
    )
    assert mix.signflip(changes) == extreme / 2 ** len(changes)


def test_cancel_within_cluster():
    hit, miss = [0, 1], [1, 0]
    records = [
        {
            "cluster": cluster,
            "rmsd": [3, 2],
            "scores": {"fast": old, "candidate": new},
        }
        for cluster, old, new in [
            ("a", miss, hit),
            ("a", hit, miss),
            ("b", miss, hit),
            ("b", miss, hit),
            ("c", miss, hit),
        ]
    ]
    assert mix.cluster_test(records) == {"nonzero_clusters": 2, "top1_signflip_p": 0.5}


def test_csv_both_references(runs, tmp_path, monkeypatch):
    control = tmp_path / "control"
    control.mkdir()
    rows = json.loads((runs[0] / "scores.json").read_text())
    for row in rows:
        row["scores"]["candidate"] = [0.6, 0.2, 0.1, 0.1, 0.1]
        row["affinity"]["candidate"] = row["affinity"]["fast"]
    decoy._save(control, rows)
    path = tmp_path / "results.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compare",
            *map(str, runs),
            "--control",
            str(control),
            "--pilot",
            str(tmp_path / "pilot"),
            "--csv",
            str(path),
        ],
    )
    mix.main()
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert [r["cohort"] for r in rows] == ["strict", "broad", "novel"] * 2
    broad = rows[1]
    assert int(broad["systems_with_correct_pose"]) == sum(
        min(r["rmsd"]) <= 2.0 and r["method"] == broad["source"]
        for r in json.loads((runs[0] / "scores.json").read_text())
    )
    for name in ("fast", "previous", "fast_calibrated", "raw", "calibrated"):
        for metric in ("brier", "ece"):
            assert 0 <= float(broad[f"{name}_{metric}"]) <= 1
    assert float(broad["delta_top1"]) == pytest.approx(1 / 3)
    assert float(broad["vs_previous_delta_top1"]) == pytest.approx(-2 / 3)
    assert float(broad["vs_previous_top1_signflip_p"]) == 0.5
    assert int(broad["vs_previous_nonzero_clusters"]) == 2
    for reference in ("fast", "previous", "fast_calibrated", "raw"):
        prefix = "" if reference == "fast" else f"vs_{reference}_"
        for metric in (
            ("logloss", "top1") if reference in ("fast", "previous") else ("logloss",)
        ):
            difference = float(broad[f"calibrated_{metric}"]) - float(
                broad[f"{reference}_{metric}"]
            )
            key = f"{prefix}delta_{metric}"
            assert float(broad[key]) == pytest.approx(difference)
            assert (
                float(broad[f"{key}_ci95_low"])
                <= difference
                <= float(broad[f"{key}_ci95_high"])
            )
    assert float(rows[2]["vs_previous_delta_top1"]) == 0
    assert float(rows[2]["vs_previous_top1_signflip_p"]) == 1


@pytest.mark.parametrize("field", ["scores", "affinity"])
def test_mixed_export_mismatch_rejected(runs, field):
    root = runs[3]
    rows = json.loads((root / "scores.json").read_text())
    rows[0][field]["candidate"][0] = 0
    decoy._save(root, rows)
    with pytest.raises(ValueError, match="Calibration changed"):
        mix.matched_rows(*runs, control=runs[0])
