"""Offline checks of comparisons with both ensemble members and controls."""

import csv
import json
import sys

import pytest

from tests import test_gnina_decoy_compare as decoy
from tools import gnina_ensemble_compare as ensemble
from tools.gnina_external import METHODS

runs = decoy.runs


@pytest.fixture
def panels(runs, tmp_path):
    original, previous, raw, calibrated = runs
    joint, control = tmp_path / "joint", tmp_path / "control"
    for folder in (joint, control):
        folder.mkdir()
        records = json.loads((original / "scores.json").read_text())
        for row in records:
            # Joint wins on the second and third systems. The ensemble wins
            # on the first. The previous model succeeds on all three.
            hit = folder == joint and not row["system"].startswith("1abc")
            first = [0.2, 0.7] if hit else [0.6, 0.2]
            row["scores"]["candidate"] = first + [0.1] * 3
            if folder == control:
                row["affinity"]["candidate"] = row["affinity"]["fast"]
        decoy._save(folder, records[::-1])
    return (original, previous, joint, raw, calibrated), control


def test_comparison_csv(panels, tmp_path, monkeypatch):
    roots, control = panels
    output = tmp_path / "ensemble.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compare",
            *map(str, roots),
            "--control",
            str(control),
            "--pilot",
            str(tmp_path / "pilot"),
            "--csv",
            str(output),
        ],
    )
    ensemble.main()
    with output.open() as stream:
        rows = list(csv.DictReader(stream))
    assert [(r["source"], r["cohort"]) for r in rows] == [
        (source, cohort)
        for source in METHODS
        for cohort in ("strict", "broad", "novel")
    ]
    for r in rows:
        assert r["systems_with_correct_pose"] == r["systems"]
        assert r["fast_hits"] == r["fast_calibrated_hits"] == "0"
        assert r["raw_hits"] == r["calibrated_hits"] == "1"
        assert r["previous_hits"] == r["systems"]
        assert int(r["joint_hits"]) == int(r["systems"]) - 1
        for name in ("fast", "previous", "joint", "fast_calibrated", "raw"):
            prefix = "" if name == "fast" else f"vs_{name}_"
            metrics = ["logloss"]
            if name in ("fast", "previous", "joint"):
                metrics.append("top1")
            for metric in metrics:
                change = float(r[f"calibrated_{metric}"]) - float(r[f"{name}_{metric}"])
                field = f"{prefix}delta_{metric}"
                value = float(r[field])
                assert value == pytest.approx(change)
                assert float(r[field + "_ci95_low"]) <= value
                assert float(r[field + "_ci95_high"]) >= value
    broad = rows[1]
    assert (broad["vs_joint_wins"], broad["vs_joint_losses"]) == ("1", "2")
    assert broad["vs_joint_nonzero_clusters"] == "3"
    assert float(broad["vs_joint_top1_signflip_p"]) == 1
    assert float(broad["vs_previous_top1_signflip_p"]) == 0.5
    assert broad["members_changed_pick"] == "1"
    assert broad["previous_correct_joint_wrong"] == "1"
    assert broad["joint_correct_previous_wrong"] == "0"
    assert broad["ensemble_wrong_both_correct"] == "2"
    assert broad["ensemble_correct_both_wrong"] == "0"


def test_reject_unmatched_joint_member(panels):
    roots, control = panels
    joint = roots[2]
    records = json.loads((joint / "scores.json").read_text())
    records[0]["cluster"] = "changed"
    decoy._save(joint, records)
    with pytest.raises(ValueError, match="Changed cluster"):
        ensemble.matched_rows(*roots, control=control)
