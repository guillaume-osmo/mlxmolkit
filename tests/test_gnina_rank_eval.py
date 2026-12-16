"""Offline paired comparison tests with synthetic five-pose systems."""

import json

import numpy as np
import pytest

from tools import gnina_rank_eval as rank
from tools.gnina_external import _affinity, _affinity_drift


def _write(root, name, data):
    (root / name).write_text(json.dumps(data))


def _rows(updated=False):
    first = [0.8, 0.6, 0.3, 0.2, 0.1]
    second = [0.6, 0.8, 0.3, 0.2, 0.1]
    return [
        {
            "system": system,
            "method": method,
            "strict": system == "a",
            "cluster": "one",
            "rmsd": [3, 1, 4, 5, 6],
            "scores": {
                "fast": first.copy(),
                "candidate": second if updated else first.copy(),
                "crossdock": first.copy(),
                "blend": first.copy(),
            },
        }
        for method in rank.METHODS
        for system in ("a", "b")
    ]


def _reports(root, rows):
    pytest.importorskip("sklearn")
    reports = rank.report(rows)
    _write(root, "scores.json", rows)
    _write(root, "report.json", reports)
    _write(root, "novel.json", {m: reports[m]["strict"] for m in rank.METHODS})


def test_pair_accuracy_weights_each_mixed_system_equally():
    first, second, third = _rows()[:3]
    first["scores"] = {"fast": [1] * 5, "candidate": [0, 1, 0, 0, 0]}
    second["rmsd"] = [1, 1, 3, 4, 5]
    second["scores"] = {"fast": [1, 1, 0, 0, 0], "candidate": [0, 0, 1, 1, 1]}
    third["rmsd"] = [4] * 5
    assert rank.pair_accuracy([third]) is None
    assert rank.pair_accuracy([first, second, third]) == pytest.approx(
        (2, 0.75, 0.5, -0.25, -0.25)
    )


def test_reordered_systems_and_frozen_reports(tmp_path):
    rerun = tmp_path / "new"
    rerun.mkdir()
    _reports(tmp_path, _rows())
    _reports(rerun, _rows(True)[::-1])
    table = rank.compare(tmp_path, rerun)
    assert table.count("0.00/0.00/100.00") == 6
    assert "1/0 | +100.00 [+100.00, +100.00]" in table
    novel = json.loads((rerun / "novel.json").read_text())
    novel["vina"]["systems_sha256"] = "bad"
    _write(rerun, "novel.json", novel)
    with pytest.raises(ValueError, match="systems_sha256"):
        rank.compare(tmp_path, rerun)
    _write(rerun, "report.json", {})
    with pytest.raises(ValueError, match="Stale"):
        rank.compare(tmp_path, rerun)


@pytest.mark.parametrize(
    "change", ["missing", "duplicate", "strict", "cluster", "rmsd", *rank.BASELINES]
)
def test_reject_drift_before_aggregation(tmp_path, change):
    rerun = tmp_path / "new"
    rerun.mkdir()
    _write(tmp_path, "scores.json", _rows())
    rows = _rows(True)
    if change == "missing":
        rows.pop()
    elif change == "duplicate":
        rows.append(rows[0])
    elif change in rank.BASELINES:
        rows[0]["scores"][change][0] += 1e-13
    else:
        rows[0][change] = {"strict": False, "cluster": "two", "rmsd": [3, 1, 4, 5, 7]}[
            change
        ]
    _write(rerun, "scores.json", rows)
    with pytest.raises(ValueError, match="systems|Duplicate|Changed"):
        rank.compare(tmp_path, rerun)


def test_affinity_drift_requires_opt_in():
    fast = np.arange(5, dtype=np.float32)
    assert _affinity(fast, fast.copy()) is None
    with pytest.raises(AssertionError):
        _affinity(fast, fast + 1e-6)
    row = {"affinity": _affinity(fast, fast * 2, measure_affinity_drift=True)}
    assert _affinity_drift([row]) == pytest.approx(
        {"mae": 2, "rmse": 6**0.5, "max_abs": 4, "pearson_r": 1}
    )
    with pytest.raises(ValueError, match="Missing affinity"):
        _affinity_drift([row, {}])
    row["affinity"]["candidate"] = [1] * 5
    assert _affinity_drift([row])["pearson_r"] is None
    row["affinity"]["candidate"][1] = np.nan
    with pytest.raises(ValueError, match="finite affinities"):
        _affinity_drift([row])


@pytest.mark.parametrize("measure", [False, True])
def test_private_checkpoint_slot(tmp_path, monkeypatch, measure):
    pytest.importorskip("sklearn")
    original, pilot, rerun = (tmp_path / key for key in ("original", "pilot", "rerun"))
    original.mkdir()
    pilot.mkdir()
    for name in ("fast", "crossdock", "candidate", "ranker"):
        (pilot / f"{name}.npz").write_text(name)
    for name in (
        "annotations.csv",
        "full_rec_index.bin",
        "meta.json",
        "seqmeta.json",
        "ccd.json",
    ):
        (original / name).touch()
    for key in rank.ARCHIVES:
        (original / f"{key}.tar.gz").touch()
    _reports(original, _rows())

    def fake_run(root, weights, selected, workers, *, measure_affinity_drift):
        assert root == weights == rerun
        assert (weights / "candidate.npz").read_text() == "ranker"
        assert (root / "ccd.json").samefile(original / "ccd.json")
        assert selected == {"a", "b"} and workers == 2
        assert measure_affinity_drift is measure
        rows = _rows(True)
        if measure:
            for row in rows:
                fast = np.arange(5)
                offset = 1 if row["method"] == "gnina" else 2
                row["affinity"] = _affinity(
                    fast, fast + offset, measure_affinity_drift=True
                )
        _write(root, "scores.json", rows)
        return rows

    def fake_audit(root, source):
        assert source == pilot
        data = json.loads((root / "report.json").read_text())
        _write(root, "novel.json", {m: data[m]["strict"] for m in rank.METHODS})

    monkeypatch.setattr(rank, "select_external", lambda *_: {"a", "b"})
    monkeypatch.setattr(rank, "run", fake_run)
    monkeypatch.setattr(rank, "audit", fake_audit)
    rank.score(
        original, rerun, pilot, pilot / "ranker.npz", 2, measure_affinity_drift=measure
    )
    table = rank.compare(original, rerun)
    assert "+100.00" in table
    if measure:
        assert table.count("affinity drift vs fast (10 poses)") == 2
        report = json.loads((rerun / "report.json").read_text())
        assert report["gnina"]["strict"]["affinity_drift"]["mae"] == 1
        assert report["vina"]["broad"]["affinity_drift"]["mae"] == 2
    else:
        assert "affinity drift" not in table
    with pytest.raises(FileExistsError):
        rank.score(original, original, pilot, pilot / "ranker.npz", 2)
    assert (pilot / "candidate.npz").read_text() == "candidate"
    assert json.loads((original / "scores.json").read_text()) == _rows()
