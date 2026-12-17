"""Verify matched panels, equal-source validation and both folds without scoring."""

import hashlib
import json
import sys

import numpy as np
import pytest

from tools import gnina_mix_test as mix
from tools.gnina_probability import calibrated_model, fit_platt
from tools.gnina_radial import radial_pool


def trial(name, top1, loss):
    cross = {"hits": 5, "top1": top1, "list_loss": loss}
    decoy = {"hits": 1, "vina_hits": 1, "fast_hits": 0, "top1": 0.5, "list_loss": 0.8}
    return {
        "recipe": name,
        "epoch": 1,
        "cross": cross,
        "decoy": decoy,
        "top1": (top1 + 0.5) / 2,
        "list_loss": (loss + 0.8) / 2,
    }


def record(root, report):
    report["sha256"] = {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*.npz")
    }
    (root / "selection.json").write_text(json.dumps(report))


@pytest.fixture
def export(tmp_path):
    for name in ("cross", "decoy", "extra/shards/000", "extra/shards/001"):
        directory = tmp_path / name
        directory.mkdir(parents=True)
        np.savez(directory / "train.npz", data=[1])
    np.savez(tmp_path / "cross/valid.npz", data=[2])
    base = {
        "unit5_conv.weight": np.zeros((1, 1), "f"),
        "unit5_conv.bias": np.zeros(1, "f"),
        "pose_output.weight": np.ones((2, 216), "f"),
        "pose_output.bias": np.ones(2, "f"),
        "affinity_output.bias": np.zeros(1, "f"),
    }
    np.savez(tmp_path / "fast.npz", **base)
    base["pose_output.bias"][1] += 1
    np.savez(tmp_path / "start.npz", **base)
    pool = radial_pool()[1:]
    np.savez(tmp_path / "start_head.npz", pool=pool)
    w = np.ones((3, 1), "f")
    np.savez(tmp_path / "joint_head.npz", pool=pool, weight=w, bias=np.float32(1))
    base["unit5_conv.weight"] += 1
    base["unit5_conv.bias"] += 1
    base["pose_output.weight"][1] += (w.T @ pool).ravel()
    base["pose_output.bias"][1] += 1
    np.savez(tmp_path / "raw.npz", **base)
    y = np.tile([1, 0, 0, 0, 0], 2)
    ids = np.tile(np.arange(5), 2)
    np.savez(
        tmp_path / "decoy/train.npz",
        role=["calibration"] * 5 + ["valid"] * 5,
        label=y,
        group=[1] * 5 + [2] * 5,
    )
    z = np.tile([2.0, 1, 0, -1, -2], 2)
    np.savez(tmp_path / "reference.npz", logits=z + 1, labels=y, indices=ids)
    np.savez(tmp_path / "calibration.npz", logits=z, labels=y, indices=ids)
    a, b = fit_platt(z, y)
    np.savez(tmp_path / "tuned.npz", **calibrated_model(base, a, b))
    # Rounded Top-1 ties, so the smaller list loss must prevail.
    trials = [trial("balanced", 0.65 + 1e-15, 1.2), trial("decoy_focus", 0.65, 1)]
    report = {
        "trials": trials,
        "epochs": 1,
        "selected": trials[1],
        "calibration": {"groups": 1, "scale": a, "intercept": b},
    }
    record(tmp_path, report)
    return report


def test_verify_only(tmp_path, export, monkeypatch):
    monkeypatch.setattr(
        sys, "argv", ["mix", str(tmp_path), str(tmp_path), "--verify-only"]
    )
    monkeypatch.setattr(mix, "evaluate_tuned", lambda *_: pytest.fail("scoring"))
    mix.main()
    assert not (tmp_path / "pilot_test.json").exists()


@pytest.mark.parametrize("key", ["top1", "list_loss"])
def test_bad_source_mean(export, key):
    export["trials"][0][key] += 0.01
    with pytest.raises(ValueError, match="source mean"):
        mix.verify_selection(export, 1)


def test_bad_selection(export):
    export["selected"] = export["trials"][0]
    with pytest.raises(ValueError, match="selection"):
        mix.verify_selection(export, 1)
    export["trials"][0]["decoy"]["fast_hits"] = 1
    with pytest.raises(ValueError, match="DecoyDB validation"):
        mix.verify_selection(export, 1)
    export["epochs"] = 2
    with pytest.raises(ValueError, match="Incomplete"):
        mix.verify_selection(export, 1)


def test_manifest_and_shards(tmp_path, export):
    shard = tmp_path / "extra/shards/000/train.npz"
    shard.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Digest mismatch"):
        mix.verify_export(tmp_path, tmp_path)
    del export["sha256"]["extra/shards/000/train.npz"]
    with pytest.raises(ValueError, match="manifest"):
        mix.verify_inputs(tmp_path, tmp_path, export["sha256"])
    shard.unlink()
    with pytest.raises(ValueError, match="Missing DecoyDB"):
        mix.verify_inputs(tmp_path, tmp_path, export["sha256"])


@pytest.mark.parametrize(
    "name, field, error",
    [
        ("reference", "indices", "reference mismatch"),
        ("raw", "pose_output.bias", "radial edit"),
        ("raw", "affinity_output.bias", "Incorrect update"),
        ("tuned", "pose_output.weight", "fold mismatch"),
    ],
)
def test_redigested_change(tmp_path, export, name, field, error):
    path = tmp_path / f"{name}.npz"
    with np.load(path) as f:
        arrays = dict(f)
    if field == "indices":
        # Both poses are negative, so label or group checks alone cannot detect this.
        arrays[field][[1, 2]] = [2, 1]
    else:
        arrays[field][-1] += 1
    np.savez(path, **arrays)
    record(tmp_path, export)
    with pytest.raises(ValueError, match=error):
        mix.verify_export(tmp_path, tmp_path)
