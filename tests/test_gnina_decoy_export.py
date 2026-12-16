"""Check a synthetic DecoyDB model before and after the calibration fold."""

import hashlib
import json

import numpy as np
import pytest

from tools.gnina_decoy_test import verify_export
from tools.gnina_probability import calibrated_model, fit_platt
from tools.gnina_radial import radial_pool


def record(root):
    hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob("*.npz")
    }
    with np.load(root / "calibration.npz") as f:
        a, b = fit_platt(f["logits"], f["labels"])
    trials = [
        {
            "recipe": name,
            "epoch": 1,
            "hits": 1,
            "vina_hits": 1,
            "fast_hits": 0,
            "top1": 0.5,
            "list_loss": loss,
        }
        for name, loss in [("hard", 0.1), ("mixed", 0.3)]
    ]
    report = {
        "valid_groups": 1,
        "epochs": 1,
        "trials": trials,
        "selected": trials[0],
        "sha256": hashes,
        "calibration": {"groups": 1, "scale": a, "intercept": b},
    }
    (root / "selection.json").write_text(json.dumps(report))


def test_export(tmp_path):
    pool = radial_pool()[1:]
    base = {
        "unit5_conv.weight": np.zeros((1, 1), "f"),
        "unit5_conv.bias": np.zeros(1, "f"),
        "pose_output.weight": np.zeros((2, 216), "f"),
        "pose_output.bias": np.zeros(2, "f"),
        "affinity_output.bias": np.zeros(1, "f"),
    }
    for name in ("initial", "fast"):
        np.savez(tmp_path / (name + ".npz"), **base)
    np.savez(tmp_path / "initial_head.npz", pool=pool)
    w = np.ones((3, 1), "f")
    np.savez(tmp_path / "joint_head.npz", pool=pool, weight=w, bias=np.float32(1))
    base["unit5_conv.weight"] += 1
    base["unit5_conv.bias"] += 1
    base["pose_output.weight"][1] = (w.T @ pool).ravel()
    base["pose_output.bias"][1] = 1
    np.savez(tmp_path / "raw.npz", **base)
    y = np.array([1, 0, 0, 0, 0])
    ids = np.tile(np.arange(5), 2)
    np.savez(tmp_path / "train.npz", role=["calibration"] * 5, label=y, group=[1] * 5)
    z = np.tile([2.0, 1, 0, -1, -2], 2)
    np.savez(tmp_path / "calibration.npz", logits=z, labels=y[ids], indices=ids)
    final = calibrated_model(base, *fit_platt(z, y[ids]))
    np.savez(tmp_path / "tuned.npz", **final)
    record(tmp_path)
    verify_export(tmp_path, tmp_path)
    final["affinity_output.bias"] += 1
    np.savez(tmp_path / "tuned.npz", **final)
    with pytest.raises(ValueError, match="Digest"):
        verify_export(tmp_path, tmp_path)
    record(tmp_path)
    with pytest.raises(ValueError, match="fold"):
        verify_export(tmp_path, tmp_path)
    np.savez(
        tmp_path / "train.npz", role=["calibration"] * 5, label=1 - y, group=[1] * 5
    )
    record(tmp_path)
    with pytest.raises(ValueError, match="label"):
        verify_export(tmp_path, tmp_path)
