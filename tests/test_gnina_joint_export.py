"""Verify the folded joint scorer without loading any test data or MLX."""

import hashlib
import json
import sys

import numpy as np
import pytest

from tools.gnina_joint_test import main, verify_export
from tools.gnina_radial import radial_pool


def record(root, choice=1):
    trials = [
        {"epoch": 1, "top1": 0.75, "list_loss": 0.4},
        {"epoch": 2, "top1": 0.75 - 1e-15, "list_loss": 0.3},
        {"epoch": 3, "top1": 0.70, "list_loss": 0.2},
    ]
    hashes = {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in root.glob("*.npz")
    }
    meta = {"trials": trials, "selected": trials[choice], "sha256": hashes}
    (root / "selection.json").write_text(json.dumps(meta))


@pytest.fixture
def run(tmp_path):
    pilot, root = tmp_path / "pilot", tmp_path / "joint"
    pilot.mkdir()
    root.mkdir()
    for split in ("train", "valid"):
        (root / f"{split}.npz").write_bytes(split.encode())
    fast = {
        "unit5_conv.weight": np.zeros((3, 3), "f"),
        "unit5_conv.bias": np.zeros(3, "f"),
        "affinity_output.weight": np.ones((1, 27648), "f"),
        "pose_output.weight": np.full((2, 27648), 0.01, "f"),
        "pose_output.bias": np.array([0.1, -0.1], "f"),
    }
    np.savez(root / "fast.npz", **fast)
    source = (root / "fast.npz").read_bytes()
    (pilot / "fast.npz").write_bytes(source)
    pool = radial_pool()
    np.savez(
        root / "rank_head.npz",
        fast_sha256=hashlib.sha256(source).hexdigest(),
        weight=np.r_[np.zeros(128, "f"), np.ones(384, "f")],
        bias=np.float32(0.2),
        pool=pool,
    )
    for key in ("unit5_conv.weight", "unit5_conv.bias"):
        fast[key] += 1
    np.savez(root / "conv.npz", **fast)
    for key in ("unit5_conv.weight", "unit5_conv.bias"):
        fast[key] += 1
    w = np.arange(384, dtype="f").reshape(3, 128) / np.float32(400)
    b = np.float32(0.4)
    np.savez(root / "joint_head.npz", weight=w, bias=b, pool=pool[1:])
    for coeff, mask in zip(w, pool[1:], strict=True):
        fast["pose_output.weight"][1] += np.outer(coeff, mask).ravel()
    fast["pose_output.bias"][1] += b
    np.savez(root / "tuned.npz", **fast)
    record(root)
    return pilot, root


def test_verify_only(run, monkeypatch):
    pilot, root = run
    monkeypatch.setattr(sys, "argv", ["verify", str(pilot), str(root), "--verify-only"])
    main()
    assert not (root / "pilot_test.json").exists()


def test_sampling_digest(run):
    pilot, root = run
    (root / "sampling.npz").write_bytes(b"sample")
    record(root)
    verify_export(pilot, root)
    (root / "sampling.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="sampling"):
        verify_export(pilot, root)


def test_complete_data_comparison(run):
    pilot, root = run
    (root / "sampling.npz").write_bytes(b"sample")
    record(root)
    path = root / "selection.json"
    report = json.loads(path.read_text())
    report.update(training={}, epochs=1)
    for trial, name in zip(
        report["trials"], ("full", "docked", "balanced"), strict=True
    ):
        trial.update(recipe=name, epoch=1)
    report["selected"] = report["trials"][1]
    path.write_text(json.dumps(report))
    verify_export(pilot, root)
    report["trials"].pop()
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Incomplete"):
        verify_export(pilot, root)


def test_selection_and_digests(run):
    pilot, root = run
    record(root, 0)
    with pytest.raises(ValueError, match="selection"):
        verify_export(pilot, root)
    record(root)
    (root / "valid.npz").write_bytes(b"other")
    with pytest.raises(ValueError, match="digest"):
        verify_export(pilot, root)
    record(root)
    (pilot / "fast.npz").write_bytes(b"other")
    with pytest.raises(ValueError, match="Pilot fast"):
        verify_export(pilot, root)


@pytest.mark.parametrize(
    ("file", "key", "index", "change", "message"),
    [
        ("conv", "pose_output.bias", 1, 1, "initialization"),
        ("tuned", "unit5_conv.weight", slice(None), -1, "joint update"),
        ("tuned", "unit5_conv.bias", slice(None), -2, "joint update"),
        ("tuned", "affinity_output.weight", (0, 5), 1, "Frozen"),
        ("tuned", "pose_output.bias", 0, 1, "Negative"),
        ("tuned", "pose_output.weight", (0, 0), 1, "Negative"),
        ("tuned", "pose_output.weight", (1, 0), 0.001, "radial fold"),
        ("tuned", "pose_output.bias", 1, 0.001, "radial fold"),
        ("rank_head", "weight", 0, 1, "initial rank"),
        ("joint_head", "pool", (2, 0), 1, "radial shells"),
        ("joint_head", "weight", (0, 40), np.nan, "Invalid joint"),
    ],
)
def test_verified_files_still_require_semantic_checks(
    run, file, key, index, change, message
):
    pilot, root = run
    path = root / f"{file}.npz"
    with np.load(path) as data:
        tensors = dict(data)
    tensors[key][index] += change
    np.savez(path, **tensors)
    record(root)
    with pytest.raises(ValueError, match=message):
        verify_export(pilot, root)
