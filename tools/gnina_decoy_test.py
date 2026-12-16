"""Verify the DecoyDB export and evaluate it on the unchanged pilot test."""

import argparse
import json
from pathlib import Path

import numpy as np

from tools.gnina_joint_test import _load, _sha256
from tools.gnina_probability import calibrated_model, fit_platt
from tools.gnina_radial import radial_pool
from tools.gnina_tune_test import evaluate_tuned


def verify_export(pilot, root):
    report = json.loads((root / "selection.json").read_text())
    trials = report["trials"]
    expected = {
        (name, e) for name in ("hard", "mixed") for e in range(1, report["epochs"] + 1)
    }
    if (
        len(trials) != len(expected)
        or {(r["recipe"], r["epoch"]) for r in trials} != expected
        or any(
            not np.isfinite(t["list_loss"])
            or t["hits"] != t["vina_hits"] + t["fast_hits"]
            or t["hits"] / (2 * report["valid_groups"]) != t["top1"]
            for t in trials
        )
        or min(trials, key=lambda t: (-t["hits"], t["list_loss"])) != report["selected"]
    ):
        raise ValueError("Incorrect selection")
    for stem in (
        "train",
        "fast",
        "initial",
        "initial_head",
        "joint_head",
        "raw",
        "calibration",
        "tuned",
    ):
        name = stem + ".npz"
        if _sha256(root / name) != report["sha256"][name]:
            raise ValueError(f"Digest mismatch for {name}")
    if _sha256(pilot / "fast.npz") != report["sha256"]["fast.npz"]:
        raise ValueError("Incorrect fast checkpoint")
    verify_folds(root, report, root / "initial.npz", root / "train.npz")


def verify_folds(root, report, initial, training, *, reference=None):
    """Verify the radial residual and Platt transform against their inputs."""
    start, head, raw, cal, final = [
        _load(p)
        for p in (
            initial,
            root / "joint_head.npz",
            root / "raw.npz",
            root / "calibration.npz",
            root / "tuned.npz",
        )
    ]
    if not start.keys() == raw.keys() == final.keys() or not np.array_equal(
        head["pool"], radial_pool()[1:]
    ):
        raise ValueError("Unexpected parameter layout")
    delta = {
        "pose_output.weight": (head["weight"].T @ head["pool"]).ravel(),
        "pose_output.bias": head["bias"],
    }
    for k, x in raw.items():
        if (
            x.dtype != np.float32
            or not np.isfinite(x).all()
            or x.shape != start[k].shape
        ):
            raise ValueError(f"Invalid parameter {k}")
        if k in delta:
            if not np.array_equal(start[k][0], x[0]) or not np.allclose(
                x[1], start[k][1] + delta[k], rtol=1e-6, atol=1e-7
            ):
                raise ValueError("Unexpected radial edit")
        elif (k in ("unit5_conv.weight", "unit5_conv.bias")) == np.array_equal(
            start[k], x
        ):
            raise ValueError(f"Incorrect update to {k}")
    ids = cal["indices"]
    if reference is not None:
        with np.load(reference, allow_pickle=False) as panel:
            if not np.array_equal(panel["indices"], ids) or not np.array_equal(
                panel["labels"], cal["labels"]
            ):
                raise ValueError("Calibration reference mismatch")
    with np.load(training, allow_pickle=False) as data:
        mask = data["role"] == "calibration"
        groups = data["group"][mask]
        labels = data["label"][mask]
    unique = np.unique(groups)
    if (
        not len(unique)
        or len(unique) != report["calibration"]["groups"]
        or not np.issubdtype(ids.dtype, np.integer)
        or ids.shape != (10 * len(unique),)
        or ids.min() < 0
        or ids.max() >= len(labels)
        or not np.array_equal(labels[ids], cal["labels"])
    ):
        raise ValueError("Calibration label mismatch")
    panels = groups[ids].reshape(2, -1, 5)
    if not np.all(panels == unique[None, :, None]):
        raise ValueError("Calibration panel mismatch")
    a, b = fit_platt(cal["logits"], cal["labels"])
    fit = report["calibration"]
    if not np.allclose([a, b], [fit["scale"], fit["intercept"]], rtol=0, atol=1e-7):
        raise ValueError("Calibration parameters differ")
    check = calibrated_model(raw, fit["scale"], fit["intercept"])
    if any(not np.array_equal(final[k], check[k]) for k in final):
        raise ValueError("Calibration fold mismatch")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pilot", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()
    verify_export(args.pilot, args.root)
    print("Verified selection, digests, updated tensors, calibration data and fold")
    if not args.verify_only:
        text = json.dumps(
            evaluate_tuned(args.pilot, args.root), indent=2, allow_nan=False
        )
        (args.root / "pilot_test.json").write_text(text + "\n")
        print(text)
