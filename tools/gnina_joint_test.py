"""Verify the joint convolution and radial head before scoring the pilot."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from tools.gnina_radial import radial_pool
from tools.gnina_tune_test import evaluate_tuned


def _sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _load(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def verify_export(pilot, root):
    """Check selection, input identity, frozen parameters and the radial fold."""
    report = json.loads((root / "selection.json").read_text())
    trials = report["trials"]
    if not trials or not all(
        0 <= t["top1"] <= 1 and np.isfinite(t["list_loss"]) for t in trials
    ):
        raise ValueError("Invalid validation metrics")
    best = min(trials, key=lambda t: (-round(t["top1"], 12), t["list_loss"]))
    if best != report["selected"]:
        raise ValueError("Checkpoint selection mismatch")
    hashes = report["sha256"]
    if "training" in report:
        expected = {
            (name, epoch)
            for name in ("full", "docked", "balanced")
            for epoch in range(1, report["epochs"] + 1)
        }
        actual = {(t["recipe"], t["epoch"]) for t in trials}
        if len(trials) != len(expected) or actual != expected:
            raise ValueError("Incomplete data comparison")
    stems = ["train", "valid", "fast", "conv", "rank_head", "joint_head", "tuned"]
    if "training" in report or "sampling.npz" in hashes:
        stems.append("sampling")
    for stem in stems:
        name = f"{stem}.npz"
        if _sha256(root / name) != hashes.get(name):
            raise ValueError(f"Incorrect digest for {name}")
    if _sha256(pilot / "fast.npz") != hashes["fast.npz"]:
        raise ValueError("Pilot fast checkpoint mismatch")

    fast, conv, tuned = [_load(root / f"{s}.npz") for s in ("fast", "conv", "tuned")]
    if fast.keys() != conv.keys() or fast.keys() != tuned.keys():
        raise ValueError("Checkpoint structure changed")
    for k, base in fast.items():
        for value in (conv[k], tuned[k]):
            if (
                value.shape != base.shape
                or value.dtype != np.float32
                or not np.isfinite(value).all()
            ):
                raise ValueError(f"Invalid tensor {k}")
        if k in ("unit5_conv.weight", "unit5_conv.bias"):
            if np.array_equal(tuned[k], conv[k]) or np.array_equal(tuned[k], base):
                raise ValueError(f"Missing joint update to {k}")
            continue
        if not np.array_equal(conv[k], base):
            raise ValueError(f"Unexpected initialization for {k}")
        if k in ("pose_output.weight", "pose_output.bias"):
            if not np.array_equal(tuned[k][0], base[0]):
                raise ValueError(f"Negative pose logit changed in {k}")
        elif not np.array_equal(tuned[k], base):
            raise ValueError(f"Frozen parameter changed in {k}")

    start = _load(root / "rank_head.npz")
    head = _load(root / "joint_head.npz")
    pool = radial_pool()
    if (
        start["fast_sha256"] != hashes["fast.npz"]
        or not np.array_equal(start["pool"], pool)
        or start["weight"].shape != (512,)
        or start["weight"][:128].any()
    ):
        raise ValueError("Incompatible initial rank head")
    for key, shape in (("weight", (3, 128)), ("bias", ()), ("pool", (3, 216))):
        value = head[key]
        if (
            value.shape != shape
            or value.dtype != np.float32
            or not np.isfinite(value).all()
        ):
            raise ValueError(f"Invalid joint head {key}")
    if not np.array_equal(head["pool"], pool[1:]):
        raise ValueError("Unexpected radial shells")
    if np.array_equal(start["weight"][128:], head["weight"].ravel()):
        raise ValueError("Missing radial weight update")
    # Only the positive-class row receives the shell-wise correction. Flatten
    # in channel-first order, matching CrossDock2018.predict_features.
    delta = (head["weight"].T @ pool[1:]).ravel()
    for key, change in (
        ("pose_output.weight", delta),
        ("pose_output.bias", head["bias"]),
    ):
        target = fast[key][1] + change
        if np.array_equal(tuned[key][1], fast[key][1]) or not np.allclose(
            tuned[key][1], target, rtol=1e-6, atol=1e-7
        ):
            raise ValueError(f"Incorrect radial fold for {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    verify_export(args.pilot, args.root)
    if args.verify_only:
        print("Joint selection, inputs, convolution and radial head verified")
        return
    text = json.dumps(evaluate_tuned(args.pilot, args.root), indent=2, allow_nan=False)
    (args.root / "pilot_test.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
