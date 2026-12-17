"""Verify the mixed-source fit before evaluating the fixed CrossDocked pilot."""

import argparse
import json
from pathlib import Path

import numpy as np

from tools.gnina_decoy_test import verify_folds
from tools.gnina_joint_test import _sha256
from tools.gnina_tune_test import evaluate_tuned


def verify_inputs(pilot, root, hashes):
    shards = sorted((root / "extra" / "shards").glob("*/train.npz"))
    if not shards or any(p.parent.name != f"{i:03d}" for i, p in enumerate(shards)):
        raise ValueError("Missing DecoyDB training shard")
    names = {
        "fast.npz",
        "start.npz",
        "start_head.npz",
        "reference.npz",
        "cross/train.npz",
        "cross/valid.npz",
        "decoy/train.npz",
        "raw.npz",
        "joint_head.npz",
        "tuned.npz",
        "calibration.npz",
    }
    names.update(p.relative_to(root).as_posix() for p in shards)
    if hashes.keys() != names:
        raise ValueError(f"Unexpected digest manifest: {sorted(names ^ hashes.keys())}")
    for name in sorted(names):
        if _sha256(root / name) != hashes[name]:
            raise ValueError(f"Digest mismatch for {name}")
    if _sha256(pilot / "fast.npz") != hashes["fast.npz"]:
        raise ValueError("Incorrect fast checkpoint")


def verify_selection(report, valid_groups):
    """Weight validation sources equally, using list loss to break Top-1 ties."""
    trials = report["trials"]
    expected = {
        (name, epoch)
        for name in ("balanced", "decoy_focus")
        for epoch in range(1, report["epochs"] + 1)
    }
    actual = {(t["recipe"], t["epoch"]) for t in trials}
    if not trials or len(trials) != len(expected) or actual != expected:
        raise ValueError("Incomplete mixed comparison")
    for t in trials:
        cross, decoy = t["cross"], t["decoy"]
        hits = (decoy["vina_hits"], decoy["fast_hits"])
        if (
            not valid_groups
            or any(not isinstance(h, int) or not 0 <= h <= valid_groups for h in hits)
            or decoy["hits"] != sum(hits)
            or decoy["top1"] != decoy["hits"] / (2 * valid_groups)
        ):
            raise ValueError("Incorrect DecoyDB validation hits")
        # CrossDocked Top-1 is a pocket mean, independent of the raw hit count.
        for source in (cross, decoy):
            if (
                not isinstance(source["hits"], int)
                or source["hits"] < 0
                or not 0 <= source["top1"] <= 1
                or not np.isfinite(source["list_loss"])
                or source["list_loss"] < 0
            ):
                raise ValueError("Invalid validation metrics")
        for key in ("top1", "list_loss"):
            if t[key] != (cross[key] + decoy[key]) / 2:
                raise ValueError(f"Incorrect source mean for {key}")
    best = min(trials, key=lambda t: (-round(t["top1"], 12), t["list_loss"]))
    if best != report["selected"]:
        raise ValueError("Incorrect selection")


def verify_export(pilot, root):
    report = json.loads((root / "selection.json").read_text())
    verify_inputs(pilot, root, report["sha256"])
    decoy = root / "decoy" / "train.npz"
    with np.load(decoy, allow_pickle=False) as data:
        valid_groups = len(np.unique(data["group"][data["role"] == "valid"]))
    verify_selection(report, valid_groups)
    verify_folds(
        root, report, root / "start.npz", decoy, reference=root / "reference.npz"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    verify_export(args.pilot, args.root)
    print("Verified both sources, selection, radial fold and calibration")
    if not args.verify_only:
        text = json.dumps(
            evaluate_tuned(args.pilot, args.root), indent=2, allow_nan=False
        )
        (args.root / "pilot_test.json").write_text(text + "\n")
        print(text)


if __name__ == "__main__":
    main()
