"""Calibrate unmodified fast on the same held-out examples as the trained model."""

import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .gnina_probability import calibrated_model, fit_platt
    from .gnina_tune_features import digest
else:
    from gnina_probability import calibrated_model, fit_platt
    from gnina_tune_features import digest


def run(root):
    report = json.loads((root / "selection.json").read_text())
    for name in ("train.npz", "fast.npz", "calibration.npz"):
        if digest(root / name) != report["sha256"][name]:
            raise ValueError(f"Mismatched input {name}")
    with (
        np.load(root / "train.npz") as packed,
        np.load(root / "train_frozen.npz") as cache,
    ):
        if (
            cache["base_sha256"] != report["sha256"]["fast.npz"]
            or cache["source_sha256"] != report["sha256"]["train.npz"]
        ):
            raise ValueError("Mismatched fast features")
        mask = packed["role"] == "calibration"
        logits = cache["pred"][mask, 0]
        labels = packed["label"][mask]
    with np.load(root / "calibration.npz") as cal:
        ids = cal["indices"]
        np.testing.assert_array_equal(labels[ids], cal["labels"])
    a, b = fit_platt(logits[ids], labels[ids])
    with np.load(root / "fast.npz") as fast:
        np.savez(root / "fast_calibrated.npz", **calibrated_model(fast, a, b))
    print(
        json.dumps(
            {"scale": a, "intercept": b, "sha256": digest(root / "fast_calibrated.npz")}
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
