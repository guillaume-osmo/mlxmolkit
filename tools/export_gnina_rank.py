"""Verify, fold and evaluate a single preselected residual ranker."""

import argparse
import json
from pathlib import Path

import numpy as np

from tools.train_gnina_head import evaluate
from tools.train_gnina_rank import Groups, check_split, digest, read_split


def fold(weights, coef, bias, pool):
    """The classifier flattens channel-first activations, then the spatial axes."""
    result = dict(weights)
    delta = coef.reshape(4, 128).T @ pool
    if not np.isfinite(delta).all() or not np.isfinite(bias):
        raise ValueError("Nonfinite pose correction")
    for key, change in (
        ("pose_output.weight", delta.ravel()),
        ("pose_output.bias", bias),
    ):
        result[key] = weights[key].copy()
        result[key][1] += change
    return result


def export(root, fast):
    selection = json.loads((root / "selection.json").read_text())
    for name in ("train.npz", "valid.npz", "rank_head.npz"):
        if digest(root / name) != selection["sha256"][name]:
            raise ValueError(f"Selection digest mismatch: {name}")
    with np.load(root / "rank_head.npz", allow_pickle=False) as head:
        coef, bias, pool = head["weight"], head["bias"], head["pool"]
        if digest(fast) != head["fast_sha256"]:
            raise ValueError("Incorrect base checkpoint")
    train, valid, test = [
        read_split(root / f"{s}.npz") for s in ("train", "valid", "test")
    ]
    check_split(train, valid)
    check_split(train, test)
    check_split(valid, test)
    if train["fast_sha256"] != digest(fast) or not np.array_equal(train["pool"], pool):
        raise ValueError("Incompatible frozen features")

    def predict(data):
        return data["fast"] + data["features"] @ coef + bias

    metrics = Groups(valid).metrics(predict(valid))
    expected = selection["trials"][selection["selected"]]
    for name, value in metrics.items():
        np.testing.assert_allclose(value, expected[name], atol=1e-6, rtol=0)
    with np.load(fast, allow_pickle=False) as model:
        weights = fold(model, coef, bias, pool)
    output = root / "ranker.npz"
    np.savez(output, **weights)
    report = evaluate(test, {"fast": test["fast"], "candidate": predict(test)})
    report["ranker_sha256"] = digest(output)
    text = json.dumps(report, indent=2, allow_nan=False)
    (root / "pilot_test.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("fast", type=Path)
    args = parser.parse_args()
    export(args.root, args.fast)
