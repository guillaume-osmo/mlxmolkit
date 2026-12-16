"""Time MLX inference on prebuilt CrossDocked pilot grids on Apple silicon."""

import argparse
import hashlib
import itertools
import json
import statistics
import time
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx
import numpy as np

from mlxmolkit.gnina import CrossDock2018
from mlxmolkit.gnina_grid import gnina_grid
from tools.gnina_pilot import sample


def pilot_grids(pilot, count):
    splits, rec, lig = sample(pilot, 12)
    rows = splits["test"]
    if count > len(rows):
        raise ValueError("Insufficient distinct pilot poses")
    with np.load(pilot / "test.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["pose"], [r.ligand for r in rows])
    ids = np.linspace(0, len(rows) - 1, count, dtype=int)
    grids = np.empty((count, 28, 48, 48, 48), dtype=np.float32)
    for i, row_id in enumerate(ids):
        row = rows[row_id]
        grids[i] = gnina_grid(rec.read(row.receptor), lig.read(row.ligand))
    x = mx.array(grids)
    mx.eval(x)
    return x, ids.tolist()


def logit(out):
    return out.log_probs[:, 1] - out.log_probs[:, 0]


def predictors(root, weight, scale, intercept):
    fast, previous, joint, shared = (
        CrossDock2018(root / f"{name}.npz")
        for name in ("fast", "previous", "joint", "tuned")
    )

    def single(model):
        def run(x):
            p = model(x)
            return logit(p), p.cnn_score, p.affinity

        return run

    def separate(x):
        a, b = previous(x), joint(x)
        z = (1 - weight) * logit(a) + weight * logit(b)
        z = scale * z + intercept
        affinity = (1 - weight) * a.affinity + weight * b.affinity
        return z, mx.sigmoid(z), affinity

    return {"fast": single(fast), "separate": separate, "shared": single(shared)}


def measure(models, x, warmup, repeats):
    # Run all six orders in rotation to balance first, middle and last slots.
    orders = tuple(itertools.permutations(models))
    mx.eval(x)
    results = {}
    for i in range(warmup):
        for name in orders[i % len(orders)]:
            results[name] = models[name](x)
            mx.eval(*results[name])
    errors = {}
    for metric, a, b in zip(
        ("logit", "probability", "affinity"),
        results["shared"],
        results["separate"],
        strict=True,
    ):
        a, b = np.asarray(a), np.asarray(b)
        errors[metric] = float(np.max(np.abs(a - b)))
        np.testing.assert_allclose(
            a, b, rtol=0, atol=1e-5, equal_nan=False, err_msg=metric
        )

    timings = {name: [] for name in models}
    for i in range(repeats):
        for name in orders[i % len(orders)]:
            start = time.perf_counter()
            mx.eval(*models[name](x))
            timings[name].append((time.perf_counter() - start) * 1000)

    batch = x.shape[0]
    medians = {name: statistics.median(times) for name, times in timings.items()}
    return {
        "batch": batch,
        "max_abs_error": errors,
        "median_ms": medians,
        "grids_per_second": {k: 1000 * batch / ms for k, ms in medians.items()},
        "shared_speedup_vs_separate": medians["separate"] / medians["shared"],
        "shared_latency_ratio_vs_fast": medians["shared"] / medians["fast"],
        "samples_ms": timings,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 16, 32])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=12)
    args = parser.parse_args()
    if min(args.warmup, args.repeats, *args.batches) < 1:
        parser.error("Expected positive batch sizes and repetition counts")
    if mx.default_device() != mx.gpu:
        raise RuntimeError("Benchmark requires the MLX GPU device")
    root = args.root
    selection = json.loads((root / "selection.json").read_text())
    weight = selection["selected"]["weight"]
    scale = selection["calibration"]["scale"]
    intercept = selection["calibration"]["intercept"]
    if not (0 <= weight <= 1 and scale > 0 and np.isfinite([scale, intercept]).all()):
        raise ValueError("Invalid ensemble or calibration parameters")
    models = predictors(root, weight, scale, intercept)
    x, ids = pilot_grids(args.pilot, max(args.batches))
    report = {
        "device": mx.device_info()["device_name"],
        "mlx": version("mlx"),
        "pilot_test_indices": ids,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "weight": weight,
        "scale": scale,
        "intercept": intercept,
        "sha256": {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in ("fast.npz", "previous.npz", "joint.npz", "tuned.npz")
        },
        "batches": [
            measure(models, x[:n], args.warmup, args.repeats) for n in args.batches
        ],
    }
    text = json.dumps(report, indent=2, allow_nan=False)
    (root / "speed.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
