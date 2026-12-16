"""Compare two Runs N' Poses evaluations with a single changed checkpoint.

Pass --pilot and --ranker to score a frozen checkpoint in a new directory.
Otherwise compare existing directories without running inference or writing files.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from tools.gnina_external import ARCHIVES, METHODS, report, run
from tools.gnina_external_split import select_external
from tools.gnina_novelty import audit

BASELINES = ("fast", "crossdock", "blend")


def score(original, rerun, pilot, ranker, workers, *, measure_affinity_drift=False):
    """Give the existing evaluator a private candidate slot and frozen metadata."""
    inputs = {
        name: original / name
        for name in (
            *(f"{key}.tar.gz" for key in ARCHIVES),
            "full_rec_index.bin",
            "annotations.csv",
            "meta.json",
            "seqmeta.json",
            "ccd.json",
        )
    }
    weights = {
        "fast": pilot / "fast.npz",
        "crossdock": pilot / "crossdock.npz",
        "candidate": ranker,
    }
    inputs.update({f"{key}.npz": path for key, path in weights.items()})
    paths = {name: path.resolve(strict=True) for name, path in inputs.items()}
    rerun.mkdir(parents=True, exist_ok=False)
    for name, path in paths.items():
        (rerun / name).symlink_to(path)
    digests = {
        k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in weights.items()
    }
    (rerun / "weights_sha256.json").write_text(json.dumps(digests, indent=2) + "\n")
    rows = run(
        rerun,
        rerun,
        select_external(rerun, pilot),
        workers,
        measure_affinity_drift=measure_affinity_drift,
    )
    (rerun / "report.json").write_text(
        json.dumps(report(rows), indent=2, allow_nan=False) + "\n"
    )
    audit(rerun, pilot)


def _records(root):
    index = {}
    for row in json.loads((root / "scores.json").read_text()):
        key = row["method"], row["system"]
        if key in index:
            raise ValueError(f"Duplicate system {key} in {root}")
        if row["method"] not in METHODS or not isinstance(row["strict"], bool):
            raise ValueError(f"Invalid source or strict flag for {key}")
        index[key] = row
    return index


def _equal(a, b):
    """Allow rounding across NumPy versions only in recomputed aggregates."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=0, abs_tol=1e-12)
    return a == b


def _reports(root, index):
    groups = report(list(index.values()))
    if not _equal(groups, json.loads((root / "report.json").read_text())):
        raise ValueError(f"Stale report.json for {root}")
    novel = json.loads((root / "novel.json").read_text())
    for method in METHODS:
        groups[method]["novel"] = novel[method]
    return groups


def pair_accuracy(rows):
    """Diagnostic for the pairwise objective, averaged over mixed systems."""
    clusters, values = [], []
    for row in rows:
        correct = np.asarray(row["rmsd"]) <= 2.0
        if not correct.any() or correct.all():
            continue
        scores = np.array([row["scores"][k] for k in ("fast", "candidate")])
        gap = scores[:, correct, None] - scores[:, None, ~correct]
        values.append(((gap > 0) + 0.5 * (gap == 0)).mean(axis=(1, 2)))
        clusters.append(row["cluster"])
    if not values:
        return None
    fast, ranker = np.asarray(values).T
    unique, idx = np.unique(clusters, return_inverse=True)
    n = len(unique)
    draws = np.random.default_rng(28).integers(n, size=(10000, n))
    delta = np.bincount(idx, weights=ranker - fast)[draws].sum(axis=1)
    delta /= np.bincount(idx)[draws].sum(axis=1)
    bounds = np.quantile(delta, [0.025, 0.975])
    bounds[np.abs(bounds) < 1e-14] = 0.0
    return len(values), fast.mean(), ranker.mean(), *bounds


def compare(original, rerun):
    """Verify every source/system pair before printing any performance figures."""
    old, new = _records(original), _records(rerun)
    if old.keys() != new.keys():
        raise ValueError(f"Different systems: {sorted(old.keys() ^ new.keys())[:5]}")
    for key, row in old.items():
        other = new[key]
        for field in ("strict", "cluster", "rmsd"):
            if row[field] != other[field]:
                raise ValueError(f"Changed {field} for {key}")
        for name in BASELINES:
            if row["scores"][name] != other["scores"][name]:
                raise ValueError(f"Changed {name} scores for {key}")

    before, after = _reports(original, old), _reports(rerun, new)
    lines = [
        "Triples show fast / pilot / ranker. Differences compare ranker with fast.",
        "Source  Cohort    N | Top-1 (%)         | W/L | Change (pp) [95% CI]     | Log loss             | Pose AUC",
    ]
    for method in METHODS:
        for scope, result in after[method].items():
            ref = before[method][scope]
            for field in ("systems_sha256", "systems", "clusters", "positive_poses"):
                if ref[field] != result[field]:
                    raise ValueError(f"Changed {field} for {method} {scope}")
            for name in BASELINES:
                if not _equal(ref["metrics"][name], result["metrics"][name]):
                    raise ValueError(f"Changed {name} metrics for {method} {scope}")
            metrics = [
                ref["metrics"]["fast"],
                ref["metrics"]["candidate"],
                result["metrics"]["candidate"],
            ]
            top = "/".join(f"{m['top1'] * 100:.2f}" for m in metrics)
            loss = "/".join(f"{m['logloss']:.4f}" for m in metrics)
            auc = "/".join(
                "n/a" if m["pose_auc"] is None else f"{m['pose_auc']:.4f}"
                for m in metrics
            )
            delta = result["delta_top1"]
            lo, hi = delta["ci95"]
            lines.append(
                f"{method:7} {scope:6} {result['systems']:4} | {top} | "
                f"{result['wins']}/{result['losses']} | {100 * delta['mean']:+.2f} "
                f"[{100 * lo:+.2f}, {100 * hi:+.2f}] | {loss} | {auc}"
            )
    lines.append(
        "Within-system pair accuracy on mixed groups, fast / ranker [95% CI for change in pp]"
    )
    for method in METHODS:
        for scope in ("strict", "broad"):
            stats = pair_accuracy(
                r
                for r in new.values()
                if r["method"] == method and (scope == "broad" or r["strict"])
            )
            if stats is not None:
                n, fast, ranker, lo, hi = stats
                lines.append(
                    f"{method:7} {scope:6} {n:4} | {fast:.2%} / {ranker:.2%} "
                    f"[{100 * lo:+.2f}, {100 * hi:+.2f}]"
                )
    for method in METHODS:
        broad = after[method]["broad"]
        if "affinity_drift" in broad:
            drift = broad["affinity_drift"]
            r = drift["pearson_r"]
            correlation = "n/a" if r is None else f"{r:.5f}"
            lines.append(
                f"{method:7} affinity drift vs fast ({broad['poses']} poses) | "
                f"MAE {drift['mae']:.5f} | RMSE {drift['rmse']:.5f} | "
                f"max abs {drift['max_abs']:.5f} | Pearson r {correlation}"
            )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("rerun", type=Path)
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--ranker", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--measure-affinity-drift",
        action="store_true",
        help="Measure changes from fast when fine-tuning the shared CNN. "
        "The default requires identical affinity outputs.",
    )
    args = parser.parse_args()
    if bool(args.pilot) != bool(args.ranker):
        parser.error("provide --pilot and --ranker together")
    if args.measure_affinity_drift and not args.ranker:
        parser.error("--measure-affinity-drift requires a new --ranker run")
    if args.ranker:
        score(
            args.original,
            args.rerun,
            args.pilot,
            args.ranker,
            args.workers,
            measure_affinity_drift=args.measure_affinity_drift,
        )
    print(compare(args.original, args.rerun))


if __name__ == "__main__":
    main()
