"""Tabulate four or five scorers after checking the saved Runs N' Poses panels."""

import argparse
import csv
import json
from pathlib import Path

from tools.gnina_external import METHODS
from tools.gnina_rank_eval import compare


def _panels(root):
    results = json.loads((root / "report.json").read_text())
    novel = json.loads((root / "novel.json").read_text())
    for method in METHODS:
        results[method]["novel"] = novel[method]
    return results


def matched_rows(original, radial, conv, joint, diverse=None):
    """Check every run against the original before extracting aggregate metrics."""
    runs = {"radial": radial, "conv": conv, "joint": joint}
    comparison = "joint"
    if diverse is not None:
        runs["diverse"] = diverse
        comparison = "diverse"
    for root in runs.values():
        compare(original, root)
    panels = {name: _panels(root) for name, root in runs.items()}
    rows = []
    for method in METHODS:
        for scope in ("strict", "broad", "novel"):
            result = panels[comparison][method][scope]
            metrics = {"fast": result["metrics"]["fast"]}
            for name, run in panels.items():
                metrics[name] = run[method][scope]["metrics"]["candidate"]
            row = {"source": method, "cohort": scope}
            for key in ("systems", "clusters", "poses"):
                row[key] = result[key]
            for key in ("hits", "top1", "logloss", "pose_auc"):
                for name, scores in metrics.items():
                    row[f"{name}_{key}"] = scores[key]
            for key in ("changed_pick", "wins", "losses"):
                row[key] = result[key]
            row["delta_top1"] = result["delta_top1"]["mean"]
            row["ci95_low"], row["ci95_high"] = result["delta_top1"]["ci95"]
            for key in ("mae", "rmse", "max_abs", "pearson_r"):
                row[f"affinity_{key}"] = result["affinity_drift"][key]
            row["systems_sha256"] = result["systems_sha256"]
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Differences, paired intervals and affinity drift compare the diverse "
        "run (joint by default) with fast.",
    )
    for key in ("original", "radial", "conv", "joint"):
        parser.add_argument(key, type=Path)
    parser.add_argument(
        "--diverse",
        type=Path,
        help="Include the diverse training run and compare it with fast.",
    )
    parser.add_argument("--csv", required=True, type=Path)
    args = parser.parse_args()
    rows = matched_rows(args.original, args.radial, args.conv, args.joint, args.diverse)
    with args.csv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
