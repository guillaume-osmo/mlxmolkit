"""Compare saved GNINA scores and calibration on matched external systems."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from tools.gnina_external import METHODS, summarize
from tools.gnina_external_split import _pilot_ids
from tools.gnina_joint_compare import _panels
from tools.gnina_novelty import novel_systems
from tools.gnina_probability import ece
from tools.gnina_rank_eval import _equal, _records, compare


def _novel(original, pilot, records):
    """Recover membership from local snapshots. Do not fetch or update metadata."""
    if pilot is None:
        pilot = original.parent / "gnina_pilot"
        if not pilot.is_dir():
            pilot = original.parent / "pilot"
    strict = {row["system"] for row in records if row["strict"]}
    ccd = json.loads((original / "ccd.json").read_text())
    meta = json.loads((original / "seqmeta.json").read_text())
    systems, _ = novel_systems(original, *_pilot_ids(pilot), strict, ccd, meta)
    return systems


def _check_calibration(raw, calibrated):
    for key, row in raw.items():
        other = calibrated[key]
        before, after = (r["scores"]["candidate"] for r in (row, other))
        if np.argmax(before) != np.argmax(after):
            raise ValueError(f"Calibration changed the first choice for {key}")
        if "affinity" not in row or "affinity" not in other:
            raise ValueError("Both evaluations require --measure-affinity-drift")
        if row["affinity"] != other["affinity"]:
            raise ValueError(f"Calibration changed affinity for {key}")


def matched_rows(original, diverse, raw, calibrated, pilot=None, control=None):
    """Report paired changes from fast with the original cluster bootstrap."""
    roots = {"fast": original, "diverse": diverse, "raw": raw, "calibrated": calibrated}
    if control is not None:
        roots["fast_calibrated"] = control
    for key, root in roots.items():
        if key != "fast":
            compare(original, root)
    records = {name: _records(root) for name, root in roots.items()}
    _check_calibration(records["raw"], records["calibrated"])
    for row in records.get("fast_calibrated", {}).values():
        if np.argmax(row["scores"]["fast"]) != np.argmax(row["scores"]["candidate"]):
            raise ValueError("Control calibration changed first choice")
        if row["affinity"]["fast"] != row["affinity"]["candidate"]:
            raise ValueError("Control calibration changed affinity")
    panels = {name: _panels(root) for name, root in roots.items()}
    baseline = records["fast"]
    novel = _novel(original, pilot, baseline.values())
    rows = []
    for source in METHODS:
        broad = [k for k in baseline if k[0] == source]
        strict = [k for k in broad if baseline[k]["strict"]]
        scopes = {
            "strict": strict,
            "broad": broad,
            "novel": [k for k in strict if k[1] in novel],
        }
        for scope, keys in scopes.items():
            result = panels["calibrated"][source][scope]
            labels = np.asarray([baseline[k]["rmsd"] for k in keys]).ravel() <= 2
            row = {"source": source, "cohort": scope}
            for key in ("systems", "clusters", "poses", "systems_sha256"):
                row[key] = result[key]
            row["positive_rate"] = float(labels.mean())
            for name, index in records.items():
                panel = panels[name][source][scope]
                # compare() checks report.json. Rebuild the novel subset too.
                if scope == "novel" and not _equal(
                    summarize([index[k] for k in keys]), panel
                ):
                    raise ValueError(f"Stale novel.json for {name} on {source}")
                scorer = "fast" if name == "fast" else "candidate"
                metrics = panel["metrics"][scorer]
                for key in (
                    "hits",
                    "top1",
                    "logloss",
                    "brier",
                    "mean_probability",
                    "pose_auc",
                ):
                    row[f"{name}_{key}"] = metrics[key]
                probabilities = np.asarray([index[k]["scores"][scorer] for k in keys])
                row[f"{name}_ece"] = ece(probabilities.ravel(), labels)
            for key in ("changed_pick", "wins", "losses"):
                row[key] = result[key]
            for key in ("delta_top1", "delta_logloss"):
                row[key] = result[key]["mean"]
                row[f"{key}_ci95_low"], row[f"{key}_ci95_high"] = result[key]["ci95"]
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Paired deltas compare the calibrated model with GNINA fast.",
    )
    for name in ("original", "diverse", "raw", "calibrated"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--pilot", type=Path, help="Pilot split directory for the scaffold check"
    )
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument(
        "--control", type=Path, help="Calibrated fast control directory"
    )
    args = parser.parse_args()
    rows = matched_rows(
        args.original, args.diverse, args.raw, args.calibrated, args.pilot, args.control
    )
    with args.csv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
