"""Compare joint CrossDocked and DecoyDB training with fast and the prior fit.

Unprefixed changes are calibrated mixed minus GNINA fast. Fields prefixed
vs_previous_ compare the same checkpoint with calibrated DecoyDB. Intervals
use the original 10,000 paired cluster bootstrap draws. Sign-flip p-values
are exact, two-sided and unadjusted for the overlapping comparisons.
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from tools.gnina_decoy_compare import matched_panels, paired_fields
from tools.gnina_external import summarize


def signflip(changes):
    """Exchange scorers independently by cluster, keeping all its systems together.

    Top-1 uses a fixed denominator, so work with integer hit differences.
    Count the possible signed sums without enumerating every assignment.
    """
    observed = 0
    counts = Counter({0: 1})
    for change in changes:
        if not change:
            continue
        observed += change
        updated = Counter()
        for total, n in counts.items():
            updated[total + change] += n
            updated[total - change] += n
        counts = updated
    extreme = sum(n for total, n in counts.items() if abs(total) >= abs(observed))
    return extreme / sum(counts.values())


def cluster_test(records):
    changes = Counter()
    for record in records:
        correct = np.asarray(record["rmsd"]) <= 2.0
        scores = record["scores"]
        new = int(correct[np.argmax(scores["candidate"])])
        old = int(correct[np.argmax(scores["fast"])])
        changes[record["cluster"]] += new - old
    nonzero = [v for v in changes.values() if v]
    return {"nonzero_clusters": len(nonzero), "top1_signflip_p": signflip(nonzero)}


def matched_rows(original, previous, raw, calibrated, *, control, pilot=None):
    roots = {
        "fast": original,
        "previous": previous,
        "fast_calibrated": control,
        "raw": raw,
        "calibrated": calibrated,
    }
    rows = []
    for row, keys, records in matched_panels(roots, pilot):
        current = [records["calibrated"][k] for k in keys]
        row["systems_with_correct_pose"] = sum(min(r["rmsd"]) <= 2.0 for r in current)
        row.update(cluster_test(current))
        # Reuse the paired estimator with a different reference in the fast
        # slot. The two calibration comparisons only need probability metrics.
        for name in ("previous", "fast_calibrated", "raw"):
            paired = []
            for key, record in zip(keys, current, strict=True):
                prior = records[name][key]["scores"]["candidate"]
                paired.append(
                    {
                        "system": record["system"],
                        "cluster": record["cluster"],
                        "rmsd": record["rmsd"],
                        "scores": {**record["scores"], "fast": prior},
                    }
                )
            stats = paired_fields(summarize(paired))
            if name == "previous":
                stats.update(cluster_test(paired))
            else:
                stats = {
                    k: v for k, v in stats.items() if k.startswith("delta_logloss")
                }
            row.update({f"vs_{name}_{k}": v for k, v in stats.items()})
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "previous", "raw", "calibrated"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--control", required=True, type=Path, help="Calibrated fast")
    parser.add_argument("--pilot", type=Path, help="Pilot data for scaffold check")
    parser.add_argument("--csv", required=True, type=Path)
    args = parser.parse_args()
    rows = matched_rows(
        args.original,
        args.previous,
        args.raw,
        args.calibrated,
        control=args.control,
        pilot=args.pilot,
    )
    with args.csv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
