"""Run the frozen tuned checkpoint on all original CrossDocked pilot test poses."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from mlxmolkit.gnina_grid import gnina_grid
from tools.gnina_pilot import sample
from tools.gnina_radial import check_rows
from tools.train_gnina_head import evaluate, load


def verify_export(pilot, root):
    """Check the ranking selection and only allow changes in convolution 5."""
    report = json.loads((root / "selection.json").read_text())
    best = min(report["trials"], key=lambda t: (-round(t["top1"], 12), t["list_loss"]))
    if best != report["selected"]:
        raise ValueError("Checkpoint selection mismatch")
    for key in ("train.npz", "valid.npz", "fast.npz", "tuned.npz"):
        path = (pilot if key == "fast.npz" else root) / key
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != report["sha256"][key]:
                raise ValueError(f"Incorrect digest for {key}")
    with np.load(pilot / "fast.npz") as fast, np.load(root / "tuned.npz") as tuned:
        if set(fast.files) != set(tuned.files):
            raise ValueError("Checkpoint structure changed")
        changed = {k for k in fast if not np.array_equal(fast[k], tuned[k])}
        if changed != {"unit5_conv.weight", "unit5_conv.bias"}:
            raise ValueError(f"Unexpected parameter updates: {changed}")


def evaluate_tuned(pilot, root):
    import mlx.core as mx

    from mlxmolkit.gnina import CrossDock2018

    data = load(pilot / "test.npz")
    splits, rec, lig = sample(pilot, 12)
    rows = splits["test"]
    check_rows(rows, data)
    fast = CrossDock2018(pilot / "fast.npz")
    tuned = CrossDock2018(root / "tuned.npz")
    scores, affinity = [], []
    for i in range(0, len(rows), 16):
        batch = rows[i : i + 16]
        grids = mx.array(
            np.stack(
                [gnina_grid(rec.read(r.receptor), lig.read(r.ligand)) for r in batch]
            )
        )
        out, ref = tuned(grids), fast(grids)
        mx.eval(out, ref)
        z = np.asarray(ref.log_probs)
        sl = slice(i, i + len(batch))
        np.testing.assert_array_equal(z[:, 1] - z[:, 0], data["fast"][sl])
        np.testing.assert_array_equal(
            np.asarray(ref.affinity), data["fast_affinity"][sl]
        )
        z = np.asarray(out.log_probs)
        scores.append(z[:, 1] - z[:, 0])
        affinity.append(np.asarray(out.affinity))
        if i % 512 == 0:
            print(i + len(batch), len(rows), flush=True)
    results = evaluate(
        data, {"fast": data["fast"], "candidate": np.concatenate(scores)}
    )
    results["affinity_mae"] = float(
        np.abs(np.concatenate(affinity) - data["fast_affinity"]).mean()
    )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    verify_export(args.pilot, args.root)
    if args.verify_only:
        print("Selection, inputs and final convolution verified")
        raise SystemExit(0)
    text = json.dumps(evaluate_tuned(args.pilot, args.root), indent=2, allow_nan=False)
    (args.root / "pilot_test.json").write_text(text + "\n")
    print(text)
