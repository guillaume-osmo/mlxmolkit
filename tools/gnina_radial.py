"""Extend the frozen GNINA pilot features with three concentric shell means."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from mlxmolkit.gnina_grid import gnina_grid
from tools.gnina_pilot import sample


def radial_pool():
    """Rows are the global mean and three shell means in flattened XYZ order."""
    xyz = 2 * np.indices((6, 6, 6)) - 5
    r2 = (xyz**2).sum(axis=0).reshape(-1)
    masks = np.array(
        [np.ones_like(r2), r2 <= 19, (r2 > 19) & (r2 <= 35), r2 > 35],
        dtype=np.float32,
    )
    return masks / masks.sum(axis=1, keepdims=True)


def check_rows(rows, pilot):
    for key, attr in [
        ("label", "label"),
        ("group", "group"),
        ("pose", "ligand"),
        ("pocket", "pocket"),
    ]:
        if not np.array_equal(pilot[key], [getattr(r, attr) for r in rows]):
            raise ValueError(f"Pilot {key} mismatch")


def extract(rows, rec, lig, model, pilot, target):
    import mlx.core as mx

    check_rows(rows, pilot)
    pool = radial_pool()
    # Keep the pilot batch size for reproducible comparisons with MLX.
    shells = []
    for start in range(0, len(rows), 16):
        batch = rows[start : start + 16]
        sl = slice(start, start + len(batch))
        grids = np.empty((len(batch), 28, 48, 48, 48), dtype=np.float32)
        for i, row in enumerate(batch):
            grids[i] = gnina_grid(rec.read(row.receptor), lig.read(row.ligand))
        activations = model.features(mx.array(grids))
        fast = model.predict_features(activations)
        global_mean = activations.mean(axis=(2, 3, 4))
        mx.eval(activations, global_mean, fast.log_probs, fast.affinity)
        for key, values in [
            ("features", global_mean),
            ("fast", fast.log_probs),
            ("fast_affinity", fast.affinity),
        ]:
            np.testing.assert_array_equal(np.asarray(values), pilot[key][sl])
        # Order the features by shell first, then channel. Each shell's
        # coefficients can be folded into the existing linear pose head.
        maps = np.asarray(activations).reshape(len(batch), 128, 216)
        shells.append((pool[1:] @ maps.transpose(0, 2, 1)).reshape(len(batch), -1))
        if start % 256 == 0:
            print(target, sl.stop, len(rows), flush=True)
    features = np.concatenate([pilot["features"], np.concatenate(shells)], axis=1)
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite features")
    np.savez(target, **(pilot | {"features": features, "pool": pool}))
    print(target, features.shape, "pilot checks passed", flush=True)


def main():
    from mlxmolkit.gnina import CrossDock2018

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.pilot.resolve() == args.output.resolve():
        parser.error("Use a separate directory to preserve the original pilot")
    args.output.mkdir(parents=True, exist_ok=True)
    splits, rec, lig = sample(args.pilot, max_groups=12)
    checkpoint = args.pilot / "fast.npz"
    digest = np.array(hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    model = CrossDock2018(checkpoint)
    for name in ("train", "valid", "test"):
        filename = name + ".npz"
        with np.load(args.pilot / filename, allow_pickle=False) as source:
            pilot = dict(source)
        pilot["fast_sha256"] = digest
        extract(splits[name], rec, lig, model, pilot, args.output / filename)


if __name__ == "__main__":
    main()
