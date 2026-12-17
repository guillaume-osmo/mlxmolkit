"""Jointly train the GNINA final convolution and radial head on two pose sources."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

if __package__:
    from . import train_gnina_decoy as decoy
    from .train_gnina_diverse import docked, docked_indices
else:
    import train_gnina_decoy as decoy
    from train_gnina_diverse import docked, docked_indices

joint = decoy.joint
conv = joint.conv
probability = decoy.probability
# Share of each optimizer update assigned to CrossDocked. The rest is DecoyDB.
RECIPES = {"balanced": 0.5, "decoy_focus": 0.25}
RATES = (2e-6, 8e-5)


def combine(parts):
    """Scope local IDs by file and share pocket weights across DecoyDB shards."""
    groups, names, pocket_names = [], set(), []
    offset = 0
    for i, part in enumerate(parts):
        keys, inverse = np.unique(part["group_name"], return_inverse=True)
        if not len(keys) or not names.isdisjoint(keys):
            raise ValueError("Duplicate or empty complex set")
        names.update(keys)
        groups.append(inverse + offset)
        offset += len(keys)
        prefix = "cross/" if i == 0 else "decoy/"
        pocket_names.append(np.char.add(prefix, part["pocket_name"]))
    train = {
        "group": np.concatenate(groups),
        "pocket": np.unique(np.concatenate(pocket_names), return_inverse=True)[1],
        "label": np.concatenate([part["label"] for part in parts]),
    }
    for k in ("x", "base", "y"):
        train[k] = torch.cat([part[k] for part in parts])
    # The first part always contains only the CrossDocked training poses.
    train["cross_rows"] = len(groups[0])
    train["cross_groups"] = int(groups[0].max()) + 1
    train["groups"] = decoy.competitions(train["group"])
    return train


def load(root, folders):
    """Load and verify CPU feature caches. Only one batch at a time uses CUDA."""
    cross = root / "cross"
    fast_digest = conv.digest(root / "fast.npz")
    for source in (cross, root / "decoy", *folders):
        if conv.digest(source / "fast.npz") != fast_digest:
            raise ValueError(f"Inconsistent fast checkpoint in {source}")
    first = conv.load_data(cross, "train", "cpu")
    valid = conv.load_data(cross, "valid", "cpu")
    for key in ("group_name", "pocket_name", "pose"):
        if not set(first[key]).isdisjoint(valid[key]):
            raise ValueError("Overlapping CrossDocked split")
    cross_valid = docked(valid)
    first_docked = docked(first)
    first_docked["pocket_name"] = first["pocket_name"][docked_indices(first)]
    del first, valid
    data = decoy.load(root / "decoy")
    old = data.pop("train")
    with np.load(root / "decoy" / "train.npz", allow_pickle=False) as archive:
        mask = archive["role"] == "train"
        old["group_name"] = archive["group_name"][mask]
        old["pocket_name"] = archive["pocket_name"][mask]
        reserved = set(archive["group_name"][~mask])
    parts = [first_docked, old]
    for folder in folders:
        with np.load(folder / "train.npz", allow_pickle=False) as packed:
            if not (packed["role"] == "train").all() or not reserved.isdisjoint(
                packed["group_name"]
            ):
                raise ValueError("Non-training DecoyDB group in expansion")
        parts.append(conv.load_data(folder, "train", "cpu"))
    return combine(parts), cross_valid, data["valid"], data["calibration"]


def batches(index, n_cross, batch, share, rng):
    """Use every complex exactly once and normalize each source within each step."""
    n_groups = len(index.rows)
    n_steps = (n_cross + batch - 1) // batch
    if not 0 < share < 1 or not 0 < n_steps <= n_groups - n_cross:
        raise ValueError("Need both sources in every update")
    cross = np.array_split(rng.permutation(n_cross), n_steps)
    other = np.array_split(n_cross + rng.permutation(n_groups - n_cross), n_steps)
    for a, b in zip(cross, other, strict=True):
        ids = np.concatenate((a, b))
        for rows, ratio in ((a, share), (b, 1 - share)):
            w = index.train_weight[rows]
            index.train_weight[rows] = w * (len(ids) * ratio / w.sum())
        yield ids


def mixed_index(train, scores):
    """Keep complete CrossDocked groups and remine 16 DecoyDB mistakes per group."""
    n = train["cross_rows"]
    hard = decoy.mine(
        train["groups"][train["cross_groups"] :], train["label"], scores, "hard", None
    )
    selected = np.concatenate((np.arange(n), hard))
    return decoy.subset(train, selected), hard[train["label"][hard] == 0]


def evaluate(cross, valid, panels, cross_scores, decoy_scores):
    a = cross["index"].metrics(cross_scores)
    b = decoy.validation(panels, decoy_scores, valid["label"])
    return {
        "cross": a,
        "decoy": b,
        "top1": (a["top1"] + b["top1"]) / 2,
        "list_loss": (a["list_loss"] + b["list_loss"]) / 2,
    }


def calibration(root, data):
    """Use the exact two shortlists per system from the previous calibration."""
    with np.load(root / "reference.npz", allow_pickle=False) as reference:
        ids = reference["indices"]
        np.testing.assert_array_equal(data["label"][ids], reference["labels"])
    groups = data["groups"]
    lists = ids.reshape(2, len(groups), 5)
    for i, group in enumerate(groups):
        if (
            not np.array_equal(lists[0, i], group[:5])
            or not np.isin(lists[1, i], group).all()
            or len(np.unique(lists[1, i])) != 5
        ):
            raise ValueError("Incorrect calibration shortlist")
    raw = conv.model_arrays(root / "raw.npz", "cuda")
    z = decoy.score(raw, data)[ids]
    y = data["label"][ids]
    a, b = probability.fit_platt(z, y)
    with np.load(root / "raw.npz", allow_pickle=False) as f:
        np.savez(root / "tuned.npz", **probability.calibrated_model(f, a, b))
    np.savez(root / "calibration.npz", logits=z, labels=y, indices=ids)
    return {
        "groups": len(groups),
        "poses": len(ids),
        "scale": a,
        "intercept": b,
        "before": probability.metrics(z, y),
        "after": probability.metrics(a * z + b, y),
    }


def run(root, shard_count, epochs=4, batch=32):
    torch.manual_seed(28)
    torch.set_num_threads(3)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    folders = [root / "extra" / "shards" / f"{i:03d}" for i in range(shard_count)]
    if not folders or sorted((root / "extra" / "shards").glob("*/train.npz")) != [
        f / "train.npz" for f in folders
    ]:
        raise ValueError("Missing or unexpected training shard")
    files = [
        "fast.npz",
        "start.npz",
        "start_head.npz",
        "reference.npz",
        "cross/train.npz",
        "cross/valid.npz",
        "decoy/train.npz",
    ]
    files.extend((f / "train.npz").relative_to(root).as_posix() for f in folders)
    train, cross, valid, cal = load(root, folders)
    start = conv.model_arrays(root / "start.npz", "cuda")
    with np.load(root / "start_head.npz", allow_pickle=False) as head:
        pool = torch.tensor(head["pool"], device="cuda")
        w = torch.zeros_like(torch.tensor(head["weight"], device="cuda"))
        b = torch.zeros((), device="cuda")
    mean, scale = joint.moments(train["x"], start, pool)
    fast = valid["base"][:, 0].numpy()
    panels = decoy.slates(valid["groups"], fast)

    def assess(model):
        return evaluate(
            cross, valid, panels, decoy.score(model, cross), decoy.score(model, valid)
        )

    report = {
        "sha256": {p: conv.digest(root / p) for p in files},
        "cross_shares": RECIPES,
        "training": {
            "groups": len(train["groups"]),
            "poses": len(train["label"]),
            "positives": int(train["label"].sum()),
            "cross_groups": train["cross_groups"],
            "cross_rows": train["cross_rows"],
        },
        "cross_valid_groups": len(cross["index"].rows),
        "device": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "epochs": epochs,
        "batch": batch,
        "rates": RATES,
        "valid_groups": len(valid["groups"]),
        "controls": {
            "fast": evaluate(cross, valid, panels, cross["pred"][:, 0], fast),
            "start": assess(start),
        },
        "trials": [],
    }
    print("Training", report["training"], "Controls", report["controls"], flush=True)
    best = None
    initial_logits = decoy.score(start, train)
    for recipe, share in RECIPES.items():
        model = joint.Joint(start, w, b, pool, mean, scale, RATES)
        rng = np.random.default_rng(28)
        mined = set()
        for epoch in range(1, epochs + 1):
            logits = (
                initial_logits if epoch == 1 else decoy.score(model.folded(), train)
            )
            current, hard = mixed_index(train, logits)
            mined.update(hard.tolist())
            losses = [
                model.step(current, ids)
                for ids in batches(
                    current["index"], train["cross_groups"], batch, share, rng
                )
            ]
            result = assess(model.folded())
            result.update(
                recipe=recipe,
                epoch=epoch,
                loss=float(torch.stack(losses).mean()),
                unique_negatives=len(mined),
            )
            report["trials"].append(result)
            print(result, flush=True)
            key = (-round(result["top1"], 12), result["list_loss"])
            if best is None or key < best:
                best = key
                report["selected"] = result
                model.save(root)
    (root / "tuned.npz").replace(root / "raw.npz")
    report["calibration"] = calibration(root, cal)
    for name in ("raw", "tuned", "joint_head", "calibration"):
        report["sha256"][f"{name}.npz"] = conv.digest(root / f"{name}.npz")
    print(
        "Selected", report["selected"], "Calibration", report["calibration"], flush=True
    )
    (root / "selection.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--shards", type=int, required=True)
    args = p.parse_args()
    run(args.root, args.shards)
