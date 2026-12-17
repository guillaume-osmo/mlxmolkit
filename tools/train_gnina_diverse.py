"""Run matched joint fits with expanded, docked-only and balanced docked data."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

if __package__:
    from . import train_gnina_joint as joint
else:
    import train_gnina_joint as joint

conv = joint.conv


def docked_indices(data):
    """Select whole mixed-label competitions after removing minimized poses."""
    idx = np.flatnonzero(np.char.find(data["pose"], "_docked_") >= 0)
    _, inverse, counts = np.unique(
        data["group"][idx], return_inverse=True, return_counts=True
    )
    pos = np.bincount(inverse, weights=data["label"][idx])
    result = idx[((pos > 0) & (pos < counts))[inverse]]
    if not len(result):
        raise ValueError("No mixed docked groups")
    return result


def docked(data):
    idx = docked_indices(data)
    keys = ("x", "base", "y", "label", "group", "group_name", "pocket", "pred")
    result = {k: data[k][idx] for k in keys}
    result["index"] = conv.GroupIndex(result)
    return result


def balanced(data, sampling):
    index = copy.copy(data["index"])
    names = data["group_name"][index.rows[:, 0]]
    weights = sampling["weight"]
    if (
        not np.array_equal(names, sampling["group_name"])
        or weights.shape != names.shape
        or not np.isfinite(weights).all()
        or not (weights > 0).all()
        or not np.isclose(weights.mean(), 1)
    ):
        raise ValueError("Mismatched training groups or weights")
    index.train_weight = weights
    return dict(data, index=index)


def summary(data):
    index = data["index"]
    return {
        "groups": len(index.rows),
        "pockets": index.pockets,
        "pairs": index.npairs,
        "poses": len(index.label),
        "negatives": index.negatives,
    }


def run(root, epochs=8, batch_size=64):
    torch.manual_seed(28)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(3)
    train = conv.load_data(root, "train", "cpu")
    valid = conv.load_data(root, "valid", "cpu")
    for field in ("pocket_name", "group_name", "pose"):
        if set(train[field]) & set(valid[field]):
            raise ValueError(f"Overlapping {field}")
    fast, start, w, b, pool = joint.load_initial(root, "cuda")
    selected_valid = docked(valid)
    short = docked(train)
    with np.load(root / "sampling.npz", allow_pickle=False) as sampling:
        weighted = balanced(short, sampling)
    arms = {"full": train, "docked": short, "balanced": weighted}

    def evaluate(model):
        metrics = conv.validate(model, selected_valid)
        metrics["full_valid"] = conv.validate(model, valid)
        return metrics

    rates = joint.RATES["moderate"]
    inputs = ("train", "valid", "sampling", "fast", "conv", "rank_head")
    report = {
        "training": {k: summary(data) for k, data in arms.items()},
        "validation": summary(selected_valid),
        "controls": {
            "fast": evaluate(fast),
            "initial": evaluate(joint.fold(start, w, b, pool)),
        },
        "rates": rates,
        "trials": [],
        "epochs": epochs,
        "batch_groups": batch_size,
        "device": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "sha256": {f"{k}.npz": conv.digest(root / f"{k}.npz") for k in inputs},
    }
    print(report, flush=True)
    best = None
    for name, data in arms.items():
        mean, scale = joint.moments(data["x"], start, pool)
        model = joint.Joint(start, w, b, pool, mean, scale, rates)
        rng = np.random.default_rng(28)
        for epoch in range(1, epochs + 1):
            order = rng.permutation(len(data["index"].rows))
            losses = [
                model.step(data, order[i : i + batch_size])
                for i in range(0, len(order), batch_size)
            ]
            result = evaluate(model.folded())
            result.update(
                recipe=name, epoch=epoch, loss=float(torch.stack(losses).mean())
            )
            report["trials"].append(result)
            print(name, epoch, result["top1"], result["list_loss"], flush=True)
            key = (-round(result["top1"], 12), result["list_loss"])
            if best is None or key < best:
                best = key
                report["selected"] = result
                model.save(root)
    report["peak_cuda_bytes"] = torch.cuda.max_memory_allocated()
    for name in ("joint_head.npz", "tuned.npz"):
        report["sha256"][name] = conv.digest(root / name)
    (root / "selection.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print("Selected", report["selected"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
