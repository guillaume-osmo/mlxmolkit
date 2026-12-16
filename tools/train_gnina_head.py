"""Fit a residual pose head on cached fast features and select by validation log loss."""

import argparse
import json
from pathlib import Path

import numpy as np


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    for key in ("fast", "crossdock"):
        data[key] = data[key][:, 1] - data[key][:, 0]
    return data


def loss(z, y):
    return float((np.logaddexp(0, z) - y * z).mean())


def predict(data, head):
    weight, bias = head
    return data["fast"] + data["features"] @ weight + bias


def fit(train, device, alpha, penalty):
    """One shared coefficient per final convolution channel, plus an intercept."""
    import torch
    from torch.nn import functional as F

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    x = tensor(train["features"])
    mean = x.mean(0)
    scale = x.std(0, unbiased=False).clamp_min(1e-4)
    x = (x - mean) / scale
    base = tensor(train["fast"])
    teacher = (base.sigmoid() + tensor(train["crossdock"]).sigmoid()) / 2
    target = (1 - alpha) * tensor(train["label"]) + alpha * teacher
    w = torch.zeros(x.shape[1], device=device, requires_grad=True)
    b = torch.zeros((), device=device, requires_grad=True)
    optimizer = torch.optim.LBFGS([w, b], max_iter=80, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        logits = base + x @ w + b
        value = (
            F.binary_cross_entropy_with_logits(logits, target)
            + 0.5 * penalty * w.square().sum()
        )
        value.backward()
        return value

    optimizer.step(closure)
    coef = w.detach() / scale
    return coef.cpu().numpy(), float((b.detach() - mean @ coef).item())


def export(source, path, head):
    """Fold the linear correction into the positive logit. Leave affinity unchanged."""
    with np.load(source, allow_pickle=False) as archive:
        model = dict(archive)
    weight, bias = head
    model["pose_output.weight"][1] += np.repeat(weight / 216, 216)
    model["pose_output.bias"][1] += bias
    np.savez(path, **model)


def evaluate(data, scores):
    from collections import defaultdict

    from sklearn.metrics import roc_auc_score

    y = data["label"]
    groups = defaultdict(list)
    for i, name in enumerate(data["group"]):
        groups[name].append(i)
    metrics = {}
    hits = {}
    pockets = []
    for ids in groups.values():
        pockets.append(data["pocket"][ids[0]])
    unique, indices = np.unique(pockets, return_inverse=True)

    def by_pocket(a):
        return np.bincount(indices, weights=a) / np.bincount(indices)

    for name, z in scores.items():
        hits[name] = by_pocket([y[ii[np.argmax(z[ii])]] for ii in groups.values()])
        metrics[name] = {
            "auc": float(roc_auc_score(y, z)),
            "logloss": loss(z, y),
            "macro_top1": float(hits[name].mean()),
        }
    delta = hits["candidate"] - hits["fast"]
    draws = np.random.default_rng(27).choice(delta, (5000, len(delta))).mean(axis=1)
    return {
        "rows": len(y),
        "groups": len(groups),
        "pockets": len(unique),
        "positive": int(y.sum()),
        "metrics": metrics,
        "candidate_minus_fast_macro_top1": float(delta.mean()),
        "pocket_bootstrap_95": np.quantile(draws, [0.025, 0.975]).tolist(),
    }


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(1)
    root = args.root
    train, valid = [load(root / (s + ".npz")) for s in ("train", "valid")]
    if set(train["pocket"]) & set(valid["pocket"]):
        raise ValueError("Training/validation overlap")
    trials = {}
    heads = {}
    for alpha in (0.0, 0.5):
        for penalty in (1.0, 0.1, 0.01):
            name = f"soft={alpha},l2={penalty}"
            heads[name] = fit(train, args.device, alpha, penalty)
            trials[name] = loss(predict(valid, heads[name]), valid["label"])
    best = min(trials, key=trials.get)
    head = heads[best]
    if not np.isfinite(list(trials.values())).all():
        raise ValueError("Nonfinite validation loss")
    export(root / "fast.npz", root / "candidate.npz", head)
    report = {
        "device": args.device,
        "train": len(train["label"]),
        "validation": len(valid["label"]),
        "validation_losses": trials,
        "fast_validation_loss": loss(valid["fast"], valid["label"]),
        "selected": best,
    }
    test = load(root / "test.npz")
    if (set(train["pocket"]) | set(valid["pocket"])) & set(test["pocket"]):
        raise ValueError("Test overlap")
    ensemble = (
        np.exp(-np.logaddexp(0, -test["fast"]))
        + np.exp(-np.logaddexp(0, -test["crossdock"]))
    ) / 2
    ensemble = np.clip(ensemble, 1e-7, 1 - 1e-7)
    scores = {
        "fast": test["fast"],
        "crossdock": test["crossdock"],
        "blend": np.log(ensemble) - np.log1p(-ensemble),
        "candidate": predict(test, head),
    }
    report["test"] = evaluate(test, scores)
    report["test"]["chance_macro_top1"] = evaluate_chance(test)
    np.savez(root / "head.npz", weight=head[0], bias=head[1])
    text = json.dumps(report, indent=2, allow_nan=False)
    (root / "results.json").write_text(text + "\n")
    print(text)


def evaluate_chance(data):
    _group, idx = np.unique(data["group"], return_inverse=True)
    frac = np.bincount(idx, weights=data["label"]) / np.bincount(idx)
    _, first = np.unique(data["group"], return_index=True)
    _, p = np.unique(data["pocket"][first], return_inverse=True)
    return float((np.bincount(p, weights=frac) / np.bincount(p)).mean())


if __name__ == "__main__":
    main()
