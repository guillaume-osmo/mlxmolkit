"""Mine DecoyDB negatives, select on distinct proteins, calibrate once after selection."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

if __package__:
    from . import gnina_probability as probability
    from . import train_gnina_joint as joint
else:
    import gnina_probability as probability
    import train_gnina_joint as joint

conv = joint.conv
RECIPES = ("hard", "mixed")
INPUTS = ("train", "fast", "initial", "initial_head")


def competitions(group):
    order = np.argsort(group, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(group[order])) + 1)


def mine(groups, labels, logits, recipe, rng):
    """Use all positives with the highest-scoring false poses or a wider sample."""
    if recipe not in RECIPES:
        raise ValueError("Unknown negative mining strategy")
    selected = []
    for g in groups:
        neg, pos = g[labels[g] == 0], g[labels[g] == 1]
        if not len(pos) or not len(neg):
            raise ValueError("Expected both classes in every training group")
        rank = neg[np.argsort(-logits[neg], kind="stable")]
        if recipe == "hard":
            chosen = rank[:16]
        else:
            # Input rows are in Vina order. Retain its first four mistakes too.
            top = np.union1d(rank[:8], neg[:4])
            rest = np.setdiff1d(neg, top)
            chosen = np.r_[top, rng.permutation(rest)[: 16 - len(top)]]
        selected.append(np.union1d(pos, chosen))
    return np.concatenate(selected)


def slates(groups, fast):
    """Two fixed five-pose shortlists per complex. No label filtering."""
    if not groups or any(len(g) < 5 for g in groups):
        raise ValueError("Need five or more poses per system")
    vina = np.stack([g[:5] for g in groups])
    cnn = np.stack([g[np.argsort(-fast[g], kind="stable")[:5]] for g in groups])
    return np.stack((vina, cnn))


def validation(panels, scores, labels):
    z, y = scores[panels], labels[panels].astype(bool)
    hits = np.take_along_axis(y, z.argmax(axis=2, keepdims=True), axis=2)
    available = y.any(axis=2)
    if not available.any():
        raise ValueError("No positive validation poses")
    pos = np.where(y, z, -np.inf)
    loss = np.logaddexp.reduce(
        z[available].astype(float), axis=1
    ) - np.logaddexp.reduce(pos[available].astype(float), axis=1)
    return {
        "hits": int(hits.sum()),
        "top1": float(hits.mean()),
        "list_loss": float(loss.mean()),
        "vina_hits": int(hits[0].sum()),
        "fast_hits": int(hits[1].sum()),
    }


def load(root):
    with np.load(root / "train.npz", allow_pickle=False) as f:
        role = f["role"]
    with np.load(root / "train_frozen.npz", allow_pickle=False) as cache:
        if cache["source_sha256"] != conv.digest(root / "train.npz") or cache[
            "base_sha256"
        ] != conv.digest(root / "fast.npz"):
            raise ValueError("Mismatched feature cache")
        arrays = dict(cache)
    if set(role) != {"train", "valid", "calibration"} or len(role) != len(
        arrays["group"]
    ):
        raise ValueError("Invalid partition")
    seen = set()
    data = {}
    for name in ("train", "valid", "calibration"):
        idx = np.flatnonzero(role == name)
        ids = set(arrays["group_name"][idx])
        if seen & ids:
            raise ValueError("Overlapping complexes")
        seen.update(ids)
        d = {k: arrays[k][idx] for k in ("group", "pocket", "label")}
        d["x"] = torch.from_numpy(arrays["features"][idx])
        d["base"] = torch.from_numpy(arrays["pred"][idx])
        d["y"] = torch.from_numpy(d["label"]).float()
        d["groups"] = competitions(d["group"])
        data[name] = d
    return data


@torch.no_grad()
def score(model, data):
    parts = [conv.predict(x.cuda(), model)[0].cpu() for x in data["x"].split(192)]
    result = torch.cat(parts).numpy()
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite predictions")
    return result


def subset(data, ids):
    # Build the grouped loss on just the mined subset, without copying the grids.
    index = conv.GroupIndex({k: data[k][ids] for k in ("group", "pocket", "label")})
    index.rows = np.where(index.rows >= 0, ids[index.rows], -1)
    index.label = data["label"]
    return dict(data, index=index)


def run(root, epochs=6, batch=12):
    torch.manual_seed(28)
    torch.set_num_threads(3)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    data = load(root)
    train, valid = data["train"], data["valid"]
    start = conv.model_arrays(root / "initial.npz", "cuda")
    with np.load(root / "initial_head.npz", allow_pickle=False) as head:
        pool = torch.tensor(head["pool"], device="cuda")
        w = torch.zeros_like(torch.tensor(head["weight"], device="cuda"))
        b = torch.zeros((), device="cuda")
    mean, scale = joint.moments(train["x"], start, pool)
    fast = valid["base"][:, 0].numpy()
    panels = slates(valid["groups"], fast)

    def evaluate(z):
        return validation(panels, z, valid["label"])

    report = {
        "sha256": {f"{s}.npz": conv.digest(root / f"{s}.npz") for s in INPUTS},
        "device": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "epochs": epochs,
        "batch": batch,
        "rates": joint.RATES["slow"],
        "valid_groups": len(valid["groups"]),
        "controls": {"fast": evaluate(fast), "initial": evaluate(score(start, valid))},
        "trials": [],
    }
    print("Controls", report["controls"], flush=True)
    best = None
    initial_logits = score(start, train)
    for recipe in RECIPES:
        model = joint.Joint(start, w, b, pool, mean, scale, joint.RATES["slow"])
        rng = np.random.default_rng(28)
        sampling = np.random.default_rng(28)
        mined = set()
        for epoch in range(1, epochs + 1):
            logits = initial_logits if epoch == 1 else score(model.folded(), train)
            ids = mine(train["groups"], train["label"], logits, recipe, sampling)
            mined.update(ids[train["label"][ids] == 0].tolist())
            current = subset(train, ids)
            order = rng.permutation(len(train["groups"]))
            losses = [
                model.step(current, order[i : i + batch])
                for i in range(0, len(order), batch)
            ]
            result = evaluate(score(model.folded(), valid))
            result.update(
                recipe=recipe,
                epoch=epoch,
                loss=float(torch.stack(losses).mean()),
                unique_negatives=len(mined),
            )
            report["trials"].append(result)
            print(result, flush=True)
            key = (-result["hits"], result["list_loss"])
            if best is None or key < best:
                best = key
                report["selected"] = result
                model.save(root)
    (root / "tuned.npz").replace(root / "raw.npz")
    raw = conv.model_arrays(root / "raw.npz", "cuda")
    cal = data["calibration"]
    lists = slates(cal["groups"], cal["base"][:, 0].numpy()).ravel()
    z = score(raw, cal)[lists]
    y = cal["label"][lists]
    a, bias = probability.fit_platt(z, y)
    with np.load(root / "raw.npz", allow_pickle=False) as arrays:
        calibrated = probability.calibrated_model(arrays, a, bias)
    np.savez(root / "tuned.npz", **calibrated)
    np.savez(root / "calibration.npz", logits=z, labels=y, indices=lists)
    report["calibration"] = {
        "scale": a,
        "intercept": bias,
        "groups": len(cal["groups"]),
        "poses": len(lists),
        "before": probability.metrics(z, y),
        "after": probability.metrics(a * z + bias, y),
    }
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
    run(p.parse_args().root)
