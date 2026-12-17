"""Select one GNINA logit blend on validation, then calibrate and export it."""

import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import train_gnina_mix as mix
    from .gnina_ensemble_export import combine
    from .gnina_ensemble_scores import INPUTS, validation_rows
else:
    import train_gnina_mix as mix
    from gnina_ensemble_export import combine
    from gnina_ensemble_scores import INPUTS, validation_rows

digest = mix.conv.digest
prob = mix.probability
FILES = (*INPUTS, "previous_cal", "joint_cal", "validation")


def arrays(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def select(cross, decoy, x, d):
    """Each source has half the vote. Endpoints serve as controls."""
    panels = mix.decoy.slates(decoy["groups"], d[:, 0])

    def evaluate(a, b):
        return mix.evaluate(cross, decoy, panels, a, b)

    fast = evaluate(x[:, 0], d[:, 0])
    trials = []

    def blend(scores, w):
        return (1 - w) * scores[:, 1] + w * scores[:, 2]

    for step in range(11):
        w = step / 10
        trials.append(dict(weight=w, **evaluate(blend(x, w), blend(d, w))))

    def key(row):
        return (
            -round(row["top1"], 12),
            row["list_loss"],
            abs(row["weight"] - 0.5),
            row["weight"],
        )

    return {
        "fast": fast,
        "trials": trials,
        "selected": min(trials[1:-1], key=key),
        "best_including_singles": min(trials, key=key),
    }


def calibration(data, previous, joint, weight):
    """Both member caches contain raw CUDA logits on the original shortlists."""
    mask = data["role"] == "calibration"
    groups = mix.decoy.competitions(data["group"][mask])
    labels = data["label"][mask]
    ids = previous["indices"]
    if (
        not np.issubdtype(ids.dtype, np.integer)
        or ids.shape != (10 * len(groups),)
        or ids.min() < 0
        or ids.max() >= len(labels)
        or not np.array_equal(ids, joint["indices"])
    ):
        raise ValueError("Calibration indices differ")
    for lists, g in zip(
        ids.reshape(2, len(groups), 5).transpose(1, 0, 2), groups, strict=True
    ):
        if (
            not np.array_equal(lists[0], g[:5])
            or len(np.unique(lists[1])) != 5
            or not np.isin(lists[1], g).all()
        ):
            raise ValueError("Calibration shortlist mismatch")
    y = labels[ids]
    for source in (previous, joint):
        if source["logits"].shape != y.shape or not np.array_equal(source["labels"], y):
            raise ValueError("Calibration labels differ")
    z = (1 - weight) * previous["logits"].astype(float) + weight * joint[
        "logits"
    ].astype(float)
    a, b = prob.fit_platt(z, y)
    return {
        "scale": a,
        "intercept": b,
        "groups": len(groups),
        "poses": len(ids),
        "before": prob.metrics(z, y),
        "after": prob.metrics(a * z + b, y),
    }


def check_members(hashes, previous, joint):
    """Bind raw logits to the member that produced them and to the same split."""
    for name, manifest, path in (
        ("previous", previous, "train.npz"),
        ("joint", joint, "decoy/train.npz"),
    ):
        for local, original in (
            (name + ".npz", "raw.npz"),
            (name + "_cal.npz", "calibration.npz"),
            ("decoy.npz", path),
            ("fast.npz", "fast.npz"),
        ):
            if hashes[local] != manifest[original]:
                raise ValueError(f"Member digest mismatch for {local}")
    if (
        hashes["cross.npz"] != joint["cross/valid.npz"]
        or hashes["previous.npz"] != joint["start.npz"]
    ):
        raise ValueError("Mismatched CrossDocked split or initialization")


def fit(root):
    hashes = {name + ".npz": digest(root / (name + ".npz")) for name in FILES}
    check_members(
        hashes,
        json.loads((root / "previous.json").read_text())["sha256"],
        json.loads((root / "joint.json").read_text())["sha256"],
    )
    cache = arrays(root / "validation.npz")
    for k in INPUTS:
        if hashes[k + ".npz"] != cache[k + "_sha256"]:
            raise ValueError("Stale validation predictions for " + k)
    members = [arrays(root / (k + ".npz")) for k in ("previous", "joint")]

    def data(source):
        with np.load(root / (source + ".npz"), allow_pickle=False) as f:
            cols = ("group", "pocket", "label", "role" if source == "decoy" else "pose")
            packed = {k: f[k] for k in cols}
        ids = validation_rows(packed, source)
        scores = cache[source + "_scores"]
        if (
            not np.array_equal(ids, cache[source + "_ids"])
            or scores.shape != (len(ids), 3)
            or not np.isfinite(scores).all()
        ):
            raise ValueError("Invalid validation score cache")
        valid = {k: v[ids] for k, v in packed.items()}
        return packed, valid, scores.astype(float)

    _, cross, x = data("cross")
    packed, decoy, d = data("decoy")
    cross["index"] = mix.conv.GroupIndex(cross)
    decoy["groups"] = mix.decoy.competitions(decoy["group"])
    report = select(cross, decoy, x, d)
    w = report["selected"]["weight"]
    raw = combine(*members, w)
    cal = calibration(
        packed, arrays(root / "previous_cal.npz"), arrays(root / "joint_cal.npz"), w
    )
    report.update(
        calibration=cal,
        sha256=hashes,
        device=str(cache["device"]),
        torch_version=str(cache["torch_version"]),
        batch=int(cache["batch"]),
        cross_groups=len(cross["index"].rows),
        decoy_groups=len(decoy["groups"]),
    )
    return report, raw


def verify(origin, report):
    """Recompute every validation score summary and check the selected tensors."""
    expected, raw = fit(origin)
    for k in ("raw.npz", "tuned.npz"):
        expected["sha256"][k] = digest(origin / k)

    def check(x, y):
        if isinstance(x, dict):
            if not isinstance(y, dict) or x.keys() != y.keys():
                raise ValueError("Inconsistent ensemble manifest")
            for k in x:
                check(x[k], y[k])
        elif isinstance(x, list):
            for a, b in zip(x, y, strict=True):
                check(a, b)
        elif isinstance(x, float):
            if not np.isclose(x, y, rtol=0, atol=1e-9):
                raise ValueError("Incorrect fit statistic")
        elif x != y:
            raise ValueError("Incorrect fit manifest or checksum")

    check(expected, report)
    cal = report["calibration"]
    tuned = prob.calibrated_model(raw, cal["scale"], cal["intercept"])
    for name, model in (("raw", raw), ("tuned", tuned)):
        saved = arrays(origin / (name + ".npz"))
        if model.keys() != saved.keys() or any(
            not np.array_equal(saved[k], v) or saved[k].dtype != v.dtype
            for k, v in model.items()
        ):
            raise ValueError("Invalid exported parameters")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()
    root = args.root
    path = root / "selection.json"
    if args.verify_only:
        verify(root, json.loads(path.read_text()))
        print("Verified member weights, validation, calibration and export")
        return
    report, raw = fit(root)
    cal = report["calibration"]
    tuned = prob.calibrated_model(raw, cal["scale"], cal["intercept"])
    for k, model in (("raw.npz", raw), ("tuned.npz", tuned)):
        np.savez(root / k, **model)
        report["sha256"][k] = digest(root / k)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["selected"], cal)


if __name__ == "__main__":
    main()
