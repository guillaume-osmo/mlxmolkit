"""Fine-tune the final 3D convolution on complete CrossDocked pose groups.

Only the training and validation caches are needed. The export retains the
original converted weight layout for inference on MLX.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

if __package__:
    from .gnina_tune_features import digest, model_arrays, predict
else:
    from gnina_tune_features import digest, model_arrays, predict

TUNABLE = ("unit5_conv.weight", "unit5_conv.bias")
# Learning rate, affinity and logit anchor strengths. Both start from fast.
RECIPES = {"conservative": (4e-5, 4.0, 0.08), "standard": (1e-4, 1.0, 0.02)}


class GroupIndex:
    """Pad only the scalar score lists. Never convolve padding poses."""

    def __init__(self, data):
        group, label = data["group"], data["label"]
        _, first, inverse, counts = np.unique(
            group, return_index=True, return_inverse=True, return_counts=True
        )
        if not len(counts) or not np.isin(label, [0, 1]).all():
            raise ValueError("Missing or invalid labels")
        positive = np.bincount(inverse, weights=label)
        if (positive == 0).any() or (positive == counts).any():
            raise ValueError("Every training or validation group needs both labels")
        if not np.array_equal(data["pocket"][first][inverse], data["pocket"]):
            raise ValueError("Group crosses pockets")
        _, p, n = np.unique(
            data["pocket"][first], return_inverse=True, return_counts=True
        )
        self.train_weight = 1 / np.sqrt(n[p])
        self.train_weight /= self.train_weight.mean()
        self.valid_weight = 1 / (len(n) * n[p])
        self.rows = np.full((len(counts), max(counts)), -1, dtype=np.int64)
        offset = np.arange(len(group)) - np.repeat(counts.cumsum() - counts, counts)
        self.rows[np.repeat(np.arange(len(counts)), counts), offset] = np.argsort(
            group, kind="stable"
        )
        self.npairs = int(positive @ (counts - positive))
        self.negatives = int((counts - positive).sum())
        self.multiple_negatives = int((counts - positive > 1).sum())
        self.pockets = len(n)
        self.label = label

    def batch(self, groups, device):
        rows = self.rows[groups]
        mask = rows >= 0
        indices = rows[mask]
        # Index -1 in the padded list is replaced with the first actual
        # position. Both masks below then exclude it from all objectives.
        layout = np.where(mask, mask.cumsum().reshape(mask.shape) - 1, 0)
        good = self.label[rows].astype(bool)
        arrays = (
            indices,
            layout,
            mask & good,
            mask & ~good,
            self.train_weight[groups].astype("f"),
        )
        return tuple(torch.as_tensor(x, device=device) for x in arrays)

    def metrics(self, scores):
        valid = self.rows >= 0
        positive = self.label[self.rows].astype(bool) & valid
        z = np.where(valid, scores[self.rows], -np.inf).astype(float)
        hits = positive[np.arange(len(z)), z.argmax(axis=1)]
        loss = np.logaddexp.reduce(z, axis=1) - np.logaddexp.reduce(
            np.where(positive, z, -np.inf), axis=1
        )
        return {
            "top1": float(self.valid_weight @ hits),
            "list_loss": float(self.valid_weight @ loss),
            "hits": int(hits.sum()),
        }


def rank_loss(scores, layout, positive, negative):
    """Give half the rank loss to the current hardest negative in each complex."""
    z = scores[layout]
    high_negative = z.masked_fill(~negative, -torch.inf).amax(1)
    high_positive = z.masked_fill(~positive, -torch.inf).amax(1)
    hard = F.softplus(high_negative - high_positive + 0.5)
    pairs = negative[:, :, None] & positive[:, None, :]
    gap = z[:, :, None] - z[:, None, :]
    pair = (F.softplus(gap) * pairs).sum((1, 2)) / pairs.sum((1, 2))
    return 0.5 * (pair + hard)


def load_data(root, split, device):
    with np.load(root / (split + "_frozen.npz"), allow_pickle=False) as archive:
        if archive["base_sha256"] != digest(root / "fast.npz") or archive[
            "source_sha256"
        ] != digest(root / (split + ".npz")):
            raise ValueError(f"Inconsistent cached features for {split}")
        data = dict(archive)
    x = torch.as_tensor(data.pop("features"), device=device)
    if x.shape != (len(data["label"]), 64, 6, 6, 6):
        raise ValueError("Incorrect feature shape")
    data["index"] = GroupIndex(data)
    data["x"] = x
    data["base"] = torch.as_tensor(data["pred"], device=device)
    data["y"] = torch.as_tensor(data["label"], device=device, dtype=torch.float32)
    return data


def export(model, path):
    arrays = {}
    for key, value in model.items():
        a = value.detach().cpu().numpy()
        if a.ndim == 5:
            a = a.transpose(0, 2, 3, 4, 1)
        if not np.isfinite(a).all():
            raise ValueError("Nonfinite weights")
        arrays[key] = np.ascontiguousarray(a)
    np.savez(path, **arrays)


@torch.no_grad()
def validate(model, valid):
    device = model["unit5_conv.weight"].device
    parts = [
        torch.stack(predict(x.to(device), model), dim=1) for x in valid["x"].split(256)
    ]
    output = torch.cat(parts).cpu().numpy()
    if not np.isfinite(output).all():
        raise ValueError("Nonfinite validation predictions")
    metrics = valid["index"].metrics(output[:, 0])
    metrics["affinity_mae"] = float(np.abs(output[:, 1] - valid["pred"][:, 1]).mean())
    return metrics


def run(root, epochs=10, batch_size=64):
    device = "cuda"
    torch.manual_seed(28)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    train, valid = [load_data(root, s, device) for s in ("train", "valid")]
    for field in ("pocket_name", "group_name", "pose"):
        if set(train[field]) & set(valid[field]):
            raise ValueError(f"Overlapping {field}")
    frozen = model_arrays(root / "fast.npz", device)
    groups = train["index"]
    trials = []
    report = {
        "groups": len(groups.rows),
        "pockets": groups.pockets,
        "pairs": groups.npairs,
        "poses": len(groups.label),
        "negatives": groups.negatives,
        "multiple_negatives": groups.multiple_negatives,
        "fast": validate(frozen, valid),
        "trials": trials,
        "epochs": epochs,
        "batch_groups": batch_size,
        "device": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "sha256": {
            key: digest(root / key) for key in ("train.npz", "valid.npz", "fast.npz")
        },
    }
    print("fast", report["fast"], "training groups", report["groups"], flush=True)
    best = None
    for name, (lr, affinity_weight, pose_weight) in RECIPES.items():
        model = dict(frozen)
        for key in TUNABLE:
            model[key] = frozen[key].clone().requires_grad_()
        opt = torch.optim.Adam([model[k] for k in TUNABLE], lr=lr)
        rng = np.random.default_rng(28)
        for epoch in range(1, epochs + 1):
            order = rng.permutation(len(groups.rows))
            losses = []
            for start in range(0, len(order), batch_size):
                idx, layout, pos, neg, weight = groups.batch(
                    order[start : start + batch_size], device
                )
                z, a = predict(train["x"][idx], model)
                baseline = train["base"][idx]
                ranking = rank_loss(z, layout, pos, neg)
                # Average auxiliary penalties within each complex so a long
                # list cannot dominate the step simply by having more poses.
                aux = (
                    0.15
                    * F.binary_cross_entropy_with_logits(
                        z, train["y"][idx], reduction="none"
                    )
                    + pose_weight * (z - baseline[:, 0]).square()
                    + affinity_weight * (a - baseline[:, 1]).square()
                )
                mask = pos | neg
                per_group = (aux[layout] * mask).sum(1) / mask.sum(1)
                loss = ((ranking + per_group) * weight).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                losses.append(loss.detach())
            result = validate(model, valid)
            result.update(
                recipe=name, epoch=epoch, loss=float(torch.stack(losses).mean())
            )
            trials.append(result)
            print(result, flush=True)
            # Round only for ties between identical pocket-weighted hit counts.
            key = (-round(result["top1"], 12), result["list_loss"])
            if best is None or key < best:
                best = key
                report["selected"] = result
                export(model, root / "tuned.npz")
    report["sha256"]["tuned.npz"] = digest(root / "tuned.npz")
    print("selected", report["selected"], flush=True)
    (root / "selection.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    run(args.root)
