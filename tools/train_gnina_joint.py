"""Jointly optimize the last GNINA convolution and a three-shell pose residual.

Run alongside train_gnina_conv.py on the CUDA host with only training and
validation caches. No changes are required in the MLX inference path.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

if __package__:
    from . import train_gnina_conv as conv
else:
    import train_gnina_conv as conv

# Adam learning rates for the fifth convolution and standardized head update.
RATES = {"slow": (5e-6, 2e-4), "moderate": (2e-5, 6e-4)}


def load_initial(root, device):
    fast = conv.model_arrays(root / "fast.npz", device)
    start = conv.model_arrays(root / "conv.npz", device)
    if fast.keys() != start.keys() or any(
        not torch.equal(fast[k], start[k]) for k in fast if k not in conv.TUNABLE
    ):
        raise ValueError("Expected a convolution-only starting checkpoint")
    with np.load(root / "rank_head.npz", allow_pickle=False) as head:
        if (
            head["fast_sha256"] != conv.digest(root / "fast.npz")
            or head["weight"].shape != (512,)
            or head["weight"][:128].any()
            or head["pool"].shape != (4, 216)
        ):
            raise ValueError(
                "Expected a radial head trained on the same fast checkpoint"
            )
        w = torch.as_tensor(head["weight"][128:].reshape(3, 128), device=device)
        b = torch.as_tensor(head["bias"], device=device)
        pool = torch.as_tensor(head["pool"][1:], device=device)
    return fast, start, w, b, pool


@torch.no_grad()
def moments(x, model, pool):
    """Training-only statistics from the initial convolution, kept fixed."""
    parts = []
    for batch in x.split(256):
        maps = F.conv3d(
            batch.to(pool.device),
            model["unit5_conv.weight"],
            model["unit5_conv.bias"],
            padding=1,
        )
        maps = F.relu(maps).flatten(2)
        parts.append((pool @ maps.transpose(1, 2)).to(x.device))
    std, mean = torch.std_mean(torch.cat(parts), dim=0, unbiased=False)
    return mean.to(pool.device), std.clamp_min(1e-4).to(pool.device)


def fold(model, w, b, pool):
    """Differentiable fold into the positive row. Always use the base row."""
    delta = (w.T @ pool).flatten()
    result = dict(model)
    for key, change in (("pose_output.weight", delta), ("pose_output.bias", b)):
        base = model[key]
        result[key] = torch.stack((base[0], base[1] + change))
    return result


class Joint:
    """Learn a residual in standardized units on top of the previous ranker."""

    def __init__(self, start, weight, bias, pool, mean, scale, rates):
        self.model = dict(start)
        self.w, self.b, self.pool = weight, bias, pool
        self.mean, self.scale = mean, scale
        for key in conv.TUNABLE:
            self.model[key] = start[key].detach().clone().requires_grad_()
        self.dw = torch.zeros_like(weight, requires_grad=True)
        self.db = torch.zeros_like(bias, requires_grad=True)
        self.optimizer = torch.optim.Adam(
            [
                {"params": [self.model[k] for k in conv.TUNABLE], "lr": rates[0]},
                {"params": [self.dw, self.db], "lr": rates[1]},
            ]
        )

    def head(self):
        update = self.dw / self.scale
        return self.w + update, self.b + self.db - (update * self.mean).sum()

    def folded(self):
        return fold(self.model, *self.head(), self.pool)

    def step(self, train, groups):
        idx, layout, pos, neg, weight = train["index"].batch(groups, train["x"].device)
        # Large caches can stay on the host. Only the current competition
        # and its labels have to be resident on the training device.
        device = self.w.device
        layout, pos, neg, weight = (t.to(device) for t in (layout, pos, neg, weight))
        self.optimizer.zero_grad(set_to_none=True)
        z, a = conv.predict(train["x"][idx].to(device), self.folded())
        base = train["base"][idx].to(device)
        ranking = conv.rank_loss(z, layout, pos, neg)
        mask = pos | neg
        aux = (
            0.15
            * F.binary_cross_entropy_with_logits(
                z, train["y"][idx].to(device), reduction="none"
            )
            + 0.02 * (z - base[:, 0]).square()
            + 4.0 * (a - base[:, 1]).square()
        )
        loss = ((ranking + (aux[layout] * mask).sum(1) / mask.sum(1)) * weight).mean()
        loss.backward()
        self.optimizer.step()
        return loss.detach()

    @torch.no_grad()
    def save(self, root):
        conv.export(self.folded(), root / "tuned.npz")
        w, b = self.head()
        np.savez(
            root / "joint_head.npz",
            weight=w.cpu().numpy(),
            bias=b.cpu().numpy(),
            pool=self.pool.cpu().numpy(),
        )


def run(root, epochs=8, batch_size=64):
    device = "cuda"
    torch.manual_seed(28)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    train, valid = [conv.load_data(root, split, device) for split in ("train", "valid")]
    for field in ("pocket_name", "group_name", "pose"):
        if set(train[field]) & set(valid[field]):
            raise ValueError(f"Overlapping {field}")
    fast, start, w, b, pool = load_initial(root, device)
    mean, scale = moments(train["x"], start, pool)
    controls = {
        "fast": fast,
        "convolution": start,
        "radial": fold(fast, w, b, pool),
        "combined": fold(start, w, b, pool),
    }
    validation = {k: conv.validate(m, valid) for k, m in controls.items()}
    print("Validation controls", validation, flush=True)
    index = train["index"]
    trials = []
    report = {
        "groups": len(index.rows),
        "pockets": index.pockets,
        "pairs": index.npairs,
        "poses": len(index.label),
        "negatives": index.negatives,
        "controls": validation,
        "rates": RATES,
        "trials": trials,
        "epochs": epochs,
        "batch_groups": batch_size,
        "device": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "sha256": {
            k: conv.digest(root / k)
            for k in ("train.npz", "valid.npz", "fast.npz", "conv.npz", "rank_head.npz")
        },
    }
    best = None
    for name, rates in RATES.items():
        joint = Joint(start, w, b, pool, mean, scale, rates)
        rng = np.random.default_rng(28)
        for epoch in range(1, epochs + 1):
            order = rng.permutation(len(index.rows))
            losses = [
                joint.step(train, order[i : i + batch_size])
                for i in range(0, len(order), batch_size)
            ]
            metrics = conv.validate(joint.folded(), valid)
            metrics.update(
                recipe=name, epoch=epoch, loss=float(torch.stack(losses).mean())
            )
            trials.append(metrics)
            print(metrics, flush=True)
            key = (-round(metrics["top1"], 12), metrics["list_loss"])
            if best is None or key < best:
                best = key
                report["selected"] = metrics
                joint.save(root)
    for name in ("joint_head.npz", "tuned.npz"):
        report["sha256"][name] = conv.digest(root / name)
    print("Selected", report["selected"], flush=True)
    (root / "selection.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
