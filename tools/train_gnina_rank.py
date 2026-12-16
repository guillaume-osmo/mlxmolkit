"""Fit a residual pose ranker using only train.npz and valid.npz on a CUDA host."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_split(path):
    with np.load(path, allow_pickle=False) as archive:
        data = {
            k: archive[k]
            for k in (
                "fast",
                "features",
                "group",
                "label",
                "pocket",
                "pool",
                "pose",
                "fast_sha256",
            )
        }
    n = len(data["label"])
    x, base, pool = data["features"], data["fast"], data["pool"]
    if (
        not n
        or x.shape != (n, 512)
        or base.shape != (n, 2)
        or pool.shape != (4, 216)
        or any(data[k].shape != (n,) for k in ("label", "group", "pocket", "pose"))
        or not all(np.isfinite(a).all() for a in (x, base, pool))
        or not np.isin(data["label"], (0, 1)).all()
        or not np.allclose(pool.sum(axis=1), 1)
        or len(set(data["pose"])) != n
    ):
        raise ValueError(f"Invalid ranking cache: {path}")
    data["fast"] = base[:, 1].astype(float) - base[:, 0]
    return data


def check_split(a, b):
    if a["fast_sha256"] != b["fast_sha256"] or not np.array_equal(a["pool"], b["pool"]):
        raise ValueError("Incompatible frozen features")
    for field in ("pocket", "group", "pose"):
        if set(a[field]) & set(b[field]):
            raise ValueError(f"Shared {field} between splits")


class Groups:
    """Weight pockets equally, then complexes equally within each pocket."""

    def __init__(self, data):
        mapping = {}
        for i, name in enumerate(data["group"]):
            mapping.setdefault(name, []).append(i)
        self.rows = list(mapping.values())
        self.label = data["label"]
        self.pos, self.neg = [], []
        pair_group = []
        pockets = []
        for g, rows in enumerate(self.rows):
            if len(set(data["pocket"][rows])) != 1:
                raise ValueError("Group spans multiple pockets")
            pockets.append(data["pocket"][rows[0]])
            pos = [i for i in rows if self.label[i]]
            neg = [i for i in rows if not self.label[i]]
            if not pos or not neg:
                raise ValueError("Ranking requires both labels within every group")
            for i in pos:
                for j in neg:
                    self.pos.append(i)
                    self.neg.append(j)
                    pair_group.append(g)
        unique, idx, counts = np.unique(
            pockets, return_inverse=True, return_counts=True
        )
        self.npockets = len(unique)
        self.weight = 1.0 / (len(unique) * counts[idx])
        self.pair_weight = (self.weight / np.bincount(pair_group))[pair_group]

    def metrics(self, z):
        """Pocket-averaged Top-1 and negative log probability of choosing a hit."""
        logloss = []
        hits = []
        for rows in self.rows:
            scores = z[rows]
            labels = self.label[rows].astype(bool)
            hits.append(labels[scores.argmax()])
            logloss.append(
                np.logaddexp.reduce(scores) - np.logaddexp.reduce(scores[labels])
            )
        return {
            "top1": float(self.weight @ hits),
            "list_loss": float(self.weight @ logloss),
        }

    def objective(self, kind, device):
        import torch

        if kind == "pair":
            i = torch.tensor(self.pos, device=device)
            j = torch.tensor(self.neg, device=device)
            w = torch.as_tensor(self.pair_weight, device=device)

            def pair(z):
                return w @ torch.nn.functional.softplus(z[j] - z[i])

            return pair
        if kind != "list":
            raise ValueError("Unknown ranking objective")
        # The dummy -inf logit pads lists without contributing to either sum.
        dummy = len(self.label)
        all_rows = np.full((len(self.rows), max(map(len, self.rows))), dummy)
        positive = all_rows.copy()
        for k, rows in enumerate(self.rows):
            all_rows[k, : len(rows)] = rows
            positive[k, : len(rows)] = np.where(self.label[rows], rows, dummy)
        all_idx = torch.as_tensor(all_rows, device=device)
        pos_idx = torch.as_tensor(positive, device=device)
        weights = torch.as_tensor(self.weight, device=device)

        def list_loss(z):
            padded = torch.cat((z, z.new_full((1,), -torch.inf)))
            return weights @ (
                padded[all_idx].logsumexp(1) - padded[pos_idx].logsumexp(1)
            )

        return list_loss


def intercept(scores, positive_rate):
    """Ranking leaves a constant unidentified. Match the training hit rate."""
    lo, hi = -scores.max() - 50.0, -scores.min() + 50.0
    for _ in range(64):
        mid = (lo + hi) * 0.5
        if np.exp(-np.logaddexp(0, -scores - mid)).mean() < positive_rate:
            lo = mid
        else:
            hi = mid
    return float((lo + hi) * 0.5)


def fit(data, groups, device, basis, kind, penalty):
    import torch

    columns = {"global": slice(0, 128), "radial": slice(128, 512)}[basis]
    x = torch.as_tensor(
        data["features"][:, columns], dtype=torch.float64, device=device
    )
    scale = x.std(0, unbiased=False).clamp_min(1e-4)
    x = (x - x.mean(0)) / scale
    base = torch.as_tensor(data["fast"], dtype=x.dtype, device=device)
    ranking_loss = groups.objective(kind, device)
    w = x.new_zeros(x.shape[1], requires_grad=True)
    optimizer = torch.optim.LBFGS([w], max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        result = ranking_loss(base + x @ w) + 0.5 * penalty * w.square().sum()
        result.backward()
        return result

    optimizer.step(closure)
    coef = np.zeros(512, np.float32)
    coef[columns] = (w.detach() / scale).cpu().numpy()
    if not np.isfinite(coef).all():
        raise ValueError("Nonfinite ranking coefficients")
    scores = data["fast"] + data["features"] @ coef
    return coef, intercept(scores, data["label"].mean())


def run(root, device):
    import torch

    torch.set_num_threads(1)
    train, valid = [read_split(root / (s + ".npz")) for s in ("train", "valid")]
    check_split(train, valid)
    groups, validation = Groups(train), Groups(valid)
    trials, heads = {}, {}
    for basis in ("global", "radial"):
        for kind in ("pair", "list"):
            for penalty in (3.0, 0.3, 0.03):
                name = f"{basis}/{kind}/{penalty}"
                coef, bias = fit(train, groups, device, basis, kind, penalty)
                heads[name] = (coef, bias)
                z = valid["fast"] + valid["features"] @ coef + bias
                trials[name] = validation.metrics(z)
                print(name, trials[name], flush=True)
    best = min(trials, key=lambda k: (-trials[k]["top1"], trials[k]["list_loss"]))
    weight, bias = heads[best]
    path = root / "rank_head.npz"
    np.savez(
        path,
        weight=weight,
        bias=np.float32(bias),
        pool=train["pool"],
        fast_sha256=train["fast_sha256"],
    )
    report = {
        "selected": best,
        "trials": trials,
        "fast_validation": validation.metrics(valid["fast"]),
        "groups": len(groups.rows),
        "pockets": groups.npockets,
        "pairs": len(groups.pos),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(0) if device == "cuda" else device,
        "sha256": {
            name: digest(root / name)
            for name in ("rank_head.npz", "train.npz", "valid.npz")
        },
    }
    (root / "selection.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print("Selected", best, report["device"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    run(args.root, args.device)
