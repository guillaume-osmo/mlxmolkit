"""Cache the input of the last GNINA convolution on the CUDA training host."""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def model_arrays(path, device):
    with np.load(path, allow_pickle=False) as model:
        return {
            name: torch.as_tensor(
                value.transpose(0, 4, 1, 2, 3) if value.ndim == 5 else value,
                device=device,
            )
            for name, value in model.items()
        }


def trunk(x, model):
    """MLX units 1–4 followed by the pooling layer of unit 5."""
    for i in range(1, 5):
        if i % 2:
            x = F.avg_pool3d(x, 2)
        prefix = f"unit{i}_conv."
        x = F.conv3d(x, model[prefix + "weight"], model[prefix + "bias"], padding=i % 2)
        x = F.relu(x)
    return F.avg_pool3d(x, 2)


def predict(x, model):
    x = F.conv3d(x, model["unit5_conv.weight"], model["unit5_conv.bias"], padding=1)
    x = F.relu(x).flatten(1)
    z = F.linear(x, model["pose_output.weight"], model["pose_output.bias"])
    aff = F.linear(x, model["affinity_output.weight"], model["affinity_output.bias"])
    return z[:, 1] - z[:, 0], aff[:, 0]


def check_inputs(data):
    n = len(data["label"])
    if not n or not np.isin(data["label"], [0, 1]).all():
        raise ValueError("Invalid pose labels")
    if data["center"].shape != (n, 3) or not np.isfinite(data["center"]).all():
        raise ValueError("Invalid centers")
    if (
        data["rec_id"].shape != (n,)
        or data["rec_id"].min() < 0
        or data["rec_id"].max() >= len(data["rec_offsets"]) - 1
    ):
        raise ValueError("Invalid receptor ID")
    for prefix, start in (("rec", 0), ("lig", 14)):
        atoms = data[prefix + "s"]
        offsets = data[prefix + "_offsets"]
        if (
            offsets[0]
            or offsets[-1] != len(atoms)
            or (np.diff(offsets) <= 0).any()
            or (prefix == "lig" and len(offsets) != n + 1)
        ):
            raise ValueError("Corrupt atom offsets")
        if (
            atoms.dtype != np.float32
            or atoms.shape != (len(atoms), 5)
            or not np.isfinite(atoms).all()
            or not np.isin(atoms[:, 3], np.arange(start, start + 14)).all()
            or not ((atoms[:, 4] > 0) & (atoms[:, 4] <= 2.2)).all()
        ):
            raise ValueError("Invalid channels, coordinates or radii")


@torch.no_grad()
def extract(root, split, batch):
    from gnina_tune_grid import grids

    source = root / (split + ".npz")
    with np.load(source, allow_pickle=False) as archive:
        data = dict(archive)
    check_inputs(data)
    model = model_arrays(root / "fast.npz", "cuda")
    n = len(data["label"])
    features = np.empty((n, 64, 6, 6, 6), dtype=np.float32)
    pred = np.empty((n, 2), dtype=np.float32)
    start = time.monotonic()
    for a in range(0, n, batch):
        b = min(a + batch, n)
        x = trunk(grids(data, a, b), model)
        out = torch.stack(predict(x, model), dim=1)
        features[a:b] = x.cpu().numpy()
        pred[a:b] = out.cpu().numpy()
        if a % (batch * 50) == 0 or b == n:
            print(
                split, b, n, round(time.monotonic() - start, 2), "seconds", flush=True
            )
    if not np.isfinite(features).all() or not np.isfinite(pred).all():
        raise ValueError("Nonfinite CNN predictions")
    if split == "valid":
        ref = np.column_stack((data["fast_logit"], data["fast_affinity"]))
        print(
            "validation max abs logit and affinity differences",
            np.abs(pred - ref).max(axis=0),
        )
        np.testing.assert_allclose(pred, ref, rtol=0, atol=1e-4)
    keys = ("group", "pocket", "label", "group_name", "pocket_name", "pose")
    np.savez(
        root / (split + "_frozen.npz"),
        features=features,
        pred=pred,
        source_sha256=digest(source),
        base_sha256=digest(root / "fast.npz"),
        **{k: data[k] for k in keys},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("split", choices=("train", "valid"))
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    extract(args.root, args.split, args.batch)
