"""Score both GNINA members and fast on the two validation sets on CUDA."""

import argparse
from pathlib import Path

import numpy as np
import torch

if __package__:
    from .gnina_tune_features import check_inputs, digest, model_arrays, predict, trunk
    from .train_gnina_diverse import docked_indices
else:
    from gnina_tune_features import check_inputs, digest, model_arrays, predict, trunk
    from train_gnina_diverse import docked_indices

MODELS = ("fast", "previous", "joint")
INPUTS = (*MODELS, "cross", "decoy")


def validation_rows(data, source):
    if source == "cross":
        return docked_indices(data)
    if source != "decoy" or set(data["role"]) != {"train", "valid", "calibration"}:
        raise ValueError("Expected original DecoyDB split")
    ids = np.flatnonzero(data["role"] == "valid")
    if not set(data["group"][ids]).isdisjoint(data["group"][data["role"] != "valid"]):
        raise ValueError("Overlapping validation groups")
    return ids


def gather(data, ids):
    """Slice variable-length ligand records without changing their atom order."""
    offsets = data["lig_offsets"]
    chunks = [data["ligs"][offsets[i] : offsets[i + 1]] for i in ids]
    return {
        "rec_offsets": data["rec_offsets"],
        "recs": data["recs"],
        "rec_id": data["rec_id"][ids],
        "ligs": np.concatenate(chunks),
        "lig_offsets": np.cumsum([0] + [len(x) for x in chunks]),
        "center": data["center"][ids],
        "label": data["label"][ids],
    }


@torch.no_grad()
def run(root, batch):
    if __package__:
        from .gnina_tune_grid import grids
    else:
        from gnina_tune_grid import grids
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(3)
    models = [model_arrays(root / f"{k}.npz", "cuda") for k in MODELS]
    for k, x in models[0].items():
        if k.startswith(("unit1_", "unit2_", "unit3_", "unit4_")) and any(
            not torch.equal(x, m[k]) for m in models[1:]
        ):
            raise ValueError("Cannot share feature extractor")
    arrays = {k + "_sha256": digest(root / f"{k}.npz") for k in INPUTS}
    arrays.update(
        device=torch.cuda.get_device_name(0),
        torch_version=str(torch.__version__),
        batch=batch,
    )
    for source in ("cross", "decoy"):
        with np.load(root / f"{source}.npz", allow_pickle=False) as f:
            data = dict(f)
        ids = validation_rows(data, source)
        packed = gather(data, ids)
        check_inputs(packed)
        chunks = []
        for start in range(0, len(ids), batch):
            x = trunk(grids(packed, start, min(start + batch, len(ids))), models[0])
            chunks.append(torch.stack([predict(x, m)[0] for m in models], dim=1).cpu())
        scores = torch.cat(chunks).numpy()
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite validation logits")
        if source == "cross":
            np.testing.assert_allclose(
                scores[:, 0], data["fast_logit"][ids], rtol=0, atol=1e-4
            )
        print(source, len(ids), "validation poses", flush=True)
        arrays[source + "_ids"] = ids
        arrays[source + "_scores"] = scores
    np.savez(root / "validation.npz", **arrays)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--batch", type=int, default=24)
    args = p.parse_args()
    run(args.root, args.batch)
