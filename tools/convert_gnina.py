"""Convert a pinned GNINA CrossDock or fast TorchScript checkpoint to MLX NPZ."""

import argparse
import hashlib
import io
from pathlib import Path

import numpy as np

CHECKPOINT_SHA256 = {
    "crossdock": "0e6b2984cb2a3b93689751c7064531eff8679d2f50dd061b35dfbee5a421c577",
    "fast": "1339832d25efa65a33fd26d420afaeaa977ea76ba792055383a9cdb9e69213f7",
}


def convert(source, destination, *, variant=None):
    """Verify the exact bytes before deserialization, optionally requiring a variant."""
    data = Path(source).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest not in CHECKPOINT_SHA256.values():
        raise ValueError("Unrecognized GNINA checkpoint SHA256")
    if variant is not None and digest != CHECKPOINT_SHA256.get(variant):
        raise ValueError(f"Checkpoint SHA256 does not match {variant!r}")
    import torch

    model = torch.jit.load(io.BytesIO(data), map_location="cpu").eval()
    arrays = {}
    for key, tensor in model.state_dict().items():
        a = tensor.detach().numpy()
        if a.ndim == 5:
            a = a.transpose(0, 2, 3, 4, 1)
        arrays[key] = np.ascontiguousarray(a)
    with Path(destination).open("wb") as out:
        np.savez(out, **arrays)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("output")
    parser.add_argument(
        "--variant", choices=CHECKPOINT_SHA256, help="Require this checkpoint variant"
    )
    args = parser.parse_args()
    convert(args.checkpoint, args.output, variant=args.variant)
