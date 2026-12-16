"""Convert the pinned upstream TorchScript checkpoint to an MLX NPZ."""

import argparse
import hashlib
import io
from pathlib import Path

import numpy as np

SHA256 = "0e6b2984cb2a3b93689751c7064531eff8679d2f50dd061b35dfbee5a421c577"


def convert(source, destination):
    data = Path(source).read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Unexpected crossdock_default2018_1.3.pt SHA256")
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
    args = parser.parse_args()
    convert(args.checkpoint, args.output)
