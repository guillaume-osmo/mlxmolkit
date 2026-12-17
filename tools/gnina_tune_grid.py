"""Build training grids on CUDA from packed, pretyped atoms. Requires Triton."""

import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _deposit(atoms, origins, grid):
    # The largest XS radius is 2.2 A. At 0.5 A spacing the 1.5-radius
    # cutoff fits in the 14 lattice positions floor(center) + [-6, 7].
    atom = tl.program_id(0) * 6
    b = tl.load(atoms + atom + 5).to(tl.int32)
    channel = tl.load(atoms + atom + 3).to(tl.int32)
    r = tl.load(atoms + atom + 4)
    i = tl.arange(0, 4096)
    x = tl.load(atoms + atom)
    y = tl.load(atoms + atom + 1)
    z = tl.load(atoms + atom + 2)
    ox = tl.load(origins + 3 * b)
    oy = tl.load(origins + 3 * b + 1)
    oz = tl.load(origins + 3 * b + 2)
    ix = tl.floor((x - ox) * 2.0).to(tl.int32) - 6 + i // 196
    iy = tl.floor((y - oy) * 2.0).to(tl.int32) - 6 + (i // 14) % 14
    iz = tl.floor((z - oz) * 2.0).to(tl.int32) - 6 + i % 14
    dx = ox + ix * 0.5 - x
    dy = oy + iy * 0.5 - y
    dz = oz + iz * 0.5 - z
    d = tl.sqrt(dx * dx + dy * dy + dz * dz)
    dr = d / r
    tail = tl.maximum(
        0.0, (0.5413411329464508 * dr - 1.6240233988393524) * dr + 1.2180175491295143
    )
    value = tl.where(d <= r, tl.exp(-2.0 * d * d / (r * r)), tail)
    valid = (i < 2744) & (d <= 1.5 * r)
    valid = (
        valid & (ix >= 0) & (ix < 48) & (iy >= 0) & (iy < 48) & (iz >= 0) & (iz < 48)
    )
    idx = (((b * 28 + channel) * 48 + ix) * 48 + iy) * 48 + iz
    tl.atomic_add(grid + idx, value, mask=valid, sem="relaxed")


def grids(data, start, stop):
    centers = data["center"][start:stop]
    if not 0 < len(centers) <= 128:
        raise ValueError("Expected a batch of 1 to 128 poses")
    rec, lig = data["rec_offsets"], data["lig_offsets"]
    chunks = []
    for b, center in enumerate(centers):
        i = start + b
        j = data["rec_id"][i]
        receptor = data["recs"][rec[j] : rec[j + 1]]
        # Crop only atoms whose entire kernel lies outside the box.
        receptor = receptor[(np.abs(receptor[:, :3] - center) <= 15.1).all(1)]
        ligand = data["ligs"][lig[i] : lig[i + 1]]
        atoms = np.empty((len(receptor) + len(ligand), 6), dtype=np.float32)
        atoms[: len(receptor), :5] = receptor
        atoms[len(receptor) :, :5] = ligand
        atoms[:, 5] = b
        chunks.append(atoms)
    atoms = torch.as_tensor(np.concatenate(chunks), device="cuda")
    origins = torch.as_tensor(centers - np.float32(11.75), device="cuda")
    output = torch.zeros(
        (len(centers), 28, 48, 48, 48), device="cuda", dtype=torch.float32
    )
    _deposit[(len(atoms),)](atoms, origins, output, enable_fp_fusion=False)
    return output
