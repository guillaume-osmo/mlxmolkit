"""Pack mapped GNINA atoms and per-pose metadata for last-block training."""

import argparse
import json
from pathlib import Path

import numpy as np

from mlxmolkit.gnina_grid import _LIG, _RADII, _REC, _mapped_atoms
from tools.gnina_pilot import MolCache, sample
from tools.gnina_radial import check_rows
from tools.gnina_split import Row


def atoms(cache, key, ligand=False):
    """Keep native atom order and raw-type radius within each merged channel."""
    raw = cache.read(key)
    if not raw:
        raise ValueError(f"Missing coordinates for {key}")
    mapped = _mapped_atoms(raw)
    if not len(mapped):
        raise ValueError(f"No mapped atoms for {key}")
    types = mapped["type"]
    out = np.empty((len(mapped), 5), dtype=np.float32)
    out[:, :3] = mapped["xyz"]
    out[:, 3] = _LIG[types] + 14 if ligand else _REC[types]
    out[:, 4] = _RADII[types]
    return out


def pack(rows, rec, lig):
    if not rows or len({r.ligand for r in rows}) != len(rows):
        raise ValueError("Expected nonempty unique poses")
    if any(r.label not in (0, 1) for r in rows):
        raise ValueError("Expected binary pose labels")
    receptors, groups, pockets = {}, {}, {}
    recs, ligs = [], []
    rec_offsets, lig_offsets = [0], [0]
    rec_ids, group_ids, pocket_ids = [], [], []
    centers = []
    for row in rows:
        if row.receptor not in receptors:
            receptors[row.receptor] = len(recs)
            recs.append(atoms(rec, row.receptor))
            rec_offsets.append(rec_offsets[-1] + len(recs[-1]))
        rec_ids.append(receptors[row.receptor])
        group_ids.append(groups.setdefault(row.group, len(groups)))
        pocket_ids.append(pockets.setdefault(row.pocket, len(pockets)))
        pose = atoms(lig, row.ligand, ligand=True)
        ligs.append(pose)
        lig_offsets.append(lig_offsets[-1] + len(pose))
        centers.append(pose[:, :3].mean(axis=0))
    return {
        "recs": np.concatenate(recs),
        "ligs": np.concatenate(ligs),
        "rec_offsets": np.asarray(rec_offsets, dtype=np.int64),
        "lig_offsets": np.asarray(lig_offsets, dtype=np.int64),
        "rec_id": np.asarray(rec_ids, dtype=np.int64),
        "center": np.stack(centers),
        "group": np.asarray(group_ids, dtype=np.int64),
        "pocket": np.asarray(pocket_ids, dtype=np.int64),
        "label": np.asarray([r.label for r in rows], dtype=np.int64),
        "group_name": np.asarray([r.group for r in rows]),
        "pocket_name": np.asarray([r.pocket for r in rows]),
        "pose": np.asarray([r.ligand for r in rows]),
    }


def build(root, pilot, split):
    if root.resolve() == pilot.resolve():
        raise ValueError("Use a separate output directory to preserve the pilot")
    if split == "valid":
        splits, rec, lig = sample(pilot, 12)
        rows = splits["valid"]
        with np.load(pilot / "valid.npz", allow_pickle=False) as ref:
            check_rows(rows, ref)
            fast, affinity = ref["fast"], ref["fast_affinity"]
        if fast.shape != (len(rows), 2) or affinity.shape != (len(rows),):
            raise ValueError("Invalid validation predictions")
        if not np.isfinite(fast).all() or not np.isfinite(affinity).all():
            raise ValueError("Nonfinite validation predictions")
        data = pack(rows, rec, lig)
        data["fast_logit"] = (fast[:, 1] - fast[:, 0]).astype(np.float32)
        data["fast_affinity"] = affinity.astype(np.float32)
    elif split == "train":
        rows = [Row(**r) for r in json.loads((root / "train.json").read_text())]
        rec, lig = (
            MolCache(path, [(0, path.stat().st_size)])
            for path in (root / "rec.molcache2", root / "lig.molcache2")
        )
        data = pack(rows, rec, lig)
    else:
        raise ValueError("Expected train or valid split")
    root.mkdir(exist_ok=True, parents=True)
    output = root / f"{split}.npz"
    np.savez_compressed(output, **data)
    print(output, len(rows), "poses,", len(data["rec_offsets"]) - 1, "receptors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("--split", choices=("train", "valid"), required=True)
    args = parser.parse_args()
    build(args.root, args.pilot, args.split)
