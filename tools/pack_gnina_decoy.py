"""Pack checked DecoyDB poses with new symmetry-corrected labels for the GPU."""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from tools.gnina_decoy_geometry import read
from tools.gnina_diversity import snapshots
from tools.gnina_split import Row
from tools.pack_gnina_tune import pack

SPLITS = ("train", "valid", "calibration")


class Records(dict):
    def read(self, key):
        return self[key]


def prepare(job):
    folder, smiles = job
    try:
        rec, lig, xyz, rmsd, scores = read(folder, smiles)
        if len(rmsd) < 10 or len(rmsd) > 100 or np.any(np.diff(scores[:, 0]) < -1e-5):
            raise ValueError("unexpected Vina ranks")
        # Keep every receptor atom that could enter any 48-voxel grid.
        centers = xyz.mean(axis=1)
        keep = (
            (rec["xyz"] >= centers.min(0) - 16) & (rec["xyz"] <= centers.max(0) + 16)
        ).all(1)
        if not keep.any():
            raise ValueError("empty receptor grid")
        return rec[keep], lig, xyz, rmsd, scores[:, 1]
    except ValueError as error:
        return str(error)


def build(external, tune, diverse, root, workers):
    _, ccd = snapshots(external, tune, diverse, root)
    raw = (root / "split.json").read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != json.loads((root / "split_audit.json").read_text())["split_sha256"]
    ):
        raise ValueError("Split digest mismatch")
    split = json.loads(raw)
    meta = {
        r["pdb"] + "-" + r["ccd"]: r
        for r in json.loads((root / "eligible.json").read_text())
    }
    keys = sorted(split)
    jobs = [(root / "structures" / key, ccd[key[5:]]["SMILES"]) for key in keys]
    rejection = Counter()
    stats = {s: Counter() for s in SPLITS}
    recs, ligs, rows, roles = Records(), Records(), [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for n, (key, res) in enumerate(zip(keys, pool.map(prepare, jobs), strict=True)):
            if n % 100 == 0:
                print(n, len(rows), dict(rejection), flush=True)
            if isinstance(res, str):
                rejection[res] += 1
                continue
            rec, lig, xyz, rmsd, published = res
            role = split[key]
            report = stats[role]
            good = rmsd <= 2
            report.update(
                complexes=1,
                poses=len(good),
                positive=int(good.sum()),
                label_changes=int(np.count_nonzero(good != (published <= 2))),
                no_hit=int(not good.any()),
                top5_positive=int(good[:5].sum()),
            )
            if role == "train" and (not good.any() or good.all()):
                continue
            report.update(
                packed_groups=1, packed_poses=len(good), packed_positive=int(good.sum())
            )
            recs[key] = rec.tobytes()
            pocket = ",".join(meta[key]["uniprot"])
            for i, coords in enumerate(xyz):
                name = f"{key}_{i + 1:03d}"
                lig["xyz"] = coords
                ligs[name] = lig.tobytes()
                rows.append(Row(int(good[i]), key, name, key, pocket))
                roles.append(role)
    print(stats, rejection, flush=True)
    data = pack(rows, recs, ligs)
    data["role"] = np.asarray(roles)
    np.savez_compressed(root / "train.npz", **data)
    (root / "packing.json").write_text(
        json.dumps({"rejected": rejection, "counts": stats}, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("external", "tune", "diverse", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    build(a.external, a.tune, a.diverse, a.root, a.workers)
