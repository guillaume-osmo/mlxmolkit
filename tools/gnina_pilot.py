"""Extract two GNINA baselines and frozen fast features from public molcache2 files."""

import argparse
import struct
from pathlib import Path

import numpy as np

from mlxmolkit.gnina_grid import gnina_grid
from tools.gnina_split import select


class MolCache:
    """Read the libmolgrid v-1 index and only dereference selected records."""

    def __init__(self, path, windows):
        self.path = Path(path)
        self.windows = windows
        self.offsets = {}
        with self.path.open("rb") as f:
            version, self.end = struct.unpack("<iQ", f.read(12))
            if version != -1 or not 12 <= self.end < self.path.stat().st_size:
                raise ValueError("Invalid molcache2 header")
            f.seek(self.end)
            while raw := f.read(1):
                name = f.read(raw[0]).decode()
                (start,) = struct.unpack("<Q", f.read(8))
                if not name or not 12 <= start <= self.end - 20:
                    raise ValueError("Invalid molcache2 record")
                if any(a <= start < b for a, b in windows):
                    self.offsets[name] = start

    def read(self, name):
        start = self.offsets[name]
        with self.path.open("rb") as f:
            f.seek(start)
            (count,) = struct.unpack("<I", f.read(4))
            stop = start + 4 + 16 * count
            if (
                count == 0
                or stop > self.end
                or not any(a <= start and stop <= b for a, b in self.windows)
            ):
                return None
            return f.read(16 * count)


# Fixed aligned windows (MiB) across the downsampled v1.3 caches.
WINDOWS = [
    (0, 0),
    (16, 8),
    (96, 24),
    (416, 168),
    (1648, 688),
    (1712, 720),
    (1744, 736),
    (336, 128),
]


def sample(root, max_groups):
    def cache(prefix, index, size):
        ranges = [(pair[index] << 20, (pair[index] + size) << 20) for pair in WINDOWS]
        ranges.sort()
        # The first two windows are contiguous and may straddle a record.
        ranges[:2] = [(0, ranges[1][1])]
        return MolCache(root / (prefix + ".molcache2"), ranges)

    rec = cache("rec", 0, 16)
    lig = cache("lig", 1, 8)

    def available(a, b):
        return (
            a in rec.offsets
            and b in lig.offsets
            and rec.read(a) is not None
            and lig.read(b) is not None
        )

    return select(root / "types", available, max_groups=max_groups), rec, lig


def extract(rows, rec, lig, models, batch_size, target):
    import mlx.core as mx

    outputs = []
    for i in range(0, len(rows), batch_size):
        batch = rows[i : i + batch_size]
        x = mx.array(
            np.stack(
                [gnina_grid(rec.read(r.receptor), lig.read(r.ligand)) for r in batch]
            )
        )
        cross, fast = models
        features = fast.features(x)
        student = fast.predict_features(features)
        teacher = cross(x)
        tensors = [
            features.mean(axis=(2, 3, 4)),
            student.log_probs,
            teacher.log_probs,
            student.affinity,
            teacher.affinity,
        ]
        mx.eval(tensors)
        outputs.append([np.asarray(a) for a in tensors])
        if i % (batch_size * 16) == 0:
            print(target, i + len(batch), len(rows), flush=True)
    fields = ["features", "fast", "crossdock", "fast_affinity", "crossdock_affinity"]
    data = {
        key: np.concatenate(parts)
        for key, parts in zip(fields, zip(*outputs, strict=True), strict=True)
    }
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError("Nonfinite CNN output")
    np.savez(
        target,
        **data,
        label=[r.label for r in rows],
        group=[r.group for r in rows],
        pocket=[r.pocket for r in rows],
        pose=[r.ligand for r in rows],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--max-groups", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    splits, rec, lig = sample(args.root, args.max_groups)
    for name, rows in splits.items():
        print(
            name,
            len(rows),
            len({r.group for r in rows}),
            len({r.pocket for r in rows}),
            sum(r.label for r in rows),
            flush=True,
        )
        if not rows:
            raise ValueError("Empty split")
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    if args.audit_only:
        return
    from mlxmolkit.gnina import CrossDock2018

    models = [CrossDock2018(args.root / p) for p in ["crossdock.npz", "fast.npz"]]
    for name, rows in splits.items():
        extract(rows, rec, lig, models, args.batch_size, args.root / (name + ".npz"))


if __name__ == "__main__":
    main()
