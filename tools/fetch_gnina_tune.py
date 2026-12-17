"""Extend the sparse pilot caches for the selected training records only.

Use a separate output directory containing train.json from gnina_tune_split.
The resulting files have holes and are unsuitable for any other selection.
"""

import argparse
import hashlib
import json
import struct
import tempfile
import time
import urllib.request
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tools.fetch_gnina_pilot import CACHES, URL
from tools.gnina_pilot import WINDOWS, MolCache

TRAIN_SHA256 = "a9dbad036f93fcf0f7e10a8d7c2a869f189c1990c502e2695df2f1451cda392c"

# SHA-256 over sorted unique UTF-8 filenames, each followed by NUL and
# the raw molcache2 record (little-endian atom count and atom bytes).
SHA256 = {
    "rec": "772fa78bcbd092467d29af5a5f42e92ee913727a49f2339e31b70b5b4f2658bb",
    "lig": "5d7d7bab03a66d55f5bf2fc99b9a20b1ecc958640eceb9723bcf0fa6fe1ca1e4",
}


def _ranges(records, windows, gap):
    """Merge nearby missing byte ranges, keeping requests below 1 MiB."""
    merged = []
    for _, lo, hi in sorted(records, key=lambda record: record[1]):
        if any(a <= lo and hi <= b for a, b in windows):
            continue
        if merged and lo - merged[-1][1] <= gap and hi - merged[-1][0] <= 1 << 20:
            merged[-1][1] = hi
        else:
            merged.append([lo, hi])
    return merged


def _transfer(url, size, start, stop, path):
    span = f"{start}-{stop - 1}"
    request = urllib.request.Request(url, headers={"Range": f"bytes={span}"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                if (
                    response.status != 206
                    or response.headers.get("Content-Range") != f"bytes {span}/{size}"
                ):
                    raise ValueError(f"Unexpected range for {url}")
                data = response.read(stop - start + 1)
                if len(data) != stop - start:
                    raise OSError(f"Incomplete range {span} for {url}")
            break
        except OSError:
            if attempt == 4:
                raise
            time.sleep(2**attempt)
    with path.open("r+b") as stream:
        stream.seek(start)
        stream.write(data)


def _pilot(path, windows, expected, out=None):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for lo, hi in windows:
            stream.seek(lo)
            data = stream.read(hi - lo)
            digest.update(data)
            if out is not None:
                out.seek(lo)
                out.write(data)
    if digest.hexdigest() != expected:
        raise ValueError(f"Invalid pilot windows or index in {path}")


def _verify(path, records, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for name, lo, hi in records:
            stream.seek(lo)
            record = stream.read(hi - lo)
            if len(record) != hi - lo or len(record) < 20:
                raise ValueError(f"Truncated record {name}")
            count = struct.unpack_from("<I", record)[0]
            if len(record) != 4 + 16 * count:
                raise ValueError(f"Invalid record {name}")
            digest.update(name.encode() + b"\0" + record)
    if digest.hexdigest() != expected:
        raise ValueError(f"Unexpected training records in {path}")


def fetch(root, pilot, rows, index):
    prefix, width, start, end, old_digest = CACHES[index]
    filename = f"{prefix}.molcache2"
    path = root / filename
    source = pilot / filename
    windows = [(pair[index] << 20, (pair[index] + width) << 20) for pair in WINDOWS]
    windows.append((start, end))
    _pilot(source, windows, old_digest)
    offsets = MolCache(source, [(0, end)]).offsets
    starts = sorted(offsets.values()) + [start]
    names = sorted({row[("receptor", "ligand")[index]] for row in rows})
    records = [(n, offsets[n], starts[bisect_right(starts, offsets[n])]) for n in names]
    if path.exists():
        _pilot(path, windows, old_digest)
        _verify(path, records, SHA256[prefix])
        return
    url = URL + f"crossdock2020_1.3_{filename}"
    ranges = _ranges(records, windows, (131072, 65536)[index])
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        cache = Path(tmp) / filename
        with cache.open("xb") as out:
            _pilot(source, windows, old_digest, out)
        with ThreadPoolExecutor(max_workers=8) as pool:
            jobs = [
                pool.submit(_transfer, url, end, lo, hi, cache) for lo, hi in ranges
            ]
            for job in jobs:
                job.result()
        _pilot(cache, windows, old_digest)
        _verify(cache, records, SHA256[prefix])
        # Publish only after verification and never overwrite another run.
        path.hardlink_to(cache)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("pilot", type=Path)
    args = parser.parse_args()
    data = (args.root / "train.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != TRAIN_SHA256:
        raise ValueError("Training selection changed. Check the split metadata.")
    rows = json.loads(data)
    for index, cache in enumerate(CACHES):
        fetch(args.root, args.pilot, rows, index)
        print(cache[0], "training records verified", flush=True)


if __name__ == "__main__":
    main()
