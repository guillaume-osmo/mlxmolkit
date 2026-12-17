"""Extend verified sparse CrossDocked training caches for the expanded train.json.

Only the selected ligand and receptor records are guaranteed to be present.
The download needs requests. Completed ranges survive an interrupted run.
"""

import argparse
import hashlib
import json
import tempfile
import threading
import time
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tools import fetch_gnina_tune as prior
from tools.gnina_pilot import MolCache

ELIGIBLE_SHA256 = "ae3e6c754f84cde395d7d7b724e234434b8ad818b77b06c0935605369483c627"
# Same sorted, NUL-delimited filenames and raw record bytes as fetch_gnina_tune.
SHA256 = {
    "rec": "6d623454e898da20078e04dbe62c01e01c9c2db50e27dc397095ddf15b2727f5",
    "lig": "35093d65a8edf5b677488a00147ec2a06f8bdd8edbc93485c18cdc5dc3aca49c",
}
_state = threading.local()


def _transfer(url, size, lo, hi):
    import requests

    span = f"bytes={lo}-{hi - 1}"
    headers = {"Range": span, "Accept-Encoding": "identity"}
    if not hasattr(_state, "session"):
        _state.session = requests.Session()
    for attempt in range(6):
        try:
            with _state.session.get(url, headers=headers, timeout=90, stream=True) as r:
                r.raise_for_status()
                if (
                    r.status_code != 206
                    or r.headers.get("Content-Range") != f"bytes {lo}-{hi - 1}/{size}"
                ):
                    raise ValueError(f"Unexpected range for {url} {span}")
                block = r.content
                if len(block) != hi - lo:
                    raise OSError("Incomplete coordinate range")
                return block
        except OSError as error:
            if attempt == 5:
                raise
            delay = 2**attempt
            # DecoyDB's resolver can exhaust its request quota within one run.
            # Let every worker respect the server's reset window.
            response = getattr(error, "response", None)
            if response is not None and response.status_code == 429:
                seconds = response.headers.get("Retry-After", "")
                if seconds.isdecimal():
                    delay = max(delay, int(seconds) + 1)
            time.sleep(delay)


def _get(parts, url, size, lo, hi):
    path = parts / f"{lo}-{hi}"
    if path.exists():
        cached = path.read_bytes()
        if (
            len(cached) == hi - lo + 32
            and hashlib.sha256(cached[32:]).digest() == cached[:32]
        ):
            return lo, cached[32:]
    data = _transfer(url, size, lo, hi)
    path.write_bytes(hashlib.sha256(data).digest() + data)
    return lo, data


def _download(parts, url, size, ranges, out):
    parts.mkdir(exist_ok=True)
    required = sum(b - a for a, b in ranges)
    print(parts.name, len(ranges), "ranges", required, "bytes", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        jobs = {pool.submit(_get, parts, url, size, lo, hi) for lo, hi in ranges}
        for i, job in enumerate(as_completed(jobs), 1):
            jobs.remove(job)
            lo, data = job.result()
            out.seek(lo)
            out.write(data)
            if i % 100 == 0 or i == len(ranges):
                print(parts.name, i, "/", len(ranges), flush=True)


def fetch(root, previous, rows, old_rows, index):
    prefix, width, start, end, expected = prior.CACHES[index]
    key = ("receptor", "ligand")[index]
    windows = [
        (pair[index] << 20, (pair[index] + width) << 20) for pair in prior.WINDOWS
    ]
    windows.append((start, end))
    filename = prefix + ".molcache2"
    path, source = root / filename, previous / filename
    prior._pilot(source, windows, expected)
    offsets = MolCache(source, [(0, end)]).offsets
    starts = sorted(offsets.values()) + [start]

    def records(names):
        return [
            (name, offsets[name], starts[bisect_right(starts, offsets[name])])
            for name in sorted(names)
        ]

    names = {r[key] for r in rows}
    selected = records(names)
    if path.exists():
        prior._pilot(path, windows, expected)
        prior._verify(path, selected, SHA256[prefix])
        return
    old_names = {r[key] for r in old_rows}
    prior._verify(source, records(old_names), prior.SHA256[prefix])
    ranges = prior._ranges(records(names - old_names), windows, (131072, 65536)[index])
    url = prior.URL + "crossdock2020_1.3_" + filename
    parts = root / f"{prefix}.parts"
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        cache = Path(tmp) / filename
        with cache.open("xb") as out, source.open("rb") as stream:
            prior._pilot(source, windows, expected, out)
            for _, lo, hi in records(names & old_names):
                stream.seek(lo)
                out.seek(lo)
                out.write(stream.read(hi - lo))
            _download(parts, url, end, ranges, out)
        prior._pilot(cache, windows, expected)
        prior._verify(cache, selected, SHA256[prefix])
        path.hardlink_to(cache)
    for lo, hi in ranges:
        (parts / f"{lo}-{hi}").unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("previous", type=Path)
    args = parser.parse_args()
    raw = (args.root / "train.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != ELIGIBLE_SHA256:
        raise ValueError("Unexpected eligible manifest")
    old = (args.previous / "train.json").read_bytes()
    if hashlib.sha256(old).hexdigest() != prior.TRAIN_SHA256:
        raise ValueError("Unexpected prior training manifest")
    rows, old_rows = json.loads(raw), json.loads(old)
    for index in (0, 1):
        fetch(args.root, args.previous, rows, old_rows, index)
        print(prior.CACHES[index][0], "verified", flush=True)


if __name__ == "__main__":
    main()
