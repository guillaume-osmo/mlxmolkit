"""Download just the selected data windows and indices into sparse molcache files."""

import argparse
import hashlib
import io
import struct
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from tools.gnina_pilot import WINDOWS

URL = "https://bits.csb.pitt.edu/files/crossdock2020/downsampled_"
TYPES_HASH = "bc856fe1793ba90f3a2b8cbb2c5db7221260bb4693ae6a61f8958f3bc27986d4"
# Digests over coordinate windows in WINDOWS order, followed by the index.
CACHES = [
    (
        "rec",
        16,
        2055500784,
        2056707834,
        "ece99a1c430aa862064c5973d764eae87d982d0f47539c61f61798f02315e2e6",
    ),
    (
        "lig",
        8,
        869282624,
        963652813,
        "2fcfc838f59a32ba4dced3bab8444f6f2177681ee42241feca6ab1a674bb1b32",
    ),
]


def fetch_cache(root, index):
    prefix, width, start, end, expected = CACHES[index]
    path = root / (prefix + ".molcache2")
    if path.exists():
        raise FileExistsError(path)
    url = URL + "crossdock2020_1.3_" + prefix + ".molcache2"
    ranges = [(pair[index] << 20, (pair[index] + width) << 20) for pair in WINDOWS]
    ranges.append((start, end))
    digest = hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        scratch = Path(tmp) / path.name
        with scratch.open("w+b") as out:
            for lo, hi in ranges:
                out.seek(lo)
                for offset in range(lo, hi, 4 << 20):
                    stop = min(hi, offset + (4 << 20))
                    part = f"{offset}-{stop - 1}"
                    request = urllib.request.Request(
                        url, headers={"Range": "bytes=" + part}
                    )
                    with urllib.request.urlopen(request, timeout=120) as response:
                        if (
                            response.status != 206
                            or response.headers.get("Content-Range")
                            != f"bytes {part}/{end}"
                        ):
                            raise ValueError(f"Unexpected range from {url}")
                        data = response.read(stop - offset + 1)
                    if len(data) != stop - offset:
                        raise ValueError("Truncated coordinate range")
                    digest.update(data)
                    out.write(data)
            out.seek(0)
            if (
                out.read(12) != struct.pack("<iQ", -1, start)
                or digest.hexdigest() != expected
            ):
                raise ValueError(f"Unexpected {prefix} cache digest")
        scratch.rename(path)


def fetch_types(root):
    with urllib.request.urlopen(
        URL + "CrossDocked2020_v1.3_types.tgz", timeout=180
    ) as response:
        data = response.read(24 << 20)
    if hashlib.sha256(data).hexdigest() != TYPES_HASH:
        raise ValueError("Unexpected downsampled types archive")
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        (root / "types").mkdir()
        for key in ["train0", "test0", "test1", "test2"]:
            name = f"types/it2_tt_v1.3_10p20n_{key}.types"
            (root / name).write_bytes(archive.extractfile(name).read())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    if not (args.root / "types").exists():
        fetch_types(args.root)
    for index, cache in enumerate(CACHES):
        if not (args.root / (cache[0] + ".molcache2")).exists():
            fetch_cache(args.root, index)


if __name__ == "__main__":
    main()
