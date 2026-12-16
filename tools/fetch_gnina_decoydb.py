"""Retrieve selected DecoyDB complexes from the ZIP without downloading the corpus.

The Hugging Face archive uses ZIP64. Pin its central directory, fetch the
contiguous range of each selected complex, and let zipfile verify all CRCs.
"""

import argparse
import hashlib
import re
import tempfile
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tools.fetch_gnina_diverse import _transfer

REVISION = "c66362269e8740b6eb85db3fe618be1058f558c0"
URL = (
    f"https://huggingface.co/datasets/YupuZ/Decoy_DB/resolve/{REVISION}/structures.zip"
)
SIZE = 6575458993
OFFSET = 6540571325
TAIL_SHA256 = "f5b345a706555cc1594c6bfc2cf24cd07e86f25f39bfb001d187af20cfaadd2e"
SUFFIXES = ("decoy_scores.csv", "target.pdbqt", "decoys.pdbqt", "ligand.pdbqt")


def _directory(root):
    path = root / "structures.tail"
    data = path.read_bytes() if path.exists() else _transfer(URL, SIZE, OFFSET, SIZE)
    if hashlib.sha256(data).hexdigest() != TAIL_SHA256:
        raise ValueError("DecoyDB ZIP directory digest mismatch")
    if not path.exists():
        path.write_bytes(data)
    return data


def _complete(folder, members):
    for info in members:
        path = folder / Path(info.filename).name
        if (
            not path.is_file()
            or path.stat().st_size != info.file_size
            or zlib.crc32(path.read_bytes()) != info.CRC
        ):
            return False
    return True


def _plan(root, archive, ids):
    files = sorted(archive.infolist(), key=lambda f: f.header_offset)
    index = {f.filename: i for i, f in enumerate(files)}
    for key in sorted(ids):
        stem = f"PDBdata/{key[:2]}/{key}/{key}_"
        try:
            positions = sorted(index[stem + suffix] for suffix in SUFFIXES)
        except KeyError as e:
            raise ValueError(f"Incomplete DecoyDB entry {key}") from e
        start, end = positions[0], positions[-1] + 1
        if end - start != len(SUFFIXES):
            raise ValueError(f"Noncontiguous DecoyDB entry {key}")
        members = files[start:end]
        folder = root / "structures" / key
        if not _complete(folder, members):
            lo = files[start].header_offset
            hi = files[end].header_offset if end < len(files) else archive.start_dir
            yield lo, hi, folder, members


def fetch(root, ids, workers=8):
    ids = set(ids)
    if not ids or not all(re.fullmatch(r"[A-Z0-9]{4}-[A-Z0-9]{1,5}", k) for k in ids):
        raise ValueError("Expected DecoyDB IDs of the form PDB-CCD")
    root.mkdir(parents=True, exist_ok=True)
    # Use a temporary sparse file so offsets in the original ZIP stay valid.
    with tempfile.TemporaryFile(dir=root) as backing:
        backing.seek(OFFSET)
        backing.write(_directory(root))
        with zipfile.ZipFile(backing) as archive, ThreadPoolExecutor(workers) as pool:
            todo = list(_plan(root, archive, ids))
            print(
                len(ids),
                "selected,",
                len(todo),
                "downloads,",
                sum(hi - lo for lo, hi, _, _ in todo),
                "bytes",
                flush=True,
            )
            jobs = {
                pool.submit(_transfer, URL, SIZE, lo, hi): (lo, folder, members)
                for lo, hi, folder, members in todo
            }
            for n, task in enumerate(as_completed(jobs), 1):
                lo, folder, members = jobs.pop(task)
                backing.seek(lo)
                backing.write(task.result())
                bundle = {
                    Path(info.filename).name: archive.read(info) for info in members
                }
                folder.mkdir(parents=True, exist_ok=True)
                for name, data in bundle.items():
                    (folder / name).write_bytes(data)
                if n % 100 == 0 or n == len(todo):
                    print(n, "/", len(todo), "verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--ids", type=Path, required=True, help="One PDB-CCD per line")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    fetch(args.root, args.ids.read_text().split(), args.workers)
