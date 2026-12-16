"""Offline range and integrity checks for the expanded sparse caches."""

import hashlib
import io
import struct

import pytest

from tools import fetch_gnina_tune as fetch


def test_ranges_merge_only_missing_records():
    records = [("b", 31, 42), ("a", 8, 12), ("d", 60, 72), ("c", 45, 56)]
    assert fetch._ranges(records, [(0, 12)], 3) == [[31, 56], [60, 72]]


def test_sparse_extension(tmp_path, monkeypatch):
    source = tmp_path / "pilot"
    source.mkdir()
    path = tmp_path / "rec.molcache2"
    offset = 1 << 20
    record = struct.pack("<Ifffi", 1, 1.0, 2.0, 3.0, 4)
    index = offset + len(record)
    header = struct.pack("<iQ", -1, index)
    coords = header.ljust(offset, b"\0")
    trailer = b"\x01a" + struct.pack("<Q", offset)
    pilot = coords + bytes(len(record)) + trailer
    (source / path.name).write_bytes(pilot)
    old_hash = hashlib.sha256(coords + trailer).hexdigest()
    monkeypatch.setattr(fetch, "WINDOWS", [(0, 0)])
    monkeypatch.setattr(fetch, "CACHES", [("rec", 1, index, len(pilot), old_hash)])
    monkeypatch.setitem(
        fetch.SHA256, "rec", hashlib.sha256(b"a\0" + record).hexdigest()
    )
    calls = []
    expected = f"bytes {offset}-{index - 1}/{len(pilot)}"

    def download(request, timeout):
        calls.append(request.get_header("Range"))
        response = io.BytesIO(record)
        response.status = 206
        response.headers = {"Content-Range": expected}
        return response

    monkeypatch.setattr(fetch.urllib.request, "urlopen", download)
    rows = [{"receptor": "a"}] * 2
    fetch.fetch(tmp_path, source, rows, 0)
    fetch.fetch(tmp_path, source, rows, 0)
    assert calls == [f"bytes={offset}-{index - 1}"]
    assert path.read_bytes() == coords + record + trailer
    assert (source / path.name).read_bytes() == pilot
    broken = coords + record[:-1] + b"\xff" + trailer
    path.write_bytes(broken)
    with pytest.raises(ValueError, match="Unexpected training records"):
        fetch.fetch(tmp_path, source, rows, 0)
    assert path.read_bytes() == broken
