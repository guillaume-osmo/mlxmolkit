"""Offline sparse-cache extension and interrupted transfer checks."""

import hashlib
import struct
from unittest.mock import MagicMock

import pytest

from tools import fetch_gnina_diverse as fetch


def test_prior_and_pilot_records_are_reused(tmp_path, monkeypatch):
    previous = tmp_path / "old"
    previous.mkdir()
    record = struct.pack("<Ifffi", 1, 1, 2, 3, 4)
    width = len(record)
    offset = 1 << 20
    start = offset + 2 * width
    header = struct.pack("<iQ", -1, start)
    first = header.ljust(offset - width, b"\0") + record
    trailer = b"".join(
        b"\x01" + name + struct.pack("<Q", i)
        for name, i in [(b"a", offset - width), (b"b", offset), (b"c", offset + width)]
    )
    full = first + record * 2 + trailer
    partial = first + record + bytes(width) + trailer
    name = "rec.molcache2"
    (previous / name).write_bytes(partial)
    old_hash = hashlib.sha256(first + trailer).hexdigest()
    monkeypatch.setattr(fetch.prior, "WINDOWS", [(0, 0)])
    monkeypatch.setattr(fetch.prior, "CACHES", [("rec", 1, start, len(full), old_hash)])
    monkeypatch.setitem(
        fetch.prior.SHA256, "rec", hashlib.sha256(b"b\0" + record).hexdigest()
    )
    monkeypatch.setitem(
        fetch.SHA256,
        "rec",
        hashlib.sha256(
            b"".join(k + b"\0" + record for k in (b"a", b"b", b"c"))
        ).hexdigest(),
    )
    calls = []

    def transfer(url, size, lo, hi):
        calls.append((lo, hi))
        return full[lo:hi]

    monkeypatch.setattr(fetch, "_transfer", transfer)
    rows = [{"receptor": k} for k in ("c", "c", "b", "a")]
    prior = [{"receptor": "b"}]
    with monkeypatch.context() as patch:
        patch.setitem(fetch.prior.SHA256, "rec", "invalid")
        with pytest.raises(ValueError, match="Unexpected training records"):
            fetch.fetch(tmp_path, previous, rows, prior, 0)
    assert calls == []
    assert not (tmp_path / name).exists()
    with monkeypatch.context() as patch:
        patch.setitem(fetch.SHA256, "rec", "invalid")
        with pytest.raises(ValueError, match="Unexpected training records"):
            fetch.fetch(tmp_path, previous, rows, prior, 0)
    assert not (tmp_path / name).exists()
    for _ in range(2):
        fetch.fetch(tmp_path, previous, rows, prior, 0)
    assert calls == [(offset + width, start)]
    assert (tmp_path / name).read_bytes() == full
    assert (previous / name).read_bytes() == partial
    (tmp_path / name).write_bytes(partial)
    with pytest.raises(ValueError, match="Invalid record"):
        fetch.fetch(tmp_path, previous, rows, prior, 0)


def test_resume_and_corrupt_parts(tmp_path, monkeypatch):
    calls = []

    def transfer(url, size, lo, hi):
        calls.append(lo)
        return b"raw"

    monkeypatch.setattr(fetch, "_transfer", transfer)
    for _ in range(2):
        assert fetch._get(tmp_path, "url", 20, 5, 8) == (5, b"raw")
    assert calls == [5]
    (tmp_path / "5-8").write_bytes(bytes(35))
    assert fetch._get(tmp_path, "url", 20, 5, 8) == (5, b"raw")
    assert calls == [5, 5]


def test_transfer_reuses_session_retries_short_body_and_checks_range(monkeypatch):
    requests = pytest.importorskip("requests")
    factory = MagicMock()
    monkeypatch.setattr(requests, "Session", factory)
    monkeypatch.setattr(fetch, "_state", fetch.threading.local())
    waits = []
    monkeypatch.setattr(fetch.time, "sleep", waits.append)

    def response(body, span="bytes 5-7/20"):
        reply = MagicMock()
        reply.__enter__.return_value = reply
        reply.status_code = 206
        reply.headers = {"Content-Range": span}
        reply.content = body
        return reply

    get = factory.return_value.get
    get.side_effect = [
        response(b"ra"),
        response(b"raw"),
        response(b"raw", "bytes 4-6/20"),
    ]
    assert fetch._transfer("url", 20, 5, 8) == b"raw"
    assert waits == [1]
    with pytest.raises(ValueError, match="Unexpected range"):
        fetch._transfer("url", 20, 5, 8)
    factory.assert_called_once_with()
    assert get.call_count == 3
    assert get.call_args.kwargs["headers"]["Range"] == "bytes=5-7"
