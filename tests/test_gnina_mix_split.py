"""Offline checks for expanding only the training partition of DecoyDB."""

import hashlib
import json

import pytest

from tools import gnina_mix_split as mix


def record(i):
    return {"pdb": f"{i}ABC", "ccd": f"C0{i}", "uniprot": [f"P{i}", f"S{i}"]}


def test_original_prefix_and_integrity(tmp_path):
    original = [["2ABC", "L01"]]
    assert mix.remaining(original + [["3ABC", "L03"], ["1ABC", "L02"]], original) == [
        ("1ABC", "L02"),
        ("3ABC", "L03"),
    ]
    with pytest.raises(ValueError, match="earlier"):
        mix.remaining([["3ABC", "L03"], *original], original)
    with pytest.raises(ValueError, match="Duplicate"):
        mix.remaining(original * 2, original)
    p = tmp_path / "starting.json"
    p.write_text(json.dumps(original))
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    assert mix.checked(p, digest) == original
    p.write_text("[]")
    with pytest.raises(ValueError, match="Changed prior"):
        mix.checked(p, digest)


def test_all_holdout_identifiers_protected():
    veto = {"pdb": {"9XYZ"}, "ccd": {"OLD"}, "uniprot": {"O0"}}
    rows = [record(i) for i in range(1, 5)]
    split = {"1ABC-C01": "train", "2ABC-C02": "valid", "3ABC-C03": "calibration"}
    mix.protect_development(veto, rows, split)
    assert veto == {
        "pdb": {"9XYZ", "2ABC", "3ABC"},
        "ccd": {"OLD", "C02", "C03"},
        "uniprot": {"O0", "P2", "P3", "S2", "S3"},
    }
    with pytest.raises(ValueError, match="Invalid earlier"):
        mix.protect_development(veto, rows[:2], split)
    with pytest.raises(ValueError, match="Invalid earlier"):
        mix.protect_development(veto, rows, split | {"4ABC-C04": "test"})


def test_cached_metadata_reused(tmp_path, monkeypatch):
    (tmp_path / "meta.json").write_text('{"1ABC":"external"}')
    (tmp_path / "seqmeta.json").write_text('{"1ABC":"seq"}')
    (tmp_path / "ccd.json").write_text("{}")
    (tmp_path / "ligand-old.json").write_text('{"C01":"old"}')
    (tmp_path / "protein-old.json").write_text('{"2ABC":"previous"}')

    def fake(root, ids, kind, fields, download):
        assert not download
        assert ids == (["3ABC"] if kind == "protein" else ["C02", "C03"])
        return dict.fromkeys(ids, "supplement")

    monkeypatch.setattr(mix, "_supplement", fake)
    pairs = [(r["pdb"], r["ccd"]) for r in map(record, (1, 2, 3))]
    meta, seq, ligands = mix.load_metadata(
        tmp_path, pairs, tmp_path, tmp_path, tmp_path, tmp_path, False
    )
    assert meta == {"1ABC": "external", "2ABC": "previous", "3ABC": "supplement"}
    assert seq == meta | {"1ABC": "seq"}
    assert ligands["C01"] == "old" and ligands["C03"] == "supplement"


def test_shards_training_only_and_ready_after_fetch(tmp_path, monkeypatch):
    rows = [record(i) for i in (1, 2, 3)]
    ccd = {r["ccd"]: {"SMILES": "CCO"} for r in rows}
    calls = []

    def fake(root, ids, workers):
        assert workers == 3
        (root / "structures").mkdir(exist_ok=True)
        calls.append(ids)

    monkeypatch.setattr(mix, "fetch", fake)
    mix.shards(tmp_path, rows, ccd, 2, 3)
    assert calls == [["1ABC-C01", "2ABC-C02"], ["3ABC-C03"]]
    for i, batch in enumerate(calls):
        folder = tmp_path / "shards" / f"{i:03d}"
        split = (folder / "split.json").read_bytes()
        assert json.loads(split) == dict.fromkeys(batch, "train")
        assert (folder / ".ready").read_text().strip() == hashlib.sha256(
            split
        ).hexdigest()
        assert (folder / "structures").samefile(tmp_path / "structures")
        assert set(json.loads((folder / "ligand-selected.json").read_text())) == {
            k[5:] for k in batch
        }

    def unavailable(*_):
        raise OSError("interrupted")

    monkeypatch.setattr(mix, "fetch", unavailable)
    with pytest.raises(OSError, match="interrupted"):
        mix.shards(tmp_path, rows, ccd, 2, 3)
    assert not (tmp_path / "shards" / "000" / ".ready").exists()
    with pytest.raises(ValueError, match="duplicate"):
        mix.manifest(tmp_path, rows + rows, ccd)


def test_archive_range_respects_retry_after(monkeypatch):
    from unittest.mock import Mock

    from tools import fetch_gnina_diverse as ranges

    requests = pytest.importorskip("requests")
    busy = requests.Response()
    busy.status_code = 429
    busy.headers["Retry-After"] = "76"
    busy._content_consumed = True
    ok = requests.Response()
    ok.status_code = 206
    ok.headers["Content-Range"] = "bytes 0-2/10"
    ok._content = b"abc"
    session = Mock()
    session.get.side_effect = [busy, ok]
    delays = []
    monkeypatch.setattr(ranges._state, "session", session, raising=False)
    monkeypatch.setattr(ranges.time, "sleep", delays.append)
    assert ranges._transfer("https://example.invalid/", 10, 0, 3) == b"abc"
    assert delays == [77]
