"""DecoyDB selective ZIP retrieval with a synthetic local archive."""

import hashlib
import io
import zipfile

import pytest

from tools import fetch_gnina_decoydb as decoy


@pytest.fixture
def archive(monkeypatch):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as stream:
        for key in ("1ABC-DEF", "2HIJ-KLM"):
            for suffix in decoy.SUFFIXES:
                stream.writestr(f"PDBdata/{key[:2]}/{key}/{key}_{suffix}", suffix)
    raw = buffer.getvalue()
    offset = raw.index(b"PK\x01\x02")
    monkeypatch.setattr(decoy, "SIZE", len(raw))
    monkeypatch.setattr(decoy, "OFFSET", offset)
    monkeypatch.setattr(decoy, "TAIL_SHA256", hashlib.sha256(raw[offset:]).hexdigest())
    requests = []

    def read(url, size, lo, hi):
        assert (url, size) == (decoy.URL, len(raw))
        requests.append((lo, hi))
        return raw[lo:hi]

    monkeypatch.setattr(decoy, "_transfer", read)
    return requests


def test_selected_range_and_resume(tmp_path, archive):
    first, second = "1ABC-DEF", "2HIJ-KLM"
    decoy.fetch(tmp_path, [first, first])
    assert len(archive) == 2
    assert archive[0] == (decoy.OFFSET, decoy.SIZE)
    assert archive[1][0] == 0 and archive[1][1] < decoy.OFFSET
    structures = tmp_path / "structures"
    assert not (structures / second).exists()
    decoy.fetch(tmp_path, [first])
    assert len(archive) == 2
    for suffix in decoy.SUFFIXES:
        assert (structures / first / f"{first}_{suffix}").read_text() == suffix
    ligand = structures / first / f"{first}_ligand.pdbqt"
    ligand.write_bytes(b"!" * ligand.stat().st_size)
    decoy.fetch(tmp_path, [first, second])
    assert sorted(archive[2:]) == [archive[1], (archive[1][1], decoy.OFFSET)]
    assert ligand.read_text() == "ligand.pdbqt"


def test_corruption_and_missing_entries(tmp_path, archive, monkeypatch):
    key = "1ABC-DEF"
    with pytest.raises(ValueError, match="PDB-CCD"):
        decoy.fetch(tmp_path, ["../path"])
    assert not archive
    with pytest.raises(ValueError, match="Incomplete"):
        decoy.fetch(tmp_path, ["9ABC-DEF"])
    read = decoy._transfer

    def corrupt(*args):
        return read(*args)[:-1] + b"!"

    monkeypatch.setattr(decoy, "_transfer", corrupt)
    with pytest.raises(zipfile.BadZipFile, match="CRC"):
        decoy.fetch(tmp_path, [key])
    assert not (tmp_path / "structures").exists()
    (tmp_path / "structures.tail").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="digest"):
        decoy.fetch(tmp_path, [key])
