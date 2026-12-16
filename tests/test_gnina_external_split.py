"""Offline tests for identifying eligible Runs N' Poses systems."""

import csv
import hashlib
import io
import json
import struct

import numpy as np
import pytest

from tools import gnina_external_split as external


def entity(chain="A", uniprot="P001", pfam="PF01", taxon=9606):
    return {
        "rcsb_entity_source_organism": [{"ncbi_taxonomy_id": taxon}],
        "rcsb_polymer_entity_container_identifiers": {
            "asym_ids": [chain],
            "auth_asym_ids": ["Z"],
            "uniprot_ids": [uniprot] if uniprot else None,
        },
        "pfams": [{"rcsb_pfam_accession": pfam}] if pfam else None,
    }


def entry(pdb, *chains):
    return {
        "rcsb_id": pdb,
        "rcsb_accession_info": {"initial_release_date": "2023-01-01T00:00:00Z"},
        "polymer_entities": list(chains),
    }


def setup_files(tmp_path, monkeypatch, rows):
    for name, rec, lig, ccd in [
        ("train", "1AAA", "1AAB", "111"),
        ("valid", "1BBB", "1BBC", "222"),
        ("test", "1CCC", "1CCD", "333"),
    ]:
        np.savez(tmp_path / f"{name}.npz", group=[f"POCKET/{rec}_A_rec_{lig}_{ccd}"])
    meta = {
        pdb: entry(pdb, entity("X", "P0", "PF0"))
        for pdb in external._pilot_ids(tmp_path)[0]
    }
    filename = b"POCKET/1ddd_A_rec_0.gninatypes"
    index = bytes([len(filename)]) + filename + struct.pack("<Q", 12)
    (tmp_path / "full_rec_index.bin").write_bytes(index)
    monkeypatch.setattr(external, "_INDEX_SHA256", hashlib.sha256(index).hexdigest())
    fields = [
        "system_id",
        "entry_pdb_id",
        "cluster",
        "num_ligand_chains",
        "ligand_ccd_code",
        "release_date",
    ]
    with (tmp_path / "annotations.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        for pdb, chains, options in rows:
            meta.setdefault(pdb, entry(pdb, *chains))
            writer.writerow(
                [
                    pdb.lower() + "__1__" + options.get("asym", "1.A") + "__1.L",
                    pdb,
                    "c1",
                    options.get("count", 1),
                    options.get("ccd", "NEW"),
                    options.get("date", "2023-01-01"),
                ]
            )
    digest = hashlib.sha256((tmp_path / "annotations.csv").read_bytes()).hexdigest()
    monkeypatch.setattr(external, "_ANNOTATIONS_SHA256", digest)
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    return meta


def test_eligible_and_strict(tmp_path, monkeypatch):
    setup_files(
        tmp_path,
        monkeypatch,
        [
            ("2AAA", [entity(), entity(chain="B", taxon=1234)], {}),
            ("2BBB", [entity(pfam="PF0")], {}),
            ("2CCC", [entity(), entity(chain="B", pfam=None)], {"asym": "1.A_1.B"}),
        ],
    )
    result = external.select_external(tmp_path, tmp_path)
    assert len(result) == 3
    assert result["2aaa__1__1.A__1.L"] == {
        "cluster": "c1",
        "date": "2023-01-01",
        "strict": True,
        "ccd": "NEW",
        "pfam": "PF01",
        "uniprot": "P001",
    }
    assert result["2bbb__1__1.A__1.L"]["strict"] is False
    assert result["2ccc__1__1.A_1.B__1.L"]["strict"] is False


def test_drop_ambiguous_or_exposed(tmp_path, monkeypatch):
    rows = [
        ("1DDD", [entity()], {}),  # in the full receptor cache
        ("1CCD", [entity()], {}),  # source PDB in pilot test
        ("2AAA", [entity()], {"ccd": "222"}),  # validation ligand
        ("2BBB", [entity(uniprot="P0")], {}),
        ("2CCC", [entity(uniprot=None)], {}),
        ("2DDD", [entity(taxon=1234)], {}),
        ("2EEE", [entity(taxon=None)], {}),
        ("2FFF", [entity()], {"asym": "1.A_1.B"}),
        ("2GGG", [entity()], {"date": "2023-01-02"}),
        ("2HHH", [entity()], {"count": 2}),
        ("2III", [entity()], {"date": "2022-12-31"}),
    ]
    meta = setup_files(tmp_path, monkeypatch, rows)
    meta["2III"]["rcsb_accession_info"]["initial_release_date"] = "2022-12-31T00:00:00Z"
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    assert not external.select_external(tmp_path, tmp_path)
    del meta["1AAB"]
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="1AAB"):
        external.select_external(tmp_path, tmp_path)


def test_index_integrity(tmp_path):
    bad = tmp_path / "bad.bin"
    bad.write_bytes(b"")
    with pytest.raises(ValueError, match="receptor index"):
        external._receptors(bad)
    (tmp_path / "annotations.csv").write_bytes(b"")
    with pytest.raises(ValueError, match="annotations"):
        list(external._annotations(tmp_path))


def test_download_and_reuse_metadata(tmp_path, monkeypatch):
    meta = setup_files(tmp_path, monkeypatch, [("2AAA", [entity()], {})])
    dest = tmp_path / "external"
    dest.mkdir()
    (dest / "annotations.csv").write_bytes((tmp_path / "annotations.csv").read_bytes())
    calls = []

    def mock(url, timeout):
        calls.append(url)
        return io.BytesIO(
            json.dumps({"data": {"entries": list(meta.values())}}).encode()
        )

    monkeypatch.setattr(external.urllib.request, "urlopen", mock)
    external.fetch_metadata(dest, tmp_path)
    external.fetch_metadata(dest, tmp_path)
    assert len(calls) == 1
    assert all(key in calls[0] for key in meta)
    assert json.loads((dest / "meta.json").read_text()) == meta
