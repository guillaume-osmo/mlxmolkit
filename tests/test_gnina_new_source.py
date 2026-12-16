"""Offline checks for source restrictions and holdout isolation."""

import hashlib
import json

import numpy as np
import pytest

from tools import gnina_new_source as new


def polymer(tag, source=9606):
    return {
        "rcsb_polymer_entity_container_identifiers": {
            "uniprot_ids": [f"P{tag}"],
            "asym_ids": [str(tag)],
        },
        "pfams": [{"rcsb_pfam_accession": f"PF{tag}"}],
        "rcsb_polymer_entity_group_membership": [
            {"aggregation_method": "sequence_identity", "group_id": f"{tag}_30"}
        ],
        "rcsb_entity_source_organism": [{"ncbi_taxonomy_id": source}],
    }


@pytest.fixture
def veto():
    return {
        "pdb": {"8AAA"},
        "ccd": {"ABC"},
        "uniprot": {"P3"},
        "pfam": {"PF4"},
        "clusters": {"5_30"},
        "scaffolds": {"c1ccccc1"},
    }


def test_candidates():
    assert new.candidates([["2DEF", "LIG"], ["1ABC", "01A"]]) == [
        ("1ABC", "01A"),
        ("2DEF", "LIG"),
    ]
    for invalid in (
        [],
        [["1abc", "LIG"]],
        [["1ABC", None]],
        [["1ABC", "A_B"]],
        [["1ABC", "LIG"]] * 2,
    ):
        with pytest.raises(ValueError):
            new.candidates(invalid)


def test_source_and_all_entities(veto):
    data = {"1ABC": {"rcsb_id": "1ABC", "polymer_entities": [polymer(1), polymer(2)]}}
    other = data["1ABC"]["polymer_entities"][1]
    for allowed in (9606, 10090, 10116, 9913, 9796):
        other["rcsb_entity_source_organism"] = [{"ncbi_taxonomy_id": allowed}]
        assert new._protein("1ABC", data, data, veto) is None
    for invalid in (
        None,
        [],
        [{}],
        [{"ncbi_taxonomy_id": 9606}, {"ncbi_taxonomy_id": 1234}],
    ):
        other["rcsb_entity_source_organism"] = invalid
        assert (
            new._protein("1ABC", data, data, veto) == "missing or out-of-scope source"
        )


def test_screen_checks_every_match_and_keeps_prior_training(veto):
    pytest.importorskip("rdkit")
    meta = {
        f"{i}AAA": {"rcsb_id": f"{i}AAA", "polymer_entities": [polymer(1), polymer(i)]}
        for i in range(2, 6)
    }
    ccd = {"DEF": {"SMILES": "CCO"}, "GHI": {"SMILES": "Cc1ccccc1"}}
    pairs = [(p, "DEF") for p in meta] + [
        ("8AAA", "DEF"),
        ("2AAA", "ABC"),
        ("2AAA", "GHI"),
    ]
    good, rejected = new.screen(pairs, meta, meta, ccd, veto, ({"2AAA"}, {"DEF"}))
    assert good == [
        {
            "pdb": "2AAA",
            "ccd": "DEF",
            "uniprot": ["P1", "P2"],
            "pfam": ["PF1", "PF2"],
            "clusters": ["1_30", "2_30"],
            "scaffold": "",
            "prior_pdb": True,
            "prior_ccd": True,
        }
    ]
    assert rejected == {
        "PDB": 1,
        "CCD": 1,
        "UniProt": 1,
        "Pfam": 1,
        "sequence cluster": 1,
        "scaffold": 1,
    }


def test_both_pilot_pdb_roles_and_secondary_chains(tmp_path, veto):
    meta = {
        f"{i}AAA": {"polymer_entities": [polymer(i), polymer(i + 10)]}
        for i in range(1, 5)
    }
    np.savez(tmp_path / "valid.npz", group=["A_HUMAN_1_42/1aaa_A_rec_2aaa_def"])
    np.savez(tmp_path / "test.npz", group=["B_MOUSE_1_27/3aaa_A_rec_4aaa_ghi"])
    new.protect_pilot(veto, tmp_path, meta)
    assert veto["pdb"] == {"8AAA"} | meta.keys()
    assert veto["ccd"] == {"ABC", "DEF", "GHI"}
    assert veto["uniprot"] == {"P1", "P2", "P3", "P4", "P11", "P12", "P13", "P14"}


def test_cache_and_manifest_identity(tmp_path, monkeypatch, veto):
    pytest.importorskip("rdkit")
    root = tmp_path / "new"
    root.mkdir()
    (root / "candidates.json").write_text('[["1XYZ","TST"],["2DEF","ALT"]]')
    (tmp_path / "train.json").write_text("[]")
    with pytest.raises(ValueError, match="manifest"):
        new.build(tmp_path, tmp_path, tmp_path, tmp_path, root)
    monkeypatch.setattr(new, "ELIGIBLE_SHA256", hashlib.sha256(b"[]").hexdigest())
    monkeypatch.setattr(new, "_veto", lambda *_: veto)
    np.savez(tmp_path / "valid.npz", group=["A_HUMAN_1_42/3aaa_A_rec_3aaa_def"])
    np.savez(tmp_path / "test.npz", group=["B_MOUSE_1_27/4aaa_A_rec_4aaa_ghi"])
    meta = {
        pdb: {"rcsb_id": pdb, "polymer_entities": [polymer(i)]}
        for pdb, i in [("1XYZ", 1), ("3AAA", 3), ("4AAA", 4)]
    }
    for name in ("meta", "seqmeta"):
        (tmp_path / f"{name}.json").write_text(json.dumps(meta))
    (tmp_path / "ccd.json").write_text("{}")
    (tmp_path / "ligand-cache.json").write_text('{"TST":{"SMILES":"CCO"}}')
    with pytest.raises(FileNotFoundError, match="fetch-metadata"):
        new.build(tmp_path, tmp_path, tmp_path, tmp_path, root)

    def supplement(_, ids, kind, fields, fetch):
        if kind == "protein":
            assert ids == {"2DEF"} and "ncbi_taxonomy_id" in fields
            return {"2DEF": {"rcsb_id": "2DEF", "polymer_entities": [polymer(2)]}}
        assert ids == {"ALT"}
        return {"ALT": {"SMILES": "C"}}

    monkeypatch.setattr(new, "_supplement", supplement)
    audit = new.build(tmp_path, tmp_path, tmp_path, tmp_path, root)
    assert audit["eligible"] == audit["neither_prior_id"] == 2
    assert (
        audit["eligible_sha256"]
        == hashlib.sha256((root / "eligible.json").read_bytes()).hexdigest()
    )
