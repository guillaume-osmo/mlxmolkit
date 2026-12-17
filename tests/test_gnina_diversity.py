"""Offline tests for training-set diversity counts."""

import json

import pytest

from tools.gnina_diversity import annotations, snapshots, summarize
from tools.gnina_split import Row


def row(code, label=0):
    pocket = "ABC_HUMAN_10_200_0"
    rec = f"{pocket}/1aaa_B_rec"
    group = f"{rec}_2bbb_{code}"
    return Row(label, rec + "_0", f"{group}_lig_{label}", group, pocket)


def polymer(uniprot, pfam):
    return {
        "rcsb_polymer_entity_container_identifiers": {"uniprot_ids": [uniprot]},
        "pfams": [{"rcsb_pfam_accession": pfam}],
    }


def test_group_coverage_and_scaffold_merging():
    pytest.importorskip("rdkit")
    meta = {
        "1AAA": {
            "rcsb_id": "1AAA",
            "polymer_entities": [
                polymer("P2", "PF1"),
                polymer("P1", "PF2"),
                polymer("P1", "PF2"),
            ],
        },
        "2BBB": {"rcsb_id": "2BBB", "polymer_entities": [polymer("P3", "PF3")]},
    }
    ccd = {
        "ABC": {"SMILES": "Cc1ccccc1"},
        "DEF": {"SMILES": "CCc1ccccc1.Cl"},
        "GHI": {"SMILES": "CC(C)O"},
    }
    groups = annotations([row("abc"), row("abc", 1), row("def"), row("ghi")], meta, ccd)
    assert groups[row("abc").group] == {
        "pdb": "1AAA",
        "ccd": "ABC",
        "pfam": ["PF1", "PF2"],
        "uniprot": ["P1", "P2"],
        "scaffold": "c1ccccc1",
    }
    stats = summarize(groups)
    assert stats["groups"] == stats["ccd"] == 3
    assert stats["uniprot"] == stats["pfam"] == 2
    assert stats["top10_pfam_fraction"] == 1
    assert stats["scaffolds"] == stats["acyclic_ccd"] == 1
    assert stats["top_scaffold_fraction"] == 2 / 3
    acyclic = summarize({"acyclic": groups[row("ghi").group]})
    assert acyclic["top_scaffold_fraction"] == 0
    assert acyclic["acyclic_groups"] == 1


def test_missing_annotations():
    with pytest.raises(ValueError, match="1AAA"):
        annotations([row("abc")], {}, {})
    meta = {"1AAA": {"rcsb_id": "1AAA", "polymer_entities": [polymer("P1", "PF1")]}}
    with pytest.raises(ValueError, match="ABC"):
        annotations([row("abc")], meta, {})
    with pytest.raises(ValueError, match="Empty"):
        summarize({})


def test_concentration_counts_each_group_once():
    groups = {
        i: {
            "pdb": str(i),
            "uniprot": [str(i)],
            "pfam": ["F" + str(i)],
            "scaffold": str(i),
            "ccd": str(i),
        }
        for i in range(12)
    }
    groups[1]["pfam"].append("F0")
    groups[0]["pfam"].append("F1")
    stats = summarize(groups)
    assert stats["top_pfam_fraction"] == 2 / 12
    assert stats["top10_pfam_fraction"] == stats["top10_scaffold_fraction"] == 10 / 12


def test_snapshot_batches(tmp_path):
    for file, key in (
        ("meta", "1AAA"),
        ("ccd", "ABC"),
        ("protein-new", "1BBB"),
        ("ligand-new", "DEF"),
    ):
        (tmp_path / f"{file}.json").write_text(json.dumps({key: {}}))
    meta, ccd = snapshots(tmp_path, tmp_path)
    assert set(meta) == {"1AAA", "1BBB"}
    assert set(ccd) == {"ABC", "DEF", "MLR"}
