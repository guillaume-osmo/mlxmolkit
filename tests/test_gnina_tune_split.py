"""Exercise split isolation without downloading any training data."""

import json

import numpy as np
import pytest

from tools import gnina_tune_split as tune
from tools.gnina_split import Row


def group(rec="1aaa", ligand="2bbb", compound="abc", protein="A"):
    pocket = f"{protein}_HUMAN_10_200_0"
    receptor = f"{pocket}/{rec}_A_rec"
    name = f"{receptor}_{ligand}_{compound}"
    return [
        Row(i, receptor + "_0.gninatypes", f"{name}_lig_{i}.gninatypes", name, pocket)
        for i in (0, 1)
    ]


def polymer(uniprot="P1", family="PF1", cluster="12_30"):
    return {
        "rcsb_polymer_entity_container_identifiers": {
            "uniprot_ids": [uniprot] if uniprot else None
        },
        "pfams": [{"rcsb_pfam_accession": family}] if family else None,
        "rcsb_polymer_entity_group_membership": [
            {"aggregation_method": "sequence_identity", "group_id": cluster}
        ]
        if cluster
        else None,
    }


@pytest.fixture
def veto():
    return {
        "pdb": {"8XXX"},
        "ccd": {"XYZ"},
        "uniprot": {"P2"},
        "pfam": {"PF2"},
        "clusters": {"13_30"},
        "scaffolds": {"c1ccccc1"},
    }


def test_identifiers_and_group_rejection(veto):
    pytest.importorskip("rdkit")
    good = group()
    rows = good + group("8xxx") + group(ligand="8xxx") + group(ligand="3ccc")
    rows += group(compound="xyz") + group(compound="def") + group(compound="ghi")
    meta = {
        p: {"rcsb_id": p, "polymer_entities": [polymer()]}
        for p in ["1AAA", "2BBB", "3CCC"]
    }
    # A second polymer from the ligand-source structure shares a family.
    meta["3CCC"]["polymer_entities"].append(polymer(family="PF2"))
    ccd = {"ABC": {"SMILES": "CCO"}, "DEF": {"SMILES": "Cc1ccccc1"}}
    retained, reasons = tune._filter(rows, meta, meta, ccd, veto)
    assert retained == good
    assert reasons == {
        "PDB": 2,
        "Pfam": 1,
        "CCD": 1,
        "scaffold": 1,
        "unresolved ligand": 1,
    }


@pytest.mark.parametrize(
    ("params", "reason"),
    [
        ({"uniprot": "P2"}, "UniProt"),
        ({"family": "PF2"}, "Pfam"),
        ({"cluster": "13_30"}, "sequence cluster"),
        ({"uniprot": None}, "incomplete UniProt or Pfam"),
        ({"family": None}, "incomplete UniProt or Pfam"),
        ({"cluster": None}, "incomplete cluster"),
        ({"cluster": "13_50"}, "incomplete cluster"),
    ],
)
def test_veto_all_chains(params, reason, veto):
    meta = {
        "1AAA": {"rcsb_id": "1AAA", "polymer_entities": [polymer(), polymer(**params)]}
    }
    assert tune._protein_rejection("1AAA", meta, meta, veto) == reason
    assert tune._protein_rejection("1AAA", meta, {}, veto) == "unresolved protein"


def test_check_actual_held_out_caches(tmp_path):
    folds = {
        "train": group(),
        "valid": group("3ccc", "4ddd", "def", "B"),
        "test": group("5eee", "6fff", "ghi", "C"),
    }
    for name in ("valid", "test"):
        rows = folds[name]
        np.savez(
            tmp_path / (name + ".npz"),
            group=[r.group for r in rows],
            pose=[r.ligand for r in rows],
        )
    tune._check_holdout(tmp_path, folds)
    for rows in [
        group(ligand="3ccc"),
        group("6fff"),
        group(compound="def"),
        group(protein="C"),
    ]:
        with pytest.raises(ValueError, match="overlaps"):
            tune._check_holdout(tmp_path, folds | {"train": rows})
    with pytest.raises(ValueError, match="Unrecognised"):
        tune._check_holdout(tmp_path, folds | {"valid": []})


def test_new_metadata_is_opt_in(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError, match="fetch-metadata"):
        tune._supplement(tmp_path, ["1AAA"], "protein", "fields", False)

    def fetch(path, ids, kind, fields):
        path.write_text(json.dumps({ids[0]: {}}))
        return json.loads(path.read_text())

    with monkeypatch.context() as m:
        m.setattr(tune, "_fetch", fetch)
        assert tune._supplement(tmp_path, ["1AAA"], "protein", "fields", True) == {
            "1AAA": {}
        }
    assert tune._supplement(tmp_path, ["1AAA"], "protein", "fields", False) == {
        "1AAA": {}
    }
    next(tmp_path.glob("*.json")).write_text('{"2BBB":{}}')
    with pytest.raises(ValueError, match="Unexpected RCSB"):
        tune._supplement(tmp_path, ["1AAA"], "protein", "fields", False)
