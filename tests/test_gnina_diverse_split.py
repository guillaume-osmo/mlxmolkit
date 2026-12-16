"""Offline protection and reproducibility tests for the expanded split."""

import numpy as np
import pytest

from tools import gnina_diverse_split as split
from tools.gnina_split import Row


def group(gene="NEW", rec="1abc", source="2def", ccd="lig"):
    pocket = f"{gene}_HUMAN_1_200_0"
    key = f"{pocket}/{rec}_A_rec_{source}_{ccd}"
    return [Row(label, rec, f"{key}_lig_{label}", key, pocket) for label in (0, 1)]


def test_candidates_disjoint_and_complete():
    held = group("HOLD", "3ghi", "4jkl", "abc")
    good = group()
    blocked = group("OCCUPIED")
    train = good + blocked + group("HOLD") + group(rec="4JKL") + group(source="3GHI")
    train += group(ccd="ABC") + group("SINGLE")[:1]
    assert split._candidates(train[::-1], held[:1], {blocked[0].pocket}) == good


def test_held_out_cache_only_reserves_actual_groups(tmp_path):
    valid = group("VAL", "3ghi", "4jkl", "val")
    test = group("TEST", "5mno", "6pqr", "tst")
    unused = group("UNUSED", "7stu", "8vwx", "zzz")
    folds = {"train": group(), "valid": valid + unused, "test": test}
    for name, rows in (("valid", valid), ("test", test)):
        np.savez(
            tmp_path / f"{name}.npz",
            group=[r.group for r in rows],
            pose=[r.ligand for r in rows],
        )
    held = split._actual(tmp_path, folds)
    assert held == valid + test
    assert split._candidates(valid + unused, held, set()) == unused


def test_protect_all_chains_and_pdb_roles():
    def entity(name):
        return {"rcsb_polymer_entity_container_identifiers": {"uniprot_ids": [name]}}

    meta = {
        "1ABC": {"polymer_entities": [entity("A"), entity("B")]},
        "2DEF": {"polymer_entities": [entity("C")]},
    }
    assert split._held_uniprot(group(), meta) == {"A", "B", "C"}


def test_prepend_exact_original_and_reject_drift():
    old = group()
    extra = group("OTHER")
    assert split._ordered(extra + old, old) == old + extra
    with pytest.raises(ValueError, match="original"):
        split._ordered(extra + old[:1], old)
    with pytest.raises(ValueError, match="duplicate"):
        split._ordered(extra + extra + old, old)


def test_changed_training_manifest(tmp_path):
    (tmp_path / "train.json").write_text("[]")
    with pytest.raises(ValueError, match="separate"):
        split.build(tmp_path, tmp_path, tmp_path, tmp_path)
    with pytest.raises(ValueError, match="manifest"):
        split.build(tmp_path, tmp_path, tmp_path, tmp_path / "new")
