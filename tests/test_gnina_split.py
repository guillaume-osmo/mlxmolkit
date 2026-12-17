import pytest

from tools.gnina_split import select


def _poses(pocket, rec, source, code):
    prefix = f"{pocket}/{rec}_A_rec"
    return [
        f"{label} 0.0000 2.0000 {prefix}_0.gninatypes "
        f"{prefix}_{source}_{code}_lig_tt_docked_{label}.gninatypes #-3.3\n"
        for label in (0, 1)
    ]


def _write(root, name, rows):
    (root / f"it2_tt_v1.3_10p20n_{name}.types").write_text("".join(rows))


def _all(rec, lig):
    return True


def test_pocket_assignment_and_leakage(tmp_path):
    test = _poses("A_HUMAN_1", "1aaa", "1bbb", "aaa")
    valid = _poses("B_RAT_1", "2aaa", "2bbb", "bbb")
    train = _poses("C_BOVIN_1", "3aaa", "3bbb", "ccc")
    # Exclude shared protein prefixes, PDB IDs across roles, and ligand codes.
    conflicts = [
        _poses("A_HUMAN_2", "4aaa", "4bbb", "ddd"),
        _poses("D_MOUSE_1", "1bbb", "5bbb", "eee"),
        _poses("E_HORSE_1", "6aaa", "2aaa", "fff"),
        _poses("F_HUMAN_1", "7aaa", "7bbb", "bbb"),
        _poses("G_OTHER_1", "8aaa", "8bbb", "ggg"),
    ]
    extra = [row for group in conflicts for row in group]
    _write(tmp_path, "test0", test)
    _write(tmp_path, "test1", _poses("B_RAT_1", "9aaa", "9bbb", "xxx"))
    _write(tmp_path, "test2", train + extra)
    _write(tmp_path, "train0", valid + train + extra)
    result = select(tmp_path, _all)
    for split, rows in (("train", train), ("valid", valid), ("test", test)):
        assert [r.ligand for r in result[split]] == [l.split()[4] for l in rows]
        assert [r.label for r in result[split]] == [0, 1]
    # Missing valid data must not let its keys move into training.
    partial = select(tmp_path, lambda rec, lig: not rec.startswith("B_RAT"))
    assert partial["valid"] == []
    assert partial["train"] == result["train"]


def test_whole_groups_and_per_pocket_cap(tmp_path):
    for name in ("test1", "test2", "train0"):
        _write(tmp_path, name, [])
    rows = [
        line
        for code in ("aaa", "bbb", "ccc")
        for pocket in ("A_MOUSE_1", "B_HORSE_1")
        for line in _poses(pocket, "1aaa", "1bbb", code)
    ]
    rows += _poses("C_RAT_1", "2aaa", "2bbb", "ddd")[:1]
    _write(tmp_path, "test0", rows)
    first = select(tmp_path, _all, max_groups=1)["test"]
    assert len(first) == 4
    assert len({r.pocket for r in first}) == 2
    _write(tmp_path, "test0", reversed(rows))
    assert first == select(tmp_path, _all, max_groups=1)["test"]
    without = select(tmp_path, lambda rec, lig: lig != first[0].ligand, max_groups=1)
    assert len(without["test"]) == 4
    assert all(r.group != first[0].group for r in without["test"])


def test_unassigned_and_ambiguous_pockets(tmp_path):
    for name in ("test0", "test1", "test2"):
        _write(tmp_path, name, [])
    rows = _poses("A_HUMAN_1", "1aaa", "1bbb", "aaa")
    _write(tmp_path, "train0", rows)
    with pytest.raises(ValueError, match="Unassigned"):
        select(tmp_path, _all)
    for name in ("test1", "test2"):
        _write(tmp_path, name, rows)
    with pytest.raises(ValueError, match="Overlapping"):
        select(tmp_path, _all)
