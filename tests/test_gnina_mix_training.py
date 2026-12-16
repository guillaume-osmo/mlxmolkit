"""CPU invariants for training on competitions from multiple sources."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from tools.train_gnina_mix import (
    batches,
    calibration,
    combine,
    conv,
    evaluate,
    load,
    mixed_index,
)


def test_rejects_different_frozen_network_across_sources(tmp_path):
    (tmp_path / "fast.npz").write_bytes(b"base")
    for name in ("cross", "decoy", "shard"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "fast.npz").write_bytes(b"other" if name == "shard" else b"base")
    with pytest.raises(ValueError, match="Inconsistent fast checkpoint"):
        load(tmp_path, [folder])


@pytest.mark.parametrize("slot,replacement", [(0, 1), (10, 1), (10, 5)])
def test_rejects_bad_reference_before_scoring(tmp_path, slot, replacement):
    groups = [np.arange(5), np.arange(5, 10)]
    y = np.tile([0, 0, 0, 0, 1], 2)
    ids = np.tile(np.arange(10), 2)
    # Reorder Vina, duplicate a fast choice, or move it to the other system.
    # The three corruptions leave the labels unchanged.
    if slot == 0:
        ids[[0, replacement]] = ids[[replacement, 0]]
    else:
        ids[slot] = replacement
    np.savez(tmp_path / "reference.npz", indices=ids, labels=np.tile(y, 2))
    with pytest.raises(ValueError, match="Incorrect calibration shortlist"):
        calibration(tmp_path, {"groups": groups, "label": y})


def part(name, n=4, pocket="p"):
    label = np.zeros(n, dtype=np.uint8)
    label[0] = 1
    return {
        "group_name": np.repeat(name, n),
        "pocket_name": np.repeat(pocket, n),
        "label": label,
        "y": torch.tensor(label, dtype=torch.float32),
        "x": torch.arange(n)[:, None],
        "base": torch.zeros((n, 2)),
    }


def test_group_offsets_and_pocket_scope():
    t = combine([part("x"), part("z"), part("a"), part("b", pocket="q")])
    assert t["cross_rows"] == 4 and t["cross_groups"] == 1
    assert len(t["groups"]) == 4
    np.testing.assert_array_equal(t["group"], np.repeat(np.arange(4), 4))
    assert t["pocket"][0] != t["pocket"][4] == t["pocket"][8] != t["pocket"][12]
    with pytest.raises(ValueError, match="Duplicate"):
        combine([part("x"), part("z"), part("z")])


@pytest.mark.parametrize("share", [0.25, 0.5])
def test_batches_have_exact_source_shares_and_full_coverage(share):
    index = conv.GroupIndex(
        {
            "group": np.repeat(np.arange(11), 2),
            "label": np.tile([0, 1], 11),
            "pocket": np.repeat([0, 0, 0, 1, 2, 3, 3, 4, 5, 5, 6], 2),
        }
    )
    initial = index.train_weight.copy()
    seen = []
    for ids in batches(index, 7, 3, share, np.random.default_rng(28)):
        seen.extend(ids)
        for rows, expected in ((ids[ids < 7], share), (ids[ids >= 7], 1 - share)):
            weights = index.train_weight[rows]
            assert weights.sum() == pytest.approx(expected * len(ids))
            np.testing.assert_allclose(
                weights / weights.sum(), initial[rows] / initial[rows].sum()
            )
    assert sorted(seen) == list(range(11))
    with pytest.raises(ValueError, match="both sources"):
        next(batches(index, 10, 3, share, np.random.default_rng(28)))


def test_remining_keeps_cross_and_remaps_features():
    t = combine([part("cross", 21), part("a", 21), part("b", 3)])
    z = np.arange(len(t["label"]), dtype=float)
    for scores, expected in ((z, range(26, 42)), (-z, range(22, 38))):
        current, neg = mixed_index(t, scores)
        assert set(neg) == {*expected, 43, 44}
        rows, _, pos, negative, _ = current["index"].batch([0, 1, 2], "cpu")
        assert set(rows.tolist()) == {*range(21), 21, *neg, 42}
        assert pos.sum(1).tolist() == [1, 1, 1]
        assert negative.sum(1).tolist() == [20, 16, 2]
        assert t["x"][rows][:21, 0].tolist() == list(range(21))


def test_validation_gives_both_sources_equal_weight():
    # Three CrossDocked hits in one pocket and a miss in the other.
    cross = {
        "index": conv.GroupIndex(
            {
                "group": np.repeat(np.arange(4), 2),
                "label": np.tile([1, 0], 4),
                "pocket": np.repeat([0, 0, 0, 1], 2),
            }
        )
    }
    panels = np.tile(np.arange(5), (2, 1, 1))
    result = evaluate(
        cross,
        {"label": np.array([0, 0, 0, 0, 1])},
        panels,
        np.array([1, 0, 1, 0, 1, 0, 0, 1]),
        np.arange(5, dtype=float),
    )
    assert result["cross"]["hits"] == 3
    assert result["cross"]["top1"] == pytest.approx(0.5)
    assert result["decoy"]["top1"] == 1
    assert result["top1"] == pytest.approx(0.75)
    assert result["list_loss"] == pytest.approx(
        (result["cross"]["list_loss"] + result["decoy"]["list_loss"]) / 2
    )
