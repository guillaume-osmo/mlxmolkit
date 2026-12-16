import numpy as np
import pytest

pytest.importorskip("torch")
from tools.train_gnina_decoy import competitions, mine, slates, subset, validation


def test_hard_and_mixed_mining():
    y = np.zeros(60, dtype=int)
    y[[0, 10, 37]] = 1
    g = np.repeat([1, 5], 30)
    groups = competitions(g)
    z = np.arange(len(y))
    rng = np.random.default_rng(28)
    hard = mine(groups, y, z, "hard", rng)
    assert len(hard) == 35
    assert set(hard) == {0, 10, 37, *range(14, 30), *range(44, 60)}
    changed = mine(groups, y, -z, "hard", rng)
    assert 1 in changed and 29 not in changed
    mixed = mine(groups, y, z, "mixed", rng)
    assert len(mixed) == 35 and {0, 1, 2, 3, 4, 10, 29, 30, 31, 32, 33, 37, 59} <= set(
        mixed
    )
    view = subset({"group": g, "pocket": g, "label": y}, hard)
    idx, _, pos, neg, _ = view["index"].batch([0, 1], "cpu")
    assert set(idx.tolist()) == set(hard)
    assert int(pos.sum()) == 3 and int(neg.sum()) == 32
    with pytest.raises(ValueError, match="both classes"):
        mine(groups, np.zeros_like(y), z, "hard", rng)


def test_panel_does_not_drop_all_negative_systems():
    g = competitions(np.repeat([0, 1], 8))
    z = np.arange(16)
    panels = slates(g, z)
    np.testing.assert_array_equal(panels[:, 0], [[0, 1, 2, 3, 4], [7, 6, 5, 4, 3]])
    labels = np.zeros(len(z), dtype=int)
    labels[4] = 1
    m = validation(panels, z, labels)
    assert m["hits"] == 1 and m["top1"] == 0.25
    assert m["vina_hits"] == 1 and m["fast_hits"] == 0
    with pytest.raises(ValueError, match="positive"):
        validation(panels, z, labels * 0)
