"""Verify group filtering, data-dependent weights and docked validation."""

import numpy as np
import pytest

from tools.gnina_diverse_weights import additions, balance, docked_rows
from tools.gnina_split import Row


def test_added_coverage_requires_no_shared_family_and_nonempty_scaffold():
    meta = {
        "a": {"pfam": ["F"], "scaffold": "S"},
        "b": {"pfam": ["G", "F"], "scaffold": "T"},
        "c": {"pfam": ["G"], "scaffold": ""},
        "d": {"pfam": ["H"], "scaffold": "T"},
    }
    assert additions(meta, {"a"}) == {
        "groups": 3,
        "unseen_families": 2,
        "unseen_scaffold": 2,
        "both": 1,
    }


def test_inverse_frequencies_and_redocking():
    a = {"pfam": ["A"], "ccd": "X", "scaffold": "S"}
    b = {"pfam": ["B"], "ccd": "Y", "scaffold": "U"}
    groups = {"a": a, "b": a, "c": b}
    w = balance(groups, {"b"})
    np.testing.assert_allclose(w, [0.5, 1.5, 1.0])
    # Acyclic ligands sharing no compound code are distinct for weighting.
    groups = {k: dict(a, ccd=k, scaffold="") for k in groups}
    np.testing.assert_allclose(balance(groups, set()), 1)
    groups["b"]["ccd"] = "a"
    w = balance(groups, set())
    assert w[2] / w[0] == pytest.approx(np.sqrt(2))


def example():
    labels = [1, 0, 0, 1, 0, 1, 1, 0, 1]
    groups = [0, 1, 0, 1, 2, 2, 3, 3, 3]
    return [
        Row(
            label,
            "r",
            f"x_{'min' if i in (0, 5, 8) else 'docked'}_{i}",
            str(group),
            "p",
        )
        for i, (label, group) in enumerate(zip(labels, groups, strict=True))
    ]


def test_drop_minimized_and_single_class():
    rows = example()
    assert docked_rows(rows) == [rows[i] for i in (1, 3, 6, 7)]


def test_docked_competitions_and_weight_alignment():
    torch = pytest.importorskip("torch")
    from tools.train_gnina_diverse import balanced, docked, docked_indices

    rows = example()
    x = torch.arange(len(rows))
    data = {
        "group": np.asarray([int(r.group) for r in rows]),
        "group_name": np.asarray([r.group for r in rows]),
        "label": np.asarray([r.label for r in rows]),
        "pocket": np.zeros(len(rows), dtype=int),
        "pose": np.asarray([r.ligand for r in rows]),
        "x": x,
        "base": x,
        "y": x,
        "pred": x.numpy(),
    }
    assert [rows[i] for i in docked_indices(data)] == docked_rows(rows)
    view = docked(data)
    assert view["x"].tolist() == [1, 3, 6, 7]
    assert view["index"].npairs == 2
    assert view["index"].metrics(view["label"])["top1"] == pytest.approx(1.0)
    weights = np.array([1.5, 0.5])
    sample = {"group_name": np.array(["1", "3"]), "weight": weights}
    weighted = balanced(view, sample)
    np.testing.assert_array_equal(weighted["index"].train_weight, weights)
    np.testing.assert_array_equal(view["index"].train_weight, [1, 1])
    assert weighted["index"].metrics(view["label"]) == view["index"].metrics(
        view["label"]
    )
    for bad in (
        {"group_name": sample["group_name"][::-1]},
        {"weight": np.array([0, 2])},
        {"weight": np.array([np.nan, 1])},
    ):
        with pytest.raises(ValueError, match="Mismatched"):
            balanced(view, sample | bad)
    with pytest.raises(ValueError, match="No mixed"):
        docked_indices(data | {"label": np.zeros(len(rows))})
