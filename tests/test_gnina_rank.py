"""Grouped rankings, train-only offsets and MLX classifier export."""

import os
from pathlib import Path

import numpy as np
import pytest

from tools.export_gnina_rank import fold
from tools.gnina_radial import radial_pool
from tools.train_gnina_rank import Groups, check_split, fit, intercept, read_split


def grouped():
    return {
        "label": np.array([1, 0, 1, 0, 1, 1, 0, 0]),
        "group": np.array(list("aabbcccc")),
        "pocket": np.array(list("ppppqqqq")),
    }


def test_grouped_weights_and_checks():
    data = grouped()
    groups = Groups(data)
    np.testing.assert_allclose(groups.weight, [0.25, 0.25, 0.5])
    np.testing.assert_allclose(groups.pair_weight, [0.25, 0.25] + [0.125] * 4)
    assert np.all(data["group"][groups.pos] == data["group"][groups.neg])
    data["label"][1] = 1
    with pytest.raises(ValueError, match="both labels"):
        Groups(data)
    data["pocket"][1] = "q"
    with pytest.raises(ValueError, match="multiple pockets"):
        Groups(data)


@pytest.mark.parametrize("kind", ["pair", "list"])
def test_ranking_objective(kind):
    torch = pytest.importorskip("torch")
    data = grouped()
    groups = Groups(data)
    loss = groups.objective(kind, "cpu")
    z = torch.tensor(
        [1.0, -2.0, 3.0, 0.0, 4.0, 5.0, 1.0, 2.0],
        dtype=torch.float64,
        requires_grad=True,
    )
    score = loss(z)
    assert score.item() == pytest.approx(
        loss(z + torch.tensor([1, 1, -5, -5, 2, 2, 2, 2])).item()
    )
    assert loss(-z).item() > score.item()
    if kind == "list":
        assert score.item() == pytest.approx(
            groups.metrics(z.detach().numpy())["list_loss"]
        )
    score.backward()
    assert torch.isfinite(z.grad).all()
    assert (z.grad[data["label"] == 1] < 0).all()
    assert (z.grad[data["label"] == 0] > 0).all()
    data["features"] = np.repeat(data["label"][:, None], 512, axis=1).astype("f")
    data["fast"] = np.zeros(8)
    coef, bias = fit(data, groups, "cpu", "radial", kind, 0.3)
    assert not coef[:128].any()
    logits = data["features"] @ coef + bias
    assert groups.metrics(logits)["top1"] == 1
    assert loss(torch.tensor(logits, dtype=torch.float64)).item() < np.log(2)


def test_intercept_and_overlap():
    z = np.array([-10.0, -3.0, 5.0, 14.0])
    shifted = z + intercept(z, 0.25)
    assert np.mean(1 / (1 + np.exp(-shifted))) == pytest.approx(0.25)
    np.testing.assert_array_equal(np.argsort(z), np.argsort(shifted))
    data = {
        "group": ["a"],
        "pocket": ["p"],
        "pose": ["x"],
        "fast_sha256": "hash",
        "pool": radial_pool(),
    }
    other = dict(data, group=["b"], pocket=["q"], pose=["y"])
    check_split(data, other)
    for key in ("group", "pocket", "pose"):
        with pytest.raises(ValueError, match=key):
            check_split(data, other | {key: data[key]})
    with pytest.raises(ValueError, match="Incompatible"):
        check_split(data, other | {"fast_sha256": "other"})


def test_fold_updates_only_the_positive_logit():
    rng = np.random.default_rng(2)
    maps = rng.normal(size=(3, 128, 216)).astype("f")
    w = {
        "pose_output.weight": rng.normal(size=(2, 27648)).astype("f") * 0.01,
        "pose_output.bias": np.array([0.2, -0.7], dtype="f"),
        "affinity_output.weight": np.ones((1, 27648), dtype="f"),
    }
    pool = radial_pool()
    coef = rng.normal(size=512).astype("f")
    folded = fold(w, coef, 0.3, pool)
    np.testing.assert_array_equal(
        folded["affinity_output.weight"], w["affinity_output.weight"]
    )
    for k in ("pose_output.weight", "pose_output.bias"):
        np.testing.assert_array_equal(folded[k][0], w[k][0])
    delta = (
        maps.reshape(len(maps), -1)
        @ (folded["pose_output.weight"][1] - w["pose_output.weight"][1])
        + folded["pose_output.bias"][1]
        - w["pose_output.bias"][1]
    )
    expected = (pool @ maps.transpose(0, 2, 1)).reshape(len(maps), -1) @ coef + 0.3
    np.testing.assert_allclose(delta, expected, atol=1e-5)


def test_real_ranker_export():
    if not os.getenv("GNINA_RANK") or not os.getenv("GNINA_PILOT"):
        pytest.skip("requires GNINA_RANK and GNINA_PILOT")
    import mlx.core as mx

    from mlxmolkit.gnina import CrossDock2018
    from mlxmolkit.gnina_grid import gnina_grid
    from tools.gnina_pilot import sample

    root = Path(os.environ["GNINA_RANK"])
    pilot = Path(os.environ["GNINA_PILOT"])
    test = read_split(root / "test.npz")
    fast = CrossDock2018(pilot / "fast.npz")
    ranker = CrossDock2018(root / "ranker.npz")
    with np.load(root / "rank_head.npz") as h:
        expected = test["fast"] + test["features"] @ h["weight"] + h["bias"]
    splits, rec, lig = sample(pilot, 12)
    idx = np.linspace(0, len(test["label"]) - 1, 32, dtype=int)
    rows = [splits["test"][i] for i in idx]
    np.testing.assert_array_equal(test["pose"][idx], [r.ligand for r in rows])
    grids = mx.array(
        np.stack([gnina_grid(rec.read(r.receptor), lig.read(r.ligand)) for r in rows])
    )
    actual = ranker(grids)
    logits = np.asarray(actual.log_probs)
    np.testing.assert_allclose(
        logits[:, 1] - logits[:, 0], expected[idx], atol=1e-5, rtol=0
    )
    np.testing.assert_array_equal(
        np.asarray(actual.affinity), np.asarray(fast(grids).affinity)
    )
