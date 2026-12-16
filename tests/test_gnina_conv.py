"""Last-block ranking, hard-negative gradients, grouping and MLX layout."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tools.gnina_tune_features import check_inputs, model_arrays, predict, trunk
from tools.gnina_tune_test import verify_export
from tools.train_gnina_conv import TUNABLE, GroupIndex, export, rank_loss


def groups():
    return {
        "group": np.array([2, 1, 0, 2, 2, 0, 1, 0]),
        "pocket": np.array([1, 0, 0, 1, 1, 0, 0, 0]),
        "label": np.array([0, 0, 1, 1, 0, 0, 1, 1]),
    }


def test_masks_and_pocket_weighting():
    group = GroupIndex(groups())
    assert group.npairs == 5 and group.multiple_negatives == 1
    np.testing.assert_allclose(group.valid_weight, [0.25, 0.25, 0.5])
    assert group.metrics(np.arange(8))["top1"] == pytest.approx(0.5)
    idx, layout, pos, neg, _ = group.batch([2, 1, 0], "cpu")
    assert idx.tolist() == [0, 3, 4, 1, 6, 2, 5, 7]
    assert (pos | neg).sum() == 8
    assert not pos[1, 2] and not neg[1, 2]
    assert idx[layout[pos]].tolist() == [3, 6, 2, 7]


def test_highest_scoring_negative_is_mined_dynamically():
    group = GroupIndex(groups())
    _, layout, pos, neg, _ = group.batch([2, 1], "cpu")
    for first, last, high in [(0.4, 0.3, 0), (0.3, 0.4, 2)]:
        z = torch.tensor(
            [first, 1.0, last, -2.0, 2.0], dtype=torch.float64, requires_grad=True
        )
        loss = rank_loss(z, layout, pos, neg)
        reference = (
            0.5 * np.logaddexp(0.0, 0.4 - 1 + 0.5)
            + 0.25 * np.logaddexp(0.0, 0.4 - 1)
            + 0.25 * np.logaddexp(0.0, 0.3 - 1)
        )
        assert loss[0].item() == pytest.approx(reference)
        loss[0].backward()
        assert z.grad[high] > z.grad[2 - high] > 0
        assert z.grad[1] < 0 and z.grad[3:].abs().sum() == 0


def test_bad_group_rejected():
    d = groups()
    d["label"][3] = 0
    with pytest.raises(ValueError, match="both labels"):
        GroupIndex(d)
    d = groups()
    d["pocket"][3] = 0
    with pytest.raises(ValueError, match="pockets"):
        GroupIndex(d)


def test_grid_input_guards():
    d = {
        "recs": np.array([[0, 0, 0, 1, 1.9]], dtype="f"),
        "ligs": np.array([[1, 1, 1, 14, 1.9]], dtype="f"),
        "rec_offsets": np.array([0, 1]),
        "lig_offsets": np.array([0, 1]),
        "rec_id": np.array([0]),
        "center": np.ones((1, 3), dtype="f"),
        "label": np.array([0]),
    }
    check_inputs(d)
    d["ligs"][0, 3] = 29
    with pytest.raises(ValueError, match="channels"):
        check_inputs(d)
    d["rec_id"][0] = 1
    with pytest.raises(ValueError, match="receptor"):
        check_inputs(d)


def test_roundtrip_and_freezing(tmp_path):
    rng = np.random.default_rng(96)
    arrays = {
        k: rng.normal(size=shape).astype("f") * 0.01
        for k, shape in {
            "unit5_conv.weight": (4, 3, 3, 3, 2),
            "unit5_conv.bias": (4,),
            "pose_output.weight": (2, 32),
            "pose_output.bias": (2,),
            "affinity_output.weight": (1, 32),
            "affinity_output.bias": (1,),
        }.items()
    }
    src = tmp_path / "base.npz"
    dest = tmp_path / "tuned.npz"
    np.savez(src, **arrays)
    model = model_arrays(src, "cpu")
    trainable = [model[k].requires_grad_() for k in TUNABLE]
    opt = torch.optim.SGD(trainable, lr=0.1)
    z, _ = predict(torch.tensor(rng.normal(size=(4, 2, 2, 2, 2)).astype("f")), model)
    z.sum().backward()
    opt.step()
    export(model, dest)
    with np.load(dest) as out:
        for key, old in arrays.items():
            assert out[key].shape == old.shape
            assert np.array_equal(old, out[key]) == (key not in TUNABLE)


def test_selection_and_export_guard(tmp_path):
    weights = {
        "unit5_conv.weight": [1],
        "unit5_conv.bias": [2],
        "pose_output.bias": [3],
    }
    np.savez(tmp_path / "fast.npz", **weights)
    for k in TUNABLE:
        weights[k][0] += 1
    np.savez(tmp_path / "tuned.npz", **weights)
    for name in ("train.npz", "valid.npz"):
        (tmp_path / name).write_bytes(b"features")
    scores = [{"top1": 0.5, "list_loss": 1.0}, {"top1": 0.5, "list_loss": 0.8}]
    meta = tmp_path / "selection.json"

    def record(chosen):
        hashes = {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in tmp_path.glob("*.npz")
        }
        meta.write_text(
            json.dumps({"trials": scores, "selected": scores[chosen], "sha256": hashes})
        )

    record(0)
    with pytest.raises(ValueError, match="selection"):
        verify_export(tmp_path, tmp_path)
    record(1)
    verify_export(tmp_path, tmp_path)
    weights["pose_output.bias"][0] += 1
    np.savez(tmp_path / "tuned.npz", **weights)
    with pytest.raises(ValueError, match="digest"):
        verify_export(tmp_path, tmp_path)
    record(1)
    with pytest.raises(ValueError, match="parameter"):
        verify_export(tmp_path, tmp_path)


def check_dense_logits(x, model, mlx_logits, torch_logits):
    """Check both float32 backends against an independent float64 projection."""
    # On fully occupied random grids, the radial contributions can cancel
    # almost completely. A relative tolerance on the remainder alone then
    # depends on which float32 reduction happens to be the reference.
    precise = {k: v.double() for k, v in model.items()}
    features = (
        torch.nn.functional.conv3d(
            trunk(torch.tensor(x, dtype=torch.float64), precise),
            precise["unit5_conv.weight"],
            precise["unit5_conv.bias"],
            padding=1,
        )
        .relu()
        .flatten(1)
    )
    w, b = precise["pose_output.weight"], precise["pose_output.bias"]
    terms = features * (w[1] - w[0])
    reference = (terms.sum(1) + (b[1] - b[0])).numpy()
    # Keep the original tolerance for well-conditioned scores. For cancellation
    # allow one float32 epsilon of the absolute sum of the dot product terms.
    magnitude = terms.abs().sum(1).numpy()
    budget = 1e-5 + np.maximum(1e-6 * abs(reference), np.finfo("f").eps * magnitude)
    for logits in (mlx_logits, torch_logits):
        np.testing.assert_array_less(abs(logits - reference), budget)
    np.testing.assert_array_less(abs(mlx_logits - torch_logits), budget)


@pytest.mark.parametrize("real", [False, True], ids=["dense", "real"])
def test_tuned_mlx_prediction(real):
    if not os.environ.get("GNINA_TUNED"):
        pytest.skip("requires GNINA_TUNED")
    import mlx.core as mx

    from mlxmolkit.gnina import CrossDock2018
    from mlxmolkit.gnina_grid import gnina_grid
    from tools.gnina_pilot import sample

    path = Path(os.environ["GNINA_TUNED"])
    model = model_arrays(path, "cpu")
    if real:
        if not os.environ.get("GNINA_PILOT"):
            pytest.skip("requires GNINA_PILOT")
        splits, rec, lig = sample(Path(os.environ["GNINA_PILOT"]), 12)
        rows = splits["test"]
        x = np.stack(
            [
                gnina_grid(rec.read(rows[i].receptor), lig.read(rows[i].ligand))
                for i in np.linspace(0, len(rows) - 1, 32, dtype=int)
            ]
        )
    else:
        x = np.random.default_rng(98).random((2, 28, 48, 48, 48), dtype="f")
    logit, affinity = predict(trunk(torch.tensor(x), model), model)
    mlx_model = CrossDock2018(path)
    result = mlx_model(mx.array(x))
    for a, b in zip(result, mlx_model(mx.array(x), metal=False), strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    logits = np.asarray(result.log_probs)
    rtol = 0 if real else 1e-6
    actual = logits[:, 1] - logits[:, 0]
    print(
        "Max logit, affinity and probability errors",
        abs(actual - logit.numpy()).max(),
        abs(np.asarray(result.affinity) - affinity.numpy()).max(),
        abs(np.asarray(result.cnn_score) - logit.sigmoid().numpy()).max(),
    )
    if real:
        np.testing.assert_allclose(actual, logit.numpy(), rtol=0, atol=1e-5)
    else:
        check_dense_logits(x, model, actual, logit.numpy())
    np.testing.assert_allclose(
        np.asarray(result.affinity), affinity.numpy(), rtol=rtol, atol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(result.cnn_score), logit.sigmoid().numpy(), rtol=0, atol=1e-5
    )
