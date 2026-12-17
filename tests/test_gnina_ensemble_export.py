"""Check single-trunk GNINA export against two independently scored models."""

import itertools

import numpy as np
import pytest

from tools.gnina_ensemble_export import combine
from tools.gnina_probability import calibrated_model


@pytest.fixture
def members():
    channels = (28, 32, 32, 64, 64, 128)
    model = {}
    for i, (cin, cout) in enumerate(itertools.pairwise(channels), 1):
        k = 3 if i % 2 else 1
        w = np.zeros((cout, k, k, k, cin), np.float32)
        w[0, k // 2, k // 2, k // 2, 0] = 1
        model[f"unit{i}_conv.weight"] = w
        model[f"unit{i}_conv.bias"] = np.zeros(cout, np.float32)
    for name, n in (("pose_output", 2), ("affinity_output", 1)):
        w = np.zeros((n, 128 * 216), np.float32)
        w[:, 0] = np.arange(1, n + 1)
        model[name + ".weight"] = w
        model[name + ".bias"] = np.arange(n, dtype=np.float32)
    other = {k: v.copy() for k, v in model.items()}
    # The two branches activate at opposite ends of the input range.
    other["unit5_conv.weight"][0, 1, 1, 1, 0] = -1
    other["unit5_conv.bias"][0] = 0.5
    other["pose_output.bias"][:] = [1, -1]
    other["pose_output.weight"][:, 0] = [-1, 3]
    other["affinity_output.bias"][:] = 2
    other["affinity_output.weight"][:, 0] = -2
    return model, other


@pytest.mark.parametrize("w", [0, 1])
def test_endpoint_preserves_single_model(members, w):
    out = combine(*members, w)
    assert out.keys() == members[w].keys()
    for key, arr in members[w].items():
        np.testing.assert_array_equal(out[key], arr)
        assert not np.shares_memory(out[key], arr)


def test_reject_bad_members(members):
    a, b = members
    for weight in (-0.1, 1.1, np.nan, np.inf, True, [0.5], "0.5"):
        with pytest.raises(ValueError, match="weight"):
            combine(a, b, weight)
    key = "unit2_conv.bias"
    with pytest.raises(ValueError, match="Different shared"):
        combine(a, {**b, key: b[key] + 1}, 0.5)
    with pytest.raises(ValueError, match="keys"):
        combine(a, dict(b, junk=np.zeros(1)), 0.5)
    for bad in (b[key].astype(float), b[key][1:], b[key] + np.nan):
        with pytest.raises(ValueError, match="unit2_conv"):
            combine({**a, key: bad}, b, 0.5)
    del b["pose_output.weight"]
    with pytest.raises(ValueError, match="pose_output"):
        combine(a, b, 0.5)


def test_both_branches_and_calibration(tmp_path, members):
    import mlx.core as mx

    from mlxmolkit.gnina import CrossDock2018

    def load(name, arrays):
        path = tmp_path / name
        np.savez(path, **arrays)
        return CrossDock2018(path)

    a = load("a.npz", members[0])
    b = load("b.npz", members[1])
    w = 0.375
    with np.load(tmp_path / "a.npz") as left, np.load(tmp_path / "b.npz") as right:
        out = combine(left, right, w)
    fused = load("pair.npz", out)
    tuned = load("calibrated.npz", calibrated_model(out, 0.75, -0.125))
    x = mx.broadcast_to(
        mx.arange(2, dtype=mx.float32)[:, None, None, None, None], (2, 28, 48, 48, 48)
    )
    features = fused.features(x)
    assert features.shape == (2, 256, 6, 6, 6)
    np.testing.assert_array_equal(
        np.asarray(features),
        np.asarray(mx.concatenate([a.features(x), b.features(x)], axis=1)),
    )
    before, after = a(x), b(x)
    prediction = fused.predict_features(features)
    reference = fused(x, metal=False)
    calibrated = tuned(x)
    for fast, standard in zip(prediction, reference, strict=True):
        np.testing.assert_array_equal(np.asarray(fast), np.asarray(standard))

    def logit(result):
        z = np.asarray(result.log_probs)
        return z[:, 1] - z[:, 0]

    target = (1 - w) * logit(before) + w * logit(after)
    np.testing.assert_allclose(logit(prediction), target, atol=1e-6)
    np.testing.assert_allclose(logit(calibrated), 0.75 * target - 0.125, atol=1e-6)
    expected = (1 - w) * np.asarray(before.affinity) + w * np.asarray(after.affinity)
    for result in (prediction, calibrated):
        np.testing.assert_allclose(np.asarray(result.affinity), expected, atol=1e-6)
    with pytest.raises(ValueError, match="256"):
        fused.predict_features(features[:, :128])
    with pytest.raises(ValueError, match="affinity_output"):
        load(
            "bad.npz",
            {**out, "affinity_output.weight": members[0]["affinity_output.weight"]},
        )
