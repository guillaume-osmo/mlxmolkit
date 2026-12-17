"""Check the calibration fit and its MLX export using synthetic pose logits."""

import numpy as np
import pytest

from tools.gnina_probability import calibrated_model, fit_platt, metrics


def test_fit_shrinks_overconfidence_and_preserves_ranking():
    logits = np.repeat([-6.0, 0.0, 6.0], 10)
    labels = np.r_[np.arange(10) < 1, np.arange(10) < 3, np.arange(10) < 8]
    scale, offset = fit_platt(logits, labels)
    assert 0 < scale < 1 and offset < 0
    adjusted = scale * logits + offset
    np.testing.assert_array_equal(np.argsort(adjusted), np.argsort(logits))
    assert metrics(adjusted, labels)["logloss"] < metrics(logits, labels)["logloss"]
    residual = 1 / (1 + np.exp(-adjusted)) - labels
    assert abs(logits @ residual + scale - 1) < 1e-7
    assert abs(residual.sum() + offset) < 1e-7


def test_reversed_order_fits_intercept_at_positive_boundary():
    scale, offset = fit_platt([-10, 9, 10], [1, 0, 0])
    assert scale == pytest.approx(0.001)
    assert offset < 0
    assert fit_platt([0, 0], [1, 0]) == (1.0, 0.0)


def test_metrics_include_saturated_probabilities_and_weight_bins_by_size():
    # Two opposite residuals in the middle bin partly cancel.
    scores = metrics([-1000, 0, np.log(0.55 / 0.45), 1000], [1, 0, 1, 1])
    assert scores["mean_probability"] == pytest.approx(2.05 / 4)
    assert scores["positive_rate"] == 0.75
    assert scores["ece"] == pytest.approx(1.05 / 4)
    assert scores["brier"] == pytest.approx((1 + 0.25 + 0.45**2) / 4)
    loss = (1000 + np.log(2) - np.log(0.55)) / 4
    assert scores["logloss"] == pytest.approx(loss)
    assert metrics([0], [0])["ece"] == 0.5


@pytest.mark.parametrize(
    "z,y",
    [
        ([], []),
        ([1], [1, 0]),
        ([[1]], [[0]]),
        ([np.inf], [0]),
        ([1], [np.nan]),
        ([1], [2]),
    ],
)
def test_invalid_vectors(z, y):
    for fn in (fit_platt, metrics):
        with pytest.raises(ValueError):
            fn(z, y)


def test_fit_needs_both_classes():
    with pytest.raises(ValueError, match="both classes"):
        fit_platt([-1, 1], [1, 1])


def test_affine_fold_changes_only_positive_pose_row():
    rng = np.random.default_rng(28)
    model = {
        "pose_output.weight": rng.normal(size=(2, 8)).astype("f"),
        "pose_output.bias": np.array([-0.2, 0.7], dtype="f"),
        "affinity_output.weight": rng.normal(size=(1, 8)).astype("f"),
        "unit5_conv.bias": np.ones(8, dtype="f"),
    }
    original = {k: v.copy() for k, v in model.items()}
    adjusted = calibrated_model(model, 0.36, -1.7)
    for name, old in original.items():
        np.testing.assert_array_equal(model[name], old)
        assert adjusted[name].dtype == old.dtype
        if name.startswith("pose_output."):
            np.testing.assert_array_equal(adjusted[name][0], old[0])
        else:
            np.testing.assert_array_equal(adjusted[name], old)
    x = rng.normal(size=(32, 8))

    def difference(data):
        z = x @ data["pose_output.weight"].T + data["pose_output.bias"]
        return z[:, 1] - z[:, 0]

    expected = 0.36 * difference(original) - 1.7
    np.testing.assert_allclose(difference(adjusted), expected, atol=1e-6)


def test_invalid_export():
    model = {"pose_output.weight": np.ones((2, 4)), "pose_output.bias": np.zeros(2)}
    for scale, offset in ((0, 0), (-1, 0), (np.inf, 1), (1, np.nan)):
        with pytest.raises(ValueError):
            calibrated_model(model, scale, offset)
    with pytest.raises(ValueError, match="two-class"):
        calibrated_model(model | {"pose_output.bias": np.zeros(1)}, 1, 0)
    with pytest.raises(ValueError, match="Nonfinite"):
        calibrated_model(model | {"other": np.nan}, 1, 0)
