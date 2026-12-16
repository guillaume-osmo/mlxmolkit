"""Spatial pooling, export order and pose identification for rank training."""

import numpy as np
import pytest

from tools.gnina_radial import check_rows, radial_pool
from tools.gnina_split import Row


def test_shell_sizes_and_normalization():
    pool = radial_pool()
    assert pool.shape == (4, 216) and pool.dtype == np.float32
    np.testing.assert_allclose(pool.sum(axis=1), 1, atol=2e-7)
    np.testing.assert_array_equal(np.count_nonzero(pool, axis=1), [216, 56, 80, 80])
    np.testing.assert_array_equal(np.count_nonzero(pool[1:], axis=0), 1)
    for mask in pool:
        np.testing.assert_array_equal(
            mask[mask != 0], np.float32(1 / mask.nonzero()[0].size)
        )


@pytest.mark.parametrize("axes", [(0, 1), (0, 2), (1, 2)])
def test_shell_mean_invariant_to_quarter_turns(axes):
    pool = radial_pool()
    values = np.random.default_rng(7).normal(size=(6, 6, 6))
    rotated = np.rot90(values, axes=axes)
    np.testing.assert_allclose(
        pool @ rotated.ravel(), pool @ values.ravel(), atol=1e-14
    )


def test_fold_shell_weights_into_pose_head():
    rng = np.random.default_rng(91)
    maps = rng.normal(size=(5, 128, 216))
    coeff = rng.normal(size=(4, 128))
    pool = radial_pool()
    features = pool @ maps.transpose(0, 2, 1)
    scores = features.reshape(len(maps), -1) @ coeff.ravel()
    folded = coeff.T @ pool
    np.testing.assert_allclose(scores, maps.reshape(len(maps), -1) @ folded.ravel())


@pytest.mark.parametrize("key", ["group", "pocket", "pose", "label"])
def test_pilot_alignment(key):
    rows = [Row(1, "r1", "a", "g1", "p1"), Row(0, "r2", "b", "g2", "p2")]
    pilot = {
        "group": ["g1", "g2"],
        "pocket": ["p1", "p2"],
        "pose": ["a", "b"],
        "label": [1, 0],
    }
    check_rows(rows, pilot)
    pilot[key].reverse()
    with pytest.raises(ValueError, match=key):
        check_rows(rows, pilot)
