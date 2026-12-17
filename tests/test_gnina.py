import itertools
import os

import numpy as np
import pytest

from tools.convert_gnina import convert


def test_reject_unknown_checkpoint(tmp_path):
    source = tmp_path / "unknown.pt"
    source.write_bytes(b"unknown")
    with pytest.raises(ValueError, match="SHA256"):
        convert(source, tmp_path / "model.npz")


def test_invalid_weights(tmp_path):
    from mlxmolkit.gnina import CrossDock2018

    path = tmp_path / "missing.npz"
    np.savez(path, junk=np.zeros(1))
    with pytest.raises(ValueError, match="pose_output"):
        CrossDock2018(path)


@pytest.mark.parametrize(
    ("env", "variant"), [("GNINA_PT", "crossdock"), ("GNINA_FAST_PT", "fast")]
)
def test_upstream(tmp_path, env, variant):
    if not os.getenv(env):
        pytest.skip(f"Set {env} for upstream parity")

    import mlx.core as mx
    import torch

    from mlxmolkit.gnina import CrossDock2018

    path = tmp_path / "weights.npz"
    other = "crossdock" if variant == "fast" else "fast"
    with pytest.raises(ValueError, match="does not match"):
        convert(os.environ[env], path, variant=other)
    assert not path.exists()
    reference = convert(os.environ[env], path, variant=variant)
    model = CrossDock2018(path)
    with pytest.raises(ValueError, match="grid batch"):
        model(mx.zeros((1, 27, 48, 48, 48)))
    grids = np.zeros((3, 28, 48, 48, 48), dtype=np.float32)
    grids[1] = np.random.default_rng(42).random(grids.shape[1:], dtype=np.float32)
    grids[2] = np.maximum(grids[1] - 0.99, 0) * 100
    with torch.no_grad():
        expected = reference(torch.from_numpy(grids))
    actual = model(mx.array(grids))
    baseline = model(mx.array(grids), metal=False)
    for new, old in zip(actual, baseline, strict=True):
        np.testing.assert_array_equal(np.asarray(new), np.asarray(old))
    for a, b in zip(actual, expected):
        print("absolute errors", np.abs(np.asarray(a) - b.numpy()))
        np.testing.assert_allclose(np.asarray(a), b.numpy(), rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(
        np.asarray(actual.cnn_score), expected[0][:, 1].exp().numpy(), atol=1e-5
    )


def test_heads_and_batch(tmp_path):
    import mlx.core as mx

    from mlxmolkit.gnina import CrossDock2018

    weights = {}
    channels = [28, 32, 32, 64, 64, 128]
    for i, (a, b) in enumerate(itertools.pairwise(channels), 1):
        k = 3 if i % 2 else 1
        w = np.zeros((b, k, k, k, a), np.float32)
        w[0, k // 2, k // 2, k // 2, 0] = 1
        weights[f"unit{i}_conv.weight"] = w
        weights[f"unit{i}_conv.bias"] = np.zeros(b, np.float32)
    for head, n in (("pose", 2), ("affinity", 1)):
        w = np.zeros((n, 27648), np.float32)
        w[-1, 1] = 1
        weights[f"{head}_output.weight"] = w
        weights[f"{head}_output.bias"] = np.zeros(n, np.float32)
    path = tmp_path / "identity.npz"
    np.savez(path, **weights)
    x = np.zeros((2, 28, 48, 48, 48), np.float32)
    x[1, 0, :8, :8, 8:16] = 1
    result = CrossDock2018(path)(mx.array(x))
    np.testing.assert_allclose(np.asarray(result.affinity), [0, 1])
    np.testing.assert_allclose(
        np.asarray(result.cnn_score), [0.5, 1 / (1 + np.exp(-1))], atol=1e-6
    )


@pytest.mark.parametrize(
    "shape", [(2, 28, 48, 48, 48), (2, 24, 24, 24, 32), (2, 12, 12, 12, 64)]
)
def test_pool_order(shape):
    import mlx.core as mx

    from mlxmolkit.gnina import _pool

    if mx.default_device() != mx.gpu:
        pytest.skip("requires Metal")
    first = shape[1] == 28
    x = mx.random.uniform(shape=shape, key=mx.random.key(73))
    for grids in (x, x[..., ::-1]):
        actual = np.asarray(_pool(grids, first, True))
        expected = np.asarray(_pool(grids, first, False))
        if first:
            assert actual.shape[-1] == 32
            np.testing.assert_array_equal(actual[..., 28:], 0)
            actual = actual[..., :28]
        np.testing.assert_array_equal(actual, expected)


def test_first_convolution_padding():
    import mlx.core as mx

    from mlxmolkit.gnina import _pool

    if mx.default_device() != mx.gpu:
        pytest.skip("requires Metal")
    grids = mx.random.uniform(shape=(2, 28, 48, 48, 48), key=mx.random.key(82))
    w = mx.random.uniform(
        low=-1, high=1, shape=(32, 3, 3, 3, 28), key=mx.random.key(84)
    )
    original = mx.conv3d(_pool(grids, True, False), w, padding=1)
    padded = mx.pad(w, [(0, 0)] * 4 + [(0, 4)])
    fused = mx.conv3d(_pool(grids, True, True), padded, padding=1)
    np.testing.assert_array_equal(np.asarray(original), np.asarray(fused))
