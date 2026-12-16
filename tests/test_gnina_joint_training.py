"""Check joint optimization and gradients against explicit radial pooling."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tools.gnina_radial import radial_pool
from tools.train_gnina_joint import Joint, conv, fold, moments


@pytest.fixture
def inputs():
    generator = torch.Generator().manual_seed(28)

    def random(*shape):
        return torch.randn(*shape, generator=generator) * 0.1

    x = random(6, 2, 6, 6, 6)
    model = {
        "unit5_conv.weight": random(4, 2, 3, 3, 3),
        "unit5_conv.bias": random(4),
        "pose_output.weight": random(2, 4 * 216),
        "pose_output.bias": random(2),
        "affinity_output.weight": random(1, 4 * 216),
        "affinity_output.bias": random(1),
    }
    return (
        x,
        model,
        random(3, 4),
        torch.tensor(-0.25),
        torch.from_numpy(radial_pool()[1:]),
    )


def test_shell_gradient_and_standardization(inputs):
    x, model, w, b, pool = inputs
    mean, scale = moments(x, model, pool)
    joint = Joint(model, w, b, pool, mean, scale, (1e-5, 1e-3))
    with torch.no_grad():
        joint.dw.fill_(0.002)
        joint.db.fill_(0.1)
    maps = torch.relu(
        torch.nn.functional.conv3d(
            x,
            joint.model["unit5_conv.weight"],
            joint.model["unit5_conv.bias"],
            padding=1,
        )
    ).flatten(2)
    features = pool @ maps.transpose(1, 2)
    torch.testing.assert_close(mean, features.mean(0))
    torch.testing.assert_close(scale, features.std(0, unbiased=False).clamp_min(1e-4))
    initial, _ = conv.predict(x, joint.model)
    residual = (
        (features * w + (features - mean) / scale * joint.dw).sum((1, 2)) + b + joint.db
    )
    expected = initial + residual
    actual, _ = conv.predict(x, joint.folded())
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    params = [joint.model[k] for k in conv.TUNABLE] + [joint.dw, joint.db]
    reference = torch.autograd.grad(expected.sum(), params)
    grads = torch.autograd.grad(actual.sum(), params)
    for g, ref in zip(grads, reference, strict=True):
        torch.testing.assert_close(g, ref, rtol=1e-4, atol=1e-4)


def test_update_and_save(inputs, tmp_path):
    x, model, w, b, pool = inputs
    joint = Joint(model, w, b, pool, *moments(x, model, pool), (2e-5, 6e-4))
    initial = fold(model, w, b, pool)
    for k, v in joint.folded().items():
        assert torch.equal(v, initial[k])
    data = {
        "group": np.array([0, 0, 0, 1, 1, 1]),
        "pocket": np.array([0, 0, 0, 1, 1, 1]),
        "label": np.array([1, 0, 0, 0, 1, 1]),
    }
    train = {
        "x": x,
        "base": torch.stack(conv.predict(x, model), dim=1),
        "y": torch.tensor(data["label"], dtype=torch.float32),
        "index": conv.GroupIndex(data),
    }
    assert torch.isfinite(joint.step(train, np.array([0, 1])))
    assert joint.dw.abs().sum() > 0 and joint.db.abs() > 0
    joint.save(tmp_path)
    restored = conv.model_arrays(tmp_path / "tuned.npz", "cpu")
    for k, v in restored.items():
        assert torch.equal(v, joint.folded()[k])
        if k in conv.TUNABLE:
            assert not torch.equal(v, model[k])
        elif k.startswith("pose_output"):
            assert torch.equal(v[0], model[k][0])
            assert not torch.equal(v[1], initial[k][1])
        else:
            assert torch.equal(v, model[k])
    with np.load(tmp_path / "joint_head.npz") as head:
        np.testing.assert_array_equal(head["weight"], joint.head()[0].detach().numpy())
