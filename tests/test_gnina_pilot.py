"""Reader, evaluation and deployment checks for the pilot."""

import struct

import numpy as np
import pytest

from tools.gnina_pilot import MolCache
from tools.train_gnina_head import evaluate, evaluate_chance, export, fit, loss, predict


def test_cache(tmp_path):
    data = struct.pack("<fffi", 1, 2, 3, 4)
    file = tmp_path / "test.molcache2"
    file.write_bytes(
        struct.pack("<iQI", -1, 32, 1) + data + b"\x03foo" + struct.pack("<Q", 12)
    )
    assert MolCache(file, [(0, 32)]).read("foo") == data
    assert MolCache(file, [(0, 31)]).read("foo") is None
    assert not MolCache(file, [(0, 12)]).offsets
    file.write_bytes(struct.pack("<iQI", -1, 13, 1))
    with pytest.raises((ValueError, struct.error)):
        MolCache(file, [(0, 32)])


def test_head_export(tmp_path):
    rng = np.random.default_rng(8)
    features = rng.normal(size=(3, 128, 216)).astype("f")
    w = rng.normal(size=(2, 27648)).astype("f") * 0.01
    b = np.array([1, 2], dtype="f")
    file = tmp_path / "fast.npz"
    out = tmp_path / "trained.npz"
    np.savez(
        file,
        **{
            "pose_output.weight": w,
            "pose_output.bias": b,
            "affinity_output.bias": b[:1],
        },
    )
    head = (rng.normal(size=128).astype("f"), 0.5)
    export(file, out, head)
    old = features.reshape(3, -1) @ w.T + b
    expected = predict(
        {"features": features.mean(axis=2), "fast": old[:, 1] - old[:, 0]}, head
    )
    with np.load(out) as a:
        new = (
            features.reshape(3, -1) @ a["pose_output.weight"].T + a["pose_output.bias"]
        )
        np.testing.assert_allclose(expected, new[:, 1] - new[:, 0], atol=1e-5)
        np.testing.assert_array_equal(a["affinity_output.bias"], b[:1])


def test_pocket_top1():
    pytest.importorskip("sklearn")
    data = {
        "label": np.array([1, 0, 0, 1, 0, 1, 0]),
        "pocket": np.array(list("AAAAABB")),
        "group": np.array(list("aaabbcc")),
    }
    scores = np.array([1.0, 0, 0, 1, 0, 0, 1])
    r = evaluate(data, {"fast": scores, "candidate": -scores})
    assert r["metrics"]["fast"]["macro_top1"] == 0.5
    assert evaluate_chance(data) == pytest.approx(((1 / 3 + 1 / 2) / 2 + 1 / 2) / 2)
    assert r["candidate_minus_fast_macro_top1"] == 0


def test_fit():
    pytest.importorskip("torch")
    y = np.array([0, 1] * 16)
    x = np.stack([y, np.ones(len(y))], axis=1)
    train = {
        "label": y,
        "features": x,
        "fast": np.zeros(len(y)),
        "crossdock": y * 2.0 - 1.0,
    }
    head = fit(train, "cpu", 0.5, 0.1)
    assert loss(predict(train, head), y) < loss(train["fast"], y)


@pytest.mark.parametrize("variant", ["crossdock", "fast"])
def test_real_poses(variant, tmp_path):
    """Point GNINA_PILOT at the downloaded pilot to exercise real-pose CNN parity."""
    import os
    from pathlib import Path

    if not os.getenv("GNINA_PILOT"):
        pytest.skip("requires both checkpoints and the pilot caches")
    import mlx.core as mx
    import torch

    from mlxmolkit.gnina import CrossDock2018
    from mlxmolkit.gnina_grid import gnina_grid
    from tools.convert_gnina import convert
    from tools.gnina_pilot import sample

    root = Path(os.environ["GNINA_PILOT"])
    split, rec, lig = sample(root, 12)
    rows = split["train"][:16]
    assert len(rows) == 16
    inputs = np.stack(
        [gnina_grid(rec.read(r.receptor), lig.read(r.ligand)) for r in rows]
    )
    dest = tmp_path / "model.npz"
    reference = convert(root / (variant + ".pt"), dest, variant=variant)
    with torch.no_grad():
        logp, affinity = reference(torch.from_numpy(inputs))
    model = CrossDock2018(dest)
    out = model(mx.array(inputs))
    np.testing.assert_allclose(
        np.asarray(out.cnn_score), logp.exp().numpy()[:, 1], atol=1e-5, rtol=0
    )
    np.testing.assert_allclose(
        np.asarray(out.affinity), affinity.numpy(), atol=1e-5, rtol=0
    )


def test_sparse_download(tmp_path, monkeypatch):
    import hashlib
    import io

    from tools import fetch_gnina_pilot as fetch

    # A header and one block, one skipped MiB, then the index.
    block = struct.pack("<iQ", -1, 2 << 20) + bytes((1 << 20) - 12)
    index = b"\x01a" + struct.pack("<Q", 12)
    size = (2 << 20) + len(index)
    digest = hashlib.sha256(block + index).hexdigest()
    monkeypatch.setattr(fetch, "WINDOWS", [(0, 0)])
    monkeypatch.setattr(fetch, "CACHES", [("rec", 1, 2 << 20, size, digest)])

    def respond(req, timeout):
        part = req.headers["Range"].split("=")[1]
        response = io.BytesIO(block if part.startswith("0-") else index)
        response.status = 206
        response.headers = {"Content-Range": f"bytes {part}/{size}"}
        return response

    monkeypatch.setattr(fetch.urllib.request, "urlopen", respond)
    fetch.fetch_cache(tmp_path, 0)
    path = tmp_path / "rec.molcache2"
    assert path.stat().st_size == size
    assert MolCache(path, [(0, 1 << 20)]).offsets == {"a": 12}
    with pytest.raises(FileExistsError):
        fetch.fetch_cache(tmp_path, 0)
    monkeypatch.setattr(fetch, "CACHES", [("lig", 1, 2 << 20, size, "invalid")])
    with pytest.raises(ValueError, match="digest"):
        fetch.fetch_cache(tmp_path, 0)
    assert not (tmp_path / "lig.molcache2").exists()
