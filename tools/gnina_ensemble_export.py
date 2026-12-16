"""Export two GNINA rankers with a single copy of their common convolutions."""

import itertools

import numpy as np


def _member(source):
    """Validate one unstacked float32 checkpoint in the MLX layout."""
    arrays = dict(source)
    shapes = {"pose_output": (2, 128 * 216), "affinity_output": (1, 128 * 216)}
    channels = (28, 32, 32, 64, 64, 128)
    for i, (cin, cout) in enumerate(itertools.pairwise(channels), 1):
        k = 3 if i % 2 else 1
        shapes[f"unit{i}_conv"] = (cout, k, k, k, cin)
    for name, shape in shapes.items():
        for suffix, dims in ((".weight", shape), (".bias", shape[:1])):
            key = name + suffix
            value = arrays.get(key)
            if (
                not isinstance(value, np.ndarray)
                or value.dtype != np.float32
                or value.shape != dims
                or not np.isfinite(value).all()
            ):
                raise ValueError(f"Expected finite float32 {key} with shape {dims}")
    if len(arrays) != 2 * len(shapes):
        raise ValueError("Unexpected checkpoint keys")
    return arrays


def combine(previous, joint, weight):
    """Return an NPZ-ready model. Weight is the joint model's fraction.

    Both pose logits and affinity are linear combinations of the two readouts.
    Stacking the two convolutions preserves each member's ReLU before mixing.
    Apply any probability calibration to the combined model only once.
    """
    w = np.asarray(weight)
    if w.ndim or w.dtype.kind not in "fiu" or not 0 <= w.item() <= 1:
        raise ValueError("Expected a scalar weight in [0, 1]")
    w = float(w)
    a, b = _member(previous), _member(joint)
    for key in a:
        if key.startswith(
            ("unit1_", "unit2_", "unit3_", "unit4_")
        ) and not np.array_equal(a[key], b[key]):
            raise ValueError(f"Different shared tensor {key}")
    if w == 0 or w == 1:
        return {k: v.copy() for k, v in (b if w else a).items()}

    out = {}
    for key, x in a.items():
        y = b[key]
        if key.startswith("unit5_"):
            out[key] = np.concatenate((x, y), axis=0)
        elif key.startswith(("pose_output.", "affinity_output.")):
            # Channel-first flattening places all 216 positions of each
            # channel together. The second member follows the first.
            left = (1 - w) * x.astype(np.float64)
            right = w * y.astype(np.float64)
            mixed = (
                np.concatenate((left, right), axis=1)
                if key.endswith(".weight")
                else left + right
            )
            out[key] = mixed.astype(np.float32)
        else:
            out[key] = x.copy()
    return out
