"""MLX inference for GNINA crossdock_default2018_1.3 on prepared grids."""

import itertools
from typing import NamedTuple

import mlx.core as mx


class Prediction(NamedTuple):
    log_probs: mx.array
    affinity: mx.array

    @property
    def cnn_score(self):
        """Probability assigned to the positive pose class."""
        return mx.exp(self.log_probs[:, 1])


class CrossDock2018:
    """Load converted weights. No Torch dependency at inference time."""

    def __init__(self, path):
        self.weights = mx.load(str(path))
        shapes = {
            "pose_output": (2, 27648),
            "affinity_output": (1, 27648),
        }
        channels = (28, 32, 32, 64, 64, 128)
        for i, (cin, cout) in enumerate(itertools.pairwise(channels), 1):
            k = 3 if i % 2 else 1
            shapes[f"unit{i}_conv"] = (cout, k, k, k, cin)
        for name, shape in shapes.items():
            for suffix, dims in ((".weight", shape), (".bias", shape[:1])):
                key = name + suffix
                value = self.weights.get(key)
                if value is None or value.shape != dims or value.dtype != mx.float32:
                    raise ValueError(f"Expected float32 {key} with shape {dims}")

    def __call__(self, grids: mx.array) -> Prediction:
        """Score float32 GNINA grids in Torch order (N, 28, 48, 48, 48)."""
        if grids.shape[1:] != (28, 48, 48, 48) or not grids.shape[0]:
            raise ValueError("Expected a nonempty (N, 28, 48, 48, 48) grid batch")
        if grids.dtype != mx.float32:
            raise TypeError("Expected float32 density grids")
        w = self.weights
        x = grids.transpose(0, 2, 3, 4, 1)
        for i in range(1, 6):
            name = f"unit{i}_conv"
            if i % 2:
                n, d, h, width, c = x.shape
                x = x.reshape(n, d // 2, 2, h // 2, 2, width // 2, 2, c).mean(
                    axis=(2, 4, 6)
                )
                x = mx.conv3d(x, w[name + ".weight"], padding=1)
            else:
                x = x @ w[name + ".weight"][:, 0, 0, 0, :].T
            x = mx.maximum(x + w[name + ".bias"], 0)

        # The trained linear heads flatten channels first.
        features = x.transpose(0, 4, 1, 2, 3).reshape(grids.shape[0], -1)
        logits = features @ w["pose_output.weight"].T + w["pose_output.bias"]
        affinity = features @ w["affinity_output.weight"].T + w["affinity_output.bias"]
        return Prediction(
            logits - mx.logsumexp(logits, axis=1, keepdims=True), affinity[:, 0]
        )
