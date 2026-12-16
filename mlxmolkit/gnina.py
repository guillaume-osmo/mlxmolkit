"""MLX inference for GNINA crossdock_default2018_1.3 on prepared grids."""

import itertools
from functools import lru_cache
from typing import NamedTuple

import mlx.core as mx


@lru_cache(maxsize=1)
def _pool_kernel():
    return mx.fast.metal_kernel(
        name="crossdock_pool_aligned",
        input_names=["x"],
        output_names=["out"],
        source="""
        // First layer reads NCDHW and writes NDHWC. One group transposes
        // 32 pooled positions across all channels via a padded shared tile.
        // Later layers are already channels-last, one output per thread.
        constexpr uint volume = D * D * D;
        constexpr uint step = FIRST ? 1 : C;
        threadgroup float tile[FIRST ? C * 33 : 1];
        uint tid = thread_index_in_threadgroup;
        uint group = threadgroup_position_in_grid.x;
        for (uint j = tid; j < (FIRST ? C * 32 : 256); j += 256) {
            uint idx = FIRST ? group * 32 + j % 32 : thread_position_in_grid.x;
            uint point = FIRST ? idx : idx / C;
            uint pos = point % volume;
            uint channel = FIRST ? j / 32 : idx % C;
            uint offset = 2 * (pos % D + pos / D % D * 2*D + pos / (D*D) * 4*D*D);
            uint base = point / volume * C * volume * 8 + offset * step
                      + channel * (FIRST ? volume * 8 : 1);
            // Match the MLX strided reduction order over the eight voxels.
            float sum = 0;
            for (uint k = 0; k < 8; ++k) {
                uint delta = (k&1) + ((k>>1)&1)*2*D + (k>>2)*4*D*D;
                sum += x[base + delta * step];
            }
            if constexpr (FIRST) {
                tile[channel * 33 + j % 32] = sum * 0.125f;
            } else {
                out[idx] = sum * 0.125f;
            }
        }
        if constexpr (FIRST) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Fill MLX conv3d's 32-channel input directly. Four lanes
            // supply padding without reading beyond the 28-channel tile.
            for (uint j = tid; j < 32 * 32; j += 256) {
                out[group * 1024 + j] = j % 32 < C ? tile[j % 32 * 33 + j / 32] : 0.0f;
            }
        }
        """,
    )


def _pool(x, first, metal):
    if first:
        n, c, d, h, width = x.shape
    else:
        n, d, h, width, c = x.shape
    if metal and mx.default_device() == mx.gpu and x.size < 2**32:
        shape = (n, d // 2, h // 2, width // 2, 32 if first else c)
        threads = n * (shape[1] ** 3 // 32) * 256 if first else x.size // 8
        return _pool_kernel()(
            inputs=[x],
            template=[("D", d // 2), ("C", c), ("FIRST", first)],
            grid=(threads, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[shape],
            output_dtypes=[mx.float32],
        )[0]
    if first:
        x = x.transpose(0, 2, 3, 4, 1)
    return x.reshape(n, d // 2, 2, h // 2, 2, width // 2, 2, c).mean(axis=(2, 4, 6))


@mx.compile
def _activate(x, bias):
    return mx.maximum(x + bias, 0)


class Prediction(NamedTuple):
    log_probs: mx.array
    affinity: mx.array

    @property
    def cnn_score(self):
        """Probability assigned to the positive pose class."""
        return mx.exp(self.log_probs[:, 1])


class CrossDock2018:
    """Load a converted scorer or a pair sharing CNN units 1–4."""

    def __init__(self, path):
        self.weights = mx.load(str(path))
        # A shared-trunk ensemble stacks two 128-channel final convolutions.
        # Check both readouts and the final convolution against the same width.
        pose = self.weights.get("pose_output.weight")
        if pose is None or pose.shape not in ((2, 128 * 216), (2, 256 * 216)):
            raise ValueError("Expected pose_output.weight for 128 or 256 channels")
        self.feature_channels = pose.shape[1] // 216
        shapes = {
            "pose_output": (2, self.feature_channels * 216),
            "affinity_output": (1, self.feature_channels * 216),
        }
        channels = (28, 32, 32, 64, 64, self.feature_channels)
        for i, (cin, cout) in enumerate(itertools.pairwise(channels), 1):
            k = 3 if i % 2 else 1
            shapes[f"unit{i}_conv"] = (cout, k, k, k, cin)
        for name, shape in shapes.items():
            for suffix, dims in ((".weight", shape), (".bias", shape[:1])):
                key = name + suffix
                value = self.weights.get(key)
                if value is None or value.shape != dims or value.dtype != mx.float32:
                    raise ValueError(f"Expected float32 {key} with shape {dims}")

        # Reuse the matching zero-padded filter across inference calls.
        self._padded_weight = mx.pad(
            self.weights["unit1_conv.weight"], [(0, 0)] * 4 + [(0, 4)]
        )

    def features(self, grids: mx.array, *, metal: bool = True) -> mx.array:
        """Return (N, C, 6, 6, 6) activations, with 128 channels per member."""
        if grids.shape[1:] != (28, 48, 48, 48) or not grids.shape[0]:
            raise ValueError("Expected a nonempty (N, 28, 48, 48, 48) grid batch")
        if grids.dtype != mx.float32:
            raise TypeError("Expected float32 density grids")
        w = self.weights
        x = grids
        for i in range(1, 6):
            name = f"unit{i}_conv"
            if i % 2:
                x = _pool(x, i == 1, metal)
                weight = w[name + ".weight"]
                if i == 1 and x.shape[-1] == 32:
                    weight = self._padded_weight
                x = mx.conv3d(x, weight, padding=1)
            else:
                x = x @ w[name + ".weight"][:, 0, 0, 0, :].T
            bias = w[name + ".bias"]
            x = _activate(x, bias) if metal else mx.maximum(x + bias, 0)

        return x.transpose(0, 4, 1, 2, 3)

    def predict_features(self, activations: mx.array) -> Prediction:
        """Apply the trained heads to channel-first activations."""
        if activations.shape[1:] != (self.feature_channels, 6, 6, 6):
            raise ValueError(
                f"Expected (N, {self.feature_channels}, 6, 6, 6) activations"
            )
        w = self.weights
        features = activations.reshape(activations.shape[0], -1)
        logits = features @ w["pose_output.weight"].T + w["pose_output.bias"]
        affinity = features @ w["affinity_output.weight"].T + w["affinity_output.bias"]
        return Prediction(
            logits - mx.logsumexp(logits, axis=1, keepdims=True), affinity[:, 0]
        )

    def __call__(self, grids: mx.array, *, metal: bool = True) -> Prediction:
        """Score float32 GNINA grids in Torch order (N, 28, 48, 48, 48)."""
        return self.predict_features(self.features(grids, metal=metal))
