"""Shared operations on packed fingerprints."""
from __future__ import annotations

from functools import lru_cache
from numbers import Integral

import mlx.core as mx
import numpy as np

from .fp_uint32 import fp_uint8_to_uint32
from .tanimoto_metal_u32 import popcount_rows_metal


def _as_words(fingerprints: mx.array | np.ndarray) -> mx.array:
    bits = mx.array(fingerprints)
    if bits.ndim != 2:
        raise ValueError("fingerprints must be a two-dimensional packed array")
    if bits.dtype == mx.uint8:
        return fp_uint8_to_uint32(bits)
    if bits.dtype in (mx.uint32, mx.int32):
        return bits.astype(mx.uint32)
    raise ValueError("packed fingerprints must have dtype uint8, uint32, or int32")


def _positive_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")



def _popcounts(words: mx.array) -> mx.array:
    if not all(words.shape):
        return mx.zeros((words.shape[0],), dtype=mx.uint32)
    return popcount_rows_metal(words)


@lru_cache(maxsize=1)
def _intersections_kernel():
    return mx.fast.metal_kernel(
        name="fingerprint_search_intersections",
        input_names=["a", "b"],
        output_names=["intersections"],
        source="""
size_t i = thread_position_in_grid.y;
size_t j = thread_position_in_grid.x;
if (i >= a_shape[0] || j >= b_shape[0]) { return; }
uint width = a_shape[1];
uint count = 0;
for (uint word = 0; word < width; ++word) {
    count += popcount(a[i * width + word] & b[j * width + word]);
}
intersections[i * b_shape[0] + j] = count;
""",
    )


def _intersections(a: mx.array, b: mx.array) -> mx.array:
    rows, width = a.shape
    cols = b.shape[0]
    if not rows or not cols or not width:
        return mx.zeros((rows, cols), dtype=mx.uint32)
    return _intersections_kernel()(
        inputs=[a, b], grid=(cols, rows, 1), threadgroup=(16, 16, 1),
        output_shapes=[(rows, cols)], output_dtypes=[mx.uint32],
    )[0]
