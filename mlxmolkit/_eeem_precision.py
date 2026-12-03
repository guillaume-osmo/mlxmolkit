"""Compensated GPU matrix assembly and residuals for the eEEM charge solve."""
from __future__ import annotations

from functools import lru_cache

import mlx.core as mx
import numpy as np

# Float pairs retain rounding error from fitted coefficients and geometry.
# The pivoted factorization still works in float32. Its residual is computed
# with these pairs before solving once more for the correction.
_HEADER = """
inline float2 renormalize(float a, float b) {
    float sum = a + b;
    return float2(sum, b - (sum - a));
}
inline float2 add_df(float2 a, float2 b) {
    float sum = a.x + b.x;
    float moved = sum - a.x;
    float error = (a.x - (sum - moved)) + (b.x - moved);
    return renormalize(sum, error + a.y + b.y);
}
inline float2 multiply_df(float2 a, float2 b) {
    float product = a.x * b.x;
    float error = fma(a.x, b.x, -product);
    return renormalize(product, error + fma(a.x, b.y, a.y * b.x));
}
inline float2 divide_df(float2 a, float2 b) {
    float leading = a.x / b.x;
    float2 residual = add_df(a, -multiply_df(float2(leading, 0), b));
    return renormalize(leading, residual.x / b.x);
}
inline float2 load_df(const device float* pairs, size_t index) {
    return float2(pairs[2 * index], pairs[2 * index + 1]);
}
"""

_ASSEMBLY = """
uint col = thread_position_in_grid.x;
uint row = thread_position_in_grid.y;
uint batch = thread_position_in_grid.z;
uint atoms = coords_shape[1];
uint n = atoms + 1;
if (row >= n || col >= n) { return; }
size_t system_base = (size_t)batch * atoms;
size_t row_id = (size_t)batch * n + row;
size_t matrix_id = row_id * n + col;
float2 value = float2(0);
if (row == atoms) {
    value.x = col < atoms ? 1.0f : 0.0f;
    if (col == atoms) {
        rhs_hi[row_id] = totals[batch];
        rhs_lo[row_id] = 0.0f;
    }
} else if (col == atoms) {
    value.x = -1.0f;
} else if (row == col) {
    uint type = types[system_base + row];
    float2 chi = load_df(atomic_params, 2 * type);
    float2 eta = load_df(atomic_params, 2 * type + 1);
    size_t graph_row = (system_base + row) * atoms;
    for (uint other = 0; other < atoms; ++other) {
        size_t key = ((size_t)type * atomic_params_shape[0] + types[system_base + other]) * 4;
        if (bonded[graph_row + other]) {
            chi = add_df(chi, load_df(corrections, key));
            eta = add_df(eta, load_df(corrections, key + 1));
        } else if (second[graph_row + other]) {
            chi = add_df(chi, load_df(corrections, key + 2));
            eta = add_df(eta, load_df(corrections, key + 3));
        }
    }
    rhs_hi[row_id] = -chi.x;
    rhs_lo[row_id] = -chi.y;
    value = eta;
} else {
    size_t a = (system_base + row) * 3;
    size_t b = (system_base + col) * 3;
    float2 squared = float2(0);
    for (uint k = 0; k < 3; ++k) {
        float2 delta = add_df(load_df(coords, a + k), -load_df(coords, b + k));
        squared = add_df(squared, multiply_df(delta, delta));
    }
    if (squared.x > 0.0f) {
        float root = sqrt(squared.x);
        float low = (fma(-root, root, squared.x) + squared.y) / (2 * root);
        value = divide_df(float2(kappa[0], kappa[1]), renormalize(root, low));
    }
}
matrix_hi[matrix_id] = value.x;
matrix_lo[matrix_id] = value.y;
"""

_RESIDUAL = """
uint row = thread_position_in_grid.x;
uint batch = thread_position_in_grid.y;
uint n = rhs_hi_shape[1];
if (row >= n) { return; }
size_t base = (size_t)batch * n;
size_t rhs_index = base + row;
size_t offset = rhs_index * n;
float2 error = float2(rhs_hi[rhs_index], rhs_lo[rhs_index]);
for (uint col = 0; col < n; ++col) {
    float2 coefficient = float2(matrix_hi[offset + col], matrix_lo[offset + col]);
    error = add_df(error, -multiply_df(coefficient, float2(solution[base + col], 0)));
}
out[rhs_index] = error.x;
"""


def pack_pairs(values) -> mx.array:
    source = np.asarray(values, dtype=np.float64)
    high = source.astype(np.float32)
    low = (source - high).astype(np.float32)
    return mx.array(np.stack((high, low), axis=-1))


@lru_cache(maxsize=1)
def _assembly_kernel():
    return mx.fast.metal_kernel(
        name="eeem_precise_system",
        input_names=["coords", "types", "atomic_params", "corrections", "kappa", "bonded", "second", "totals"],
        output_names=["matrix_hi", "matrix_lo", "rhs_hi", "rhs_lo"],
        header=_HEADER, source=_ASSEMBLY,
    )


def assemble(coords64, types, atomic, corrections, kappa, bonded, second, totals):
    batch, atoms, _ = coords64.shape
    n = atoms + 1
    return _assembly_kernel()(
        inputs=[pack_pairs(coords64), types, atomic, corrections, kappa, bonded, second, mx.array(totals, mx.float32)],
        grid=(n, n, batch), threadgroup=(8, 8, 1),
        output_shapes=[(batch, n, n), (batch, n, n), (batch, n), (batch, n)],
        output_dtypes=[mx.float32] * 4, stream=mx.gpu,
    )


@lru_cache(maxsize=1)
def _residual_kernel():
    return mx.fast.metal_kernel(
        name="eeem_precise_residual",
        input_names=["matrix_hi", "matrix_lo", "rhs_hi", "rhs_lo", "solution"],
        output_names=["out"], header=_HEADER, source=_RESIDUAL,
    )


def residual(matrix, matrix_lo, rhs, rhs_lo, solution):
    batch, n = rhs.shape
    return _residual_kernel()(
        inputs=[matrix, matrix_lo, rhs, rhs_lo, solution],
        grid=(n, batch, 1), threadgroup=(min(n, 64), 1, 1),
        output_shapes=[rhs.shape], output_dtypes=[mx.float32], stream=mx.gpu,
    )[0]
