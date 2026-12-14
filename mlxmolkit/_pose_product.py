"""Small row-major matrix products for rigid pose refinement."""
from functools import lru_cache

import mlx.core as mx


@lru_cache(None)
def _product_kernel():
    return mx.fast.metal_kernel(
        name="pose_product_3x3",
        input_names=["x", "y"],
        output_names=["z"],
        source=r"""
        uint i = thread_position_in_grid.x;
        uint row = (i / 3) * 3, col = (i / 9) * 9 + i % 3;
        // Preserve the left-to-right FMA order of MLX float32 matmul.
        z[i] = fma(x[row+2], y[col+6],
                   fma(x[row+1], y[col+3], x[row] * y[col]));
        """,
    )


@mx.custom_function
def product(x, y):
    """Multiply a batch of float32 3x3 matrices, one thread per output."""
    if (x.shape != y.shape or x.shape[1:] != (3, 3) or not x.size
            or x.dtype != mx.float32 or y.dtype != mx.float32):
        raise ValueError("Expected two nonempty float32 batches of shape (B, 3, 3)")
    return _product_kernel()(
        inputs=[x, y], output_shapes=[x.shape], output_dtypes=[mx.float32],
        grid=(x.size, 1, 1), threadgroup=(min(256, x.size), 1, 1),
    )[0]


@product.vjp
def _product_vjp(primals, cotangent, outputs):
    # MLX accumulates both contributions when the inputs alias, as in K @ K.
    x, y = primals
    return product(cotangent, mx.swapaxes(y, 1, 2)), product(mx.swapaxes(x, 1, 2), cotangent)
