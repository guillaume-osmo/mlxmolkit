"""L-BFGS inverse-Hessian product for six rigid-body coordinates."""
from functools import lru_cache
import mlx.core as mx


@lru_cache(None)
def _kernel():
    return mx.fast.metal_kernel(
        name="pose_inverse_hessian",
        input_names=["g", "s", "y", "rho", "count"],
        output_names=["out"],
        source=r"""
        uint i = thread_position_in_grid.x;
        int n = count[i];
        float q[6], a[M];
        for (int k=0; k<6; ++k) q[k] = g[i*6+k];
        for (int j=0; j<n; ++j) {
            uint h = i*M+j;
            float dot = 0;
            for (int k=0; k<6; ++k) dot += s[h*6+k]*q[k];
            a[j] = rho[h]*dot;
            for (int k=0; k<6; ++k) q[k] -= a[j]*y[h*6+k];
        }
        if (n) {
            float sy=0, yy=0;
            for (int k=0; k<6; ++k) {
                uint t = i*M*6+k;
                sy += s[t]*y[t];
                yy += y[t]*y[t];
            }
            float gamma = sy/max(yy, 1e-30f);
            for (int k=0; k<6; ++k) q[k] *= gamma;
        }
        for (int j=n-1; j>=0; --j) {
            uint h = i*M+j;
            float dot = 0;
            for (int k=0; k<6; ++k) dot += y[h*6+k]*q[k];
            float scale = a[j]-rho[h]*dot;
            for (int k=0; k<6; ++k) q[k] += s[h*6+k]*scale;
        }
        for (int k=0; k<6; ++k) out[i*6+k] = -q[k];
        """,
    )


def pose_direction(g, s, y, rho, count):
    rows, m, dim = s.shape
    assert dim == 6
    return _kernel()(
        inputs=[g, s, y, rho, count], template=[("M", m)],
        output_shapes=[g.shape], output_dtypes=[mx.float32],
        grid=(rows, 1, 1), threadgroup=(min(rows, 256), 1, 1),
    )[0]
