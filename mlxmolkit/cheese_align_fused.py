"""Fused Metal kernel for openCHEESE-like overlap and its pose gradient in one pass.

:mod:`mlxmolkit.cheese_align_mlx` gets its gradient from autodiff, which is
exact and was how this kernel was checked, but it pays for every intermediate.
Measured on 16,000 rows of 23-atom molecules (M3 Max): one value-and-gradient
costs 48.6 ms for 8.5 M atom-pair terms, or 0.2 G terms/s. The same arithmetic
in :mod:`mlxmolkit.cheese_fused` runs at 2.5 G terms/s. The gap is not
bandwidth and not arithmetic -- 48.6 ms is some 570 times the cost of one pass
over the pair tensor, for work that needs about three -- it is that
``dist2``, ``exp_sum``, ``mixed``, ``pref``, the exponential, their products
and every backward counterpart are each a separate tensor written to memory
and read back.

So this kernel does what :mod:`mlxmolkit.cheese_fused` does for scoring: one
thread owns one pose, walks both atom lists in registers and never writes an
atom pair anywhere. The gradient comes out of the same loop as the value,
reusing the exponential each term already needed.

**The derivative.** A probe atom sits at body position ``x_i`` and is placed at
``p_i = x_i M + T`` (row vectors, the convention
:func:`mlxmolkit.cheese.align_cheese_pair` uses). For the shape channel

    O   = sum_ij A_i A_j (pi/(a_i+a_j))^{3/2} exp(-g_ij |p_i - r_j|^2)
    g_ij = a_i a_j / (a_i + a_j)

each term depends on the pose only through ``p_i``, and

    dv_ij/dp_i = -2 g_ij v_ij (p_i - r_j).

Collecting the inner sum into a per-atom force ``f_i = sum_j -2 g_ij v_ij
(p_i - r_j)`` gives the whole pose gradient as two accumulations:

    dO/dT = sum_i f_i                 (3 numbers)
    dO/dM = sum_i x_i^T f_i           (3x3, an outer product)

The electrostatic channel is the same shape of expression with ESP-Sim's
expansion of ``1/r`` in place of the atom Gaussians,

    E = sum_ij q_i q_j sum_k a_k exp(b_k d^2),
    dE/dp_i = sum_j q_i q_j sum_k 2 a_k b_k exp(b_k d^2) (p_i - r_j),

and the ``exp(b_k d^2)`` are computed once and used for both the value and the
derivative.

**Why dO/dM and not a torque.** Returning the derivative with respect to the
rotation *matrix* leaves the kernel with no opinion about how a rotation is
parametrised. Rodrigues, a quaternion, a 6D representation -- each is a
function from parameters to ``M``, differentiated by MLX on 3x3 matrices,
where there are no atom pairs and the cost is nil. A torque would have forced
the kernel to know which parametrisation and which side the increment acts on,
and would have had to be corrected by the Jacobian of the exponential map for
any pose away from the identity.

**What it bought.** Against the autodiff backend on 4,000 drug-like pairs with
four starts each (M3 Max), overlays identical to 1e-5: shape 1,080 -> 2,024
pairs/s, shape and electrostatics 511 -> 1,787 pairs/s. The electrostatic
channel is now nearly free, since its exponentials are evaluated in the same
register loop that already has the squared distance, where autodiff paid nine
more pair tensors for it.

In isolation the kernel runs 1.82 G atom-pair terms/s while computing the value
and both gradients -- within 1.4x of what :mod:`mlxmolkit.cheese_fused` reaches
for the value alone. That also means the kernel is no longer where the time
goes: it is about 18% of a solve at 16,000 rows, the rest being the optimiser's
per-iteration bookkeeping and host synchronisation, whose cost is nearly
independent of the batch. Larger batches therefore still pay off -- 2,049
pairs/s at 4,000 pairs against 5,154 at 32,000 -- and the next real gain is in
the optimiser, not here.

Correctness is pinned against the autodiff path in
``tests/test_cheese_align_fused.py``: two independent derivations of the same
derivative, which is the only check worth having on hand-written gradients.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import numpy as np

from mlxmolkit.cheese import (
    CheeseBatch,
    _ESPSIM_GAUSS_A_NP,
    _ESPSIM_GAUSS_B_NP,
    atom_gaussian_parameters_mlx,
)

__all__ = ["fused_overlap_pose_grad", "pack_align_inputs"]


def _esp_value_and_deriv() -> str:
    """Metal for the ESP-Sim value and its ``d/d(d^2)``, sharing exponentials.

    The 3x3 coefficient table is symmetric, so the nine terms fold to six with
    a multiplicity -- and both the value and the derivative are weighted sums
    of the same six exponentials, so each is evaluated once.
    """

    a, b = _ESPSIM_GAUSS_A_NP, _ESPSIM_GAUSS_B_NP
    if not (np.allclose(a, a.T) and np.allclose(b, b.T)):
        raise AssertionError("ESP-Sim coefficient tables are expected to be symmetric")
    lines, value, deriv = [], [], []
    n = 0
    for i in range(3):
        for j in range(i, 3):
            mult = 1.0 if i == j else 2.0
            lines.append(f"const float _ee{n} = metal::exp({b[i, j]:.10e}f * d2);")
            value.append(f"{mult * a[i, j]:.10e}f * _ee{n}")
            # d/d(d^2) of a*exp(b*d^2) is a*b*exp(b*d^2); the factor 2 from
            # d(d^2)/dp = 2*(p - r) is applied once, outside.
            deriv.append(f"{mult * a[i, j] * b[i, j]:.10e}f * _ee{n}")
            n += 1
    return (
        "\n            ".join(lines)
        + "\n            const float esp_v = "
        + " + ".join(value)
        + ";\n            const float esp_dv = "
        + " + ".join(deriv)
        + ";"
    )


_SOURCE = """
    const uint b = thread_position_in_grid.x;
    const uint n_rows = row_pair_shape[0];
    if (b >= n_rows) { return; }

    const uint pr = row_pair[b];
    const uint pa = p_off[pr];
    const uint na = p_off[pr + 1] - pa;
    const uint rb = r_off[pr];
    const uint nb = r_off[pr + 1] - rb;

    // Row-vector placement: (x M)_j = sum_a x_a M[a][j], M row-major.
    const float m0 = M[9 * b + 0], m1 = M[9 * b + 1], m2 = M[9 * b + 2];
    const float m3 = M[9 * b + 3], m4 = M[9 * b + 4], m5 = M[9 * b + 5];
    const float m6 = M[9 * b + 6], m7 = M[9 * b + 7], m8 = M[9 * b + 8];
    const float tx = T[3 * b + 0], ty = T[3 * b + 1], tz = T[3 * b + 2];

    float so = 0.0f, eo = 0.0f;
    float sfx = 0.0f, sfy = 0.0f, sfz = 0.0f;
    float efx = 0.0f, efy = 0.0f, efz = 0.0f;
    // Named scalars rather than float[9]: an array indexed by a loop variable
    // can land in thread-local memory instead of registers. Measured no
    // difference here -- the compiler was already promoting them -- so this is
    // kept for explicitness, not for speed.
    float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f;
    float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f;
    float s20 = 0.0f, s21 = 0.0f, s22 = 0.0f;
    float e00 = 0.0f, e01 = 0.0f, e02 = 0.0f;
    float e10 = 0.0f, e11 = 0.0f, e12 = 0.0f;
    float e20 = 0.0f, e21 = 0.0f, e22 = 0.0f;

    for (uint a = 0; a < na; ++a) {
        const uint ia = pa + a;
        const float x0 = p_xyz[3 * ia], x1 = p_xyz[3 * ia + 1], x2 = p_xyz[3 * ia + 2];
        const float px = x0 * m0 + x1 * m3 + x2 * m6 + tx;
        const float py = x0 * m1 + x1 * m4 + x2 * m7 + ty;
        const float pz = x0 * m2 + x1 * m5 + x2 * m8 + tz;
        const float ea = p_exp[ia], aa = p_amp[ia], qa = p_chg[ia];

        // Per-probe-atom force, accumulated over the reference atoms in
        // registers; only these six numbers reach the outer accumulation.
        float fx = 0.0f, fy = 0.0f, fz = 0.0f;
        float gx = 0.0f, gy = 0.0f, gz = 0.0f;

        for (uint c = 0; c < nb; ++c) {
            const uint ib = rb + c;
            const float dx = px - r_xyz[3 * ib];
            const float dy = py - r_xyz[3 * ib + 1];
            const float dz = pz - r_xyz[3 * ib + 2];
            const float d2 = dx * dx + dy * dy + dz * dz;

            const float eb = r_exp[ib];
            const float es = metal::max(ea + eb, 1.0e-12f);
            const float pref = PI15 / (es * metal::sqrt(es));
            const float gam = ea * eb / es;
            const float v = aa * r_amp[ib] * pref * metal::exp(-gam * d2);
            so += v;
            const float cs = -2.0f * gam * v;
            fx += cs * dx; fy += cs * dy; fz += cs * dz;

            ESP_VALUE_AND_DERIV
            const float qq = qa * r_chg[ib];
            eo += qq * esp_v;
            const float ce = 2.0f * qq * esp_dv;
            gx += ce * dx; gy += ce * dy; gz += ce * dz;
        }

        sfx += fx; sfy += fy; sfz += fz;
        efx += gx; efy += gy; efz += gz;
        // dO/dM = sum_i x_i^T f_i
        s00 += x0 * fx; s01 += x0 * fy; s02 += x0 * fz;
        s10 += x1 * fx; s11 += x1 * fy; s12 += x1 * fz;
        s20 += x2 * fx; s21 += x2 * fy; s22 += x2 * fz;
        e00 += x0 * gx; e01 += x0 * gy; e02 += x0 * gz;
        e10 += x1 * gx; e11 += x1 * gy; e12 += x1 * gz;
        e20 += x2 * gx; e21 += x2 * gy; e22 += x2 * gz;
    }

    out_so[b] = so;
    out_eo[b] = eo;
    out_gts[3 * b + 0] = sfx; out_gts[3 * b + 1] = sfy; out_gts[3 * b + 2] = sfz;
    out_gte[3 * b + 0] = efx; out_gte[3 * b + 1] = efy; out_gte[3 * b + 2] = efz;
    out_gms[9 * b + 0] = s00; out_gms[9 * b + 1] = s01; out_gms[9 * b + 2] = s02;
    out_gms[9 * b + 3] = s10; out_gms[9 * b + 4] = s11; out_gms[9 * b + 5] = s12;
    out_gms[9 * b + 6] = s20; out_gms[9 * b + 7] = s21; out_gms[9 * b + 8] = s22;
    out_gme[9 * b + 0] = e00; out_gme[9 * b + 1] = e01; out_gme[9 * b + 2] = e02;
    out_gme[9 * b + 3] = e10; out_gme[9 * b + 4] = e11; out_gme[9 * b + 5] = e12;
    out_gme[9 * b + 6] = e20; out_gme[9 * b + 7] = e21; out_gme[9 * b + 8] = e22;
"""

_INPUTS = [
    "row_pair",
    "p_off", "p_xyz", "p_exp", "p_amp", "p_chg",
    "r_off", "r_xyz", "r_exp", "r_amp", "r_chg",
    "M", "T",
]
_OUTPUTS = ["out_so", "out_eo", "out_gts", "out_gms", "out_gte", "out_gme"]

_kernel_cache: dict[str, Any] = {}


def _kernel(with_esp=True):
    key = "align" if with_esp else "shape"
    if key not in _kernel_cache:
        _kernel_cache[key] = mx.fast.metal_kernel(
            name="cheese_align_value_grad" if with_esp else "cheese_align_shape_grad",
            input_names=_INPUTS,
            output_names=_OUTPUTS,
            source=_SOURCE.replace("ESP_VALUE_AND_DERIV", _esp_value_and_deriv() if with_esp else
                                   "const float esp_v=0.0f, esp_dv=0.0f;"),
            header=f"constant float PI15 = {np.pi ** 1.5:.10e}f;\n",
        )
    return _kernel_cache[key]


def pack_align_inputs(
    batch: CheeseBatch,
    *,
    centre: bool = False,
    gaussian_alpha: float = 2.7,
    vdw_scale: float = 1.0,
    default_radius: float = 1.80,
):
    """Flatten a padded batch to contiguous per-atom arrays plus CSR offsets.

    Padding is dropped rather than carried, so a batch padded to its largest
    molecule costs nothing for the rest. With ``centre`` the coordinates are
    shifted to their amplitude-weighted centroid -- the probe's body frame,
    which is what the rotation acts on -- and the centroids are returned.
    """

    mask = np.asarray(batch.mask).astype(bool)
    counts = mask.sum(axis=1)
    if not np.array_equal(mask, np.arange(mask.shape[1])[None, :] < counts[:, None]):
        raise ValueError(
            "the fused aligner needs prefix masks (real atoms first), as built by cheese_batch"
        )

    exponent, amplitude = atom_gaussian_parameters_mlx(
        batch.atomic_numbers,
        gaussian_alpha=gaussian_alpha,
        vdw_scale=vdw_scale,
        default_radius=default_radius,
    )
    amplitude = amplitude * batch.mask
    coords = np.asarray(batch.coords).astype(np.float64)
    amp_np = np.asarray(amplitude).astype(np.float64)

    centroid = np.zeros((coords.shape[0], 3))
    if centre:
        total = np.maximum(amp_np.sum(axis=1, keepdims=True), 1.0e-12)
        centroid = (coords * amp_np[:, :, None]).sum(axis=1) / total
        coords = coords - centroid[:, None, :]

    offsets = np.zeros(len(counts) + 1, dtype=np.uint32)
    np.cumsum(counts, out=offsets[1:])
    flat = mx.array(np.flatnonzero(mask.reshape(-1)).astype(np.uint32))
    packed = (
        mx.array(offsets),
        mx.reshape(
            mx.take(mx.reshape(mx.array(coords.astype(np.float32)), (-1, 3)), flat, axis=0), (-1,)
        ),
        mx.take(mx.reshape(exponent.astype(mx.float32), (-1,)), flat),
        mx.take(mx.reshape(amplitude.astype(mx.float32), (-1,)), flat),
        mx.take(
            mx.reshape((mx.array(batch.charges, dtype=mx.float32) * batch.mask), (-1,)), flat
        ),
    )
    return packed, centroid


def fused_overlap_pose_grad(probe_packed, reference_packed, row_pair: mx.array, M: mx.array, T: mx.array, *, with_esp=True):
    """Overlap values and pose gradients for a batch of poses, in one dispatch.

    Args:
        probe_packed: ``pack_align_inputs(probe, centre=True)[0]`` -- body-frame
            coordinates, since ``M`` rotates about the probe centroid.
        reference_packed: ``pack_align_inputs(reference)[0]``.
        row_pair: ``(B,)`` uint32, which pair each row belongs to. Rows that
            share a pair share its atoms, so a start policy costs nothing in
            memory.
        M: ``(B, 3, 3)`` rotations, applied as ``x @ M``.
        T: ``(B, 3)`` translations, in the reference frame.
        with_esp: skip the ESP exponentials for shape-only refinement when
            false. Final reported scores are computed separately.

    Returns:
        ``(so, eo, dso_dT, dso_dM, deo_dT, deo_dM)`` with shapes
        ``(B,) (B,) (B, 3) (B, 3, 3) (B, 3) (B, 3, 3)``.
    """

    n_rows = int(row_pair.shape[0])
    outputs = _kernel(with_esp)(
        inputs=[
            row_pair,
            *probe_packed,
            *reference_packed,
            mx.reshape(M.astype(mx.float32), (-1,)),
            mx.reshape(T.astype(mx.float32), (-1,)),
        ],
        output_shapes=[(n_rows,), (n_rows,), (n_rows, 3), (n_rows, 3, 3), (n_rows, 3), (n_rows, 3, 3)],
        output_dtypes=[mx.float32] * 6,
        grid=(n_rows, 1, 1),
        threadgroup=(min(256, n_rows), 1, 1),
    )
    return tuple(outputs)
