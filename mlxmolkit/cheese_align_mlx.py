"""Batched openCHEESE-like overlays with one L-BFGS solve per pair and start.

This independent implementation draws on the CHEESE papers for shape and
electrostatic similarity. Principal-axis initialization also draws on
ROCS and Roshambo. No exact match to CHEESE scores or poses is implied.

:func:`mlxmolkit.cheese.align_cheese_pair` refines a pose by coordinate
descent on a 12-point stencil -- six rotations and six translations around the
incumbent, each a full ``O(A^2)`` overlap in NumPy, up to ``max_refine_steps``
times for each of ``refine_top_k`` starts. One pair therefore costs on the
order of ten thousand overlap evaluations, on one core, in Python. The stencil
is also a poor direction: it can only move along an axis, so a descent that
lies between two axes is reached in a staircase, and when no probe improves on
the incumbent the only recourse is to halve the step.

This module replaces the stencil with the derivative. The overlay score is a
sum of Gaussians in the pose parameters, so its gradient is available exactly,
and one evaluation of value-and-gradient gives a better direction than
thirteen evaluations of the stencil gave. The remaining structure then falls
out:

* **Analytic gradient.** The objective is written in MLX ops and differentiated
  with ``mx.value_and_grad``; no finite differences, no stencil.
* **L-BFGS with a line search** (:func:`mlxmolkit.batch_lbfgs.lbfgs_batch`)
  instead of step halving, so curvature is used and a rejected step costs one
  backtrack rather than a permanently smaller step.
* **Every pair and every start in one batch.** The starts of a pair are
  independent minimisations, so they go in the batch dimension beside the other
  pairs: asking for four starts instead of one costs no extra wall time until
  the GPU is actually full. Quality that used to be bought with time is free.

Two details decide whether this converges well.

*Preconditioning.* A rotation parameter is a radian and a translation parameter
is an angstrom, and a radian moves an atom at radius ``r`` by ``r``
angstroms. Mixed units make the first steepest-descent step -- the one L-BFGS
takes before it has curvature -- badly scaled. The rotation parameters are
therefore carried in angstrom-equivalent units, divided by each probe's
radius of gyration, so a unit step moves the molecule about as far either way.

*Where the score is clipped.* The reported shape Tanimoto is clipped into
``[0, 1]``, which has zero derivative on the boundary. The optimiser is given
the unclipped score so the gradient stays alive at a perfect overlay; clipping
is applied once, when the result is reported.

The objective itself is the same function
:func:`mlxmolkit.cheese.align_cheese_pair` maximises -- same atom Gaussians,
same ESP-Sim expansion of ``1/r``, same metrics, same
``CheeseAlignmentConfig`` weights -- so results are comparable pair for pair.
What differs is the search, and it is a better search: see
``tests/test_cheese_align_mlx.py`` for the measured comparison.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import numpy as np

from mlxmolkit.batch_lbfgs import lbfgs_batch
from mlxmolkit.cheese_align_fused import fused_overlap_pose_grad, pack_align_inputs
from mlxmolkit.cheese import (
    CheeseAlignmentConfig,
    CheeseBatch,
    _ESPSIM_GAUSS_A_NP,
    _ESPSIM_GAUSS_B_NP,
    _effective_electrostatic_weight,
    _proper_signed_permutation_matrices_np,
    atom_gaussian_parameters_mlx,
)

__all__ = ["BatchAlignmentResult", "align_cheese_batch", "BACKENDS", "START_MODES"]

#: Start policies. ``inertial4`` uses the identity and the
#: three 180-degree flips about the principal axes.
#: ``octahedral24`` is the full proper signed permutation group, which also
#: covers pairs whose principal axes come out ordered differently because their
#: moments are nearly degenerate.
#:
#: Measured on 4,000 drug-like pairs (M3 Max, shape objective): ``octahedral24``
#: costs 6.8x the wall time of ``inertial4`` and buys +0.002 mean shape
#: Tanimoto. The batch is already compute bound at four starts, so the extra
#: twenty are paid for in full. Use ``octahedral24`` to rescue a specific hard
#: pair or to check how much the start policy is costing you on a sample, not
#: as a default.
START_MODES = ("inertial4", "octahedral24")

#: Value-and-gradient backends; see ``backend`` on :func:`align_cheese_batch`.
BACKENDS = ("fused", "autodiff", "fused_lbfgs", "fused_compact", "fused_metal", "fused_state")

_EPS = 1.0e-12
_ESPSIM_A_FLAT = tuple(float(v) for v in _ESPSIM_GAUSS_A_NP.reshape(-1))
_ESPSIM_B_FLAT = tuple(float(v) for v in _ESPSIM_GAUSS_B_NP.reshape(-1))


@dataclass(frozen=True)
class BatchAlignmentResult:
    """Best overlay per pair, plus what the optimiser did to get there.

    Every array is indexed by pair. ``start_index`` is which start won, which
    is worth looking at: if it is almost always 0 the extra starts are not
    earning their place on this data, and if it is spread out they are.
    ``n_iters`` and ``converged`` come from the per-system L-BFGS state, so a
    pair that stopped on its gradient test is distinguishable from one that
    ran out of iterations.
    """

    shape: np.ndarray
    electrostatic: np.ndarray
    combined: np.ndarray
    overlap: np.ndarray
    objective: np.ndarray
    rotation: np.ndarray
    translation: np.ndarray
    start_index: np.ndarray
    n_iters: np.ndarray
    converged: np.ndarray
    n_starts: int
    n_evals: int


def _as_np(value: Any) -> np.ndarray:
    return np.asarray(value) if not isinstance(value, mx.array) else np.array(value)


def _start_symmetries(mode: str) -> np.ndarray:
    """The signed permutation matrices for a start policy, as ``(S, 3, 3)``."""

    if mode == "octahedral24":
        return np.stack(_proper_signed_permutation_matrices_np()).astype(np.float64)
    if mode == "inertial4":
        return np.stack(
            [
                np.diag([1.0, 1.0, 1.0]),
                np.diag([1.0, -1.0, -1.0]),
                np.diag([-1.0, 1.0, -1.0]),
                np.diag([-1.0, -1.0, 1.0]),
            ]
        )
    raise ValueError(f"starts must be one of {START_MODES}, got {mode!r}")


def _principal_frames(coords: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised :func:`mlxmolkit.cheese._weighted_principal_axes_np` over a batch.

    Same convention: axes are columns, ordered by descending moment, and the
    frame is made right-handed. Padded atoms carry zero weight, so they move
    neither the centroid nor the covariance.
    """

    total = np.maximum(weights.sum(axis=1, keepdims=True), _EPS)
    centroid = (coords * weights[:, :, None]).sum(axis=1) / total
    centered = coords - centroid[:, None, :]
    cov = np.einsum("pai,pa,paj->pij", centered, weights, centered) / total[:, :, None]
    values, vectors = np.linalg.eigh(cov)
    order = np.argsort(values, axis=1)[:, ::-1]
    axes = np.take_along_axis(vectors, order[:, None, :], axis=2)
    flip = np.linalg.det(axes) < 0
    axes[flip, :, -1] *= -1.0
    return centroid, axes


def _rotation_from_rotvec(w: mx.array, product=mx.matmul) -> mx.array:
    """Rodrigues' formula, for coordinates held as row vectors.

    ``w`` is ``(B, 3)``; the result is ``(B, 3, 3)`` such that
    ``x @ R`` rotates the row vector ``x`` by ``w``. That is the transpose of
    the usual column-vector matrix, and it is the convention
    :func:`mlxmolkit.cheese.align_cheese_pair` uses throughout.
    """

    theta2 = mx.sum(w * w, axis=-1, keepdims=True)
    # sin(t)/t and (1-cos t)/t^2, both taken to their limits at t -> 0, which
    # is exactly where every start begins.
    #
    # Both branches of a `where` are evaluated AND differentiated, so the
    # closed form must be fed an operand that is safe even on the rows the
    # Taylor branch will win: at theta2 = 0 the derivative of sqrt is
    # unbounded, and that infinity reaches the gradient through the `where`
    # even though its value does not. Substituting 1 on those rows keeps the
    # untaken branch smooth; the Taylor branch supplies the real derivative.
    small = theta2 < 1.0e-8
    safe_theta2 = mx.where(small, mx.ones_like(theta2), theta2)
    safe_theta = mx.sqrt(safe_theta2)
    a = mx.where(small, 1.0 - theta2 / 6.0, mx.sin(safe_theta) / safe_theta)
    b = mx.where(small, 0.5 - theta2 / 24.0, (1.0 - mx.cos(safe_theta)) / safe_theta2)
    wx, wy, wz = w[:, 0], w[:, 1], w[:, 2]
    zero = mx.zeros_like(wx)
    # The cross-product matrix, built for row-vector use (hence the sign).
    k = mx.stack(
        [
            mx.stack([zero, wz, -wy], axis=-1),
            mx.stack([-wz, zero, wx], axis=-1),
            mx.stack([wy, -wx, zero], axis=-1),
        ],
        axis=-2,
    )
    eye = mx.broadcast_to(mx.eye(3, dtype=w.dtype), k.shape)
    return eye + a[:, :, None] * k + b[:, :, None] * product(k, k)


def _pairwise_dist2(a: mx.array, b: mx.array) -> mx.array:
    """``|a_i - b_j|^2`` for batched point sets, via one GEMM.

    Expanding the square keeps the ``(..., A, A, 3)`` difference tensor off
    the device, which is what made the reference path bandwidth bound.
    """

    aa = mx.sum(a * a, axis=-1)[..., :, None]
    bb = mx.sum(b * b, axis=-1)[..., None, :]
    return mx.maximum(aa + bb - 2.0 * mx.matmul(a, mx.swapaxes(b, -1, -2)), 0.0)


def align_cheese_batch(
    probe: CheeseBatch,
    reference: CheeseBatch,
    *,
    config: CheeseAlignmentConfig | None = None,
    starts: str = "inertial4",
    backend: str = "fused_state",
    max_iters: int = 60,
    grad_tol: float = 1.0e-4,
    max_step: float | None = 1.0,
    chunk: int | None = None,
) -> BatchAlignmentResult:
    """Overlay pair ``i`` of ``probe`` onto pair ``i`` of ``reference``.

    Args:
        probe: padded probe batch, ``P`` molecules.
        reference: padded reference batch, also ``P`` molecules.
        config: the usual :class:`CheeseAlignmentConfig`. Its scoring fields --
            ``gaussian_alpha``, ``vdw_scale``, ``default_radius``,
            ``shape_weight``, ``electrostatic_weight``, ``electrostatic_metric``,
            ``map_electrostatic_to_unit``, ``optimize`` -- are honoured, so the
            objective matches ``align_cheese_pair``. Its *search* fields
            (``start_mode``, ``max_initial_starts``, ``refine_top_k``,
            ``rotation_step_degrees`` and the rest of the stencil's controls)
            do not apply here and are ignored; ``starts`` and ``max_iters``
            replace them.
        starts: a key of :data:`START_MODES`. Every start is refined -- there
            is no coarse-score-then-keep-the-best-k stage, because on a GPU the
            extra starts ride along in the batch for free until it is full.
        backend: ``fused_state`` (default) compacts active poses and uses Metal
            state updates with the original L-BFGS direction and pose arithmetic.
            ``fused`` computes the value and the pose gradient
            in one Metal kernel, with every atom pair kept in registers;
            ``autodiff`` differentiates the MLX expression instead. They agree
            to float32 and the autodiff path is what the kernel is checked
            against, so it stays available as the reference.
            ``fused_lbfgs`` also fuses the
            six-coordinate L-BFGS recursion on Metal. Float32 rounding can
            change the selected start and pose for near-tied scores.
            ``fused_compact`` removes finished poses at solver checkpoints.
            ``fused_metal`` adds Metal line-search decisions and history
            updates to ``fused_compact``. Interpolation stays in MLX.
        max_iters: accepted L-BFGS steps per start.
        grad_tol: stop a start when its largest gradient component falls below
            this, in units of score per angstrom.
        max_step: cap on one step, in angstroms -- meaningful because the
            rotation parameters are preconditioned into angstrom-equivalent
            units. Its job is the first step of each start, which L-BFGS takes
            along steepest descent before it has any curvature: uncapped, that
            step overshoots a bounded score like a Tanimoto and is then walked
            back by the line search. Capping it at 1 A cut the evaluations per
            accepted step from 6.2 to 5.0 on 1,000 drug-like pairs, a 20% wall
            time saving, with the mean shape Tanimoto unchanged to four
            decimals. ``None`` leaves the step uncapped.
        chunk: pairs per device call. ``None`` processes every pair at once;
            set it when ``P * S * A^2`` stops fitting comfortably.

    Returns:
        :class:`BatchAlignmentResult`, one entry per pair.
    """

    cfg = config or CheeseAlignmentConfig()
    if probe.coords.shape[0] != reference.coords.shape[0]:
        raise ValueError("probe and reference batches must have the same length")
    if starts not in START_MODES:
        raise ValueError(f"starts must be one of {START_MODES}, got {starts!r}")
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")

    n_pairs = int(probe.coords.shape[0])
    if chunk is None or chunk >= n_pairs:
        return _align_chunk(probe, reference, cfg, starts, backend, max_iters, grad_tol, max_step)

    parts = [
        _align_chunk(
            _slice_batch(probe, lo, min(lo + chunk, n_pairs)),
            _slice_batch(reference, lo, min(lo + chunk, n_pairs)),
            cfg,
            starts,
            backend,
            max_iters,
            grad_tol,
            max_step,
        )
        for lo in range(0, n_pairs, chunk)
    ]
    return BatchAlignmentResult(
        **{
            field: np.concatenate([getattr(p, field) for p in parts], axis=0)
            for field in (
                "shape",
                "electrostatic",
                "combined",
                "overlap",
                "objective",
                "rotation",
                "translation",
                "start_index",
                "n_iters",
                "converged",
            )
        },
        n_starts=parts[0].n_starts,
        n_evals=sum(p.n_evals for p in parts),
    )


def _slice_batch(batch: CheeseBatch, lo: int, hi: int) -> CheeseBatch:
    return CheeseBatch(
        atomic_numbers=batch.atomic_numbers[lo:hi],
        coords=batch.coords[lo:hi],
        charges=batch.charges[lo:hi],
        mask=batch.mask[lo:hi],
        ids=None if batch.ids is None else tuple(batch.ids[lo:hi]),
    )


def _align_chunk(
    probe: CheeseBatch,
    reference: CheeseBatch,
    cfg: CheeseAlignmentConfig,
    starts: str,
    backend: str,
    max_iters: int,
    grad_tol: float,
    max_step: float | None,
) -> BatchAlignmentResult:
    p_exp, p_amp = atom_gaussian_parameters_mlx(
        probe.atomic_numbers,
        gaussian_alpha=cfg.gaussian_alpha,
        vdw_scale=cfg.vdw_scale,
        default_radius=cfg.default_radius,
    )
    r_exp, r_amp = atom_gaussian_parameters_mlx(
        reference.atomic_numbers,
        gaussian_alpha=cfg.gaussian_alpha,
        vdw_scale=cfg.vdw_scale,
        default_radius=cfg.default_radius,
    )
    p_amp = p_amp * probe.mask
    r_amp = r_amp * reference.mask
    p_q = probe.charges * probe.mask
    r_q = reference.charges * reference.mask

    charges_available = bool(mx.any(mx.abs(p_q) > 0).item() and mx.any(mx.abs(r_q) > 0).item())
    esp_weight = _effective_electrostatic_weight(cfg, charges_available)
    shape_weight = float(cfg.shape_weight)
    total_weight = shape_weight + esp_weight
    if total_weight <= 0:
        raise ValueError("at least one alignment score weight must be positive")
    metric = cfg.electrostatic_metric.lower()
    if metric not in {"carbo", "tanimoto"}:
        raise ValueError("electrostatic_metric must be 'carbo' or 'tanimoto'")

    p_xyz_np = _as_np(probe.coords).astype(np.float64)
    r_xyz_np = _as_np(reference.coords).astype(np.float64)
    p_amp_np = _as_np(p_amp).astype(np.float64)
    r_amp_np = _as_np(r_amp).astype(np.float64)

    p_centroid, p_axes = _principal_frames(p_xyz_np, p_amp_np)
    r_centroid, r_axes = _principal_frames(r_xyz_np, r_amp_np)

    symmetries = _start_symmetries(starts)
    n_starts = symmetries.shape[0]
    n_pairs = p_xyz_np.shape[0]
    # base[p, s] = probe_axes @ symmetry @ ref_axes.T, the same start rotations
    # align_cheese_pair builds, for row-vector use.
    base = np.einsum("pij,sjk,plk->psil", p_axes, symmetries, r_axes)

    centered_probe = mx.array((p_xyz_np - p_centroid[:, None, :]).astype(np.float32))
    ref_xyz = mx.array(r_xyz_np.astype(np.float32))
    ref_centroid = mx.array(r_centroid.astype(np.float32))

    # Rotation parameters are carried in angstrom-equivalent units: one unit of
    # a rotation parameter should displace the molecule about as far as one
    # angstrom of translation, so steepest descent is not badly scaled before
    # L-BFGS has learnt the curvature.
    weight_total = np.maximum(p_amp_np.sum(axis=1), _EPS)
    rg = np.sqrt(
        np.maximum(
            (p_amp_np * np.sum((p_xyz_np - p_centroid[:, None, :]) ** 2, axis=-1)).sum(axis=1)
            / weight_total,
            1.0e-6,
        )
    )
    rot_scale = mx.array(np.repeat(1.0 / rg, n_starts).astype(np.float32))[:, None]

    p_shape, p_esp = _self_terms(centered_probe, p_exp, p_amp, p_q)
    r_shape, r_esp = _self_terms(ref_xyz, r_exp, r_amp, r_q)
    self_shape = p_shape, r_shape
    self_esp = p_esp, r_esp

    # Flatten (pair, start) into the batch dimension: a start is an independent
    # minimisation, so it belongs beside the other pairs, not in a loop.
    def tile(x: mx.array) -> mx.array:
        return mx.repeat(x, n_starts, axis=0)

    b_probe = tile(centered_probe)
    b_ref = tile(ref_xyz)
    b_ref_centroid = tile(ref_centroid)
    b_p_q, b_r_q = tile(p_q), tile(r_q)
    b_self_shape = tile(self_shape[0]), tile(self_shape[1])
    b_self_esp = tile(self_esp[0]), tile(self_esp[1])
    b_base = mx.array(base.reshape(n_pairs * n_starts, 3, 3).astype(np.float32))

    def score(params: mx.array, clip: bool) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        rot = mx.matmul(_rotation_from_rotvec(params[:, :3] * rot_scale), b_base)
        aligned = mx.matmul(b_probe, rot) + (b_ref_centroid + params[:, 3:])[:, None, :]
        dist2 = _pairwise_dist2(aligned, b_ref)

        # Atom parameters are independent of the start. Broadcast only after
        # computing the Gaussian factors, then reduce in the original order.
        exp_sum = mx.maximum(p_exp[:, :, None] + r_exp[:, None, :], _EPS)
        mixed = p_exp[:, :, None] * r_exp[:, None, :] / exp_sum
        pref = (mx.array(np.pi, dtype=mx.float32) / exp_sum) ** 1.5
        weight = p_amp[:, :, None] * r_amp[:, None, :] * pref
        d2 = dist2.reshape(n_pairs, n_starts, *dist2.shape[1:])
        terms = weight[:, None] * mx.exp(-mixed[:, None] * d2)
        overlap = mx.sum(terms.reshape(dist2.shape), axis=(1, 2))
        denom = mx.maximum(b_self_shape[0] + b_self_shape[1] - overlap, _EPS)
        shape = overlap / denom
        if clip:
            shape = mx.clip(shape, 0.0, 1.0)

        if esp_weight == 0.0:
            esp = mx.zeros_like(shape)
        else:
            qq = b_p_q[:, :, None] * b_r_q[:, None, :]
            cross = _esp_sum(qq, dist2)
            if metric == "carbo":
                esp_denom = mx.sqrt(
                    mx.maximum(b_self_esp[0], _EPS) * mx.maximum(b_self_esp[1], _EPS)
                )
            else:
                esp_denom = mx.maximum(b_self_esp[0] + b_self_esp[1] - cross, _EPS)
            esp = cross / esp_denom

        esp_channel = _renormalize(esp, metric) if cfg.map_electrostatic_to_unit else esp
        combined = (shape_weight * shape + esp_weight * esp_channel) / total_weight
        objective = combined if cfg.optimize == "combined" else shape
        return objective, shape, esp, overlap

    def fun(params: mx.array) -> tuple[mx.array, mx.array]:
        # L-BFGS minimises; the overlay score is maximised. The unclipped score
        # is handed to the optimiser so a perfect overlay still has a gradient.
        #
        # The systems are independent, so one vjp with a cotangent of ones
        # returns every row's value and every row's own gradient from a single
        # forward and a single backward pass -- value_and_grad on the summed
        # scalar would give the same gradients but throw the per-row values
        # away, costing a second forward pass to get them back.
        values, grads = _value_and_rowgrad(params)
        return values, grads

    @mx.compile
    def _value_and_rowgrad(params: mx.array) -> tuple[mx.array, mx.array]:
        # Compiling the whole value-and-gradient fuses the elementwise chain
        # over the (B, A, A) pair tensors, which is where the time goes: the
        # arithmetic per element is cheap and every unfused op pays another
        # round trip to memory for it. The optimiser calls this once per
        # evaluation with a fixed shape, so it compiles once per batch.
        def energy(x: mx.array) -> mx.array:
            return -score(x, clip=False)[0]

        values, grads = mx.vjp(energy, (params,), (mx.ones((params.shape[0],), params.dtype),))
        return values[0], grads[0]

    def fun_fused(params: mx.array, *, rot_scale=rot_scale, b_base=b_base,
                  b_ref_centroid=b_ref_centroid, b_self_shape=b_self_shape,
                  b_self_esp=b_self_esp, row_pair=None) -> tuple[mx.array, mx.array]:
        """The same value and gradient, from the fused kernel.

        The kernel returns the overlaps and their derivatives with respect to
        the rotation *matrix* and the translation, so everything here is either
        per row or 3x3: the metrics and their one-line derivatives, and a vjp
        through the pose construction, which touches no atom pair. The
        expensive part -- every atom pair of every pose -- happens once, in
        registers, inside the kernel.
        """

        # Compaction can shrink a solve below the crossover for custom dispatch.
        product = mx.matmul
        if backend == "fused_state" and len(params) >= 4096 and rot_scale.dtype == mx.float32:
            from ._pose_product import product

        def pose(x: mx.array) -> mx.array:
            return product(_rotation_from_rotvec(x[:, :3] * rot_scale, product), b_base)

        rot = pose(params)
        trans = b_ref_centroid + params[:, 3:]
        so, eo, d_so_dt, d_so_dm, d_eo_dt, d_eo_dm = fused_overlap_pose_grad(
            probe_packed, reference_packed, row_pair, rot, trans,
            with_esp=cfg.optimize == "combined" and esp_weight != 0.0,
        )

        # d/d(overlap) of each metric, written out rather than differentiated.
        shape_denom = mx.maximum(b_self_shape[0] + b_self_shape[1] - so, _EPS)
        shape = so / shape_denom
        d_shape_d_so = (b_self_shape[0] + b_self_shape[1]) / (shape_denom * shape_denom)

        if esp_weight == 0.0:
            esp = mx.zeros_like(shape)
            d_esp_d_eo = mx.zeros_like(shape)
        elif metric == "carbo":
            esp_denom = mx.sqrt(mx.maximum(b_self_esp[0], _EPS) * mx.maximum(b_self_esp[1], _EPS))
            esp = eo / esp_denom
            d_esp_d_eo = 1.0 / esp_denom
        else:
            esp_denom = mx.maximum(b_self_esp[0] + b_self_esp[1] - eo, _EPS)
            esp = eo / esp_denom
            d_esp_d_eo = (b_self_esp[0] + b_self_esp[1]) / (esp_denom * esp_denom)

        map_factor = (
            (0.5 if metric == "carbo" else 0.75) if cfg.map_electrostatic_to_unit else 1.0
        )
        esp_channel = _renormalize(esp, metric) if cfg.map_electrostatic_to_unit else esp
        combined = (shape_weight * shape + esp_weight * esp_channel) / total_weight
        if cfg.optimize == "combined":
            objective = combined
            w_so = (shape_weight / total_weight) * d_shape_d_so
            w_eo = (esp_weight / total_weight) * map_factor * d_esp_d_eo
        else:
            objective = shape
            w_so = d_shape_d_so
            w_eo = mx.zeros_like(shape)

        # Minimising the negative, so every derivative flips sign here.
        cot_m = -(w_so[:, None, None] * d_so_dm + w_eo[:, None, None] * d_eo_dm)
        grad_t = -(w_so[:, None] * d_so_dt + w_eo[:, None] * d_eo_dt)
        _, pose_grads = mx.vjp(pose, (params,), (cot_m,))
        return -objective, mx.concatenate([pose_grads[0][:, :3], grad_t], axis=1)

    direction_fn = None
    if backend != "autodiff":
        probe_packed, probe_centroid_packed = pack_align_inputs(
            probe,
            centre=True,
            gaussian_alpha=cfg.gaussian_alpha,
            vdw_scale=cfg.vdw_scale,
            default_radius=cfg.default_radius,
        )
        reference_packed, _ = pack_align_inputs(
            reference,
            gaussian_alpha=cfg.gaussian_alpha,
            vdw_scale=cfg.vdw_scale,
            default_radius=cfg.default_radius,
        )
        if not np.allclose(probe_centroid_packed, p_centroid, atol=1e-4):
            raise AssertionError("fused packing disagrees with the batched centroid")
        row_pair = mx.array(np.repeat(np.arange(n_pairs), n_starts).astype(np.uint32))
        from functools import partial

        # Preserve the reference arithmetic for the state-only backend.
        use_pose_kernels = backend in ("fused_lbfgs", "fused_compact", "fused_metal")
        compile_pose = use_pose_kernels and (cfg.optimize == "shape" or esp_weight == 0.0)

        def subset(ids):
            fn = partial(fun_fused, rot_scale=rot_scale[ids], b_base=b_base[ids],
                         b_ref_centroid=b_ref_centroid[ids], row_pair=row_pair[ids],
                         b_self_shape=tuple(v[ids] for v in b_self_shape),
                         b_self_esp=tuple(v[ids] for v in b_self_esp))
            return mx.compile(fn) if compile_pose else fn

        step_fun = partial(fun_fused, row_pair=row_pair)
        if use_pose_kernels or backend == "fused_state":
            from ._pose_direction import pose_direction

            direction_fn = partial(pose_direction, ordered=backend == "fused_state")
            # Compiling the ESP graph slowed combined overlays on M3 Max.
            if compile_pose:
                step_fun = mx.compile(step_fun)
    else:
        step_fun = fun

    x0 = mx.zeros((n_pairs * n_starts, 6), dtype=mx.float32)
    result = lbfgs_batch(
        step_fun, x0, max_iters=max_iters, grad_tol=grad_tol,
        max_step=max_step, _direction_fn=direction_fn,
        _subset=subset if backend in ("fused_compact", "fused_metal", "fused_state") else None,
        _pose_update=backend in ("fused_metal", "fused_state"),
    )

    params = mx.array(result.x, dtype=mx.float32)
    objective, shape, esp, overlap = score(params, clip=True)
    esp_channel = _renormalize(esp, metric) if cfg.map_electrostatic_to_unit else esp
    combined = (shape_weight * shape + esp_weight * esp_channel) / total_weight
    rot = mx.matmul(_rotation_from_rotvec(params[:, :3] * rot_scale), b_base)
    mx.eval(objective, shape, esp, overlap, combined, rot)

    # Pick the winning start per pair.
    obj_np = np.asarray(objective).reshape(n_pairs, n_starts)
    best = np.argmax(obj_np, axis=1)
    rows = np.arange(n_pairs) * n_starts + best

    rot_np = np.asarray(rot).reshape(n_pairs * n_starts, 3, 3)[rows].astype(np.float64)
    delta_np = np.asarray(params[:, 3:]).reshape(n_pairs * n_starts, 3)[rows].astype(np.float64)
    translation = r_centroid + delta_np - np.einsum("pi,pij->pj", p_centroid, rot_np)

    def pick(values: mx.array) -> np.ndarray:
        return np.asarray(values).reshape(-1)[rows].astype(np.float64)

    return BatchAlignmentResult(
        shape=pick(shape),
        electrostatic=pick(esp) if esp_weight else np.zeros(n_pairs),
        combined=pick(combined),
        overlap=pick(overlap),
        objective=obj_np[np.arange(n_pairs), best],
        rotation=rot_np,
        translation=translation,
        start_index=best.astype(np.int64),
        n_iters=result.n_iters.reshape(n_pairs, n_starts)[np.arange(n_pairs), best],
        converged=result.converged.reshape(n_pairs, n_starts).any(axis=1),
        n_starts=n_starts,
        n_evals=int(result.n_evals),
    )


def _renormalize(score: mx.array, metric: str) -> mx.array:
    """Map a signed similarity onto ``[0, 1]``; mirrors ``_renormalize_electrostatic_np``."""

    if metric == "carbo":
        return 0.5 * (score + 1.0)
    return 0.75 * (score + (1.0 / 3.0))


def _self_overlap(coords: mx.array, exponent: mx.array, amplitude: mx.array) -> mx.array:
    dist2 = _pairwise_dist2(coords, coords)
    exp_sum = mx.maximum(exponent[:, :, None] + exponent[:, None, :], _EPS)
    mixed = exponent[:, :, None] * exponent[:, None, :] / exp_sum
    pref = (mx.array(np.pi, dtype=mx.float32) / exp_sum) ** 1.5
    return mx.sum(
        amplitude[:, :, None] * amplitude[:, None, :] * pref * mx.exp(-mixed * dist2), axis=(1, 2)
    )


def _self_esp(coords: mx.array, charges: mx.array) -> mx.array:
    dist2 = _pairwise_dist2(coords, coords)
    qq = charges[:, :, None] * charges[:, None, :]
    return _esp_sum(qq, dist2)


@mx.compile
def _weighted_exp(qq, dist2, width):
    return qq * mx.exp(width * dist2)


def _esp_sum(qq, dist2):
    # Six unique Gaussian widths. Preserve the original nine additions.
    terms = {}
    total = mx.zeros((qq.shape[0],), dtype=mx.float32)
    for a_k, b_k in zip(_ESPSIM_A_FLAT, _ESPSIM_B_FLAT):
        if b_k not in terms:
            terms[b_k] = mx.sum(_weighted_exp(qq, dist2, mx.array(b_k, dtype=mx.float32)), axis=(1, 2))
        total = total + a_k * terms[b_k]
    return total


def _self_terms(coords, exponent, amplitude, charges):
    # Repeated screening inputs share self overlaps. Use exact row bytes
    # including all padding and charges, with no cross-call cache.
    n = len(coords)
    if n >= 4096:
        fields = [np.ascontiguousarray(x).reshape(n, -1) for x in (coords, exponent, amplitude, charges)]
        rows = np.concatenate([x.view(np.uint8) for x in fields], axis=1)
        index = {}
        first = []
        inverse = np.empty(n, np.int32)
        for i, row in enumerate(rows):
            j = index.setdefault(row.tobytes(), len(index))
            if j == len(first):
                first.append(i)
            inverse[i] = j
        if len(first) <= n // 2:
            ids, back = mx.array(first), mx.array(inverse)
            xyz = coords[ids]
            return (_self_overlap(xyz, exponent[ids], amplitude[ids])[back],
                    _self_esp(xyz, charges[ids])[back])
    return _self_overlap(coords, exponent, amplitude), _self_esp(coords, charges)
