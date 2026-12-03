"""Conformer comparison for MLX coordinates and RDKit molecules."""
from __future__ import annotations

from functools import lru_cache
from math import sqrt
from numbers import Integral

import mlx.core as mx
import numpy as np


def _pairwise_rmsd(xyz, block_size):
    from rdkit.Numerics import rdAlignment

    count, n_atoms, _ = xyz.shape
    centered = xyz - xyz.mean(axis=1, keepdims=True)
    squared_norms = np.einsum("ijk,ijk->i", centered, centered)
    rmsd = np.zeros((count, count), dtype=np.float32)
    for start in range(0, count, block_size):
        a = slice(start, start + block_size)
        at = centered[a].swapaxes(-1, -2)
        for stop in range(0, start + 1, block_size):
            b = slice(stop, stop + block_size)
            covariance = at[:, None] @ centered[b][None]
            # Optimal proper-rotation overlap is the sum of the singular
            # values, with the smallest signed for reflections.
            singular = np.linalg.svd(covariance, compute_uv=False)
            overlap = singular[..., 0] + singular[..., 1] + np.copysign(
                singular[..., 2], np.linalg.det(covariance),
            )
            squared = squared_norms[a, None] + squared_norms[None, b] - 2 * overlap
            distances = np.sqrt(np.maximum(squared, 0) / n_atoms)
            if start == stop:
                distances = 0.5 * (distances + distances.T)
            rmsd[a, b] = distances
            rmsd[b, a] = distances.T
            # RDKit's quaternion solver has a specific numerical result
            # when a covariance is nearly rank one. Preserve that result.
            for i, j in zip(*np.nonzero(singular[..., 1] <= 0.001 * singular[..., 0])):
                probe, reference = start + i, stop + j
                if probe > reference:
                    ssd, _ = rdAlignment.GetAlignmentTransform(xyz[reference], xyz[probe])
                    rmsd[probe, reference] = rmsd[reference, probe] = sqrt(max(ssd, 0) / n_atoms)
    np.fill_diagonal(rmsd, 0)
    return mx.array(rmsd)


@lru_cache(maxsize=1)
def _reference_rmsd_kernel():
    return mx.fast.metal_kernel(
        name="first_conformer_rmsd",
        input_names=["coords", "reference_rms"],
        output_names=["out"],
        source="""
uint i = thread_position_in_grid.y;
uint j = thread_position_in_grid.x;
uint n = coords_shape[0];
if (i >= n || i < j) { return; }
size_t width = (size_t)coords_shape[1] * 3;
float distance = 0.0f;
if (j == 0) {
    distance = reference_rms[i];
} else if (i != j) {
    for (size_t k = 0; k < width; ++k) {
        float delta = coords[i * width + k] - coords[j * width + k];
        distance = fma(delta, delta, distance);
    }
    distance = sqrt(distance / coords_shape[1]);
}
out[(size_t)i * n + j] = distance;
if (i != j) { out[(size_t)j * n + i] = distance; }
""",
    )


def _first_reference_rmsd(xyz):
    from rdkit.Numerics import rdAlignment

    count, n_atoms, _ = xyz.shape
    reference = xyz[0]
    center = reference.mean(axis=0)
    aligned = np.empty_like(xyz)
    aligned[0] = reference - center
    reference_rms = np.zeros(count, dtype=np.float32)
    for i, probe in enumerate(xyz[1:], 1):
        # Near-linear structures can have distinct optimal rotations. Use
        # RDKit's choice so later distances between probes match RDKit.
        ssd, transform = rdAlignment.GetAlignmentTransform(reference, probe)
        aligned[i] = probe @ transform[:3, :3].T + transform[:3, 3] - center
        reference_rms[i] = sqrt(max(ssd, 0) / n_atoms)

    if count * count * n_atoms <= 16_384:
        i, j = np.tril_indices(count, -1)
        delta = aligned[i] - aligned[j]
        distances = np.sqrt(np.einsum("ijk,ijk->i", delta, delta) / n_atoms)
        rmsd = np.zeros((count, count), dtype=np.float32)
        rmsd[i, j] = rmsd[j, i] = distances
        rmsd[0, :] = rmsd[:, 0] = reference_rms
        return mx.array(rmsd)
    return _reference_rmsd_kernel()(
        inputs=[mx.array(aligned, dtype=mx.float32), mx.array(reference_rms)],
        grid=(count, count, 1), threadgroup=(16, 16, 1), output_shapes=[(count, count)],
        output_dtypes=[mx.float32], stream=mx.gpu,
    )[0]


def conformer_rmsd_matrix_mlx(coordinates, *, block_size: int = 64,
                              alignment: str = "pairwise") -> mx.array:
    """Return an MLX matrix of RMSDs in angstroms for the same atom order.

    Pairwise mode independently fits each pair using float64 CPU singular
    value solves in bounded tiles. First-conformer mode uses RDKit's fit to
    row 0 and fuses distance calculations on Metal for larger batches.
    """
    if isinstance(block_size, bool) or not isinstance(block_size, Integral) or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    if alignment not in ("pairwise", "first-conformer"):
        raise ValueError("alignment must be 'pairwise' or 'first-conformer'")
    xyz = np.ascontiguousarray(coordinates, dtype=np.float64)
    if xyz.ndim != 3 or xyz.shape[-1] != 3 or not xyz.shape[1]:
        raise ValueError("coordinates must have shape (n_conformers, n_atoms > 0, 3)")
    if not np.isfinite(xyz).all():
        raise ValueError("coordinates must be finite")
    if not len(xyz):
        return mx.zeros((0, 0), dtype=mx.float32)
    if alignment == "first-conformer":
        return _first_reference_rmsd(xyz)
    return _pairwise_rmsd(xyz, block_size)


@lru_cache(maxsize=1)
def _tfd_kernel():
    return mx.fast.metal_kernel(
        name="rdkit_torsion_deviation",
        input_names=["angles", "starts", "coefficients"],
        output_names=["out"],
        source="""
uint i = thread_position_in_grid.y;
uint j = thread_position_in_grid.x;
if (i >= angles_shape[0] || i <= j) { return; }
uint width = angles_shape[1];
float score = 0.0f;
for (uint t = 0; t < coefficients_shape[0]; ++t) {
    float closest = 180.0f;
    for (uint a = starts[t]; a < starts[t+1]; ++a) {
        for (uint b = starts[t]; b < starts[t+1]; ++b) {
            float delta = fabs(angles[(size_t)i * width + a] - angles[(size_t)j * width + b]);
            if (isfinite(delta)) { closest = min(closest, min(delta, 360.0f - delta)); }
        }
    }
    score += closest * coefficients[t];
}
out[(size_t)i * (i - 1) / 2 + j] = score;
""",
    )


def _torsion_angles(mol, conformers, torsions, rings):
    from rdkit.Chem import TorsionFingerprints, rdMolTransforms

    dihedral = rdMolTransforms.GetDihedralDeg
    rows = []
    for conf in conformers:
        try:
            row = [dihedral(conf, *atoms) % 360 for group, _ in torsions for atoms in group]
            row.extend(sum(abs(dihedral(conf, *atoms)) for atoms in group) / len(group)
                       for group, _ in rings)
        except ValueError:
            # GetDihedralDeg rejects coincident adjacent coordinates.
            # RDKit TFD computes a NaN angle and ignores that candidate.
            angles = TorsionFingerprints.CalculateTorsionAngles(mol, torsions, rings, confId=conf.GetId())
            row = [value for values, _ in angles for value in values]
        rows.append(row)
    return np.asarray(rows, dtype=np.float64)


def _torsion_distances_cpu(angles, starts, coefficients):
    i, j = np.tril_indices(len(angles), -1)
    left, right = angles[i], angles[j]
    if left.shape[1] == len(coefficients):
        delta = np.abs(left - right)
        return np.fmin(180, np.minimum(delta, 360 - delta)) @ coefficients
    scores = np.zeros(len(i), dtype=np.float64)
    for t, weight in enumerate(coefficients):
        a, b = starts[t:t + 2]
        delta = np.abs(left[:, a:b, None] - right[:, None, a:b])
        closest = np.fmin(180, np.minimum(delta, 360 - delta)).min(axis=(1, 2))
        scores += closest * weight
    return scores


def torsion_fingerprint_deviation(mol, *, use_weights: bool = True, max_dev: str = "equal",
                                  symmetry_radius: int = 2, ignore_colinear_bonds: bool = True,
                                  as_mlx: bool = False) -> np.ndarray | mx.array:
    """Condensed TFD using RDKit torsions and Metal reduction for larger batches."""
    from rdkit.Chem import TorsionFingerprints

    conformers = list(mol.GetConformers())
    count = len(conformers)
    if not count:
        raise ValueError("torsion fingerprint deviation requires a conformer")
    torsions, rings = TorsionFingerprints.CalculateTorsionLists(
        mol, maxDev=max_dev, symmRadius=symmetry_radius, ignoreColinearBonds=ignore_colinear_bonds,
    )
    size = count * (count - 1) // 2
    if not size or not (torsions or rings):
        return mx.zeros((size,), dtype=mx.float32) if as_mlx else np.zeros(size, dtype=np.float32)
    widths = [len(group) for group, _ in torsions] + [1] * len(rings)
    starts = np.r_[0, np.cumsum(widths)].astype(np.uint32)
    data = _torsion_angles(mol, conformers, torsions, rings)
    deviations = np.array([maximum for _, maximum in torsions + rings], dtype=np.float64)
    weights = np.asarray(TorsionFingerprints.CalculateTorsionWeights(
        mol, ignoreColinearBonds=ignore_colinear_bonds,
    )) if use_weights else np.ones(len(widths))
    normalizer = weights.sum()
    coeffs = weights / deviations
    if normalizer:
        coeffs /= normalizer
    if size * sum(width * width for width in widths) <= 16_384:
        result = _torsion_distances_cpu(data, starts, coeffs).astype(np.float32)
        return mx.array(result) if as_mlx else result
    out = _tfd_kernel()(
        inputs=[mx.array(data, dtype=mx.float32), mx.array(starts), mx.array(coeffs, dtype=mx.float32)],
        grid=(count, count, 1), threadgroup=(16, 16, 1),
        output_shapes=[(size,)], output_dtypes=[mx.float32], stream=mx.gpu,
    )[0]
    return out if as_mlx else np.asarray(out)


def torsion_fingerprint_deviation_batch(molecules, **kwargs):
    """Return TFD lower triangles in molecule input order."""
    return [torsion_fingerprint_deviation(mol, **kwargs) for mol in molecules]
