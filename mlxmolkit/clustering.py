"""MLX clustering of packed fingerprints."""
from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from .bitbirch import bitbirch as bitbirch
from ._packed import _as_words, _positive_int


@dataclass(frozen=True)
class KMeansResult:
    labels: mx.array
    centers: mx.array
    cluster_sizes: mx.array
    inertia: float
    n_iter: int


def _unpack(words: mx.array) -> mx.array:
    bits = (words[:, :, None] >> mx.arange(32, dtype=mx.uint32)) & 1
    return bits.reshape(words.shape[0], words.shape[1] * 32).astype(mx.float32)


def _distance(points: mx.array, centers: mx.array,
              point_norms: mx.array, metric: str) -> mx.array:
    inner = points @ centers.T
    norms = point_norms[:, None] + mx.sum(centers * centers, axis=1)
    if metric == "cosine":
        return mx.maximum(norms - 2 * inner, 0)
    union = norms - inner
    return mx.where(union > 0, 1 - inner / mx.where(union > 0, union, 1), 0)


def _seeds(points: mx.array, point_norms: mx.array, n_clusters: int, init: str,
           rng: np.random.Generator, metric: str):
    if init == "random":
        return points[mx.array(rng.choice(points.shape[0], n_clusters, replace=False))]
    selected = [int(rng.integers(points.shape[0]))]
    nearest = np.full(points.shape[0], np.inf)
    available = np.ones(points.shape[0], dtype=bool)
    for _ in range(n_clusters - 1):
        last = selected[-1]
        distance = np.asarray(_distance(points, points[last:last + 1], point_norms, metric))[:, 0]
        np.minimum(nearest, distance, out=nearest)
        available[last] = False
        candidates = np.flatnonzero(available)
        weights = nearest[candidates]
        if init == "maxmin":
            chosen = candidates[np.argmax(weights)]
        else:
            total = weights.sum()
            chosen = rng.choice(candidates, p=weights / total if total > 0 else None)
        selected.append(int(chosen))
    return points[mx.array(selected)]


def _assign(points, centers, point_norms, metric, block_size):
    labels, distances = [], []
    for start in range(0, points.shape[0], block_size):
        rows = slice(start, start + block_size)
        block = _distance(points[rows], centers, point_norms[rows], metric)
        label = mx.argmin(block, axis=1)
        nearest = mx.take_along_axis(block, label[:, None], axis=1).squeeze(1)
        if points.shape[0] <= block_size:
            return label, nearest
        mx.eval(label, nearest)
        labels.append(label)
        distances.append(nearest)
    return mx.concatenate(labels), mx.concatenate(distances)


def _cluster_sizes(labels: mx.array, n_clusters: int) -> mx.array:
    return mx.zeros((n_clusters,), dtype=mx.int32).at[labels].add(1)


def kmeans(
    fingerprints, n_clusters: int, *, metric: str = "tanimoto", init="k-means++",
    n_init: int = 1, max_iter: int = 300, tol: float = 1e-4,
    fit_size: int | None = None, random_state: int | None = None, block_size: int = 4096,
) -> KMeansResult:
    """Fit k-means to packed bits using MLX distance and update operations.

    Tanimoto uses the continuous Tanimoto distance to mean bit vectors.
    Cosine mode uses squared Euclidean distance on L2-normalized input rows.
    The optional fit sample controls training only. Labels cover all inputs.
    """
    _positive_int(n_clusters, "n_clusters")
    _positive_int(n_init, "n_init")
    _positive_int(block_size, "block_size")
    if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)) or max_iter < 0:
        raise ValueError("max_iter must be a non-negative integer")
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("tol must be finite and non-negative")
    if metric not in ("tanimoto", "cosine"):
        raise ValueError("metric must be 'tanimoto' or 'cosine'")
    words = _as_words(fingerprints)
    if words.shape[0] < n_clusters or not words.shape[1]:
        raise ValueError("need at least n_clusters fingerprints of positive width")
    if fit_size is not None:
        _positive_int(fit_size, "fit_size")
        if fit_size < n_clusters:
            raise ValueError("fit_size must be at least n_clusters")
    rng = np.random.default_rng(random_state)
    points = _unpack(words)
    if metric == "cosine":
        points = points / mx.maximum(mx.sqrt(mx.sum(points * points, axis=1, keepdims=True)), 1)
    subset = fit_size is not None and fit_size < points.shape[0]
    fit = points[mx.array(rng.choice(points.shape[0], fit_size, replace=False))] if subset else points
    fit_norms = mx.sum(fit * fit, axis=1)
    # For binary points, sums through 2**24 are exact in float32.
    # Bound the one-hot matrix to keep very large fits memory efficient.
    matrix_sums = (metric == "tanimoto" and fit.shape[0] >= 1024
                   and fit.shape[0] * n_clusters <= (1 << 21))
    cluster_ids = mx.arange(n_clusters)[:, None] if matrix_sums else None

    given = None
    if isinstance(init, str):
        if init not in ("k-means++", "random", "maxmin"):
            raise ValueError("init must be 'k-means++', 'random', 'maxmin', or initial centers")
    else:
        given = mx.array(init, dtype=mx.float32)
        if given.shape != (n_clusters, fit.shape[1]) or not mx.all(mx.isfinite(given)).item():
            raise ValueError(f"init must contain finite centers of shape {(n_clusters, fit.shape[1])}")
        n_init = 1

    best = None
    for _ in range(n_init):
        centers = _seeds(fit, fit_norms, n_clusters, init, rng, metric) if given is None else given
        labels, distances = _assign(fit, centers, fit_norms, metric, block_size)
        inertia = float(mx.sum(distances).item()) if tol and max_iter else None
        for iteration in range(1, max_iter + 1):
            if matrix_sums:
                membership = (cluster_ids == labels).astype(mx.float32)
                sums = membership @ fit
                sizes = mx.sum(membership, axis=1)
            else:
                sizes = _cluster_sizes(labels, n_clusters)
                sums = mx.zeros_like(centers).at[labels].add(fit)
            updated = mx.where(sizes[:, None] > 0, sums / mx.maximum(sizes[:, None], 1), centers)
            next_labels, distances = _assign(fit, updated, fit_norms, metric, block_size)
            if tol:
                next_total = mx.sum(distances)
                unchanged = mx.array_equal(next_labels, labels)
                mx.eval(next_total, unchanged)
                updated_inertia = float(next_total.item())
                stop = unchanged.item() or 0 <= inertia - updated_inertia <= tol * inertia
                inertia = updated_inertia
            else:
                mx.eval(updated, next_labels, distances)
                stop = False
            centers, labels = updated, next_labels
            if stop:
                break
        if inertia is None:
            inertia = float(mx.sum(distances).item())
        if best is None or inertia < best.inertia:
            best = KMeansResult(labels, centers, _cluster_sizes(labels, n_clusters), inertia,
                                iteration if max_iter else 0)
    if subset:
        labels, _ = _assign(points, best.centers, mx.sum(points * points, axis=1), metric, block_size)
        return KMeansResult(labels, best.centers, _cluster_sizes(labels, n_clusters),
                            best.inertia, best.n_iter)
    return best
