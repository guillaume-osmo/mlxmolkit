"""Memory-bounded similarity and exact search over packed fingerprints."""
from __future__ import annotations

import mlx.core as mx
import numpy as np

from ._packed import _popcounts, _as_words, _intersections, _positive_int
from .tanimoto_metal_u32 import tanimoto_matrix_metal_u32


def iter_fingerprint_similarity_blocks(
    a, b=None, *, metric: str = "tanimoto", block_size: int = 1024,
):
    """Yield (query_slice, reference_slice, MLX score block) in row-major order.

    Accepts packed uint8 bytes or uint32/int32 words. Each score block contains
    at most block_size squared elements. Consume blocks as you iterate to keep
    intermediate memory bounded. Supports Tanimoto and packed-bit cosine.
    """
    _positive_int(block_size, "block_size")
    if metric not in ("tanimoto", "cosine"):
        raise ValueError("metric must be 'tanimoto' or 'cosine'")
    a = _as_words(a)
    b = a if b is None else _as_words(b)
    if a.shape[1] != b.shape[1]:
        raise ValueError("fingerprint widths must match")
    if metric == "cosine":
        a_norms = mx.sqrt(_popcounts(a).astype(mx.float32))
        b_norms = a_norms if b is a else mx.sqrt(_popcounts(b).astype(mx.float32))
    for row in range(0, a.shape[0], block_size):
        rows = slice(row, min(row + block_size, a.shape[0]))
        for col in range(0, b.shape[0], block_size):
            cols = slice(col, min(col + block_size, b.shape[0]))
            if metric == "tanimoto":
                if a.shape[1]:
                    scores = tanimoto_matrix_metal_u32(a[rows], b[cols])
                else:
                    scores = mx.zeros((rows.stop - rows.start, cols.stop - cols.start))
            else:
                denominator = a_norms[rows, None] * b_norms[None, cols]
                counts = _intersections(a[rows], b[cols]).astype(mx.float32)
                scores = mx.minimum(counts / mx.maximum(denominator, 1), 1)
            yield rows, cols, scores


def _stable_top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Select k columns per row with earlier columns winning exact ties."""
    width = scores.shape[1]
    if k * 8 >= width or width <= 128:
        return np.argsort(-scores, axis=1, kind="stable")[:, :k]

    # Partition finds each row's boundary score without sorting the whole
    # tile. Pick only enough boundary ties to fill k before sorting the result.
    pivot = width - k
    boundary = np.partition(scores, pivot, axis=1)[:, pivot, None]
    above = scores > boundary
    tied = scores == boundary
    remaining = k - np.count_nonzero(above, axis=1, keepdims=True)
    selected = above | (tied & (np.cumsum(tied, axis=1, dtype=np.int32) <= remaining))
    order = np.nonzero(selected)[1].reshape(scores.shape[0], k)
    top_scores = np.take_along_axis(scores, order, axis=1)
    top_order = np.argsort(-top_scores, axis=1, kind="stable")
    return np.take_along_axis(order, top_order, axis=1)


class FingerprintSearchIndex:
    """Exact, blockwise top-k using Metal popcounts and float64 NumPy ranking."""

    def __init__(self, fingerprints, metric: str = "tanimoto", *, block_size: int = 1024):
        if metric not in ("tanimoto", "cosine"):
            raise ValueError("metric must be 'tanimoto' or 'cosine'")
        _positive_int(block_size, "block_size")
        self._bits = _as_words(fingerprints)
        self._counts = np.asarray(_popcounts(self._bits), dtype=np.float64)
        self._metric = metric
        self._block_size = block_size

    def __len__(self) -> int:
        return self._bits.shape[0]

    @property
    def metric(self) -> str:
        return self._metric

    def search(self, queries, k: int, threshold: float = 0.0, *, prune: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Return (scores, indices) sorted by descending score then ascending index.

        Set queries to None to search against the library while excluding each
        row's own index. Missing hits use NaN and -1. Both arrays have shape
        (number of queries, k).
        """
        _positive_int(k, "k")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        self_search = queries is None
        queries = self._bits if self_search else _as_words(queries)
        if queries.shape[1] != self._bits.shape[1]:
            raise ValueError("fingerprint widths must match")
        scores = np.full((queries.shape[0], k), np.nan)
        indices = np.full((queries.shape[0], k), -1, dtype=np.int64)
        if not len(self) or not queries.shape[0]:
            return scores, indices

        block = self._block_size
        first_tile = None
        if self_search:
            counts = self._counts
        else:
            query_popcounts = _popcounts(queries)
            if threshold == 0:
                # At zero threshold the first tile cannot be pruned. Submit
                # its intersections with the query popcounts in one batch.
                first_tile = _intersections(queries[:block], self._bits[:block])
                mx.eval(query_popcounts, first_tile)
            counts = np.asarray(query_popcounts, dtype=np.float64)
        for row in range(0, queries.shape[0], block):
            end = min(row + block, queries.shape[0])
            query_bits = queries[row:end]
            query_counts = counts[row:end, None]
            best_scores = np.empty((end - row, 0), dtype=np.float64)
            best_indices = np.empty((end - row, 0), dtype=np.int64)
            for col in range(0, len(self), block):
                col_end = min(col + block, len(self))
                library_counts = self._counts[None, col:col_end]
                if prune and (threshold > 0 or best_scores.shape[1] == k):
                    best_count = np.clip(query_counts[:, 0], library_counts.min(), library_counts.max())
                    upper_denominator = np.maximum(query_counts[:, 0], best_count)
                    upper = np.divide(np.minimum(query_counts[:, 0], best_count),
                                      upper_denominator, out=np.zeros(end - row),
                                      where=upper_denominator != 0)
                    if self.metric == "cosine":
                        upper = np.sqrt(upper)
                    cutoff = np.full(end - row, threshold)
                    if best_scores.shape[1] == k:
                        cutoff = np.maximum(cutoff, best_scores[:, -1])
                    # A tile whose best possible score is strictly below every
                    # query cutoff cannot supply a hit or change tied ranks.
                    if np.all(upper < np.nextafter(cutoff, -np.inf)):
                        continue
                if row == col == 0 and first_tile is not None:
                    common = np.asarray(first_tile)
                else:
                    common = np.asarray(_intersections(query_bits, self._bits[col:col_end]))
                if self.metric == "tanimoto":
                    denominator = query_counts + library_counts
                    denominator -= common
                else:
                    denominator = np.sqrt(query_counts * library_counts)
                tile_scores = np.zeros(common.shape)
                np.divide(common, denominator, out=tile_scores, where=denominator != 0)
                tile_scores[tile_scores < threshold] = -np.inf
                if self_search:
                    diagonal = np.arange(max(row, col), min(end, col_end))
                    tile_scores[diagonal - row, diagonal - col] = -np.inf
                # Library blocks are visited in index order, so a stable sort
                # preserves ascending original row indices for tied scores.
                order = _stable_top_k(tile_scores, min(k, col_end - col))
                new_scores = np.take_along_axis(tile_scores, order, axis=1)
                new_indices = order + col
                if not best_scores.shape[1]:
                    best_scores, best_indices = new_scores, new_indices
                    continue
                choices = np.concatenate((best_scores, new_scores), axis=1)
                positions = np.concatenate((best_indices, new_indices), axis=1)
                merge = np.argsort(-choices, axis=1, kind="stable")[:, :k]
                best_scores = np.take_along_axis(choices, merge, axis=1)
                best_indices = np.take_along_axis(positions, merge, axis=1)

            width = best_scores.shape[1]
            valid = np.isfinite(best_scores)
            scores[row:end, :width] = np.where(valid, best_scores, np.nan)
            indices[row:end, :width] = np.where(valid, best_indices, -1)
        return scores, indices
