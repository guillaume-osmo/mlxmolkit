"""Fingerprint diversity selection with Metal similarity and bounded workspace."""
from __future__ import annotations

import mlx.core as mx
import numpy as np

from ._packed import _popcounts, _as_words, _intersections, _positive_int


def _picker_data(words, block_size, max_picks):
    size = words.shape[0]
    if 0 < size <= min(block_size, 2048) and max_picks >= max(16, size // 64):
        # Read one bounded tile instead of synchronizing Metal on every pick.
        common = np.asarray(_intersections(words, words))
        return common.diagonal().astype(np.int64), common
    return np.asarray(_popcounts(words), dtype=np.int64), None


def _update_distances(words, counts, nearest, index, block_size, full_common, *, start=0):
    if full_common is not None:
        block_size = words.shape[0]
    for row in range(start, words.shape[0], block_size):
        rows = slice(row, row + block_size)
        if full_common is None:
            common = np.asarray(_intersections(words[rows], words[index:index + 1]))[:, 0]
        else:
            common = full_common[index, rows]
        union = counts[rows] + counts[index] - common
        scores = np.divide(common, union, out=np.zeros(common.shape), where=union != 0)
        np.subtract(1, scores, out=scores)
        np.minimum(nearest[rows], scores, out=nearest[rows])
    nearest[index] = -np.inf


def _leader_picks(words, threshold, size, block_size, counts, full_common):
    nearest = np.full(words.shape[0], np.inf, dtype=np.float64)
    picks = []
    for idx in range(words.shape[0]):
        if nearest[idx] > threshold:
            picks.append(idx)
            if len(picks) == size:
                break
            _update_distances(words, counts, nearest, idx, block_size, full_common, start=idx + 1)
    return np.array(picks, dtype=np.int64)


def fused_leader(fingerprints, threshold: float, *, pick_size: int | None = None,
                 block_size: int = 8192) -> np.ndarray:
    """Select the first remaining row more than threshold Tanimoto distance away."""
    _positive_int(block_size, "block_size")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be a Tanimoto distance in [0, 1]")
    words = _as_words(fingerprints)
    size = words.shape[0] if pick_size is None else pick_size
    if pick_size is not None:
        _positive_int(pick_size, "pick_size")
    if words.shape[0] and (size == 1 or threshold == 1):
        return np.array([0], dtype=np.int64)
    counts, full_common = _picker_data(words, block_size, size)
    return _leader_picks(words, threshold, size, block_size, counts, full_common)


def fused_maxmin(fingerprints, pick_size: int, *, random_state: int | None = None,
                 first_pick: int | None = None, block_size: int = 8192) -> np.ndarray:
    """Repeatedly select the row farthest from its nearest previously picked row."""
    _positive_int(pick_size, "pick_size")
    _positive_int(block_size, "block_size")
    words = _as_words(fingerprints)
    count = words.shape[0]
    if pick_size > count:
        raise ValueError("pick_size cannot exceed the number of fingerprints")
    if first_pick is not None and (
        isinstance(first_pick, bool) or not isinstance(first_pick, (int, np.integer))
        or not 0 <= first_pick < count
    ):
        raise ValueError("first_pick is outside the fingerprint library")
    idx = int(np.random.default_rng(random_state).integers(count)) if first_pick is None else first_pick
    if pick_size == 1:
        return np.array([idx], dtype=np.int64)
    counts, full_common = _picker_data(words, block_size, pick_size)
    nearest = np.full(count, np.inf, dtype=np.float64)
    picks = np.empty(pick_size, dtype=np.int64)
    picks[0] = idx
    for pick in range(1, pick_size):
        _update_distances(words, counts, nearest, idx, block_size, full_common)
        idx = int(np.argmax(nearest))
        picks[pick] = idx
    return picks


def fused_dise(fingerprints, cutoff: float, *, assignment: str = "nearest",
               block_size: int = 8192) -> list[tuple[int, ...]]:
    """Directed sphere exclusion on packed fingerprints, with RDKit distance semantics."""
    if assignment not in ("nearest", "first"):
        raise ValueError("assignment must be 'nearest' or 'first'")
    _positive_int(block_size, "block_size")
    if not 0 <= cutoff <= 1:
        raise ValueError("threshold must be a Tanimoto distance in [0, 1]")
    words = _as_words(fingerprints)
    counts, full_common = _picker_data(words, block_size, words.shape[0])
    centers = _leader_picks(words, cutoff, words.shape[0], block_size, counts, full_common)
    labels = np.full(words.shape[0], -1, dtype=np.int64)
    best = np.full(words.shape[0], np.inf)
    for label, center in enumerate(centers):
        distances = np.full(words.shape[0], np.inf)
        _update_distances(words, counts, distances, center, block_size, full_common)
        use = (distances < best) if assignment == "nearest" else ((labels < 0) & (distances <= cutoff))
        labels[use] = label
        best[use] = distances[use]
    # A centroid owns itself even when its fingerprint is the empty set.
    labels[centers] = np.arange(len(centers))
    groups = [[] for _ in centers]
    for row, label in enumerate(labels):
        if row != centers[label]:
            groups[label].append(row)
    clusters = [(int(center), *members) for center, members in zip(centers, groups)]
    return sorted(clusters, key=len, reverse=True)
