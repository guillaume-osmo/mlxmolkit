"""Sequential BitBIRCH for packed molecular fingerprints."""
from __future__ import annotations

from dataclasses import dataclass, field

import mlx.core as mx
import numpy as np

from ._packed import _as_words, _positive_int


@dataclass
class _Entry:
    sums: np.ndarray
    size: int
    children: list[_Entry] | None = None
    members: list[int] = field(default_factory=list)
    center: np.ndarray = field(init=False)
    ones: int = field(init=False)
    squares: int = field(init=False)

    def __post_init__(self) -> None:
        self.ones = int(self.sums.sum())
        self.squares = int(self.sums @ self.sums)
        self._update_center()

    def _update_center(self) -> None:
        self.center = np.packbits(self.sums >= (self.size + 1) // 2,
                                  bitorder="little").view(np.uint32)

    def add(self, bits: np.ndarray, ones: int, squares: int) -> None:
        self.sums[bits] += 1
        self.size += 1
        self.ones, self.squares = ones, squares
        self._update_center()


def _similarities(query: np.ndarray, centers: np.ndarray) -> np.ndarray:
    common = np.bitwise_count(centers & query).sum(axis=1)
    union = np.bitwise_count(centers | query).sum(axis=1)
    return np.divide(common, union, out=np.zeros(common.shape), where=union != 0)


def _summary(entries: list[_Entry]) -> _Entry:
    sums = np.sum([entry.sums for entry in entries], axis=0, dtype=np.int64)
    return _Entry(sums, sum(entry.size for entry in entries), children=entries)


def _split(entries: list[_Entry]) -> list[_Entry]:
    centers = np.array([entry.center for entry in entries])
    left_seed, right_seed, min_sim = 0, 1, np.inf
    for i, center in enumerate(centers[:-1]):
        similarities = _similarities(center, centers[i + 1:])
        j = int(np.argmin(similarities))
        if similarities[j] < min_sim:
            left_seed, right_seed, min_sim = i, i + 1 + j, similarities[j]
            if min_sim == 0:
                break
    left = _similarities(centers[left_seed], centers) >= _similarities(centers[right_seed], centers)
    left[right_seed] = False
    return [_summary([entry for entry, side in zip(entries, left) if side]),
            _summary([entry for entry, side in zip(entries, left) if not side])]


def _insert(entries: list[_Entry], word: np.ndarray, bits: np.ndarray, idx: int,
            threshold: float, branching: int) -> list[_Entry]:
    nearest = 0
    if len(entries) > 1:
        centers = np.array([entry.center for entry in entries])
        nearest = int(np.argmax(_similarities(word, centers)))
    entry = entries[nearest]
    size = entry.size + 1
    ones = entry.ones + bits.size
    squares = entry.squares + 2 * int(entry.sums[bits].sum()) + bits.size
    if entry.children is not None:
        children = _insert(entry.children, word, bits, idx, threshold, branching)
        if children is entry.children:
            entry.add(bits, ones, squares)
        else:
            entries[nearest:nearest + 1] = children
    else:
        # iSIM Jaccard aggregates on/on pairs and on/off pairs. The cached
        # first and second moments change only at the new row's on bits.
        common = (squares - ones) // 2
        denominator = common + size * ones - squares
        if common >= threshold * denominator:
            entry.add(bits, ones, squares)
            entry.members.append(idx)
        else:
            sums = np.zeros(entry.sums.size, dtype=np.int64)
            sums[bits] = 1
            entries.append(_Entry(sums, 1, members=[idx]))
    return _split(entries) if len(entries) > branching else entries


def _leaves(entries: list[_Entry]):
    for entry in entries:
        if entry.children is None:
            yield entry
        else:
            yield from _leaves(entry.children)


def bitbirch(fingerprints, threshold: float, *, branching_factor: int = 64,
             return_centroids: bool = False):
    """Cluster packed bits using a CPU BitBIRCH tree and return MLX arrays.

    Rows are inserted sequentially. Labels are assigned by earliest member.
    Optional uint32 centroids use majority bits, rounding ties up.
    """
    _positive_int(branching_factor, "branching_factor")
    if branching_factor < 3:
        raise ValueError("branching_factor must be at least 3")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1]")
    words = np.ascontiguousarray(_as_words(fingerprints), dtype=np.uint32)
    n_rows, width = words.shape
    labels = np.empty(n_rows, dtype=np.int32)
    tree = []
    for idx, word in enumerate(words):
        row = np.unpackbits(word.view(np.uint8), bitorder="little")
        if tree:
            updated = _insert(tree, word, np.flatnonzero(row), idx, threshold, branching_factor)
            if updated is not tree:
                tree = [_summary(updated)]
        else:
            tree.append(_Entry(row.astype(np.int64), 1, members=[idx]))
    clusters = sorted(_leaves(tree), key=lambda entry: entry.members[0])
    for label, entry in enumerate(clusters):
        labels[entry.members] = label
    if return_centroids:
        centroids = np.empty((len(clusters), width), dtype=np.uint32)
        for label, entry in enumerate(clusters):
            centroids[label] = entry.center
        return mx.array(labels), mx.array(centroids)
    return mx.array(labels)
