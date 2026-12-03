"""GPU-resident Butina assignments over a Metal-generated CSR graph."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import mlx.core as mx
import numpy as np

from ._packed import _popcounts, _as_words, _positive_int


@dataclass(frozen=True)
class ButinaDeviceResult:
    labels: mx.array
    centroids: mx.array
    cluster_count: mx.array

    def clusters(self) -> list[tuple[int, ...]]:
        """Return centroid-first clusters with members in ascending input order."""
        count = int(self.cluster_count.item())
        labels = np.asarray(self.labels)
        centroids = np.asarray(self.centroids)[:count]
        members = [[] for _ in range(count)]
        for row, label in enumerate(labels):
            if row != centroids[label]:
                members[label].append(row)
        return [(int(center), *rows) for center, rows in zip(centroids, members)]


@lru_cache(maxsize=1)
def _neighbor_kernel():
    return mx.fast.metal_kernel(
        name="butina_exact_adjacency",
        input_names=["a", "b", "a_counts", "b_counts", "minimum", "starts"],
        output_names=["neighbors"],
        source="""
size_t i = thread_position_in_grid.y;
size_t j = thread_position_in_grid.x;
if (i >= a_shape[0] || j >= b_shape[0]) return;
uint width = a_shape[1];
uint common = 0;
for (uint word = 0; word < width; ++word) {
    common += popcount(a[i * width + word] & b[j * width + word]);
}
uint union_count = a_counts[i] + b_counts[j] - common;
neighbors[i * b_shape[0] + j] = i + starts[0] != j + starts[1] && common >= minimum[union_count];
""",
    )


def _exact_neighbors(words, distance_cutoff, block_size):
    size, width = words.shape
    counts = _popcounts(words)
    # A union can contain at most width*32 bits. Evaluate every boundary
    # once using the same float64 subtraction and comparison as RDKit.
    union = np.arange(1, width * 32 + 1)
    minimum = np.zeros(width * 32 + 1, dtype=np.uint32)
    lower = np.floor((1 - distance_cutoff) * union)
    minimum[1:] = lower + (1 - lower / union > distance_cutoff)
    minimum[0] = 1
    minimum = mx.array(minimum)
    degrees = np.zeros(size, dtype=np.int32)
    blocks = []
    for row in range(0, size, block_size):
        row_end = min(row + block_size, size)
        rows, cols = [], []
        for col in range(0, size, block_size):
            col_end = min(col + block_size, size)
            row_count, col_count = row_end - row, col_end - col
            mask = _neighbor_kernel()(
                inputs=[words[row:row_end], words[col:col_end], counts[row:row_end],
                        counts[col:col_end], minimum, mx.array([row, col], mx.uint32)],
                grid=(col_count, row_count, 1), threadgroup=(16, 16, 1),
                output_shapes=[(row_count, col_count)],
                output_dtypes=[mx.bool_], stream=mx.gpu,
            )[0]
            tile_rows, tile_cols = np.nonzero(np.asarray(mask))
            if len(tile_rows):
                rows.append(tile_rows)
                cols.append(tile_cols + col)
        if rows:
            edge_rows = np.concatenate(rows) if len(rows) > 1 else rows[0]
            edge_cols = np.concatenate(cols, dtype=np.int32) if len(cols) > 1 else cols[0].astype(np.int32)
            degrees[row:row_end] = np.bincount(edge_rows, minlength=row_end - row)
            if len(rows) > 1:
                # Column blocks are visited in order. Group by row while
                # keeping each row's neighbors in ascending input order.
                edge_cols = edge_cols[np.argsort(edge_rows, kind="stable")]
            blocks.append(edge_cols)
    total = degrees.sum(dtype=np.int64)
    offset_dtype = np.int32 if total <= np.iinfo(np.int32).max else np.int64
    offsets = np.zeros(size + 1, dtype=offset_dtype)
    np.cumsum(degrees, dtype=offset_dtype, out=offsets[1:])
    return offsets, np.concatenate(blocks) if blocks else np.empty(0, np.int32)


@lru_cache(maxsize=1)
def _assign_kernel():
    return mx.fast.metal_kernel(
        name="butina_ordered_assign",
        input_names=["offsets", "indices", "reorder"],
        output_names=["labels", "centroids", "cluster_count", "degrees"],
        source="""
int lane = thread_position_in_threadgroup.x;
int n = offsets_shape[0] - 1;
const auto barrier = mem_flags::mem_device | mem_flags::mem_threadgroup;
threadgroup int best_degree[2];
threadgroup int best_row[2];
threadgroup int center;
threadgroup int winning_degree;
threadgroup int singleton_end;
device atomic_int* degree = reinterpret_cast<device atomic_int*>(degrees);
for (int row = lane; row < n; row += 64) {
    labels[row] = -1;
    centroids[row] = -1;
    atomic_store_explicit(&degree[row], int(offsets[row + 1] - offsets[row]), memory_order_relaxed);
}
threadgroup_barrier(barrier);
int cluster = 0;
while (cluster < n) {
    int highest = -1;
    int best = -1;
    for (int row = lane; row < n; row += 64) {
        if (labels[row] != -1) continue;
        int score = atomic_load_explicit(&degree[row], memory_order_relaxed);
        if (score >= highest) {
            highest = score;
            best = row;
        }
    }
    int simd_best_degree = simd_max(highest);
    int simd_best_row = simd_max(highest == simd_best_degree ? best : -1);
    if (lane % 32 == 0) {
        best_degree[lane / 32] = simd_best_degree;
        best_row[lane / 32] = simd_best_row;
    }
    threadgroup_barrier(barrier);
    if (lane == 0) {
        int winner = best_degree[0] > best_degree[1] ||
            (best_degree[0] == best_degree[1] && best_row[0] > best_row[1]) ? 0 : 1;
        winning_degree = best_degree[winner];
        center = best_row[winner];
        if (winning_degree > 0) {
            centroids[cluster] = center;
            labels[center] = cluster;
        }
    }
    threadgroup_barrier(barrier);
    if (center < 0) break;
    if (winning_degree == 0) {
        // No remaining row has a neighbor. Emit singleton IDs in reverse
        // input order without running a full reduction for every singleton.
        if (lane == 0) singleton_end = cluster;
        threadgroup_barrier(barrier);
        for (int end = n - 1; end >= 0; end -= 64) {
            int row = end - lane;
            int active = row >= 0 && labels[row] < 0;
            int prefix = simd_prefix_exclusive_sum(active);
            int count = simd_sum(active);
            if (lane % 32 == 0) best_degree[lane / 32] = count;
            threadgroup_barrier(barrier);
            if (active) {
                int id = singleton_end + prefix + (lane >= 32 ? best_degree[0] : 0);
                labels[row] = id;
                centroids[id] = row;
            }
            threadgroup_barrier(barrier);
            if (lane == 0) singleton_end += best_degree[0] + best_degree[1];
            threadgroup_barrier(barrier);
        }
        if (lane == 0) cluster_count[0] = singleton_end;
        return;
    }
    size_t start = offsets[center];
    size_t finish = offsets[center + 1];
    for (size_t edge = start + lane; edge < finish; edge += 64) {
        int row = indices[edge];
        if (labels[row] < 0) labels[row] = cluster;
    }
    threadgroup_barrier(barrier);
    if (reorder[0]) {
        // Treat the centroid as the final member in this strided walk.
        for (size_t member = start + lane; member <= finish; member += 64) {
            int row = member == finish ? center : int(indices[member]);
            if (labels[row] != cluster) continue;
            for (size_t edge = offsets[row]; edge < (size_t)offsets[row + 1]; ++edge) {
                int other = indices[edge];
                if (labels[other] < 0) {
                    atomic_fetch_sub_explicit(&degree[other], 1, memory_order_relaxed);
                }
            }
        }
    }
    ++cluster;
    threadgroup_barrier(barrier);
}
if (lane == 0) cluster_count[0] = cluster;
""",
    )


def butina_tanimoto_device(fingerprints, cutoff: float, *, reordering: bool = True,
                           block_size: int | None = None) -> ButinaDeviceResult:
    """Cluster packed fingerprints and return GPU labels and centroid indices."""
    cutoff = float(cutoff)
    if not np.isfinite(cutoff):
        raise ValueError("cutoff must be finite")
    if block_size is not None:
        _positive_int(block_size, "block_size")
    words = _as_words(fingerprints)
    size = words.shape[0]
    if not size:
        return ButinaDeviceResult(mx.zeros((0,), mx.int32), mx.zeros((0,), mx.int32), mx.array(0, mx.int32))
    distance_cutoff = 1 - cutoff
    if distance_cutoff >= 1:
        centroids = mx.full((size,), -1, mx.int32).at[0].add(size)
        return ButinaDeviceResult(mx.zeros((size,), mx.int32), centroids, mx.array(1, mx.int32))
    if distance_cutoff >= 0 and words.shape[1]:
        offsets, indices = _exact_neighbors(words, distance_cutoff, block_size or 2048)
        if indices.size:
            return _assign_neighbors(offsets, indices, reordering)
    singletons = mx.arange(size - 1, -1, -1, dtype=mx.int32)
    return ButinaDeviceResult(singletons, singletons, mx.array(size, mx.int32))


def _assign_neighbors(offsets, indices, reordering):
    size = len(offsets) - 1
    labels, centroids, count, _ = _assign_kernel()(
        inputs=[mx.array(offsets), mx.array(indices), mx.array([reordering], dtype=mx.bool_)],
        grid=(64, 1, 1), threadgroup=(64, 1, 1),
        output_shapes=[(size,), (size,), (1,), (size,)],
        output_dtypes=[mx.int32] * 4, stream=mx.gpu,
    )
    return ButinaDeviceResult(labels, centroids, count[0])
