"""Exact sparse-graph Butina assignment with dynamic Metal waves."""
from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

from .butina_device import ButinaDeviceResult


# Bound CSR scratch without synchronizing the host to read the edge count.
_EDGES_PER_ROW = 16


@lru_cache(maxsize=2)
def _unpack_neighbors(resume: bool = False):
    return mx.fast.metal_kernel(
        name="butina_dynamic_unpack_neighbors_resumed" if resume else "butina_dynamic_unpack_neighbors",
        input_names=["graph", "offsets", "prefix_labels", "active_words"] if resume else ["graph", "offsets"],
        output_names=["neighbors"],
        source="""
uint lane = thread_position_in_threadgroup.x;
uint row = threadgroup_position_in_grid.x;
uint stride = graph_shape[1];
if (offsets[graph_shape[0]] > EDGES_PER_ROW * graph_shape[0]) return;
SKIP_ROW
uint begin = offsets[row];
for (uint block = 0; block < stride; block += 32) {
    uint word = block + lane;
    uint bits = word < stride ? graph[(size_t)row * stride + word] : 0;
    MASK_REMOVED
    uint count = popcount(bits);
    uint position = begin + simd_prefix_exclusive_sum(count);
    while (bits) {
        neighbors[position++] = word * 32 + ctz(bits);
        bits &= bits - 1u;
    }
    begin += simd_sum(count);
}
""".replace("EDGES_PER_ROW", str(_EDGES_PER_ROW))
        .replace("SKIP_ROW", "if (prefix_labels[row] >= 0) return;" if resume else "")
        .replace("MASK_REMOVED", "if (word < stride) bits &= active_words[word];" if resume else ""),
    )


@lru_cache(maxsize=2)
def _dynamic_waves(resume: bool = False):
    return mx.fast.metal_kernel(
        name="butina_dynamic_assign_waves_resumed" if resume else "butina_dynamic_assign_waves",
        input_names=["offsets", "neighbors", "prefix_labels"] if resume else ["offsets", "neighbors"],
        output_names=["owners", "priorities", "remaining_count", "degrees", "neighbor_max", "chosen", "assigned"],
        source="""
const auto barrier = mem_flags::mem_device | mem_flags::mem_threadgroup;
uint lane = thread_position_in_threadgroup.x;
uint threads = threads_per_threadgroup.x;
uint n = offsets_shape[0] - 1;
threadgroup atomic_uint remaining;
if (lane == 0) atomic_store_explicit(&remaining, n, memory_order_relaxed);
INACTIVE_COUNT
for (uint row = lane; row < n; row += threads) {
    // The caller can sort and gather safely even if the waves bail out.
    owners[row] = row;
    priorities[row] = 0;
    degrees[row] = offsets[row + 1] - offsets[row];
    MARK_REMOVED
}
if (offsets[n] > neighbors_shape[0]) {
    if (lane == 0) remaining_count[0] = n;
    return;
}
START_RESIDUAL_COUNT
threadgroup_barrier(barrier);
for (int wave = 0; wave < 48; ++wave) {
    // Degree fits in 16 bits with room for the active-row marker. A larger
    // original row wins ties, so each active vertex has a unique priority.
    for (uint row = lane; row < n; row += threads) {
        int degree = degrees[row];
        uint highest = 0;
        if (degree >= 0) {
            highest = (uint(degree + 1) << 16) | row;
            for (int j = offsets[row]; j < offsets[row + 1]; ++j) {
                uint other = neighbors[j];
                int other_degree = degrees[other];
                if (other_degree >= 0) {
                    highest = max(highest, (uint(other_degree + 1) << 16) | other);
                }
            }
        }
        neighbor_max[row] = highest;
    }
    threadgroup_barrier(barrier);
    // Only an active distance-two maximum can claim its closed neighborhood.
    for (uint row = lane; row < n; row += threads) {
        int degree = degrees[row];
        uint key = (uint(degree + 1) << 16) | row;
        uint center = 0;
        if (degree >= 0 && key == neighbor_max[row]) {
            center = key;
            for (int j = offsets[row]; j < offsets[row + 1]; ++j) {
                if (neighbor_max[neighbors[j]] > key) {
                    center = 0;
                    break;
                }
            }
        }
        chosen[row] = center;
        if (center != 0) priorities[row] = center;
    }
    threadgroup_barrier(barrier);
    uint removed = 0;
    for (uint row = lane; row < n; row += threads) {
        uint center = 0;
        if (degrees[row] >= 0) {
            center = chosen[row];
            for (int j = offsets[row]; center == 0 && j < offsets[row + 1]; ++j) {
                center = chosen[neighbors[j]];
            }
            if (center != 0) {
                owners[row] = center & 0xffffu;
                ++removed;
            }
        }
        assigned[row] = center != 0;
    }
    uint removed_simd = simd_sum(removed);
    if (thread_index_in_simdgroup == 0 && removed_simd != 0) {
        atomic_fetch_sub_explicit(&remaining, removed_simd, memory_order_relaxed);
    }
    threadgroup_barrier(barrier);
    if (atomic_load_explicit(&remaining, memory_order_relaxed) == 0) break;
    for (uint row = lane; row < n; row += threads) {
        int degree = degrees[row];
        if (degree < 0) continue;
        if (assigned[row]) {
            degrees[row] = -1;
        } else {
            for (int j = offsets[row]; j < offsets[row + 1]; ++j) {
                degree -= assigned[neighbors[j]];
            }
            degrees[row] = degree;
        }
    }
    threadgroup_barrier(barrier);
}
if (lane == 0) remaining_count[0] = atomic_load_explicit(&remaining, memory_order_relaxed);
""".replace("INACTIVE_COUNT", "uint inactive = 0;" if resume else "")
        .replace("MARK_REMOVED", "if (prefix_labels[row] >= 0) { degrees[row] = -1; ++inactive; }" if resume else "")
        .replace("START_RESIDUAL_COUNT", """
threadgroup_barrier(mem_flags::mem_threadgroup);
uint group_inactive = simd_sum(inactive);
if (thread_index_in_simdgroup == 0 && group_inactive != 0) {
    atomic_fetch_sub_explicit(&remaining, group_inactive, memory_order_relaxed);
}
""" if resume else ""),
    )


def _assign_dynamic_waves(
    graph: mx.array, degrees: mx.array, *, prefix: tuple[mx.array, mx.array] | None = None,
) -> tuple[ButinaDeviceResult, mx.array]:
    """Try parallel waves and report unfinished rows for device-side fallback.

    Each wave's centers outrank every active row within two edges. Any
    sequential center chosen ahead of a wave center has a larger key and
    therefore cannot touch its members. The wave can remove disjoint clusters
    together with the same membership and key as the sequential algorithm.
    Sorting the recorded keys restores its strictly decreasing centroid order.
    """
    n = graph.shape[0]
    resume = prefix is not None
    with mx.stream(mx.gpu):
        if prefix is not None:
            prefix_labels, _ = prefix
            degrees = mx.where(prefix_labels < 0, degrees, 0)
        offsets = mx.concatenate([mx.zeros((1,), dtype=mx.int32), mx.cumsum(degrees)])
        graph_inputs = [graph, offsets]
        if prefix is not None:
            graph_inputs.extend(prefix)
        neighbors = _unpack_neighbors(resume)(
            inputs=graph_inputs, grid=(32 * n, 1, 1), threadgroup=(32, 1, 1),
            output_shapes=[(_EDGES_PER_ROW * n,)], output_dtypes=[mx.int32], stream=mx.gpu,
        )[0]
        threads = 1024
        wave_inputs = [offsets, neighbors]
        if prefix is not None:
            wave_inputs.append(prefix[0])
        owners, priorities, remaining, *_ = _dynamic_waves(resume)(
            inputs=wave_inputs, grid=(threads, 1, 1), threadgroup=(threads, 1, 1),
            output_shapes=[(n,), (n,), (1,), (n,), (n,), (n,), (n,)],
            output_dtypes=[mx.int32, mx.uint32, mx.uint32, mx.int32, mx.uint32, mx.uint32, mx.int32],
            stream=mx.gpu,
        )
        order = mx.argsort(mx.bitwise_invert(priorities)).astype(mx.int32)
        rows = mx.arange(n, dtype=mx.int32)
        ranks = mx.zeros_like(rows).at[order].add(rows)
        count = mx.sum((priorities != 0).astype(mx.int32))
        return ButinaDeviceResult(ranks[owners], mx.where(rows < count, order, -1), count), remaining
