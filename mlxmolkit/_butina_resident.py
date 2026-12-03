"""Experimental Butina clustering with a GPU-resident packed neighbor graph."""
from __future__ import annotations

from functools import lru_cache

import mlx.core as mx
import numpy as np

from ._packed import _as_words, _popcounts, _positive_int
from .butina_device import ButinaDeviceResult


@lru_cache(maxsize=3)
def _graph_kernel(fixed_width: int):
    chunk_width = 32 if fixed_width == 32 else 64
    word_width = f"{fixed_width}u" if fixed_width else "words_shape[1]"
    return mx.fast.metal_kernel(
        name=f"butina_resident_pack_graph_{fixed_width}",
        input_names=["words", "counts", "minimum"],
        output_names=["graph"],
        source=f"""
constexpr uint y_lanes = 8;
constexpr uint batch = 32 / y_lanes;
constexpr uint chunk_width = {chunk_width};
uint x = thread_position_in_threadgroup.x;
uint y = thread_position_in_threadgroup.y;
uint lane = y * 32u + x;
// Map each threadgroup to one upper-triangular 32x32 tile.
// Correct the floating estimate against integer triangular numbers.
uint tile = threadgroup_position_in_grid.x;
uint col_word = uint(0.5f * (sqrt(8.0f * float(tile) + 1.0f) - 1.0f));
uint start = col_word * (col_word + 1u) / 2u;
if (start > tile) {{
    start -= col_word;
    --col_word;
}} else if (start + col_word + 1u <= tile) {{
    ++col_word;
    start += col_word;
}}
uint row_word = tile - start;
uint row_start = row_word * 32u;
uint col_start = col_word * 32u;
uint n = words_shape[0];
uint stride = (n + 31u) / 32u;
uint width = {word_width};
uint col = col_start + x;
uint b = col < n ? counts[col] : 0;
uint a[batch];
uint common[batch];
bool possible[batch];
#pragma unroll
for (uint sub = 0; sub < batch; ++sub) {{
    uint row = row_start + y + sub * y_lanes;
    a[sub] = row < n ? counts[row] : 0;
    common[sub] = 0;
    possible[sub] = row < n && col < n && row != col
                   && min(a[sub], b) >= minimum[max(a[sub], b)];
}}
threadgroup uint left_tile[32][chunk_width];
threadgroup uint right_tile[chunk_width][32];
threadgroup uint rows[32];
for (uint chunk_offset = 0; chunk_offset < width; chunk_offset += chunk_width) {{
    uint length = min(width - chunk_offset, chunk_width);
    for (uint index = lane; index < 32u * length; index += 32u * y_lanes) {{
        uint mol = index / length;
        uint word = index % length;
        uint a_row = row_start + mol;
        uint b_row = col_start + mol;
        left_tile[mol][word] = a_row < n ? words[(size_t)a_row * width + chunk_offset + word] : 0;
        right_tile[word][mol] = b_row < n ? words[(size_t)b_row * width + chunk_offset + word] : 0;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint sub = 0; sub < batch; ++sub) {{
        if (possible[sub]) {{
            for (uint k = 0; k < length; ++k) {{
                common[sub] += popcount(left_tile[y + sub * y_lanes][k] & right_tile[k][x]);
            }}
        }}
    }}
    if (width > chunk_width) threadgroup_barrier(mem_flags::mem_threadgroup);
}}
#pragma unroll
for (uint sub = 0; sub < batch; ++sub) {{
    uint i = y + sub * y_lanes;
    uint row = row_start + i;
    bool hit = possible[sub] && common[sub] >= minimum[a[sub] + b - common[sub]];
    uint bits = simd_sum(hit ? 1u << x : 0u);
    if (x == 0) {{
        rows[i] = bits;
        if (row < n) graph[(size_t)row * stride + col_word] = bits;
    }}
}}
if (row_word != col_word) {{
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (y == 0) {{
        // This threadgroup owns both graph blocks, including the
        // complete mirrored word written by each lane.
        uint mirrored = 0;
        #pragma unroll
        for (uint i = 0; i < 32; ++i) mirrored |= ((rows[i] >> x) & 1u) << i;
        if (col < n) graph[(size_t)col * stride + row_word] = mirrored;
    }}
}}
""",
    )


@lru_cache(maxsize=1)
def _degree_kernel():
    return mx.fast.metal_kernel(
        name="butina_resident_graph_degrees",
        input_names=["graph"],
        output_names=["degrees"],
        source="""
uint lane = thread_position_in_threadgroup.x;
uint row = threadgroup_position_in_grid.x;
uint stride = graph_shape[1];
uint degree = 0;
for (uint w = lane; w < stride; w += 32) {
    degree += popcount(graph[(size_t)row * stride + w]);
}
degree = simd_sum(degree);
if (lane == 0) degrees[row] = degree;
""",
    )


@lru_cache(maxsize=3)
def _assign_kernel(threads: int):
    return mx.fast.metal_kernel(
        name=f"butina_resident_assign_{threads}",
        input_names=["graph", "initial_degrees", "reorder"],
        output_names=["labels", "centroids", "cluster_count", "degrees", "members", "active_words"],
        source="""
constexpr int threads = 256;
constexpr int simdgroups = threads / 32;
int lane = thread_position_in_threadgroup.x;
int n = graph_shape[0];
int stride = graph_shape[1];
const auto barrier = mem_flags::mem_device | mem_flags::mem_threadgroup;
threadgroup ulong best[simdgroups];
threadgroup int center;
threadgroup int winning_degree;
threadgroup atomic_int member_count;
threadgroup int singleton_end;
for (int i = lane; i < n; i += threads) {
    labels[i] = -1;
    centroids[i] = -1;
    degrees[i] = initial_degrees[i];
}
for (int w = lane; w < stride; w += threads) {
    active_words[w] = ~0u >> max(32 * (w + 1) - n, 0);
}
threadgroup_barrier(barrier);
int cluster = 0;
ulong key = 0;
bool dirty = true;
while (cluster < n) {
    // Scores only decrease. Keep this lane's best candidate until it
    // is removed or its degree changes.
    if (dirty) {
        key = 0;
        for (int w = lane; w < stride; w += threads) {
            uint bits = active_words[w];
            while (bits) {
                int i = 32 * w + int(ctz(bits));
                bits &= bits - 1u;
                ulong candidate = ((ulong)(degrees[i] + 1) << 32) | uint(i);
                key = max(candidate, key);
            }
        }
    }
    // Keep the degree and input-order tie break in a single ordering key.
    uint high = simd_max(uint(key >> 32));
    uint low = simd_max(high == uint(key >> 32) ? uint(key) : 0u);
    if ((lane & 31) == 0) best[lane / 32] = ((ulong)high << 32) | low;
    threadgroup_barrier(barrier);
    if (lane == 0) {
        ulong winner = 0;
        for (int i = 0; i < simdgroups; ++i) winner = max(winner, best[i]);
        winning_degree = int(winner >> 32) - 1;
        center = int(uint(winner));
        if (winning_degree > 0) {
            centroids[cluster] = center;
            labels[center] = cluster;
            if (reorder[0]) {
                atomic_store_explicit(&member_count, 1, memory_order_relaxed);
                members[0] = center;
            }
        }
    }
    threadgroup_barrier(barrier);
    if (winning_degree < 0) break;
    if (winning_degree == 0) {
        if (lane == 0) singleton_end = cluster;
        threadgroup_barrier(barrier);
        for (int end = n - 1; end >= 0; end -= threads) {
            int row = end - lane;
            int active = row >= 0 && labels[row] < 0;
            int prefix = simd_prefix_exclusive_sum(active);
            int count = simd_sum(active);
            if ((lane & 31) == 0) best[lane / 32] = count;
            threadgroup_barrier(barrier);
            if (active) {
                int id = singleton_end + prefix;
                for (int j = 0; j < lane / 32; ++j) id += int(best[j]);
                labels[row] = id;
                centroids[id] = row;
            }
            threadgroup_barrier(barrier);
            if (lane == 0) {
                for (int j = 0; j < simdgroups; ++j) singleton_end += int(best[j]);
            }
            threadgroup_barrier(barrier);
        }
        if (lane == 0) cluster_count[0] = singleton_end;
        return;
    }
    int lane_best = int(uint(key));
    dirty = center == lane_best;
    for (int i = lane; i < stride; i += threads) {
        uint active = active_words[i];
        uint bits = graph[(size_t)center * stride + i] & active;
        if (i == center / 32) active &= ~(1u << (center % 32));
        active_words[i] = active & ~bits;
        while (bits) {
            int row = 32 * i + int(ctz(bits));
            bits &= bits - 1u;
            labels[row] = cluster;
            dirty = dirty || row == lane_best;
            if (reorder[0]) {
                int slot = atomic_fetch_add_explicit(&member_count, 1, memory_order_relaxed);
                members[slot] = row;
            }
        }
    }
    threadgroup_barrier(barrier);
    if (reorder[0]) {
        int count = atomic_load_explicit(&member_count, memory_order_relaxed);
        // Every lane exclusively owns the degrees in its target words.
        for (int w = lane; w < stride; w += threads) {
            uint active = active_words[w];
            for (int m = 0; m < count; ++m) {
                uint bits = graph[(size_t)members[m] * stride + w] & active;
                while (bits) {
                    int row = 32 * w + int(ctz(bits));
                    bits &= bits - 1u;
                    --degrees[row];
                    dirty = dirty || row == lane_best;
                }
            }
        }
    }
    ++cluster;
    threadgroup_barrier(barrier);
}
if (lane == 0) cluster_count[0] = cluster;
""".replace("constexpr int threads = 256;", f"constexpr int threads = {threads};"),
    )


@lru_cache(maxsize=1)
def _static_wave_kernel():
    return mx.fast.metal_kernel(
        name="butina_resident_static_wave",
        input_names=["graph", "degrees", "state"],
        output_names=["updated"],
        source="""
uint lane = thread_position_in_threadgroup.x;
uint row = threadgroup_position_in_grid.x;
if (state[row] >= 0) {
    if (lane == 0) updated[row] = state[row];
    return;
}
uint stride = graph_shape[1];
// A row only depends on neighbors that precede it in RDKit order.
int degree = degrees[row];
bool reject = false;
bool wait = false;
for (uint word = lane; word < stride && !reject; word += 32) {
    uint bits = graph[(size_t)row * stride + word];
    while (bits) {
        uint adjacent = 32u * word + ctz(bits);
        bits &= bits - 1u;
        int adj_degree = degrees[adjacent];
        if (adj_degree > degree || (adj_degree == degree && adjacent > row)) {
            reject |= state[adjacent] == 1;
            wait |= state[adjacent] == -1;
        }
    }
}
reject = simd_any(reject);
wait = simd_any(wait);
if (lane == 0) updated[row] = reject ? 0 : (wait ? -1 : 1);
""",
    )


@lru_cache(maxsize=1)
def _static_owner_kernel():
    return mx.fast.metal_kernel(
        name="butina_resident_static_owners",
        input_names=["graph", "degrees", "state"],
        output_names=["owners"],
        source="""
uint lane = thread_position_in_threadgroup.x;
uint row = threadgroup_position_in_grid.x;
if (state[row] == 1) {
    if (lane == 0) owners[row] = row;
    return;
}
// Wave completion order can differ from centroid priority order.
uint stride = graph_shape[1];
ulong best = 0;
for (uint word = lane; word < stride; word += 32) {
    uint bits = graph[(size_t)row * stride + word];
    while (bits) {
        uint adjacent = 32u * word + ctz(bits);
        bits &= bits - 1u;
        if (state[adjacent] == 1) {
            best = max(best, (ulong(degrees[adjacent] + 1) << 32) | adjacent);
        }
    }
}
uint max_degree = simd_max(uint(best >> 32));
uint chosen = simd_max((best >> 32) == max_degree ? uint(best) : 0);
if (lane == 0) owners[row] = chosen;
""",
    )


def _assign_static_waves(graph: mx.array, degrees: mx.array) -> ButinaDeviceResult | None:
    n = graph.shape[0]
    launch = dict(
        grid=(32 * n, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(n,)], output_dtypes=[mx.int32], stream=mx.gpu,
    )
    wave = _static_wave_kernel()
    # State is unresolved (-1), excluded (0) or selected as a centroid (1).
    state = mx.full((n,), -1, dtype=mx.int32)
    # Keep launch overhead bounded when a long priority chain resolves only
    # one vertex per sweep. The caller can reuse the same graph to finish.
    for _ in range(6):
        for _ in range(4):
            state = wave(inputs=[graph, degrees, state], **launch)[0]
        if not mx.any(state < 0).item():
            break
    else:
        return None

    owner = _static_owner_kernel()(inputs=[graph, degrees, state], **launch)[0]
    selected = state == 1
    keys = ((degrees.astype(mx.int64) + 1) << 32) | mx.arange(n, dtype=mx.int64)
    order = mx.argsort(-mx.where(selected, keys, 0)).astype(mx.int32)
    rank = mx.argsort(order).astype(mx.int32)
    count = mx.sum(selected.astype(mx.int32))
    centroids = mx.where(mx.arange(n, dtype=mx.int32) < count, order, -1)
    return ButinaDeviceResult(rank[owner], centroids, count)


def butina_tanimoto_resident(
    fingerprints, cutoff: float, *, reordering: bool = True, max_graph_bytes: int = 128 << 20,
) -> ButinaDeviceResult:
    """Cluster in Metal memory and return GPU labels, centroid IDs, and count.

    The packed adjacency graph needs 4*N*ceil(N/32) bytes. The explicit
    byte limit is checked before dispatch. A uint32 MLX input stays resident.
    Large graphs with reordering=False resolve fixed centroid priorities
    in parallel before assigning each row to its highest-priority centroid.
    """
    cutoff = float(cutoff)
    if not np.isfinite(cutoff):
        raise ValueError("cutoff must be finite")
    _positive_int(max_graph_bytes, "max_graph_bytes")
    words = _as_words(fingerprints)
    n, width = words.shape
    if not n:
        empty = mx.zeros((0,), dtype=mx.int32)
        return ButinaDeviceResult(empty, empty, mx.array(0, mx.int32))
    distance_cutoff = 1 - cutoff
    if distance_cutoff >= 1:
        centroids = mx.full((n,), -1, mx.int32).at[0].add(n)
        return ButinaDeviceResult(mx.zeros((n,), mx.int32), centroids, mx.array(1, mx.int32))
    if distance_cutoff < 0 or not width:
        singletons = mx.arange(n - 1, -1, -1, dtype=mx.int32)
        return ButinaDeviceResult(singletons, singletons, mx.array(n, mx.int32))
    stride = (n + 31) // 32
    graph_bytes = n * stride * 4
    if graph_bytes > max_graph_bytes:
        raise MemoryError(f"packed Butina adjacency needs {graph_bytes} bytes")
    # Generate integer bounds with the same float64 RDKit distance
    # expression once, before launching the pairwise comparisons.
    union = np.arange(1, width * 32 + 1)
    lower = np.maximum(np.floor((1 - distance_cutoff) * union) - 1, 0)
    minimum = np.ones(width * 32 + 1, dtype=np.uint32)
    for _ in range(2):
        lower += 1 - lower / union > distance_cutoff
    minimum[1:] = lower
    tiles = stride * (stride + 1) // 2
    fixed_width = width if width in (32, 64) else 0
    graph = _graph_kernel(fixed_width)(
        inputs=[words, _popcounts(words), mx.array(minimum)],
        grid=(32 * tiles, 8, 1), threadgroup=(32, 8, 1),
        output_shapes=[(n, stride)], output_dtypes=[mx.uint32], stream=mx.gpu,
    )[0]
    degrees = _degree_kernel()(
        inputs=[graph], grid=(32 * n, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(n,)], output_dtypes=[mx.int32], stream=mx.gpu,
    )[0]
    if not reordering and n >= 4096:
        result = _assign_static_waves(graph, degrees)
        if result is not None:
            return result

    # A larger single group partitions the candidate scan and active words
    # among more lanes. Keep the smaller group for short scans.
    if n >= 20_000:
        threads = 1024
    elif n >= 12_000:
        threads = 512
    else:
        threads = 256
    labels, centroids, count, *_ = _assign_kernel(threads)(
        inputs=[graph, degrees, mx.array([reordering], dtype=mx.bool_)],
        grid=(threads, 1, 1), threadgroup=(threads, 1, 1),
        output_shapes=[(n,), (n,), (1,), (n,), (n,), (stride,)],
        output_dtypes=[mx.int32] * 5 + [mx.uint32], stream=mx.gpu,
    )
    return ButinaDeviceResult(labels, centroids, count[0])
