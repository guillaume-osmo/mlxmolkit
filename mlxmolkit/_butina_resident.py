"""Experimental Butina clustering with a GPU-resident packed neighbor graph."""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

import mlx.core as mx
import numpy as np

from ._butina_dynamic import _EDGES_PER_ROW, _assign_dynamic_waves
from ._packed import _as_words, _popcounts, _positive_int
from .butina_device import ButinaDeviceResult


_DENSE_PREFIX_CLUSTERS = 64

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
    if (chunk_width == 32) {{
        // Reuse each right-hand word across the four rows in this lane.
        // The exact pair filter still applies when emitting the packed mask.
        bool any_possible = false;
        #pragma unroll
        for (uint sub = 0; sub < batch; ++sub) any_possible |= possible[sub];
        if (simd_any(any_possible)) {{
            for (uint k = 0; k < length; ++k) {{
                uint right = right_tile[k][x];
                #pragma unroll
                for (uint sub = 0; sub < batch; ++sub) {{
                    common[sub] += popcount(left_tile[y + sub * y_lanes][k] & right);
                }}
            }}
        }}
    }} else {{
        #pragma unroll
        for (uint sub = 0; sub < batch; ++sub) {{
            if (possible[sub]) {{
                for (uint k = 0; k < length; ++k) {{
                    common[sub] += popcount(left_tile[y + sub * y_lanes][k] & right_tile[k][x]);
                }}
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
        // Transpose the 32x32 mask by exchanging one row/column index bit
        // per SIMD shuffle before writing the mirrored block.
        uint mirrored = rows[x];
        constexpr uint masks[] = {{0x55555555u, 0x33333333u, 0x0f0f0f0fu, 0x00ff00ffu, 0x0000ffffu}};
        #pragma unroll
        for (uint bit = 0; bit < 5; ++bit) {{
            uint shift = 1u << bit;
            uint mask = masks[bit];
            uint partner = simd_shuffle_xor(mirrored, ushort(shift));
            if (x & shift) mirrored = (mirrored & ~mask) | ((partner & ~mask) >> shift);
            else mirrored = (mirrored & mask) | ((partner & mask) << shift);
        }}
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


@lru_cache(maxsize=8)
def _assign_kernel(threads: int, *, mode: Literal["packed", "waves", "prefix", "resume"] = "packed"):
    inputs = ["graph", "initial_degrees", "reorder"]
    use_wave_result = ""
    max_clusters = "n"
    initial_labels, initial_centroids, initial_degrees = "-1", "-1", "initial_degrees[i]"
    initial_active = "~0u >> max(32 * (w + 1) - n, 0)"
    initial_cluster = "0"
    name = f"butina_resident_assign_{threads}"
    if mode == "prefix":
        name += "_prefix"
        inputs += ["edge_count"]
        max_clusters = f"(edge_count[0] > {_EDGES_PER_ROW} * n ? min({_DENSE_PREFIX_CLUSTERS}, n) : 0)"
    if mode == "resume":
        name += "_resume"
        inputs += ["prefix_labels", "prefix_centroids", "prefix_degrees", "prefix_active", "prefix_count"]
        initial_labels = "prefix_labels[i]"
        initial_centroids = "prefix_centroids[i]"
        initial_degrees = "prefix_degrees[i]"
        initial_active = "prefix_active[w]"
        initial_cluster = "prefix_count[0]"
    if mode in ("waves", "resume"):
        name += "_dynamic_waves"
        inputs += ["wave_remaining", "wave_labels", "wave_centroids", "wave_count"]
        offset = "int offset = prefix_count[0];" if mode == "resume" else ""
        label, centroid, count = "wave_labels[row]", "wave_centroids[row]", "wave_count[0]"
        if mode == "resume":
            label = "prefix_labels[row] >= 0 ? prefix_labels[row] : offset + wave_labels[row]"
            centroid = "row < offset ? prefix_centroids[row] : wave_centroids[row - offset]"
            count = "offset + wave_count[0]"
        use_wave_result = f"""
if (wave_remaining[0] == 0) {{
    {offset}
    for (int row = lane; row < n; row += threads) {{
        labels[row] = {label};
        centroids[row] = {centroid};
    }}
    if (lane == 0) cluster_count[0] = {count};
    return;
}}
"""
    return mx.fast.metal_kernel(
        name=name,
        input_names=inputs,
        output_names=["labels", "centroids", "cluster_count", "degrees", "members", "active_words"],
        source="""
constexpr int threads = 256;
constexpr int simdgroups = threads / 32;
int lane = thread_position_in_threadgroup.x;
int n = graph_shape[0];
int stride = graph_shape[1];
WAVE_RESULT
const auto barrier = mem_flags::mem_device | mem_flags::mem_threadgroup;
threadgroup ulong best[simdgroups];
threadgroup int center;
threadgroup int winning_degree;
threadgroup atomic_int member_count;
threadgroup int singleton_end;
for (int i = lane; i < n; i += threads) {
    labels[i] = INITIAL_LABEL;
    centroids[i] = INITIAL_CENTROID;
    degrees[i] = INITIAL_DEGREE;
}
for (int w = lane; w < stride; w += threads) {
    active_words[w] = INITIAL_ACTIVE;
}
threadgroup_barrier(barrier);
int cluster = INITIAL_CLUSTER;
ulong key = 0;
bool dirty = true;
while (cluster < MAX_CLUSTERS) {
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
""".replace("constexpr int threads = 256;", f"constexpr int threads = {threads};")
        .replace("WAVE_RESULT", use_wave_result)
        .replace("INITIAL_LABEL", initial_labels)
        .replace("INITIAL_CENTROID", initial_centroids)
        .replace("INITIAL_DEGREE", initial_degrees)
        .replace("INITIAL_ACTIVE", initial_active)
        .replace("INITIAL_CLUSTER", initial_cluster)
        .replace("MAX_CLUSTERS", max_clusters),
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

    Large sparse graphs with reordering=True use bounded, linear scratch
    space to remove independent dynamic clusters in parallel.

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
    if reordering and 4_096 <= n <= 8_192:
        return _assign_dynamic_with_prefix(graph, degrees)
    inputs = [graph, degrees, mx.array([reordering], dtype=mx.bool_)]
    if reordering and 4_096 <= n <= 32_768:
        wave, remaining = _assign_dynamic_waves(graph, degrees)
        inputs += [remaining, wave.labels, wave.centroids, wave.cluster_count[None]]
        assign = _assign_kernel(threads, mode="waves")
    else:
        assign = _assign_kernel(threads)
    labels, centroids, count, *_ = assign(
        inputs=inputs,
        grid=(threads, 1, 1), threadgroup=(threads, 1, 1),
        output_shapes=[(n,), (n,), (1,), (n,), (n,), (stride,)],
        output_dtypes=[mx.int32] * 5 + [mx.uint32], stream=mx.gpu,
    )
    return ButinaDeviceResult(labels, centroids, count[0])

def _assign_dynamic_with_prefix(graph: mx.array, degrees: mx.array) -> ButinaDeviceResult:
    # A dense graph can become sparse after assigning its highest-degree
    # clusters. Keep their exact packed assignment and try waves on the rest.
    n, stride = graph.shape
    threads = 512
    launch = dict(
        grid=(threads, 1, 1), threadgroup=(threads, 1, 1),
        output_shapes=[(n,), (n,), (1,), (n,), (n,), (stride,)],
        output_dtypes=[mx.int32] * 5 + [mx.uint32], stream=mx.gpu,
    )
    inputs = [graph, degrees, mx.array([True], dtype=mx.bool_)]
    edges = mx.sum(degrees, keepdims=True, stream=mx.gpu)
    prefix_labels, prefix_centroids, prefix_count, live_degrees, _, active = _assign_kernel(threads, mode="prefix")(
        inputs=[*inputs, edges], **launch,
    )
    wave, remaining = _assign_dynamic_waves(graph, live_degrees, prefix=(prefix_labels, active))
    labels, centroids, count, *_ = _assign_kernel(threads, mode="resume")(
        inputs=[
            *inputs, prefix_labels, prefix_centroids, live_degrees, active, prefix_count,
            remaining, wave.labels, wave.centroids, wave.cluster_count[None],
        ],
        **launch,
    )
    return ButinaDeviceResult(labels, centroids, count[0])
