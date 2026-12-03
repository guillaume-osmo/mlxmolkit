"""Exact Tanimoto top-k with native CPU and Metal search paths."""
from __future__ import annotations

from functools import lru_cache

import mlx.core as mx
import numpy as np

from ._packed import _as_words, _popcounts, _positive_int

try:
    from ._neon_topk import search_top8 as _search_top8_neon
except ImportError:
    _search_top8_neon = None


# Limit automatic NEON selection to the measured low-latency workloads.
_NEON_AUTO_MAX_TARGETS = 20_000
_NEON_AUTO_MAX_QUERIES = 64
_NEON_AUTO_MAX_PAIRS = 160_000

_INDEX_MASK = (1 << 27) - 1
_COMMON_MASK = (1 << 12) - 1


_SCORE_DIRECT = """
            uint common = 0;
            #pragma unroll(4)
            for (uint word = 0; word < width; ++word) {
                common += popcount(queries[(size_t)query * width + word]
                                   & references_t[(size_t)word * reference_count + col]);
            }
"""

_TILE_SHARED = """
        constexpr uint chunk_words = 16;
        // All eight SIMD groups read from the same reference tile.
        threadgroup uint cached[chunk_words * tile_size];
        uint local = lane + 32 * thread_position_in_threadgroup.y;
        bool full = (tile + 1u) * tile_size <= reference_count;
        #pragma unroll
        for (uint part = 0; part < slots_per_lane; ++part) {
            intersections[part] = 0;
        }
        for (uint begin = 0; begin < width; begin += chunk_words) {
            uint chunk = min(width - begin, chunk_words);
            for (uint pos = local; pos < chunk * tile_size; pos += 32 * QUERIES_PER_GROUP) {
                uint col = tile_size * tile + (pos & slot_mask);
                uint word = begin + (pos >> tile_shift);
                cached[pos] = (full || col < reference_count)
                    ? references_t[(size_t)word * reference_count + col] : 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (query < queries_shape[0]) {
                #pragma unroll(4)
                for (uint w = 0; w < chunk; ++w) {
                    uint qword = queries[(size_t)query * width + begin + w];
                    uint base = w * tile_size + lane;
                    #pragma unroll
                    for (uint part = 0; part < slots_per_lane; ++part) {
                        intersections[part] += popcount(qword & cached[base + 32 * part]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // Padded queries must reach both barriers before exiting.
        if (query >= queries_shape[0]) return;
"""


@lru_cache(maxsize=12)
def _tile_topk(width: int, tile_shift: int, query_group: int):
    shared = query_group > 1
    return mx.fast.metal_kernel(
        name=f"resident_tanimoto_topk_{width}_{tile_shift}_{query_group}",
        input_names=["queries", "references_t", "q_counts", "r_counts", "options"],
        output_names=["tile_keys"],
        source="""
        uint lane = thread_position_in_threadgroup.x;
        uint tile = threadgroup_position_in_grid.x;
        uint query = threadgroup_position_in_grid.y * QUERIES_PER_GROUP + thread_position_in_threadgroup.y;
        uint checked = query < queries_shape[0] ? q_counts[query] : 0;
        uint reference_count = references_t_shape[1];
        uint width = STATIC_WIDTH;
        constexpr uint tile_shift = TILE_SHIFT;
        constexpr uint tile_size = 1u << tile_shift;
        constexpr uint slots_per_lane = tile_size / 32;
        constexpr uint slot_mask = tile_size - 1;
        uint local_keys[slots_per_lane];
        uint intersections[slots_per_lane];
        PRELOAD_TILE
        #pragma unroll
        for (uint part = 0; part < slots_per_lane; ++part) {
            uint slot = part * 32 + lane;
            uint col = tile_size * tile + slot;
            local_keys[part] = 0;
            INIT_INTERSECTION
            if (col >= reference_count || (options[1] && col == options[2] + query)) {
                continue;
            }
            SCORE_CANDIDATE
            uint total = checked + r_counts[col] - common;
            uint rank = 0;
            if (total != 0) {
                // Distinct fractions are separated by more than
                // 1 / max_bits^2. Correct the FP32 estimate using
                // the integer residual to preserve exact ties.
                rank = uint(precise::divide(float(common), float(total)) * RANK_SCALE);
                RANK_TYPE residual = (RANK_TYPE(common) << RANK_SHIFT) - RANK_TYPE(rank * RANK_TYPE(total));
                if (residual < 0) --rank;
                else if (residual >= RANK_TYPE(total)) ++rank;
            }
            local_keys[part] = ((rank + 1) << tile_shift) | (slot_mask - slot);
            intersections[part] = common;
        }
        uint keep = options[0];
        size_t out = ((size_t)query * threadgroups_per_grid.x + tile) * keep;
        for (uint ordinal = 0; ordinal < keep; ++ordinal) {
            uint best = 0;
            uint part = 0;
            for (uint i = 0; i < slots_per_lane; ++i) {
                if (local_keys[i] > best) {
                    best = local_keys[i];
                    part = i;
                }
            }
            uint best_key = simd_max(best);
            uint slot = slot_mask - (best_key & slot_mask);
            uint common = simd_shuffle(intersections[part], ushort(slot & 31));
            if (lane == 0) {
                long value = 0;
                if (best_key) {
                    uint index = tile_size * tile + slot;
                    if (threadgroups_per_grid.x == 1) {
                        uint total = checked + r_counts[index] - common;
                        value = long((ulong(index + 1) << 24) | (ulong(total) << 12) | common);
                    } else {
                        ulong rank = best_key >> tile_shift;
                        ulong index_order = 134217727u - index;
                        value = long((rank << 39) | (index_order << 12) | common);
                    }
                }
                tile_keys[out + ordinal] = value;
            }
            if (best == best_key) local_keys[part] = 0;
        }
        """.replace("PRELOAD_TILE", _TILE_SHARED if shared else "")
            .replace("INIT_INTERSECTION", "" if shared else "intersections[part] = 0;")
            .replace("SCORE_CANDIDATE", "uint common = intersections[part];" if shared else _SCORE_DIRECT)
            .replace("QUERIES_PER_GROUP", str(query_group))
            .replace("STATIC_WIDTH", str(width) if width else "queries_shape[1]")
            .replace("RANK_SCALE", "1048576.0f" if width == 32 else "4194304.0f")
            .replace("RANK_TYPE", "int" if width == 32 else "long")
            .replace("RANK_SHIFT", "20" if width == 32 else "22")
            .replace("TILE_SHIFT", str(tile_shift)),
    )


_MERGE_ALL_CANDIDATES = """
        // Each nonzero key includes a unique index. Rescan a lane only
        // after its cached winner has been returned.
        ulong best = 0;
        ulong upper = ~0ul;
        for (uint ordinal = 0; ordinal < keep; ++ordinal) {
            if (ordinal == 0 || best == upper) {
                best = 0;
                for (uint i = lane; i < width; i += threads) {
                    ulong key = ulong(row[i]);
                    if (key < upper) best = max(best, key);
                }
            }
"""

_MERGE_RUN_HEADS = """
        const uint tiles = width / keep;
        // Every tile emits a descending run. Revisit only run heads in
        // the winning lane, rather than scanning all of its candidates.
        uint cursors[16] = {};
        ulong best = 0;
        uint best_run = 0;
        bool rescan = true;
        for (uint ordinal = 0; ordinal < keep; ++ordinal) {
            if (rescan) {
                best = 0;
                for (uint tile = lane, run = 0; tile < tiles; tile += threads, ++run) {
                    const uint cursor = cursors[run];
                    if (cursor >= keep) continue;
                    ulong key = ulong(row[tile * keep + cursor]);
                    if (key > best) {
                        best = key;
                        best_run = run;
                    }
                }
            }
"""


@lru_cache(maxsize=2)
def _merge_topk(sorted_runs: bool):
    return mx.fast.metal_kernel(
        name=f"resident_topk_simd_merge_{int(sorted_runs)}",
        input_names=["tile_keys", "q_counts", "r_counts", "options"],
        output_names=["hits"],
        source="""
        constexpr uint threads = 32;
        uint lane = thread_position_in_threadgroup.x;
        uint query = threadgroup_position_in_grid.x;
        uint width = tile_keys_shape[1];
        uint keep = options[0];
        uint q_count = q_counts[query];
        auto row = tile_keys + (size_t)query * width;
        MERGE_SCAN
            uint hi = simd_max(uint(best >> 32));
            uint lo = simd_max(uint(best >> 32) == hi ? uint(best) : 0u);
            ulong winner = (ulong(hi) << 32) | lo;
            if (lane == 0) {
                if (winner) {
                    uint index = 134217727u - uint((winner >> 12) & 134217727u);
                    uint common = uint(winner & 4095u);
                    uint total = q_count + r_counts[index] - common;
                    hits[(size_t)query * keep + ordinal] =
                        long((ulong(index + 1) << 24) | (ulong(total) << 12) | common);
                } else {
                    hits[(size_t)query * keep + ordinal] = 0;
                }
            }
            MERGE_NEXT
        }
        """.replace("MERGE_SCAN", _MERGE_RUN_HEADS if sorted_runs else _MERGE_ALL_CANDIDATES)
            .replace(
                "MERGE_NEXT",
                "rescan = winner != 0 && best == winner; if (rescan) ++cursors[best_run];"
                if sorted_runs else "upper = winner;",
            ),
    )


def _is_neon_array(value):
    return (isinstance(value, np.ndarray) and value.ndim == 2
            and value.shape[1] == 32 and value.dtype == np.uint32)


class ResidentTanimotoIndex:
    """Exact top-k Tanimoto for up to 2,048 packed bits and k <= 32.

    Metal computes candidates and merges them on-device for larger batches.
    Small CPU-resident top-8 searches can use an optional ARM NEON kernel
    when the library contains 1,024-bit fingerprints. Equal scores are sorted by
    ascending original fingerprint index.
    """

    def __init__(self, fingerprints):
        host = _search_top8_neon is not None and _is_neon_array(fingerprints)
        bits = fingerprints if host else _as_words(fingerprints)
        self._size, self._width = bits.shape
        if self._width > 64 or self._size > _INDEX_MASK + 1:
            raise ValueError("resident Tanimoto requires up to 2,048 bits and 2^27 rows")
        self._metal_cache = None
        self._host_counts = None
        if host:
            self._bits = np.array(bits, order="C", copy=True)
            self._host_counts = np.bitwise_count(self._bits).sum(axis=1, dtype=np.uint16)
        else:
            self._bits = bits
            self._metal_index()

    def _metal_index(self):
        if self._metal_cache is None:
            bits = _as_words(self._bits)
            if self._width == 0:
                bits = mx.zeros((self._size, 1), dtype=mx.uint32)
            counts = _popcounts(bits)
            references_t = mx.contiguous(bits.T)
            mx.eval(counts, references_t)
            self._metal_cache = bits, counts, references_t
        return self._metal_cache

    def search(self, queries, k: int, threshold: float = 0.0, *, backend: str = "auto"):
        """Return float64 scores and int64 row indices in RDKit score order.

        Auto uses NEON for small eligible NumPy batches. Select 'metal' to
        force GPU search or 'neon' to require the native CPU top-8 path.
        """
        _positive_int(k, "k")
        k = int(k)
        if k > 32:
            raise ValueError("resident Tanimoto supports up to 32 hits")
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be in [0, 1]")
        if backend not in ("auto", "metal", "neon"):
            raise ValueError("backend must be 'auto', 'metal', or 'neon'")
        neon_ready = self._host_counts is not None and k == 8 and _is_neon_array(queries)
        if backend == "neon" and not neon_ready:
            raise ValueError("NEON requires the native extension and 1,024-bit NumPy uint32 top-8 inputs")
        if neon_ready and (backend == "neon" or (
            backend == "auto"
            and self._size <= _NEON_AUTO_MAX_TARGETS
            and queries.shape[0] <= _NEON_AUTO_MAX_QUERIES
            and self._size * queries.shape[0] <= _NEON_AUTO_MAX_PAIRS
        )):
            q = np.require(queries, requirements=["C", "A"])
            q_counts = np.bitwise_count(q).sum(axis=1, dtype=np.uint16)
            scores, indices = _search_top8_neon(q, self._bits, q_counts, self._host_counts)
            if threshold > 0:
                below = scores < threshold
                scores[below] = np.nan
                indices[below] = -1
            return scores, indices

        references, ref_counts, references_t = self._metal_index()
        self_search = queries is None
        if self_search:
            bits = references
            counts = ref_counts
        else:
            bits = _as_words(queries)
            if bits.shape[1] != self._width:
                raise ValueError("fingerprint widths must match")
            if self._width == 0:
                bits = mx.zeros((bits.shape[0], 1), dtype=mx.uint32)
            counts = _popcounts(bits)
        q_count = bits.shape[0]
        n = self._size
        scores = np.full((q_count, k), np.nan)
        indices = np.full((q_count, k), -1, dtype=np.int64)
        if not n or not q_count:
            return scores, indices

        # Wider tiles reduce the number of candidates the final merge reads
        # on large libraries. Small libraries benefit from smaller tiles.
        tile_shift = 8 if 128 < n <= 256 or n >= 4096 else 7
        tile_size = 1 << tile_shift
        tiles = (n + tile_size - 1) // tile_size
        fixed_width = bits.shape[1] if bits.shape[1] in (32, 64) else 0
        retained = min(k, n)
        for start in range(0, q_count, 256):
            end = min(start + 256, q_count)
            rows = end - start
            query_group = 8 if n >= 4096 and rows >= 32 and fixed_width else 1
            grid_rows = ((rows + query_group - 1) // query_group) * query_group
            keys = _tile_topk(fixed_width, tile_shift, query_group)(
                inputs=[bits[start:end], references_t, counts[start:end], ref_counts,
                        mx.array([retained, self_search, start], dtype=mx.uint32)],
                grid=(32 * tiles, grid_rows, 1), threadgroup=(32, query_group, 1),
                output_shapes=[(rows, tiles * retained)], output_dtypes=[mx.int64],
                stream=mx.gpu,
            )[0]
            packed_hits = keys if tiles == 1 else _merge_topk(16 <= retained and tiles <= 512)(
                inputs=[keys, counts[start:end], ref_counts, mx.array([retained], dtype=mx.uint32)],
                grid=(32 * rows, 1, 1), threadgroup=(32, 1, 1),
                output_shapes=[(rows, retained)], output_dtypes=[mx.int64], stream=mx.gpu,
            )[0]
            packed = np.asarray(packed_hits)
            inter = (packed & _COMMON_MASK).astype(np.float64)
            denominator = (packed >> 12) & _COMMON_MASK
            values = np.divide(inter, denominator, out=np.zeros_like(inter), where=denominator != 0)
            valid = (packed != 0) & (values >= threshold)
            scores[start:end, :retained] = np.where(valid, values, np.nan)
            indices[start:end, :retained] = np.where(valid, (packed >> 24) - 1, -1)
        return scores, indices
