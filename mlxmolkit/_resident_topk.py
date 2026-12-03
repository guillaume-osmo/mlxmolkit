"""Exact Tanimoto top-k with Metal-resident candidates."""
from __future__ import annotations

from functools import lru_cache

import mlx.core as mx
import numpy as np

from ._packed import _as_words, _popcounts, _positive_int

_INDEX_MASK = (1 << 27) - 1
_COMMON_MASK = (1 << 12) - 1


@lru_cache(maxsize=6)
def _tile_topk(width: int, tile_shift: int):
    return mx.fast.metal_kernel(
        name=f"resident_tanimoto_topk_{width}_{tile_shift}",
        input_names=["queries", "references_t", "q_counts", "r_counts", "options"],
        output_names=["tile_keys"],
        source="""
        uint lane = thread_position_in_threadgroup.x;
        uint tile = threadgroup_position_in_grid.x;
        uint query = threadgroup_position_in_grid.y;
        uint checked = q_counts[query];
        uint reference_count = references_t_shape[1];
        uint width = STATIC_WIDTH;
        constexpr uint tile_shift = TILE_SHIFT;
        constexpr uint tile_size = 1u << tile_shift;
        constexpr uint slots_per_lane = tile_size / 32;
        constexpr uint slot_mask = tile_size - 1;
        uint local_keys[slots_per_lane];
        uint intersections[slots_per_lane];
        #pragma unroll
        for (uint part = 0; part < slots_per_lane; ++part) {
            uint slot = part * 32 + lane;
            uint col = tile_size * tile + slot;
            local_keys[part] = 0;
            intersections[part] = 0;
            if (col >= reference_count || (options[1] && col == options[2] + query)) {
                continue;
            }
            uint common = 0;
            #pragma unroll(4)
            for (uint word = 0; word < width; ++word) {
                common += popcount(queries[(size_t)query * width + word]
                                   & references_t[(size_t)word * reference_count + col]);
            }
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
                ulong rank = best_key >> tile_shift;
                ulong index_order = 134217727u - (tile_size * tile + slot);
                tile_keys[out + ordinal] = best_key ? long((rank << 39) | (index_order << 12) | common) : 0;
            }
            if (best == best_key) local_keys[part] = 0;
        }
        """.replace("STATIC_WIDTH", str(width) if width else "queries_shape[1]")
            .replace("RANK_SCALE", "1048576.0f" if width == 32 else "4194304.0f")
            .replace("RANK_TYPE", "int" if width == 32 else "long")
            .replace("RANK_SHIFT", "20" if width == 32 else "22")
            .replace("TILE_SHIFT", str(tile_shift)),
    )


@lru_cache(maxsize=1)
def _merge_topk():
    return mx.fast.metal_kernel(
        name="resident_topk_simd_merge",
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
            upper = winner;
        }
        """,
    )


class ResidentTanimotoIndex:
    """Exact top-k Tanimoto for up to 2,048 packed bits and k <= 32.

    Candidate scoring and selection run on Metal. Only the requested hits
    and their counts are read back to reconstruct the exact float64 scores.
    Equal scores are sorted by ascending original fingerprint index.
    """

    def __init__(self, fingerprints):
        self._bits = _as_words(fingerprints)
        n, width = self._bits.shape
        if width > 64 or n > _INDEX_MASK + 1:
            raise ValueError("resident Tanimoto requires up to 2,048 bits and 2^27 rows")
        self._width = width
        if width == 0:
            self._bits = mx.zeros((n, 1), dtype=mx.uint32)
        self._counts = _popcounts(self._bits)
        self._references_t = mx.contiguous(self._bits.T)
        mx.eval(self._counts, self._references_t)

    def search(self, queries, k: int, threshold: float = 0.0):
        """Return float64 scores and int64 row indices in RDKit score order."""
        _positive_int(k, "k")
        k = int(k)
        if k > 32:
            raise ValueError("resident Tanimoto supports up to 32 hits")
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be in [0, 1]")
        self_search = queries is None
        if self_search:
            bits = self._bits
            counts = self._counts
        else:
            bits = _as_words(queries)
            if bits.shape[1] != self._width:
                raise ValueError("fingerprint widths must match")
            if self._width == 0:
                bits = mx.zeros((bits.shape[0], 1), dtype=mx.uint32)
            counts = _popcounts(bits)
        q_count = bits.shape[0]
        n = self._bits.shape[0]
        scores = np.full((q_count, k), np.nan)
        indices = np.full((q_count, k), -1, dtype=np.int64)
        if not n or not q_count:
            return scores, indices

        # Wider tiles reduce the number of candidates the final merge reads
        # on large libraries. Small libraries benefit from smaller tiles.
        tile_shift = 8 if n >= 4096 else 7
        tile_size = 1 << tile_shift
        tiles = (n + tile_size - 1) // tile_size
        fixed_width = bits.shape[1] if bits.shape[1] in (32, 64) else 0
        tile_topk = _tile_topk(fixed_width, tile_shift)
        retained = min(k, n)
        for start in range(0, q_count, 256):
            end = min(start + 256, q_count)
            rows = end - start
            keys = tile_topk(
                inputs=[bits[start:end], self._references_t, counts[start:end], self._counts,
                        mx.array([retained, self_search, start], dtype=mx.uint32)],
                grid=(32 * tiles, rows, 1), threadgroup=(32, 1, 1),
                output_shapes=[(rows, tiles * retained)], output_dtypes=[mx.int64],
                stream=mx.gpu,
            )[0]
            packed_hits = _merge_topk()(
                inputs=[keys, counts[start:end], self._counts, mx.array([retained], dtype=mx.uint32)],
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
