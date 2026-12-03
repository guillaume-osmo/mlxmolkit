"""Validate and time exact top-k on a packed in-memory fingerprint fixture."""
from __future__ import annotations

import argparse
import platform
from statistics import median
from time import perf_counter

import mlx.core as mx
import numpy as np
from rdkit import DataStructs, rdBase

from mlxmolkit import FingerprintSearchIndex, ResidentTanimotoIndex
from mlxmolkit._resident_topk import _search_top8_neon


def _rdkit_topk(fingerprints, query_indices, k):
    scores = np.empty((len(query_indices), k), np.float64)
    indices = np.empty(scores.shape, np.int64)
    for row, query in enumerate(query_indices):
        similarities = np.asarray(DataStructs.BulkTanimotoSimilarity(fingerprints[query], fingerprints))
        boundary = np.partition(similarities, len(similarities) - k)[-k]
        eligible = np.flatnonzero(similarities >= boundary)
        order = eligible[np.argsort(-similarities[eligible], kind="stable")[:k]]
        scores[row] = similarities[order]
        indices[row] = order
    return scores, indices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packed", help="Path to a .npy matrix of packed uint32 fingerprints")
    parser.add_argument("--size", type=int, default=20_000)
    parser.add_argument("--queries", type=int, default=64)
    parser.add_argument("--hits", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--include-index", action="store_true",
                        help="Also time one-shot searches with index construction")
    args = parser.parse_args()
    words = np.load(args.packed, allow_pickle=False)[:args.size]
    if words.ndim != 2 or words.dtype != np.uint32 or not 1 <= words.shape[1] <= 64:
        parser.error("expected uint32 fingerprints with 1 to 64 words")
    if not 1 <= args.hits <= min(len(words), 32):
        parser.error("hits must be between one and the smaller of 32 or the number of fingerprints")
    if not 1 <= args.queries <= len(words) or args.repeats < 1:
        parser.error("need one or more queries and repeats")
    if not np.all(np.any(words, axis=1)):
        parser.error("expected nonempty fingerprints")

    query_indices = np.random.default_rng(17).permutation(len(words))[:args.queries]
    fingerprints = [DataStructs.CreateFromBinaryText(row.tobytes()) for row in words]
    device_words = mx.array(words)
    host_queries = words[query_indices]
    queries = mx.array(host_queries)
    previous = FingerprintSearchIndex(device_words)
    resident = ResidentTanimotoIndex(device_words)
    mx.eval(queries)
    oracle = _rdkit_topk(fingerprints, query_indices, args.hits)
    methods = (
        ("RDKit", lambda: _rdkit_topk(fingerprints, query_indices, args.hits)),
        ("Metal intersections, host ranking", lambda: previous.search(queries, args.hits)),
        ("Metal-resident top-k", lambda: resident.search(queries, args.hits, backend="metal")),
    )
    neon_available = args.hits == 8 and _search_top8_neon is not None and words.shape[1] == 32
    if neon_available:
        host_index = ResidentTanimotoIndex(words)
        methods += (
            ("Native CPU NEON top-k", lambda: host_index.search(host_queries, args.hits, backend="neon")),
            ("Auto top-k with NumPy input", lambda: host_index.search(host_queries, args.hits)),
        )
    if args.include_index:
        methods += (
            ("Metal with index and upload",
             lambda: ResidentTanimotoIndex(mx.array(words)).search(mx.array(host_queries), args.hits, backend="metal")),
        )
        if neon_available:
            methods += (
                ("CPU NEON with index",
                 lambda: ResidentTanimotoIndex(words).search(host_queries, args.hits, backend="neon")),
            )
    samples = {label: [] for label, _ in methods}
    for repetition in range(args.repeats + 1):
        order = methods if repetition % 2 else reversed(methods)
        for label, run in order:
            start = perf_counter()
            actual = run()
            elapsed = (perf_counter() - start) * 1000
            for result, expected in zip(actual, oracle):
                np.testing.assert_array_equal(result, expected)
            if repetition:
                samples[label].append(elapsed)

    print(f"RDKit {rdBase.rdkitVersion}, MLX {mx.__version__}, {platform.platform()}.")
    print(f"{args.queries} queries, {len(words)} fingerprints, top-{args.hits}, {args.repeats} warm runs.")
    for label, timings in samples.items():
        print(f"{label}: {median(timings):.3f} ms median, exact RDKit agreement.")


if __name__ == "__main__":
    main()
