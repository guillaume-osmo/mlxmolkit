import numpy as np
import pytest
from rdkit import DataStructs

from mlxmolkit import FingerprintSearchIndex, ResidentTanimotoIndex


def test_resident_tanimoto_retains_exact_scores_and_ties_across_tiles():
    words = np.zeros((400, 64), dtype=np.uint32)
    words[1::3, -1] = 0b00000011
    words[2::3, -1] = 0b00110111
    words[3::3, -1] = 0b11111111
    queries = np.zeros((280, words.shape[1]), dtype=np.uint32)
    queries[1::2, -1] = 0b00001111
    library = ResidentTanimotoIndex(words)
    reference = FingerprintSearchIndex(words)
    for search_queries in (None, queries):
        for threshold in (0, 0.5, np.nextafter(0.5, 1.0), 1):
            actual = library.search(search_queries, 8, threshold)
            expected = reference.search(search_queries, 8, threshold)
            for result, oracle in zip(actual, expected):
                np.testing.assert_array_equal(result, oracle)
    _, ids = library.search(queries[1:2], 8, 0.5)
    np.testing.assert_array_equal(ids[0], np.arange(1, 9))


def test_resident_tanimoto_empty_and_padding():
    words = np.zeros((5, 0), dtype=np.uint32)
    library = ResidentTanimotoIndex(words)
    reference = FingerprintSearchIndex(words)
    for queries in (None, words[:0], words[:1]):
        for result, oracle in zip(library.search(queries, 8), reference.search(queries, 8)):
            np.testing.assert_array_equal(result, oracle)


@pytest.mark.parametrize(("size", "hits"), [(2051, 8), (4101, 32)])
def test_resident_topk_matches_rdkit_for_explicit_queries(size, hits):
    rng = np.random.default_rng(93)
    words = rng.integers(0, 2**32, size=(size, 32), dtype=np.uint32)
    words[1200:1203] = words[4]
    indices = [4, 793, 2000]
    targets = [DataStructs.CreateFromBinaryText(row.tobytes()) for row in words]
    expected = np.array([DataStructs.BulkTanimotoSimilarity(targets[i], targets) for i in indices])
    order = np.argsort(-expected, kind="stable", axis=1)[:, :hits]
    scores, actual_indices = ResidentTanimotoIndex(words).search(words[indices], np.int64(hits))
    np.testing.assert_array_equal(actual_indices, order)
    np.testing.assert_array_equal(scores, np.take_along_axis(expected, order, axis=1))


@pytest.mark.parametrize("size", [4095, 4096])
def test_resident_topk_keeps_exact_thresholds_at_tile_crossover(size):
    query = np.full((1, 64), 0xFFFFFFFF, dtype=np.uint32)
    query[0, -1] = 0x7FFFFFFF
    words = np.zeros((size, 64), dtype=np.uint32)
    words[[0, 127, 256, 513, size - 1]] = query
    words[[0, 127, 256, 513, size - 1], 0] = 0xFFFFFFFE
    words[[1, 128, 255, 512, size - 2]] = 0xFFFFFFFF

    reference = DataStructs.CreateFromBinaryText(query[0].tobytes())
    targets = [DataStructs.CreateFromBinaryText(row.tobytes()) for row in words]
    scores = np.asarray(DataStructs.BulkTanimotoSimilarity(reference, targets))
    # These fractions have adjacent denominators near the 2048-bit limit.
    # The lower-scoring tie at row 0 must never precede the higher-scoring row 1.
    low, high = scores[:2]
    assert low == 2046 / 2047
    assert high == 2047 / 2048

    index = ResidentTanimotoIndex(words)
    for threshold in (low, np.nextafter(low, 1.0), high, np.nextafter(high, 1.0)):
        eligible = np.flatnonzero(scores >= threshold)
        order = eligible[np.argsort(-scores[eligible], kind="stable")]
        actual_scores, actual_indices = index.search(query, 32, threshold)
        expected_indices = np.full(32, -1, dtype=np.int64)
        expected_scores = np.full(32, np.nan)
        expected_indices[:len(order)] = order
        expected_scores[:len(order)] = scores[order]
        np.testing.assert_array_equal(actual_indices[0], expected_indices)
        np.testing.assert_array_equal(actual_scores[0], expected_scores)


def test_neon_auto_search_returns_exact_rdkit_scores_without_uploading(monkeypatch):
    pytest.importorskip("mlxmolkit._neon_topk")
    from rdkit import DataStructs

    rng = np.random.default_rng(763)
    words = rng.integers(0, 2**32, size=(2057, 32), dtype=np.uint32)
    words[1200:1203] = words[4]
    queries = words[[4, 999, 2056]].copy()
    targets = [DataStructs.CreateFromBinaryText(row.tobytes()) for row in words]
    query_fps = [DataStructs.CreateFromBinaryText(row.tobytes()) for row in queries]
    scores = np.array([DataStructs.BulkTanimotoSimilarity(fp, targets) for fp in query_fps])
    order = np.argsort(-scores, kind="stable", axis=1)[:, :8]
    expected_scores = np.take_along_axis(scores, order, axis=1)
    threshold = float(np.nextafter(expected_scores[0, -1], 1.0))

    index = ResidentTanimotoIndex(words)
    words[:] = 0  # The index snapshots the original NumPy matrix.

    def reject_device_setup():
        pytest.fail("A small CPU-resident query initialized Metal arrays")

    with monkeypatch.context() as patch:
        patch.setattr(index, "_metal_index", reject_device_setup)
        actual_scores, actual_ids = index.search(queries, 8)
        gated_scores, gated_ids = index.search(queries, 8, threshold, backend="neon")

    np.testing.assert_array_equal(actual_scores, expected_scores)
    np.testing.assert_array_equal(actual_ids, order)
    eligible = expected_scores >= threshold
    np.testing.assert_array_equal(gated_scores, np.where(eligible, expected_scores, np.nan))
    np.testing.assert_array_equal(gated_ids, np.where(eligible, order, -1))
    metal_scores, metal_ids = index.search(queries, 8, backend="metal")
    np.testing.assert_array_equal(metal_scores, expected_scores)
    np.testing.assert_array_equal(metal_ids, order)


def test_neon_small_library_pads_and_keeps_empty_score_convention():
    pytest.importorskip("mlxmolkit._neon_topk")
    words = np.zeros((3, 32), dtype=np.uint32)
    words[:, 0] = [1, 0, 3]
    scores, ids = ResidentTanimotoIndex(words).search(words[1:2], 8, backend="neon")
    np.testing.assert_array_equal(scores[0, :3], [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(ids[0, :3], [0, 1, 2])
    assert np.isnan(scores[:, 3:]).all()
    assert (ids[:, 3:] == -1).all()


@pytest.mark.parametrize(("size", "width", "hits", "query_count"), [
    (193, 32, 8, 3),
    (4111, 32, 8, 33),
    (4111, 64, 32, 33),
])
def test_metal_topk_covers_partial_target_and_query_tiles(size, width, hits, query_count):
    rng = np.random.default_rng(412)
    words = rng.integers(0, 2**32, size=(size, width), dtype=np.uint32)
    words[127:130] = words[4]
    words[-1] = words[4]
    query_ids = np.r_[4, rng.choice(size, query_count - 1, replace=False)]
    fps = [DataStructs.CreateFromBinaryText(row.tobytes()) for row in words]
    reference = np.array([DataStructs.BulkTanimotoSimilarity(fps[i], fps) for i in query_ids])
    expected_ids = np.argsort(-reference, kind="stable", axis=1)[:, :hits]

    scores, ids = ResidentTanimotoIndex(words).search(words[query_ids], hits, backend="metal")
    np.testing.assert_array_equal(ids, expected_ids)
    np.testing.assert_array_equal(scores, np.take_along_axis(reference, expected_ids, axis=1))
