import numpy as np
import pytest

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
    from rdkit import DataStructs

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
