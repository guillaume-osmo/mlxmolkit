import numpy as np
import pytest
from rdkit.ML.Cluster import Butina

from mlxmolkit import _butina_resident, butina_tanimoto_resident


@pytest.fixture
def wave_attempts(monkeypatch):
    attempts = []
    assign = _butina_resident._assign_dynamic_waves

    def observe(graph, degrees):
        result, remaining = assign(graph, degrees)
        attempts.append(remaining)
        return result, remaining

    monkeypatch.setattr(_butina_resident, "_assign_dynamic_waves", observe)
    return attempts


def _assert_rdkit_order(words, distances):
    expected = Butina.ClusterData(distances, len(words), 0.75, isDistData=True, reordering=True)
    actual = butina_tanimoto_resident(words, 0.25, reordering=True)
    assert tuple(actual.clusters()) == expected
    np.testing.assert_array_equal(np.asarray(actual.centroids)[len(expected):], -1)
    return expected


@pytest.mark.parametrize(("size", "uses_waves"), [(193, False), (4097, True)])
def test_dynamic_butina_orders_newly_exposed_pairs_and_singletons(size, uses_waves, wave_attempts):
    # Rows 65 and 33 compete through their common neighbor 1. Removing
    # (65, 1, 96) leaves (129, 33) as a pair of degree one. This pair must
    # precede (35, 34), even though the latter was eligible earlier.
    edges = [(1, 33), (1, 65), (33, 129), (65, 96), (34, 35), (30, 31), (31, 32), (32, 36)]
    words = np.zeros((size, 1), dtype=np.uint32)
    distances = np.ones((size, size), dtype=np.uint8)
    for bit, (left, right) in enumerate(edges):
        words[[left, right], 0] |= np.uint32(1 << bit)
        distances[left, right] = distances[right, left] = 0
    np.fill_diagonal(distances, 0)

    expected = _assert_rdkit_order(words, distances)
    assert expected[:4] == ((65, 1, 96), (32, 31, 36), (129, 33), (35, 34))
    assert (30,) in expected[4:]
    assert [remaining.item() for remaining in wave_attempts] == ([0] if uses_waves else [])


def test_dynamic_butina_falls_back_for_long_chain(wave_attempts):
    # One centroid per round qualifies on this ordered path.
    size = 4097
    edges = np.arange(size - 1)
    words = np.zeros((size, (size + 30) // 32), dtype=np.uint32)
    bits = np.uint32(1) << (edges % 32).astype(np.uint32)
    np.bitwise_or.at(words, (edges, edges // 32), bits)
    np.bitwise_or.at(words, (edges + 1, edges // 32), bits)
    distances = np.ones((size, size), dtype=np.uint8)
    np.fill_diagonal(distances, 0)
    distances[edges, edges + 1] = distances[edges + 1, edges] = 0

    _assert_rdkit_order(words, distances)
    remaining, = wave_attempts
    assert 0 < remaining.item() < size


def test_dynamic_butina_falls_back_for_dense_graph(wave_attempts):
    size = 4097
    clique = 384
    words = np.zeros((size, 1), dtype=np.uint32)
    words[:clique] = 1
    distances = np.ones((size, size), dtype=np.uint8)
    distances[:clique, :clique] = 0
    np.fill_diagonal(distances, 0)

    _assert_rdkit_order(words, distances)
    remaining, = wave_attempts
    assert remaining.item() == size
