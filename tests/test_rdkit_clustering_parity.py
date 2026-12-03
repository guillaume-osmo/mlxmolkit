from itertools import combinations

import numpy as np
import pytest
from rdkit import DataStructs
from rdkit.ML.Cluster import Butina

from mlxmolkit import bitbirch, butina_tanimoto_device, fused_leader, fused_maxmin, kmeans


def _rdkit_fps(words):
    return [DataStructs.CreateFromBitString("".join(map(str, row)))
            for row in np.unpackbits(words.view(np.uint8), axis=1, bitorder="little")]


def test_bitbirch_splits_tree_and_orders_labels():
    word_values = np.uint32(1) << np.arange(24, dtype=np.uint32)
    words = np.tile(word_values, 3)[:, None]
    labels, centroids = bitbirch(words, 1.0, branching_factor=3, return_centroids=True)
    np.testing.assert_array_equal(np.asarray(labels), np.tile(np.arange(24), 3))
    np.testing.assert_array_equal(np.asarray(centroids)[:, 0], word_values)
    labels, centers = bitbirch(np.array([[1], [3]], dtype=np.uint32), 0.5, return_centroids=True)
    np.testing.assert_array_equal(np.asarray(labels), [0, 0])
    np.testing.assert_array_equal(np.asarray(centers), [[3]])


@pytest.mark.parametrize("metric", ["tanimoto", "cosine"])
def test_kmeans_partitions_and_reports_consistent_sizes(metric):
    words = np.array([[3], [2], [3], [96], [32], [96]], dtype=np.uint32)
    result = kmeans(words, 2, metric=metric, init="maxmin", random_state=8, block_size=2)
    labels = np.asarray(result.labels)
    assert (labels[:3] == labels[0]).all()
    assert (labels[3:] == labels[3]).all()
    assert labels[0] != labels[3]
    assert result.centers.shape == (2, 32)
    np.testing.assert_array_equal(np.asarray(result.cluster_sizes), [3, 3])
    limited = kmeans(words, 2, metric=metric, init="random", random_state=8, fit_size=4, max_iter=0)
    assert limited.n_iter == 0
    assert int(limited.cluster_sizes.sum().item()) == len(words)


def test_fused_diversity_picks():
    words = np.array([[1], [1], [2], [3], [4]], dtype=np.uint32)
    np.testing.assert_array_equal(fused_leader(words, 0.5, block_size=2), [0, 2, 4])
    np.testing.assert_array_equal(fused_maxmin(words, 5, first_pick=0, block_size=2), [0, 2, 4, 3, 1])


def test_diversity_pickers_match_rdkit_with_explicit_seed():
    from rdkit.SimDivFilters import rdSimDivPickers
    from mlxmolkit import fused_dise

    words = np.array([[1], [1], [2], [3], [4], [7], [0]], dtype=np.uint32)
    fps = _rdkit_fps(words)
    np.testing.assert_array_equal(
        fused_leader(words, 0.5, block_size=2),
        list(rdSimDivPickers.LeaderPicker().LazyBitVectorPick(fps, len(fps), 0.5)),
    )
    np.testing.assert_array_equal(
        fused_maxmin(words, 5, first_pick=0, block_size=2),
        list(rdSimDivPickers.MaxMinPicker().LazyBitVectorPick(fps, len(fps), 5, firstPicks=[0])),
    )
    clusters = fused_dise(words, 0.5, assignment="nearest", block_size=3)
    assert sorted(row for group in clusters for row in group) == list(range(len(fps)))
    assert set(group[0] for group in clusters) == set(fused_leader(words, 0.5))


@pytest.mark.parametrize("reordering", (False, True))
@pytest.mark.parametrize("cutoff", (0.0, 0.35, 0.5, 0.99))
def test_gpu_butina_retains_rdkit_order(reordering, cutoff):
    from mlxmolkit import butina_tanimoto_device

    words = np.random.default_rng(17).integers(0, 2**32, size=(127, 2), dtype=np.uint32)
    words[1] = words[4]
    fps = _rdkit_fps(words)
    distances = np.array([DataStructs.BulkTanimotoSimilarity(fp, fps, returnDistance=True) for fp in fps])
    expected = Butina.ClusterData(distances, len(fps), 1 - cutoff, isDistData=True, reordering=reordering)
    device = butina_tanimoto_device(words, cutoff, reordering=reordering, block_size=21)
    assert tuple(device.clusters()) == expected


def test_bitbirch_merged_clusters_satisfy_pairwise_isim_threshold():
    words = np.random.default_rng(39).integers(0, 256, size=(80, 1), dtype=np.uint32)
    labels = np.asarray(bitbirch(words, 0.45, branching_factor=4))
    for label in np.unique(labels):
        items = [int(value) for value in words[labels == label, 0]]
        common = sum((a & b).bit_count() for a, b in combinations(items, 2))
        union = sum((a | b).bit_count() for a, b in combinations(items, 2))
        assert union == 0 or common / union >= 0.45



def test_butina_uses_rdkit_float64_cutoff():
    words = np.array([[1], [3], [16]], dtype=np.uint32)
    fps = _rdkit_fps(words)
    distances = np.array([DataStructs.BulkTanimotoSimilarity(fp, fps, returnDistance=True) for fp in fps])
    for cutoff in (0.5, np.nextafter(0.5, 1.0)):
        expected = Butina.ClusterData(distances, len(fps), 1 - cutoff, isDistData=True, reordering=True)
        assert tuple(butina_tanimoto_device(words, cutoff).clusters()) == expected
