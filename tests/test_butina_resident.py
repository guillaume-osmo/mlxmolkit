import mlx.core as mx
import numpy as np
import pytest
from rdkit import DataStructs
from rdkit.ML.Cluster import Butina

from mlxmolkit import butina_tanimoto_resident


@pytest.mark.parametrize("reordering", [True, False])
@pytest.mark.parametrize("width", [1, 32, 64, 67])
def test_resident_butina_matches_rdkit_at_cutoff_boundaries(reordering, width):
    rng = np.random.default_rng(463)
    words = rng.integers(0, 2**32, size=(129, width), dtype=np.uint32)
    words[::7] = 0
    words[0, 0] = 1
    words[7, 0] = 3
    words[8] = words[0]
    words[35, 0] = 15
    raw = words.view(np.uint8)
    fps = [DataStructs.CreateFromBinaryText(row.tobytes()) for row in raw]
    distances = np.array([
        DataStructs.BulkTanimotoSimilarity(fp, fps, returnDistance=True) for fp in fps
    ])
    np.fill_diagonal(distances, 0.0)
    packed = mx.array(words)
    for cutoff in (0, 0.25, 1 - np.nextafter(0.75, 0), 0.35, 0.5, np.nextafter(0.5, 1.0), 1):
        expected = Butina.ClusterData(
            distances, len(fps), 1 - cutoff, isDistData=True, reordering=reordering,
        )
        actual = butina_tanimoto_resident(packed, cutoff, reordering=reordering)
        assert tuple(actual.clusters()) == expected


def test_resident_butina_empty_or_insufficient_memory():
    empty = mx.zeros((0, 32), dtype=mx.uint32)
    assert butina_tanimoto_resident(empty, 0.4).clusters() == []
    no_bits = mx.zeros((4, 0), dtype=mx.uint32)
    assert butina_tanimoto_resident(no_bits, 0.4).clusters() == [(3,), (2,), (1,), (0,)]
    with pytest.raises(MemoryError, match="packed Butina adjacency needs"):
        butina_tanimoto_resident(mx.zeros((9, 32), dtype=mx.uint32), 0.4, max_graph_bytes=35)


@pytest.mark.parametrize("width", [32, 67])
def test_resident_graph_mirrors_partial_tiles_exactly(width):
    from mlxmolkit._butina_resident import _graph_kernel
    from mlxmolkit._packed import _popcounts

    rng = np.random.default_rng(371)
    words = rng.integers(0, 2**32, size=(65, width), dtype=np.uint32)
    words &= rng.integers(0, 2**32, size=words.shape, dtype=np.uint32)
    words[64] = words[0]
    words[16] = 0
    fingerprints = [DataStructs.CreateFromBinaryText(row.tobytes()) for row in words]
    distances = np.array([
        DataStructs.BulkTanimotoSimilarity(fp, fingerprints, returnDistance=True) for fp in fingerprints
    ])
    expected = distances <= 0.75
    np.fill_diagonal(expected, False)

    packed = mx.array(words)
    stride = (len(words) + 31) // 32
    tiles = stride * (stride + 1) // 2
    minimum = (np.arange(32 * width + 1, dtype=np.uint32) + 3) // 4
    minimum[0] = 1
    graph = _graph_kernel(width if width == 32 else 0)(
        inputs=[packed, _popcounts(packed), mx.array(minimum)],
        grid=(32 * tiles, 8, 1), threadgroup=(32, 8, 1),
        output_shapes=[(len(words), stride)], output_dtypes=[mx.uint32], stream=mx.gpu,
    )[0]
    mask = np.unpackbits(np.asarray(graph).view(np.uint8), axis=1, bitorder="little")
    np.testing.assert_array_equal(mask[:, :len(words)], expected)
    assert not mask[:, len(words):].any()


@pytest.mark.parametrize(("size", "reordering"), [(12000, False), (20000, True)])
def test_resident_large_assignment_preserves_ties(size, reordering):
    groups = 512
    rows = np.arange(size)
    bits = rows % groups
    words = np.zeros((size, groups // 32), dtype=np.uint32)
    words[rows, bits // 32] = np.uint32(1) << (bits % 32).astype(np.uint32)
    # Within a group all fingerprints match exactly. Different groups
    # are orthogonal, so no assignment can change another group's degree.
    group_rows = [tuple(range(group, size, groups)) for group in range(groups)]
    group_rows.sort(key=lambda group: (len(group), group[-1]), reverse=True)
    expected = [(group[-1], *group[:-1]) for group in group_rows]
    result = butina_tanimoto_resident(words, 0.4, reordering=reordering)
    assert result.clusters() == expected


@pytest.mark.parametrize("size", [11999, 12000, 19999, 20000])
def test_resident_assignment_updates_winners_across_dispatch_boundaries(size):
    rng = np.random.default_rng(231)
    path_lengths = (4, 5, 7, 8, 10, 11, 13, 14)
    path_breaks = np.cumsum(path_lengths)[:-1]
    rows = rng.choice(size, sum(path_lengths), replace=False)
    edge_count = sum(path_lengths) - len(path_lengths)
    words = np.zeros((size, (edge_count + 31) // 32), dtype=np.uint32)
    edge = 0
    # Give each path edge its own bit. Adjacent vertices share one bit,
    # while distinct paths and nonadjacent vertices have zero similarity.
    for path in np.split(rows, path_breaks):
        for left, right in zip(path, path[1:]):
            word, offset = divmod(edge, 32)
            words[[left, right], word] |= np.uint32(1 << offset)
            edge += 1

    active = np.sort(rows)
    inactive = np.setdiff1d(np.arange(size), active)
    fps = [DataStructs.CreateFromBinaryText(words[row].tobytes()) for row in active]
    distances = np.array([
        DataStructs.BulkTanimotoSimilarity(fp, fps, returnDistance=True) for fp in fps
    ])
    expected_by_mode = {}
    cutoff = 0.25
    for reordering in (False, True):
        compact = Butina.ClusterData(
            distances, len(active), 1 - cutoff, isDistData=True, reordering=reordering,
        )
        expected = [tuple(int(active[row]) for row in cluster) for cluster in compact]
        singletons = inactive.tolist()
        if reordering:
            # Once no edges remain, original and newly isolated rows all
            # have degree zero and share the descending-ID tie break.
            singletons.extend(cluster[0] for cluster in expected if len(cluster) == 1)
            expected = [cluster for cluster in expected if len(cluster) > 1]
        expected.extend((row,) for row in sorted(singletons, reverse=True))
        expected_by_mode[reordering] = expected

        actual = butina_tanimoto_resident(words, cutoff, reordering=reordering)
        assert actual.clusters() == expected

    assert expected_by_mode[False] != expected_by_mode[True]


@pytest.mark.parametrize("long_chain", [False, True])
def test_resident_static_waves_preserve_priority_and_fallback(long_chain, monkeypatch):
    from mlxmolkit import _butina_resident as resident

    if long_chain:
        active = 96
        edges = list(zip(range(active - 1), range(1, active)))
    else:
        active = 6
        # Row 2 is a centroid in an early wave and row 3 is selected later.
        # Both touch row 1, which must belong to higher-priority row 3.
        edges = [(0, 2), (0, 5), (1, 2), (1, 3), (3, 4), (4, 5)]
    n = 4099
    cutoff = 0.25
    words = np.zeros((n, (len(edges) + 31) // 32), dtype=np.uint32)
    for edge, (a, b) in enumerate(edges):
        word, bit = divmod(edge, 32)
        words[[a, b], word] |= np.uint32(1 << bit)

    fps = [DataStructs.CreateFromBinaryText(row.tobytes()) for row in words[:active]]
    distances = np.array([
        DataStructs.BulkTanimotoSimilarity(fp, fps, returnDistance=True) for fp in fps
    ])
    expected = list(Butina.ClusterData(distances, active, 1 - cutoff, isDistData=True, reordering=False))
    expected.extend((row,) for row in range(n - 1, active - 1, -1))
    if not long_chain:
        assert expected[:3] == [(5, 0, 4), (3, 1), (2,)]

    fallback_calls = []
    sequential = resident._assign_kernel

    def observe_fallback(threads):
        fallback_calls.append(threads)
        return sequential(threads)

    monkeypatch.setattr(resident, "_assign_kernel", observe_fallback)
    result = butina_tanimoto_resident(words, cutoff, reordering=False)
    assert bool(fallback_calls) == long_chain
    assert result.clusters() == expected
    np.testing.assert_array_equal(np.asarray(result.centroids)[:len(expected)], [c[0] for c in expected])
    assert np.all(np.asarray(result.centroids)[len(expected):] == -1)
