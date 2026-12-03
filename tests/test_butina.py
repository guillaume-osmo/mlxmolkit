import numpy as np
import mlx.core as mx
import pytest

from mlxmolkit.butina import (
    butina_from_neighbor_list_csr,
    butina_from_similarity_matrix,
    butina_tanimoto_mlx,
)
from mlxmolkit.fp_uint32 import fp_uint8_to_uint32
from mlxmolkit.fused_tanimoto_nlist import fused_neighbor_list_metal
from mlxmolkit.tanimoto_metal_u32 import tanimoto_matrix_metal_u32
from mlxmolkit.tanimoto_blockwise import tanimoto_neighbors_blockwise
from mlxmolkit.butina_metal import build_neighbor_list_metal

def test_butina_partition_and_no_dupes():
    rng = np.random.default_rng(0)
    N = 50
    x = rng.random((N, N), dtype=np.float32)
    sim = (x + x.T) / 2
    np.fill_diagonal(sim, 1.0)

    res = butina_from_similarity_matrix(sim, cutoff=0.8)
    all_idx = [i for c in res.clusters for i in c]
    assert len(all_idx) == N
    assert len(set(all_idx)) == N

def test_butina_csr_matches_dense():
    """butina_from_neighbor_list_csr gives same partition as butina_from_similarity_matrix."""
    rng = np.random.default_rng(42)
    N = 40
    sim = rng.random((N, N)).astype(np.float32)
    sim = (sim + sim.T) / 2
    np.fill_diagonal(sim, 1.0)
    cutoff = 0.7
    res_dense = butina_from_similarity_matrix(sim, cutoff=cutoff)
    # Build CSR by hand (same logic as GPU would)
    offsets = np.zeros((N + 1,), dtype=np.int32)
    for i in range(N):
        nbrs = [j for j in range(N) if i != j and sim[i, j] >= cutoff]
        offsets[i + 1] = offsets[i] + len(nbrs)
    indices = np.zeros((offsets[-1],), dtype=np.int32)
    for i in range(N):
        nbrs = [j for j in range(N) if i != j and sim[i, j] >= cutoff]
        indices[offsets[i] : offsets[i + 1]] = nbrs
    res_csr = butina_from_neighbor_list_csr(offsets, indices, N, cutoff=cutoff)
    all_dense = sorted([i for c in res_dense.clusters for i in c])
    all_csr = sorted([i for c in res_csr.clusters for i in c])
    assert all_dense == all_csr
    assert len(res_dense.clusters) == len(res_csr.clusters)


def test_butina_tanimoto_mlx_runs():
    """Full pipeline (nvMolKit-style): fp uint8 -> Tanimoto Metal u32 -> neighbor list -> Butina Python."""
    rng = np.random.default_rng(2)
    N = 50
    nbytes = 128  # 1024 bits
    fp = rng.integers(0, 256, size=(N, nbytes), dtype=np.uint8)
    res = butina_tanimoto_mlx(mx.array(fp), cutoff=0.6)
    assert sum(len(c) for c in res.clusters) == N


def test_fused_matches_nonfused():
    """Fused Tanimoto->CSR gives identical neighbor lists as separate Tanimoto + threshold."""
    rng = np.random.default_rng(10)
    N = 200
    nbytes = 128
    cutoff = 0.4
    fp_u8 = rng.integers(0, 256, size=(N, nbytes), dtype=np.uint8)
    fp_u32 = fp_uint8_to_uint32(mx.array(fp_u8))

    sim = tanimoto_matrix_metal_u32(fp_u32)
    mx.eval(sim)
    offsets_ref, indices_ref = build_neighbor_list_metal(sim, cutoff)
    offsets_fused, indices_fused = fused_neighbor_list_metal(fp_u32, cutoff)

    np.testing.assert_array_equal(np.diff(offsets_ref), np.diff(offsets_fused))
    for i in range(N):
        ref_set = set(indices_ref[offsets_ref[i]:offsets_ref[i + 1]].tolist())
        fused_set = set(indices_fused[offsets_fused[i]:offsets_fused[i + 1]].tolist())
        assert ref_set == fused_set, f"Row {i}: ref={ref_set} fused={fused_set}"


def test_fused_butina_end_to_end():
    """Fused pipeline produces valid partition."""
    rng = np.random.default_rng(11)
    N = 100
    nbytes = 128
    fp_u8 = rng.integers(0, 256, size=(N, nbytes), dtype=np.uint8)
    fp_u32 = fp_uint8_to_uint32(mx.array(fp_u8))
    offsets, indices = fused_neighbor_list_metal(fp_u32, 0.4)
    res = butina_from_neighbor_list_csr(offsets, indices, N, 0.4)
    all_idx = [i for c in res.clusters for i in c]
    assert len(all_idx) == N
    assert len(set(all_idx)) == N


def test_native_metal_matches_mlx():
    """Native Metal (.metallib) gives identical results to MLX compiled and JIT."""
    from mlxmolkit.native_metal import fused_neighbor_list_native

    rng = np.random.default_rng(99)
    for N in [100, 500, 2000]:
        nbytes = 128
        nwords = 32
        cutoff = 0.4
        fp_u8 = rng.integers(0, 256, size=(N, nbytes), dtype=np.uint8)
        fp_u32_np = fp_u8.view(np.uint32).reshape(N, nwords)
        fp_u32_mx = fp_uint8_to_uint32(mx.array(fp_u8))

        off_native, idx_native, _ = fused_neighbor_list_native(fp_u32_np, cutoff)
        off_compiled, idx_compiled = fused_neighbor_list_metal(fp_u32_mx, cutoff, compiled=True)
        off_jit, idx_jit = fused_neighbor_list_metal(fp_u32_mx, cutoff, compiled=False)

        np.testing.assert_array_equal(
            np.diff(off_native), np.diff(off_compiled),
            err_msg=f"N={N}: native vs compiled counts differ",
        )
        np.testing.assert_array_equal(
            np.diff(off_native), np.diff(off_jit),
            err_msg=f"N={N}: native vs JIT counts differ",
        )
        for i in range(N):
            s_nat = set(idx_native[off_native[i]:off_native[i+1]].tolist())
            s_comp = set(idx_compiled[off_compiled[i]:off_compiled[i+1]].tolist())
            s_jit = set(idx_jit[off_jit[i]:off_jit[i+1]].tolist())
            assert s_nat == s_comp, f"N={N} row {i}: native != compiled"
            assert s_nat == s_jit, f"N={N} row {i}: native != JIT"


# ---------------------------------------------------------------------------
# Tests for the blockwise divide-and-conquer path (large N memory fix)
# ---------------------------------------------------------------------------

def test_blockwise_matches_fused():
    """Blockwise tiled Metal kernel produces identical neighbors as fused kernel."""
    rng = np.random.default_rng(42)
    N = 500
    nbytes = 256
    cutoff = 0.35
    fp_u8 = rng.integers(0, 256, size=(N, nbytes), dtype=np.uint8)
    fp_u32 = fp_uint8_to_uint32(mx.array(fp_u8))

    off_fused, idx_fused = fused_neighbor_list_metal(fp_u32, cutoff)
    off_bw, idx_bw = tanimoto_neighbors_blockwise(fp_u32, cutoff, block_size=128)

    for i in range(N):
        s_fused = set(idx_fused[off_fused[i]:off_fused[i + 1]].tolist())
        s_bw = set(idx_bw[off_bw[i]:off_bw[i + 1]].tolist())
        assert s_fused == s_bw, f"Row {i}: fused has {len(s_fused)} nbrs, blockwise has {len(s_bw)}"


def test_blockwise_small_blocks():
    """Blockwise path works correctly with very small block sizes (stress-tests tiling)."""
    rng = np.random.default_rng(99)
    N = 100
    nbytes = 128
    cutoff = 0.3
    fp_u8 = rng.integers(0, 256, size=(N, nbytes), dtype=np.uint8)
    fp_u32 = fp_uint8_to_uint32(mx.array(fp_u8))

    off_ref, idx_ref = fused_neighbor_list_metal(fp_u32, cutoff)
    off_bw, idx_bw = tanimoto_neighbors_blockwise(fp_u32, cutoff, block_size=17)

    for i in range(N):
        s_ref = set(idx_ref[off_ref[i]:off_ref[i + 1]].tolist())
        s_bw = set(idx_bw[off_bw[i]:off_bw[i + 1]].tolist())
        assert s_ref == s_bw, f"Row {i} mismatch"


def test_blockwise_butina_partition():
    """Blockwise path through butina_tanimoto_mlx produces valid partition."""
    rng = np.random.default_rng(77)
    N = 200
    nbytes = 256
    fp_u8 = rng.integers(0, 256, size=(N, nbytes), dtype=np.uint8)
    fp = mx.array(fp_u8)
    res = butina_tanimoto_mlx(fp, cutoff=0.4)
    all_idx = [i for c in res.clusters for i in c]
    assert len(all_idx) == N, f"Expected {N} molecules, got {len(all_idx)}"
    assert len(set(all_idx)) == N, "Duplicate molecule in clusters"


@pytest.mark.slow
def test_blockwise_large_n_memory():
    """Memory-bounded clustering at N=2000 with small block_size."""
    rng = np.random.default_rng(150)
    N = 2000
    nbytes = 256
    cutoff = 0.4
    fp_u8 = rng.integers(0, 256, size=(N, nbytes), dtype=np.uint8)
    fp_u32 = fp_uint8_to_uint32(mx.array(fp_u8))

    off_bw, idx_bw = tanimoto_neighbors_blockwise(fp_u32, cutoff, block_size=64)
    res = butina_from_neighbor_list_csr(off_bw, idx_bw, N, cutoff)

    all_idx = [i for c in res.clusters for i in c]
    assert len(all_idx) == N
    assert len(set(all_idx)) == N
    assert len(res.clusters) > 0

    off_fused, idx_fused = fused_neighbor_list_metal(fp_u32, cutoff)
    assert off_bw[-1] == off_fused[-1], (
        f"Edge count mismatch: blockwise={off_bw[-1]} fused={off_fused[-1]}"
    )


# ---------------------------------------------------------------------------
# RDKit parity
# ---------------------------------------------------------------------------

def _rdkit_cluster(dist_matrix, n, thresh, reordering):
    from rdkit.ML.Cluster import Butina
    return [tuple(int(x) for x in c) for c in
            Butina.ClusterData(dist_matrix, n, thresh, isDistData=True,
                               reordering=reordering)]


@pytest.mark.parametrize("reordering", [False, True])
def test_greedy_matches_rdkit_exactly(reordering):
    """The greedy step reproduces RDKit tuple-for-tuple, given the same graph.

    Distances are exactly 0.0 or 1.0 with a 0.5 threshold, so the neighbor
    graph is unambiguous and this isolates the greedy from any float
    thresholding question.
    """
    rng = np.random.default_rng(7)
    N = 300
    adj = rng.random((N, N)) < 0.02
    adj = adj | adj.T
    np.fill_diagonal(adj, False)

    dist = np.where(adj, 0.0, 1.0)
    np.fill_diagonal(dist, 0.0)

    offsets = np.zeros(N + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(adj.sum(axis=1))
    indices = np.concatenate([np.flatnonzero(adj[i]) for i in range(N)]).astype(np.int64)

    ours = butina_from_neighbor_list_csr(
        offsets, indices, N, cutoff=0.5, reordering=reordering
    ).clusters
    theirs = _rdkit_cluster(dist, N, 0.5, reordering)

    assert ours == theirs


def _graded_fingerprints(seed=3, N=400, nbits=1024, nset=80, k=8, restart=50):
    """Fingerprints with graded, overlapping similarity.

    A random walk that flips ``k`` bits per step and restarts every
    ``restart`` molecules -- several connected components with genuinely
    overlapping neighborhoods, which is what makes the centroid choice (and
    therefore the tie-break) observable.  Uniform-random fingerprints will not
    do: at any useful cutoff they have no edges at all.
    """
    rng = np.random.default_rng(seed)
    bits = np.zeros((N, nbits), dtype=np.uint8)
    cur = None
    for i in range(N):
        if cur is None or i % restart == 0:
            cur = np.zeros(nbits, dtype=np.uint8)
            cur[rng.choice(nbits, nset, replace=False)] = 1
        else:
            cur = cur.copy()
            cur[rng.choice(nbits, k, replace=False)] ^= 1
        bits[i] = cur
    return np.packbits(bits, axis=1, bitorder="little")


@pytest.mark.parametrize("reordering", [False, True])
def test_butina_tanimoto_mlx_matches_rdkit(reordering):
    """Full GPU pipeline reproduces RDKit tuple-for-tuple.

    The cutoff is deliberately not a short decimal: pairs whose exact Tanimoto
    equals the cutoff are the one case where the two sides legitimately differ
    (RDKit tests ``1 - sim <= distThresh`` in double, which rejects an exact
    hit; we test ``sim >= cutoff``, which accepts it).
    """
    from rdkit import DataStructs
    from rdkit.DataStructs import cDataStructs

    fp_u8 = _graded_fingerprints()
    N = fp_u8.shape[0]

    bits = np.unpackbits(fp_u8, axis=1, bitorder="little")
    ebvs = []
    for row in bits:
        bv = cDataStructs.ExplicitBitVect(bits.shape[1])
        bv.SetBitsFromList([int(j) for j in np.flatnonzero(row)])
        ebvs.append(bv)

    cutoff = 0.6180339887
    dist = np.zeros((N, N))
    for i in range(N):
        dist[i] = 1.0 - np.asarray(DataStructs.BulkTanimotoSimilarity(ebvs[i], ebvs))

    ours = butina_tanimoto_mlx(
        mx.array(fp_u8), cutoff=cutoff, reordering=reordering
    ).clusters
    theirs = _rdkit_cluster(dist, N, 1.0 - cutoff, reordering)

    # Guard against a vacuous fixture: this must be real clustering work.
    assert max(len(c) for c in ours) > 5
    assert sum(len(c) == 1 for c in ours) > 0
    assert ours == theirs


def test_explicit_tiling_and_fingerprints_wider_than_threadgroup_storage():
    words = np.zeros((3, 71), dtype=np.uint32)
    words[:, -1] = [1, 3, 6]
    expected = ([0, 1, 2, 2], [1, 0])
    for actual in (fused_neighbor_list_metal(mx.array(words), np.float32(0.5), compiled=False),
                   tanimoto_neighbors_blockwise(mx.array(words), np.float32(0.5), block_size=2)):
        for got, ref in zip(actual, expected):
            np.testing.assert_array_equal(got, ref)
    fingerprints = mx.array(words.view(np.uint8))
    result = butina_tanimoto_mlx(fingerprints, 0.5, block_size=2)
    assert result.clusters == [(1, 0), (2,)]
    with pytest.raises(ValueError, match="block_size"):
        butina_tanimoto_mlx(fingerprints, 0.5, block_size=0)


def test_empty_fingerprints_and_large_csr_offsets():
    from mlxmolkit.fused_tanimoto_nlist import _csr_offsets

    empty = mx.zeros((0, 71), dtype=mx.uint32)
    for kernel in (fused_neighbor_list_metal, tanimoto_neighbors_blockwise):
        offsets, indices = kernel(empty, 0.25)
        np.testing.assert_array_equal(offsets, [0])
        assert len(indices) == 0
    assert not butina_tanimoto_mlx(mx.zeros((0, 4), dtype=mx.uint8), 0.25).clusters
    counts = np.array([np.iinfo(np.int32).max, 7], dtype=np.int32)
    offsets = _csr_offsets(counts)
    assert offsets.dtype == np.int64
    np.testing.assert_array_equal(offsets, [0, 2147483647, 2147483654])
