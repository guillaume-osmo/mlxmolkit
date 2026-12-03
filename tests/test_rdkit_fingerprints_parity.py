import numpy as np
import pytest
from rdkit import Chem, DataStructs

from mlxmolkit import FingerprintSearchIndex, iter_fingerprint_similarity_blocks


def _rdkit_fps(words):
    return [DataStructs.CreateFromBitString("".join(map(str, row)))
            for row in np.unpackbits(words.view(np.uint8), axis=1, bitorder="little")]


@pytest.mark.parametrize("metric", ["tanimoto", "cosine"])
def test_search_matches_rdkit_with_ties_and_padding(metric):
    a = np.array([[0], [1], [3], [0], [3], [9], [255]], dtype=np.uint32)
    index = FingerprintSearchIndex(a, metric=metric, block_size=2)
    fps = _rdkit_fps(a)
    similarities = DataStructs.TanimotoSimilarity if metric == "tanimoto" else DataStructs.CosineSimilarity
    for queries, threshold in ((None, 0.2), (a[[1, 3, 4]], 0.0)):
        scores, indices = index.search(queries, 9, threshold)
        query_fps = fps if queries is None else _rdkit_fps(queries)
        for i, q in enumerate(query_fps):
            hits = []
            for j, fp in enumerate(fps):
                if queries is None and i == j:
                    continue
                if not q.GetNumOnBits() and not fp.GetNumOnBits():
                    score = 0.0
                elif metric == "cosine" and not (q.GetNumOnBits() and fp.GetNumOnBits()):
                    score = 0.0
                else:
                    score = similarities(q, fp)
                if score >= threshold:
                    hits.append((score, j))
            hits.sort(key=lambda hit: (-hit[0], hit[1]))
            np.testing.assert_array_equal(indices[i, :len(hits)], [j for _, j in hits])
            np.testing.assert_allclose(scores[i, :len(hits)], [s for s, _ in hits])
            assert (indices[i, len(hits):] == -1).all()
            assert np.isnan(scores[i, len(hits):]).all()
    assert index.search(a[:0], 2)[0].shape == (0, 2)
    assert FingerprintSearchIndex(a[:0]).search(a, 2)[1].tolist() == [[-1, -1]] * len(a)


def test_packed_cosine_iterates_rectangular_tiles():
    words = np.array([[0], [3], [7], [8], [15]], dtype=np.uint32)
    actual = np.empty((3, 5))
    for rows, cols, block in iter_fingerprint_similarity_blocks(words[:3], words, metric="cosine", block_size=2):
        actual[rows, cols] = np.asarray(block)
    fps = _rdkit_fps(words)
    expected = [
        [DataStructs.CosineSimilarity(a, b) if a.GetNumOnBits() and b.GetNumOnBits() else 0.0 for b in fps]
        for a in fps[:3]
    ]
    np.testing.assert_allclose(actual, expected, atol=1e-7)


def test_morgan_metal_folding_matches_rdkit_with_chirality_and_odd_sizes():
    from rdkit.Chem import rdFingerprintGenerator
    from mlxmolkit import morgan_fingerprints_mlx

    mols = [Chem.MolFromSmiles(s) for s in ("", "CCO", "C[C@H](O)F", "C[C@@H](O)F", "[13CH3]C",
                                          "C1=CC(Cl)=CC=C1")] * 12
    for nbits in (127, 2048):
        generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=nbits, includeChirality=True)
        expected = np.empty((len(mols), nbits), dtype=np.uint8)
        for row, fp in zip(expected, generator.GetFingerprints(mols)):
            DataStructs.ConvertToNumpyArray(fp, row)
        words = np.asarray(morgan_fingerprints_mlx(mols, nbits=nbits))
        bits = np.unpackbits(words.view(np.uint8), axis=1, bitorder="little")
        np.testing.assert_array_equal(bits[:, :nbits], expected)
        assert not bits[:, nbits:].any()


def test_search_pruning_preserves_exact_neighbors():
    rng = np.random.default_rng(19)
    words = rng.integers(0, 2**32, size=(253, 2), dtype=np.uint32)
    words[::3, :] = 0
    for metric in ("tanimoto", "cosine"):
        index = FingerprintSearchIndex(words, metric, block_size=140)
        unpruned = index.search(None, 4, threshold=0.7, prune=False)
        pruned = index.search(None, 4, threshold=0.7)
        for expected, actual in zip(unpruned, pruned):
            np.testing.assert_array_equal(expected, actual)


def test_atom_atom_path_similarity_matches_published_hand_calculations():
    from mlxmolkit import aap_similarity

    ethane, propane, methanol = [Chem.MolFromSmiles(s) for s in ("CC", "CCC", "CO")]
    assert aap_similarity(ethane, propane, max_path_length=1) == pytest.approx(1 / 2)
    assert aap_similarity(ethane, methanol, max_path_length=1) == pytest.approx(1 / 11)
    aromatic = Chem.MolFromSmiles("c1ccncc1")
    assert aap_similarity(aromatic, aromatic) == pytest.approx(1.0)
