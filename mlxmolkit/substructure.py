"""Batched molecular graph search with RDKit matching and Metal screening."""
from __future__ import annotations

from functools import cached_property, lru_cache

import mlx.core as mx
import numpy as np

def _pattern_words(fingerprints, rows, fp_size):
    from rdkit import DataStructs

    packed = b"".join(DataStructs.BitVectToBinaryText(fp) for fp in fingerprints)
    return mx.array(np.frombuffer(packed, dtype="<u4").reshape(rows, fp_size // 32))


@lru_cache(maxsize=1)
def _screen_kernel():
    return mx.fast.metal_kernel(
        name="rdkit_pattern_containment",
        input_names=["queries", "targets", "tile"],
        output_names=["matches"],
        source="""
uint target = thread_position_in_grid.x;
uint query = thread_position_in_grid.y;
if (target >= tile[1] || query >= queries_shape[0]) { return; }
uint width = queries_shape[1];
size_t a = (size_t)query * width;
size_t b = tile[0] + target;
uint total_targets = targets_shape[1];
bool possible = true;
for (uint w = 0; w < width; ++w) {
    if ((queries[a + w] & ~targets[(size_t)w * total_targets + b]) != 0u) {
        possible = false;
        break;
    }
}
matches[(size_t)query * tile[1] + target] = possible;
""",
    )


class SubstructLibrary:
    """Snapshot targets with optional RDKit pattern screening.

    Presence queries default to the native RDKit index, while atom-level
    queries default to Metal screening followed by exact RDKit matching.
    Set screen=False to use exhaustive matching with unsanitized inputs.
    """

    def __init__(self, targets, *, screen: bool = True, fingerprint_size: int = 2048):
        from rdkit.Chem import Mol, rdSubstructLibrary

        if (not isinstance(fingerprint_size, (int, np.integer))
                or fingerprint_size < 32 or fingerprint_size % 32):
            raise ValueError("fingerprint_size must be a positive multiple of 32")
        self._targets = tuple(Mol(target) for target in targets)
        self._fingerprint_size = int(fingerprint_size)
        self._holder = rdSubstructLibrary.PatternHolder(self._fingerprint_size) if screen else None
        if self._holder is not None:
            for target in self._targets:
                self._holder.AddMol(target)

    @cached_property
    def _patterns(self):
        count = len(self._targets)
        return mx.contiguous(_pattern_words(
            (self._holder.GetFingerprint(i) for i in range(count)), count, self._fingerprint_size,
        ).T)

    @cached_property
    def _rdkit_library(self):
        from rdkit.Chem import rdSubstructLibrary

        molecules = rdSubstructLibrary.MolHolder()
        for target in self._targets:
            molecules.AddMol(target)
        if self._holder is None:
            return rdSubstructLibrary.SubstructLibrary(molecules)
        return rdSubstructLibrary.SubstructLibrary(molecules, self._holder)

    def search(self, queries, *, mode: str = "matches", use_chirality: bool = False,
               uniquify: bool = True, max_matches: int = 1000, block_size: int = 2048,
               backend: str = "auto", num_threads: int = 1):
        """Return query rows in input order and target columns in library order.

        Modes are 'matches' (atom-index tuples), 'count', and 'has'.
        Counts and matches share the same per-pair cap. The 'rdkit' backend
        uses the native library with num_threads. The 'mlx' backend uses a
        Metal membership screen. 'auto' selects RDKit for presence queries.
        """
        from rdkit.Chem import SubstructMatchParameters

        if mode not in ("matches", "count", "has"):
            raise ValueError("mode must be 'matches', 'count', or 'has'")
        if backend not in ("auto", "rdkit", "mlx"):
            raise ValueError("backend must be 'auto', 'rdkit', or 'mlx'")
        for name, value in (("max_matches", max_matches), ("block_size", block_size), ("num_threads", num_threads)):
            minimum = -1 if name == "num_threads" else 1
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        params = SubstructMatchParameters()
        params.useChirality = use_chirality
        params.uniquify = uniquify
        params.maxMatches = int(max_matches)
        queries = tuple(queries)
        shape = (len(queries), len(self._targets))
        if mode == "has":
            output = np.zeros(shape, dtype=bool)
        elif mode == "count":
            output = np.zeros(shape, dtype=np.int64)
        else:
            output = [[()] * shape[1] for _ in queries]
        if not all(shape):
            return output

        if backend == "rdkit" or (backend == "auto" and mode == "has"):
            get_matches = self._rdkit_library.GetMatches
            for i, query in enumerate(queries):
                if not query.GetNumAtoms():
                    continue
                candidates = get_matches(query, params, int(num_threads), -1)
                if mode == "has":
                    output[i, list(candidates)] = True
                elif mode == "count":
                    for j in candidates:
                        output[i, j] = len(self._targets[j].GetSubstructMatches(query, params))
                else:
                    for j in candidates:
                        output[i][j] = self._targets[j].GetSubstructMatches(query, params)
            return output

        query_patterns = None
        patterns = None
        if self._holder is not None:
            query_patterns = _pattern_words(
                (self._holder.MakeFingerprint(query) for query in queries), shape[0], self._fingerprint_size,
            )
            patterns = self._patterns
        for row in range(0, shape[0], block_size):
            query_stop = min(row + block_size, shape[0])
            for col in range(0, shape[1], block_size):
                target_stop = min(col + block_size, shape[1])
                if query_patterns is None:
                    candidates = (range(col, target_stop) for _ in range(row, query_stop))
                else:
                    mask = _screen_kernel()(
                        inputs=[query_patterns[row:query_stop], patterns,
                                mx.array([col, target_stop - col], dtype=mx.uint32)],
                        grid=(target_stop - col, query_stop - row, 1),
                        threadgroup=(16, 16, 1),
                        output_shapes=[(query_stop - row, target_stop - col)],
                        output_dtypes=[mx.bool_], stream=mx.gpu,
                    )[0]
                    candidates = (np.flatnonzero(keep) + col for keep in np.asarray(mask))
                for i, candidate_row in enumerate(candidates, start=row):
                    query = queries[i]
                    if not query.GetNumAtoms():
                        continue
                    for j in candidate_row:
                        if mode == "has":
                            output[i, j] = self._targets[j].HasSubstructMatch(query, params)
                        else:
                            hits = self._targets[j].GetSubstructMatches(query, params)
                            if mode == "count":
                                output[i, j] = len(hits)
                            else:
                                output[i][j] = hits
        return output


def find_mcs_pairs(molecule_pairs, *, parameters=None):
    """Return RDKit MCSResult objects for explicit molecule pairs on CPU."""
    from rdkit.Chem import rdFMCS

    if parameters is None:
        parameters = rdFMCS.MCSParameters()
        parameters.Timeout = 10
    return [rdFMCS.FindMCS([left, right], parameters) for left, right in molecule_pairs]
