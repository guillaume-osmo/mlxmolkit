"""Validate and time the fingerprints batch against RDKit."""
from __future__ import annotations

import argparse
import platform
from statistics import median
from time import perf_counter

import mlx.core as mx
import numpy as np
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator
from mlxmolkit import FingerprintSearchIndex, morgan_fingerprints_mlx

def _time(fn, repeats):
    fn()
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        value = fn()
        samples.append(perf_counter() - start)
    return median(samples) * 1000, value


def _equal(actual, expected):
    np.testing.assert_array_equal(actual, expected)


def _close(atol, rtol=0):
    return lambda a, b: np.testing.assert_allclose(a, b, atol=atol, rtol=rtol)


def _report(name, method, reference, compare, repeats):
    # Fail before publishing a timing for a non-equivalent result.
    compare(method(), reference())
    reference_ms, expected = _time(reference, repeats)
    method_ms, actual = _time(method, repeats)
    compare(actual, expected)
    print(f"| {name} | {reference_ms:.3f} | {method_ms:.3f} | pass |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--molecules", type=int, default=192)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.molecules < 16 or args.repeats < 1:
        parser.error("need at least 16 molecules and one repeat")
    smiles = [
        prefix + core + suffix
        for core in [*(("C" * n) for n in range(2, 12)), "c1ccc({})cc1".format("CC"), "C1CCCCC1"]
        for prefix in ("", "F", "Cl", "N", "O", "CO")
        for suffix in ("", "O", "N", "F", "Cl", "C(=O)O", "C#N")
    ]
    pool = []
    used = set()
    with rdBase.BlockLogs():
        for smi in smiles:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            canonical = Chem.MolToSmiles(mol)
            if canonical not in used:
                pool.append(mol)
                used.add(canonical)
    mols = pool[:args.molecules]
    count = len(mols)
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    fps = list(generator.GetFingerprints(mols))

    def cpu_morgan():
        packed = b"".join(DataStructs.BitVectToBinaryText(fp) for fp in generator.GetFingerprints(mols))
        return np.frombuffer(packed, dtype=np.uint32).reshape(count, 64)

    words = morgan_fingerprints_mlx(mols)
    index = FingerprintSearchIndex(words)
    query_count = min(24, count)

    def cpu_topk():
        scores = np.array([DataStructs.BulkTanimotoSimilarity(fp, fps) for fp in fps[:query_count]])
        order = np.argsort(-scores, kind="stable", axis=1)[:, :8]
        return np.take_along_axis(scores, order, axis=1), order

    def compare_topk(actual, expected):
        _close(1e-12)(actual[0], expected[0])
        _equal(actual[1], expected[1])

    print(f"RDKit {rdBase.rdkitVersion}, MLX {mx.__version__}, {platform.platform()}.")
    print(f"{count} unique molecules, median of {args.repeats} warm runs.")
    print("| Case | RDKit (ms) | MLXMolKit (ms) | Agreement |")
    print("| --- | ---: | ---: | --- |")
    rows = [
        ("Morgan generation and packing", lambda: np.asarray(morgan_fingerprints_mlx(mols)), cpu_morgan, _equal),
        ("Exact Tanimoto top-8", lambda: index.search(words[:query_count], 8), cpu_topk, compare_topk),
    ]
    for name, method, reference, compare in rows:
        _report(name, method, reference, compare, args.repeats)


if __name__ == "__main__":
    main()
