"""Validate and time the clustering batch against RDKit."""
from __future__ import annotations

import argparse
import platform
from statistics import median
from time import perf_counter

import mlx.core as mx
import numpy as np
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator
from rdkit.ML.Cluster import Butina

from mlxmolkit import butina_tanimoto_device, butina_tanimoto_resident


def _time(run, repeats, *, warm=True):
    if warm:
        run()
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        value = run()
        samples.append(perf_counter() - start)
    return median(samples) * 1000, value


def _fixture(limit):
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
    mols = pool[:limit]
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    fps = generator.GetFingerprints(mols)
    packed = b"".join(DataStructs.BitVectToBinaryText(fp) for fp in fps)
    return np.frombuffer(packed, dtype="<u4").reshape(len(mols), 64)


def _rdkit_butina(fingerprints, cutoff, reordering):
    size = len(fingerprints)
    distances = np.zeros((size, size), np.float64)
    for row, fp in enumerate(fingerprints):
        distances[row, :row] = DataStructs.BulkTanimotoSimilarity(fp, fingerprints[:row], returnDistance=True)
    for start in range(0, size, 512):
        rows = slice(start, start + 512)
        distances[:start, rows] = distances[rows, :start].T
        block = distances[rows, rows]
        block += block.T
    return Butina.ClusterData(distances, size, 1 - cutoff, isDistData=True, reordering=reordering)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--molecules", type=int, default=192)
    parser.add_argument("--packed", help="Optional .npy matrix of packed uint32 fingerprints")
    parser.add_argument("--cutoff", type=float, default=0.4321)
    parser.add_argument("--reordering", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--rdkit-repeats", type=int, default=1)
    args = parser.parse_args()
    if args.molecules < 16 or min(args.repeats, args.rdkit_repeats) < 1:
        parser.error("need at least 16 molecules and one repeat")
    if not 0 <= args.cutoff <= 1:
        parser.error("cutoff must be in [0, 1]")

    words = np.load(args.packed, allow_pickle=False)[:args.molecules] if args.packed else _fixture(args.molecules)
    if words.ndim != 2 or words.dtype != np.uint32 or not all(words.shape):
        parser.error("expected a nonempty two-dimensional matrix of packed uint32 fingerprints")
    fingerprints = [DataStructs.CreateFromBinaryText(row.tobytes()) for row in words]
    packed = mx.array(words)
    mx.eval(packed)
    print(f"RDKit {rdBase.rdkitVersion}, MLX {mx.__version__}, {platform.platform()}.")
    print(f"{len(words)} fingerprints at cutoff {args.cutoff}, reordering={args.reordering}, {args.repeats} warm Metal runs.", flush=True)
    reference_ms, expected = _time(
        lambda: _rdkit_butina(fingerprints, args.cutoff, args.reordering), args.rdkit_repeats, warm=False,
    )
    print(f"RDKit: {reference_ms:.3f} ms, {len(expected)} ordered clusters.", flush=True)
    for label, method in (
        ("CSR neighbors", butina_tanimoto_device),
        ("Metal-resident packed neighbors", butina_tanimoto_resident),
    ):
        def cluster():
            result = tuple(method(packed, args.cutoff, reordering=args.reordering).clusters())
            if result != expected:
                raise AssertionError(f"{label} differs from RDKit")
            return result

        elapsed_ms, _ = _time(cluster, args.repeats)
        print(f"{label}: {elapsed_ms:.3f} ms, exact RDKit agreement.", flush=True)


if __name__ == "__main__":
    main()
