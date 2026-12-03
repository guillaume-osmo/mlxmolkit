"""Validate and time the graph search batch against RDKit."""
from __future__ import annotations

import argparse
import platform
from statistics import median
from time import perf_counter

import mlx.core as mx
import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import rdSubstructLibrary
from mlxmolkit import SubstructLibrary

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
    queries = [Chem.MolFromSmarts(s) for s in (
        "[$(C=O)]", "c1ccccc1", "[#6;r6]", "[NX3;H2]", "[#17]", "C#N", "[OX2;H1]", "[#6;!R]-[#9]",
    )]
    library = SubstructLibrary(mols)
    rdkit_library = rdSubstructLibrary.SubstructLibrary(rdSubstructLibrary.MolHolder(), rdSubstructLibrary.PatternHolder())
    for mol in mols:
        rdkit_library.AddMol(mol)

    def cpu_has_library():
        hits = np.zeros((len(queries), count), dtype=bool)
        for i, query in enumerate(queries):
            matches = rdkit_library.GetMatches(query, useChirality=True, numThreads=1, maxResults=-1)
            hits[i, list(matches)] = True
        return hits

    def cpu_has():
        return np.array([[mol.HasSubstructMatch(query, useChirality=True) for mol in mols] for query in queries])

    print(f"RDKit {rdBase.rdkitVersion}, MLX {mx.__version__}, {platform.platform()}.")
    print(f"{count} unique molecules, median of {args.repeats} warm runs.")
    print("| Case | RDKit (ms) | MLXMolKit (ms) | Agreement |")
    print("| --- | ---: | ---: | --- |")
    rows = [
        ("SMARTS presence, exhaustive RDKit",
         lambda: library.search(queries, mode="has", use_chirality=True), cpu_has, _equal),
        ("SMARTS presence, RDKit PatternHolder",
         lambda: library.search(queries, mode="has", use_chirality=True), cpu_has_library, _equal),
        ("SMARTS presence, Metal screen",
         lambda: library.search(queries, mode="has", use_chirality=True, backend="mlx"), cpu_has_library, _equal),
    ]
    for name, method, reference, compare in rows:
        _report(name, method, reference, compare, args.repeats)


if __name__ == "__main__":
    main()
