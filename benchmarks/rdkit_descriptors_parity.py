"""Validate and time the descriptors batch against RDKit."""
from __future__ import annotations

import argparse
import platform
from statistics import median
from time import perf_counter

import mlx.core as mx
import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem, rdMolDescriptors
from mlxmolkit import Property3D, calc_3d_properties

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
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("need at least one repeat")
    template = Chem.AddHs(Chem.MolFromSmiles("CCCOCCO"))
    mol = Chem.Mol(template)
    ids = list(AllChem.EmbedMultipleConfs(mol, 16, randomSeed=37))
    requested = [Property3D.PMI1, Property3D.PMI2, Property3D.PMI3,
                 Property3D.NPR1, Property3D.NPR2, Property3D.RADIUS_OF_GYRATION,
                 Property3D.ASPHERICITY, Property3D.SPHEROCITY_INDEX]

    def properties(backend):
        data = calc_3d_properties([mol], requested, backend=backend)[0]
        return np.array([[data[conf_id][descriptor.value] for descriptor in requested] for conf_id in ids])

    def direct_properties():
        values = []
        for conf_id in ids:
            values.append([
                getattr(rdMolDescriptors, "Calc" + prop.value)(mol, confId=conf_id) for prop in requested
            ])
        return np.asarray(values)

    print(f"RDKit {rdBase.rdkitVersion}, MLX {mx.__version__}, {platform.platform()}.")
    print(f"{len(ids)} conformers, median of {args.repeats} warm runs.")
    print("| Case | RDKit (ms) | MLXMolKit (ms) | Agreement |")
    print("| --- | ---: | ---: | --- |")
    rows = [
        ("Batch RDKit conformer moments", lambda: properties("rdkit"), direct_properties, _equal),
        ("Metal conformer moments", lambda: properties("mlx"), direct_properties, _close(2e-6, 3e-6)),
    ]
    for name, method, reference, compare in rows:
        _report(name, method, reference, compare, args.repeats)


if __name__ == "__main__":
    main()
