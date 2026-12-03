"""Validate and time the conformers batch against RDKit."""
from __future__ import annotations

import argparse
import platform
from statistics import median
from time import perf_counter

import mlx.core as mx
import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem, rdDistGeom, TorsionFingerprints
from mlxmolkit import (
    ForcefieldJob,
    conformer_rmsd_matrix_mlx,
    embed_conformers_rdkit,
    optimize_forcefield_batch,
    torsion_fingerprint_deviation,
)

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
    geometry = embed_conformers_rdkit([template], count=16, seed=37)[0]
    ids = geometry.conformer_ids
    mol = geometry.molecule
    coords = geometry.coordinates
    forcefield_mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    AllChem.EmbedMolecule(forcefield_mol, randomSeed=37)
    forcefield_job = ForcefieldJob(forcefield_mol)

    def cpu_uff():
        copy = Chem.Mol(forcefield_mol)
        field = AllChem.UFFGetMoleculeForceField(copy)
        field.Minimize(maxIts=400)
        return field.CalcEnergy()

    def fire_uff():
        result = optimize_forcefield_batch([forcefield_job], model="UFF", minimizer="fire", max_iters=400)[0]
        if not result.converged:
            raise AssertionError("FIRE fixture failed to converge under the configured iteration cap")
        return result.energy

    def cpu_rmsd():
        return np.asarray(AllChem.GetConformerRMSMatrix(Chem.Mol(mol)))

    def mlx_rmsd():
        out = conformer_rmsd_matrix_mlx(coords, alignment="first-conformer")
        return np.asarray(out)[np.tril_indices(len(ids), -1)]

    def rdkit_v4():
        source = Chem.Mol(template)
        params = rdDistGeom.ETKDGv4()
        params.randomSeed = 29
        params.pruneRmsThresh = 0.2
        params.useLegacyImplementation = False
        conformers = rdDistGeom.EmbedMultipleConfs(source, 8, params)
        return np.stack([source.GetConformer(conf_id).GetPositions() for conf_id in conformers])

    print(f"RDKit {rdBase.rdkitVersion}, MLX {mx.__version__}, {platform.platform()}.")
    print(f"{len(ids)} conformers, median of {args.repeats} warm runs.")
    print("| Case | RDKit (ms) | MLXMolKit (ms) | Agreement |")
    print("| --- | ---: | ---: | --- |")
    rows = [
        ("First-conformer RMSD", mlx_rmsd, cpu_rmsd, _close(3e-6)),
        ("Torsion fingerprint deviation", lambda: torsion_fingerprint_deviation(mol),
         lambda: TorsionFingerprints.GetTFDMatrix(mol), _close(5e-7)),
        ("UFF FIRE, final energy", fire_uff, cpu_uff, _close(2e-5)),
    ]
    if hasattr(rdDistGeom, "ETKDGv4"):
        rows.append((
            "ETKDGv4 with pruning and all-in-one, RDKit backend",
            lambda: embed_conformers_rdkit([template], count=8, variant="ETKDGv4", seed=29, all_in_one=True,
                                            prune_rms_threshold=0.2)[0].coordinates,
            rdkit_v4, _equal,
        ))
    for name, method, reference, compare in rows:
        _report(name, method, reference, compare, args.repeats)


if __name__ == "__main__":
    main()
