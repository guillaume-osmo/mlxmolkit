"""Reproduce the ETKDGv2 conformer quality comparison with current RDKit."""
from __future__ import annotations

import argparse
import json

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import rdDistGeom, rdForceFieldHelpers, rdMolAlign

from mlxmolkit import generate_conformers_nk
from mlxmolkit.mmff_minimize import mmff_minimize_nk
from mlxmolkit.mmff_params import extract_mmff_params


MOLECULES = (
    ("Benzene", "c1ccccc1"),
    ("Aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
    ("(R)-Ibuprofen", "CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1"),
    ("(S)-Ibuprofen", "CC(C)Cc1ccc([C@H](C)C(=O)O)cc1"),
    ("Acetaminophen", "CC(=O)Nc1ccc(O)cc1"),
)
MMFF_ITERS = 1000


def _with_coordinates(template, positions):
    mol = Chem.Mol(template)
    mol.RemoveAllConformers()
    for xyz in positions:
        conf = Chem.Conformer(mol.GetNumAtoms())
        conf.SetPositions(np.asarray(xyz, dtype=np.float64))
        mol.AddConformer(conf, assignId=True)
    return mol


def _validate_stereo(template, mol):
    expected = dict(Chem.FindMolChiralCenters(template))
    if not expected:
        return
    copy = Chem.Mol(mol)
    for conf in copy.GetConformers():
        Chem.AssignStereochemistryFrom3D(copy, confId=conf.GetId(), replaceExistingTags=True)
        actual = dict(Chem.FindMolChiralCenters(copy))
        if any(actual.get(index) != label for index, label in expected.items()):
            raise RuntimeError(f"Conformer {conf.GetId()} changed the specified stereochemistry")


def _rdkit_starts(template, count, seed):
    mol = Chem.Mol(template)
    params = rdDistGeom.ETKDGv2()
    params.randomSeed = seed
    if len(rdDistGeom.EmbedMultipleConfs(mol, count, params)) != count:
        raise RuntimeError(f"RDKit did not generate {count} conformers")
    return mol


def _rdkit_optimize(starts):
    mol = Chem.Mol(starts)
    status = rdForceFieldHelpers.MMFFOptimizeMoleculeConfs(mol, numThreads=1, maxIters=MMFF_ITERS)
    if any(code != 0 for code, _ in status):
        raise RuntimeError("RDKit did not converge within the benchmark iteration budget")
    return mol


def _energies(mol):
    props = rdForceFieldHelpers.MMFFGetMoleculeProperties(mol)
    return np.array([
        rdForceFieldHelpers.MMFFGetMoleculeForceField(mol, props, confId=conf.GetId()).CalcEnergy()
        for conf in mol.GetConformers()
    ])


def _rmsd(probe, ref, atom_maps, pairs):
    return np.array([
        rdMolAlign.GetBestAlignmentTransform(probe, ref, i, j, map=atom_maps, reflect=False)[0]
        for i, j in pairs
    ])


def _benchmark(smiles, count, seeds):
    heavy = Chem.MolFromSmiles(smiles)
    template = Chem.AddHs(heavy)
    atom_maps = [list(enumerate(match)) for match in heavy.GetSubstructMatches(
        heavy, uniquify=False, useChirality=True,
    )]
    independent = [(i, j) for i in range(count) for j in range(count)]
    paired = [(i, i) for i in range(count)]
    pre, post, reverse, rdkit_control = [], [], [], []
    energy_gap, same_start_rmsd, same_start_energy = [], [], []
    for seed in seeds:
        reference = _rdkit_starts(template, count, seed)
        reference_final = _rdkit_optimize(reference)
        control_final = _rdkit_optimize(_rdkit_starts(template, count, seed + 1))
        poses = generate_conformers_nk([smiles], count, variant="ETKDGv2", seed=seed).molecules[0].positions_3d
        if len(poses) != count:
            raise RuntimeError(f"Metal returned {len(poses)} of {count} conformers")
        probe = _with_coordinates(template, poses)
        xyz, _, _ = mmff_minimize_nk(
            [extract_mmff_params(probe)], [count], np.asarray(poses).ravel(), max_iters=MMFF_ITERS,
        )
        probe_final = _with_coordinates(template, xyz.reshape(count, -1, 3))
        paired_final = _rdkit_optimize(probe)
        for mol in (reference, reference_final, control_final, probe, probe_final, paired_final):
            _validate_stereo(template, mol)

        probe_e = _energies(probe_final)
        ref_e = _energies(reference_final)
        ref_paired_e = _energies(paired_final)
        heavy_probe = Chem.RemoveHs(probe_final)
        heavy_ref = Chem.RemoveHs(reference_final)
        before = _rmsd(Chem.RemoveHs(probe), Chem.RemoveHs(reference), atom_maps, independent)
        after = _rmsd(heavy_probe, heavy_ref, atom_maps, independent).reshape(count, count)
        control = _rmsd(Chem.RemoveHs(control_final), heavy_ref, atom_maps, independent)
        pre.extend(before.reshape(count, count).min(axis=1))
        post.extend(after.min(axis=1))
        reverse.extend(after.min(axis=0))
        rdkit_control.extend(control.reshape(count, count).min(axis=1))
        energy_gap.extend(np.abs(probe_e - ref_e[after.argmin(axis=1)]))
        same_start_rmsd.extend(_rmsd(heavy_probe, Chem.RemoveHs(paired_final), atom_maps, paired))
        same_start_energy.extend(np.abs(probe_e - ref_paired_e))

    return {
        "atoms_with_hydrogen": template.GetNumAtoms(),
        "conformers_scored": len(post),
        "median_nearest_rmsd_pre_mmff_angstrom": float(np.median(pre)),
        "median_nearest_rmsd_post_mmff_angstrom": float(np.median(post)),
        "p90_nearest_rmsd_post_mmff_angstrom": float(np.quantile(post, 0.90)),
        "p90_rdkit_to_metal_post_mmff_angstrom": float(np.quantile(reverse, 0.90)),
        "p90_rdkit_to_rdkit_post_mmff_angstrom": float(np.quantile(rdkit_control, 0.90)),
        "median_nearest_abs_energy_gap_kcal_mol": float(np.median(energy_gap)),
        "max_same_start_rmsd_angstrom": float(np.max(same_start_rmsd)),
        "max_same_start_abs_energy_gap_kcal_mol": float(np.max(same_start_energy)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conformers", type=int, default=20)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 19, 42])
    args = parser.parse_args()
    if args.conformers <= 0 or min(args.seeds) <= 0:
        parser.error("conformers and seeds must be positive")
    print(json.dumps({"rdkit": rdBase.rdkitVersion, "seeds": args.seeds, "k": args.conformers}), flush=True)
    for name, smiles in MOLECULES:
        print(json.dumps({"molecule": name, **_benchmark(smiles, args.conformers, args.seeds)}), flush=True)


if __name__ == "__main__":
    main()
