"""Benchmark packed Metal MMFF94 against RDKit from identical ETKDG starts."""
from __future__ import annotations

import argparse
from statistics import median
from time import perf_counter

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import rdDistGeom, rdForceFieldHelpers

from benchmarks._stereo import validate_stereo
from mlxmolkit.mmff_minimize import mmff_minimize_nk
from mlxmolkit.mmff_params import extract_mmff_params_many


# Keep the original inputs and row order for --fixture historical.
SMILES_10 = [
    "CC(=O)OC1=CC=CC=C1C(=O)O",  # Aspirin
    "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O",  # Ibuprofen
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",  # Caffeine
    "OC(=O)CC1=CC=CC=C1NC1=C(Cl)C=CC=C1Cl",  # Diclofenac
    "CC(=O)NC1=CC=C(O)C=C1",  # Acetaminophen
    "CC12CCC3C(CCC4=CC(=O)CCC34C)C1CCC2O",  # Testosterone
    "OC(=O)C1=CC=CC=C1O",  # Salicylic acid
    "COC1=CC(=CC(=C1O)OC)C=O",  # Syringaldehyde
    "CC(=O)OCC=C",  # Allyl acetate
    "OC1=CC=CC2=CC=CC=C12",  # 1-Naphthol
]

SMILES_50 = SMILES_10 + [
    "CC(=O)OC1=CC=CC=C1",  # Phenyl acetate
    "C1=CC=C(C=C1)C(=O)O",  # Benzoic acid
    "CC(O)C1=CC=CC=C1",  # 1-Phenylethan-1-ol
    "OC1=CC=C(C=C1)C(O)=O",  # 4-Hydroxybenzoic
    "CC1=CC=C(C=C1)NC(=O)C",  # 4-Methylacetanilide
    "COC1=CC=C(C=C1)C(C)C(=O)O",  # 4-Methoxy-ibuprofen analog
    "CC1=CC(=CC=C1)C(=O)O",  # 3-Toluic acid
    "OC1=CC=CC=C1C=O",  # Salicylaldehyde
    "CC(=O)C1=CC=CC=C1",  # Acetophenone
    "C1CCC(CC1)C(=O)O",  # Cyclohexanecarboxylic
    "C1=CC=C(C=C1)CC(=O)O",  # Phenylacetic acid
    "CC1=CC=CC=C1O",  # 2-Methylphenol
    "OC(=O)C1CCCCC1",  # Cyclohexanecarboxylic
    "CC(C)(C)C1=CC=C(C=C1)O",  # 4-tert-Butylphenol
    "C1=CC=C2C(=C1)C=CC=C2",  # Naphthalene
    "CC1=CC2=CC=CC=C2C=C1",  # 2-Methylnaphthalene
    "OC1=CC=C2C=CC=CC2=C1",  # 2-Naphthol
    "CC(=O)NC1=CC=CC=C1",  # Acetanilide
    "COC1=CC=CC=C1O",  # Guaiacol
    "CC1=CC=CC=C1",  # Toluene
    "C1CCCCC1O",  # Cyclohexanol
    "CC(C)C1=CC=CC=C1",  # Isopropylbenzene
    "OC(=O)CC(O)(CC(=O)O)C(=O)O",  # Citric acid
    "C1=CC=C(C=C1)N1C=CC=C1",  # 1-Phenylpyrrole
    "CC(=O)OC1CC2CCC1C2",  # Norbornyl acetate
    "CC(C)=CCCC(C)=CCO",  # Geraniol
    "CC(C)=CCCC(C)=CC=O",  # Citral
    "CC1=CCC(CC1)C(C)=C",  # Limonene
    "C1CC2CCCCC2CC1",  # Decalin
    "OC(=O)C1CC1",  # Cyclopropanecarboxylic
    "CC1(C)CC1C(=O)O",  # 2,2-Dimethylcyclopropane-1-carboxylic acid
    "OC1=CC=C(C=C1)CC1=CC=C(O)C=C1",  # 4,4'-Bisphenol F
    "CC=CC(=O)O",  # Crotonic acid
    "C=CC(=O)O",  # Acrylic acid
    "CC(=O)OCC",  # Ethyl acetate
    "CCOC(=O)C1=CC=CC=C1",  # Ethyl benzoate
    "CC(C)CC(=O)O",  # Isovaleric acid
    "CCCCCC(=O)O",  # Hexanoic acid
    "CCCCCCCC(=O)O",  # Octanoic acid
    "OC(=O)C=CC1=CC=CC=C1",  # Cinnamic acid
]

# Use the named stereoisomers, keeping the historical atom order. Entries
# such as citral and unspecified ibuprofen still use their original SMILES.
_STEREO_CORRECTIONS = {
    # PubChem CID 6013, testosterone
    "CC12CCC3C(CCC4=CC(=O)CCC34C)C1CCC2O": "C[C@]12CC[C@H]3[C@@H](CCC4=CC(=O)CC[C@]34C)[C@@H]1CC[C@@H]2O",
    # PubChem CIDs 637566, 637090 and 444539
    "CC(C)=CCCC(C)=CCO": "CC(C)=CCC/C(C)=C/CO",  # Geraniol
    "CC=CC(=O)O": "C/C=C/C(=O)O",  # (E)-Crotonic acid
    "OC(=O)C=CC1=CC=CC=C1": "OC(=O)/C=C/C1=CC=CC=C1",  # (E)-Cinnamic acid
}
FIXTURES = {
    "current": [_STEREO_CORRECTIONS.get(smiles, smiles) for smiles in SMILES_50],
    "historical": SMILES_50,
}


def _embed(conformers, *, fixture="current"):
    params = rdDistGeom.ETKDGv3()
    params.randomSeed = 42
    params.useRandomCoords = True
    params.enforceChirality = True
    mols = []
    for smiles in FIXTURES[fixture]:
        template = Chem.AddHs(Chem.MolFromSmiles(smiles))
        mol = Chem.Mol(template)
        if len(rdDistGeom.EmbedMultipleConfs(mol, conformers, params)) != conformers:
            raise RuntimeError(f"ETKDG did not return {conformers} conformers for {smiles}")
        validate_stereo(template, mol, "RDKit ETKDGv3")
        mols.append(mol)
    return mols


def _rdkit(mols, threads):
    for mol in mols:
        results = rdForceFieldHelpers.MMFFOptimizeMoleculeConfs(mol, numThreads=threads, maxIters=1000)
        if any(status != 0 for status, _ in results):
            raise RuntimeError("RDKit reference did not converge at 1,000 iterations")


def _metal(mols):
    params = extract_mmff_params_many(mols)
    counts = [mol.GetNumConformers() for mol in mols]
    coords = np.concatenate([
        conformer.GetPositions().ravel() for mol in mols for conformer in mol.GetConformers()
    ]).astype(np.float32)
    optimized, _, _ = mmff_minimize_nk(params, counts, coords, max_iters=500)
    start = 0
    for mol in mols:
        size = 3 * mol.GetNumAtoms()
        for conformer in mol.GetConformers():
            conformer.SetPositions(optimized[start : start + size].reshape(-1, 3).astype(np.float64))
            start += size


def _score(starts, endpoints):
    # Build the same MMFF94 terms from the starts for both sets of endpoints.
    energies, gradients = [], []
    for original, result in zip(starts, endpoints):
        props = rdForceFieldHelpers.MMFFGetMoleculeProperties(original)
        for conformer in result.GetConformers():
            ff = rdForceFieldHelpers.MMFFGetMoleculeForceField(original, props, confId=conformer.GetId())
            coords = tuple(conformer.GetPositions().ravel())
            atom_grad = np.asarray(ff.CalcGrad(coords)).reshape(-1, 3)
            energies.append(ff.CalcEnergy(coords))
            gradients.append(np.linalg.norm(atom_grad, axis=1).max())
    return np.asarray(energies), np.asarray(gradients)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conformers", type=int, default=50, help="Conformers per input entry")
    parser.add_argument("--threads", type=int, default=14, help="Threads for the RDKit reference")
    parser.add_argument("--repeats", type=int, default=5, help="Timed runs per method after warm-up")
    parser.add_argument("--fixture", choices=tuple(FIXTURES), default="current",
                        help="Use the corrected stereo or reproduce the original input entries")
    args = parser.parse_args()
    if min(args.conformers, args.threads, args.repeats) <= 0:
        parser.error("conformers, threads and repeats must be positive")

    starts = _embed(args.conformers, fixture=args.fixture)
    methods = {"RDKit": lambda mols: _rdkit(mols, args.threads), "Metal BFGS": _metal}
    times = {name: [] for name in methods}
    endpoints = {}
    for repeat in range(args.repeats + 1):
        for name in methods if repeat % 2 == 0 else reversed(methods):
            batch = [Chem.Mol(mol) for mol in starts]
            begin = perf_counter()
            methods[name](batch)
            elapsed = (perf_counter() - begin) * 1000
            if repeat:
                times[name].append(elapsed)
            endpoints[name] = batch

    for name, batch in endpoints.items():
        for template, result in zip(starts, batch):
            validate_stereo(template, result, name)
    scores = {name: _score(starts, batch) for name, batch in endpoints.items()}
    energy_tolerance = 0.1
    reference_energies = scores["RDKit"][0]
    print(f"RDKit {rdBase.rdkitVersion}, {len(starts)} entries × {args.conformers} conformers")
    print(f"Fixture: {args.fixture}")
    print("ΔE = endpoint energy minus RDKit endpoint energy (kcal/mol)")
    for name, (energies, gradients) in scores.items():
        delta = energies - reference_energies
        finite_delta = delta[np.isfinite(delta)]
        within = np.count_nonzero(np.abs(finite_delta) <= energy_tolerance)
        higher = np.count_nonzero(finite_delta > energy_tolerance)
        lower = np.count_nonzero(finite_delta < -energy_tolerance)
        print(
            f"{name:10} {median(times[name]):.2f} ms | within {energy_tolerance:g} kcal/mol "
            f"{within}/{len(energies)} | higher by >{energy_tolerance:g} {higher} | "
            f"lower by >{energy_tolerance:g} {lower} | nonfinite {delta.size - finite_delta.size} | "
            f"mean |ΔE| {np.abs(delta).mean():.5f} | "
            f"gradient p95/max {np.quantile(gradients, 0.95):.5f}/{gradients.max():.5f} kcal/mol/Å"
        )


if __name__ == "__main__":
    main()
