"""Does the PACKED Metal MMFF return RDKit's MMFF94 energy?

Same protocol as the single-molecule parity check (10 molecules x 6 MMFF-optimised
conformers), but all 60 geometries go through ONE mmff_energy_packed call, and
each is also compared with the single-molecule mmff_energy_batch.

The centred column (per-molecule mean removed) is the one that matters for
Boltzmann weights: a constant per-molecule offset cancels, a varying one does not.

    python benchmarks/mmff_packed/parity_packed.py
"""
from __future__ import annotations

import numpy as np
import mlx.core as mx
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdForceFieldHelpers

from mlxmolkit.mmff_energy_mlx import mmff_energy_batch, params_to_mlx
from mlxmolkit.mmff_energy_packed import mmff_energy_packed, pack_molecules, pack_positions
from mlxmolkit.mmff_params import extract_mmff_params

RDLogger.DisableLog("rdApp.*")

SMILES = [
    "CCCCO", "c1ccccc1O", "CC(=O)Nc1ccc(O)cc1", "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",
    "CN1CCN(CC1)c1ccc(Nc2nccc(n2)Nc2ccccc2)cc1", "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "NC(=O)c1ccccc1", "CSCC[C@H](N)C(=O)O", "c1ccc2[nH]ccc2c1", "OCCN(CCO)CCO",
]


def main() -> None:
    mols, params, pos, e_rdkit, e_single = [], [], [], [], []
    for smiles in SMILES:
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=6, randomSeed=7))
        AllChem.MMFFOptimizeMoleculeConfs(mol, numThreads=0, maxIters=400)
        props = rdForceFieldHelpers.MMFFGetMoleculeProperties(mol)
        e_rdkit.append(np.array([
            rdForceFieldHelpers.MMFFGetMoleculeForceField(mol, props, confId=c).CalcEnergy()
            for c in cids]))
        p = extract_mmff_params(mol)
        x = np.stack([mol.GetConformer(c).GetPositions() for c in cids]).astype(np.float32)
        e_single.append(np.asarray(mmff_energy_batch(params_to_mlx(p), mx.array(x))))
        mols.append(mol); params.append(p); pos.append(x)

    packed = pack_molecules(params, [x.shape[0] for x in pos])
    packed.validate()
    e_packed = packed.split(mmff_energy_packed(packed, pack_positions(packed, pos)))

    print(f"{len(mols)} molecules, {packed.n_slots} geometries, "
          f"{packed.n_atoms} packed atoms, one call\n")
    print(f"{'smiles':42s} {'atoms':>5s} {'|raw|max':>9s} {'|centred|max':>12s} "
          f"{'single |centred|':>16s} {'|packed-single|':>15s}")
    worst_c = worst_s = worst_ps = 0.0
    for smi, mol, ep, es, er in zip(SMILES, mols, e_packed, e_single, e_rdkit):
        gap = ep - er
        gs = es - er
        c = np.abs(gap - gap.mean()).max()
        cs = np.abs(gs - gs.mean()).max()
        ps = np.abs(ep - es).max()
        worst_c, worst_s, worst_ps = max(worst_c, c), max(worst_s, cs), max(worst_ps, ps)
        print(f"{smi[:42]:42s} {mol.GetNumAtoms():5d} {np.abs(gap).max():9.4f} {c:12.4f} "
              f"{cs:16.4f} {ps:15.2e}")
    print(f"\ncentred gap vs RDKit, max:  packed {worst_c:.4f}   single-molecule {worst_s:.4f}  kcal/mol")
    print(f"packed vs single-molecule, max abs: {worst_ps:.2e} kcal/mol")


if __name__ == "__main__":
    main()
