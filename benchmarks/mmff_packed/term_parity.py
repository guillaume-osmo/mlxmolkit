"""Per-term MMFF energy gap between mlxmolkit and RDKit.

RDKit can switch each MMFF term off, so building a force field with one term
on gives that term's energy alone. Comparing term by term localises a mismatch
that the total hides; this is how the rounded angle-bend constants were found.

    python benchmarks/mmff_packed/term_parity.py
"""
from __future__ import annotations

import numpy as np
import mlx.core as mx
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import AllChem, rdForceFieldHelpers as FF

from mlxmolkit.mmff_energy_mlx import mmff_term_energies, params_to_mlx
from mlxmolkit.mmff_energy_vectorized import mmff_energy_grad_batch
from mlxmolkit.mmff_params import extract_mmff_params

RDLogger.DisableLog("rdApp.*")

SMILES = [
    "CCCCO", "c1ccccc1O", "CC(=O)Nc1ccc(O)cc1", "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",
    "CN1CCN(CC1)c1ccc(Nc2nccc(n2)Nc2ccccc2)cc1", "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "NC(=O)c1ccccc1", "CSCC[C@H](N)C(=O)O", "c1ccc2[nH]ccc2c1", "OCCN(CCO)CCO",
]
SETTERS = dict(bond="SetMMFFBondTerm", angle="SetMMFFAngleTerm",
               strbend="SetMMFFStretchBendTerm", oop="SetMMFFOopTerm",
               torsion="SetMMFFTorsionTerm", vdw="SetMMFFVdWTerm", ele="SetMMFFEleTerm")


def main() -> None:
    print(f"rdkit {rdBase.rdkitVersion}; 10 molecules x 6 MMFF-optimised conformers\n")
    raw = {k: 0.0 for k in SETTERS}
    cen = {k: 0.0 for k in SETTERS}
    tot_raw = tot_cen = tot64_cen = 0.0
    for smi in SMILES:
        mol = Chem.AddHs(Chem.MolFromSmiles(smi))
        cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=6, randomSeed=7))
        AllChem.MMFFOptimizeMoleculeConfs(mol, numThreads=0, maxIters=400)
        p = extract_mmff_params(mol)
        x = np.stack([mol.GetConformer(c).GetPositions() for c in cids])
        ours = {k: np.asarray(mx.sum(e, axis=1)).astype(float)
                for k, e in mmff_term_energies(params_to_mlx(p), mx.array(x.astype(np.float32)))}
        for name in SETTERS:
            props = FF.MMFFGetMoleculeProperties(mol)
            for other, setter in SETTERS.items():
                getattr(props, setter)(other == name)
            ref = np.array([FF.MMFFGetMoleculeForceField(mol, props, confId=c).CalcEnergy()
                            for c in cids])
            g = ours.get(name, np.zeros(len(cids))) - ref
            raw[name] = max(raw[name], np.abs(g).max())
            cen[name] = max(cen[name], np.abs(g - g.mean()).max())
        props = FF.MMFFGetMoleculeProperties(mol)
        ref = np.array([FF.MMFFGetMoleculeForceField(mol, props, confId=c).CalcEnergy() for c in cids])
        g = sum(ours.values()) - ref
        tot_raw, tot_cen = max(tot_raw, np.abs(g).max()), max(tot_cen, np.abs(g - g.mean()).max())
        g64 = mmff_energy_grad_batch(p, x)[0] - ref
        tot64_cen = max(tot64_cen, np.abs(g64 - g64.mean()).max())
    print(f"{'term':10s} {'max |raw gap|':>14s} {'max |centred|':>14s}   kcal/mol")
    for name in SETTERS:
        print(f"{name:10s} {raw[name]:14.6f} {cen[name]:14.6f}")
    print(f"{'TOTAL f32':10s} {tot_raw:14.6f} {tot_cen:14.6f}")
    print(f"{'TOTAL f64':10s} {'':14s} {tot64_cen:14.6f}   (NumPy float64 math, float32 parameters)")


if __name__ == "__main__":
    main()
