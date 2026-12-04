"""RDKit controls for the stereochemistry reported by the benchmarks."""
import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdDistGeom

from benchmarks._stereo import validate_stereo
from benchmarks.mmff_matched_accuracy import FIXTURES
from mlxmolkit import generate_conformers_nk


def _template(smiles):
    return Chem.AddHs(Chem.MolFromSmiles(smiles))


def _with_positions(template, batch):
    result = Chem.Mol(template)
    for positions in batch:
        conf = Chem.Conformer(result.GetNumAtoms())
        conf.SetPositions(np.asarray(positions, dtype=np.float64))
        result.AddConformer(conf, assignId=True)
    return result


@pytest.mark.parametrize(("good", "bad", "kind"), [
    ("C[C@H](F)Cl", "C[C@@H](F)Cl", "Atom_Tetrahedral"),
    ("OC(=O)/C=C/c1ccccc1", "OC(=O)/C=C\\c1ccccc1", "Bond_Double"),
])
def test_stereo_validator_uses_coordinates(good, bad, kind):
    mols = [_template(smiles) for smiles in (good, bad)]
    for mol in mols:
        assert rdDistGeom.EmbedMolecule(mol, randomSeed=42) == 0
    template = _template(good)
    both = _with_positions(template, [mol.GetConformer().GetPositions() for mol in mols])

    validate_stereo(template, mols[0], "RDKit")
    with pytest.raises(RuntimeError, match=rf"{kind}.*conformer 1"):
        validate_stereo(template, both, "Mismatched coordinates")
    assert Chem.MolToSmiles(both) == Chem.MolToSmiles(template)


@pytest.mark.parametrize(("row", "reference"), [
    (5, "C[C@]12CC[C@H]3[C@H]([C@@H]1CC[C@@H]2O)CCC4=CC(=O)CC[C@]34C"),
    (35, "OC/C=C(C)/CCC=C(C)C"),
    (42, "O=C(O)/C=C/C"),
    (49, "O=C(O)/C=C/c1ccccc1"),
])
def test_current_fixture_matches_reference_stereoisomer(row, reference):
    historical = Chem.MolFromSmiles(FIXTURES["historical"][row])
    current = Chem.MolFromSmiles(FIXTURES["current"][row])
    assert Chem.MolToSmiles(current) == Chem.MolToSmiles(Chem.MolFromSmiles(reference))
    Chem.RemoveStereochemistry(current)
    assert Chem.MolToSmiles(current, canonical=False) == Chem.MolToSmiles(historical, canonical=False)


@pytest.mark.parametrize("run_mmff", [False, True], ids=["etkdg", "mmff"])
def test_metal_pipeline_preserves_named_stereo(run_mmff):
    smiles = [FIXTURES["current"][i] for i in (5, 35, 42, 49)]
    smiles += ["OC(=O)/C=C\\c1ccccc1", "F/C=C/[C@H](O)C", "F/C=C\\[C@@H](O)C"]
    result = generate_conformers_nk(smiles, 6, variant="ETKDGv3", run_mmff=run_mmff, seed=42)
    for smi, entry in zip(smiles, result.molecules):
        assert len(entry.positions_3d) == 6
        assert all(entry.stereo_ok)
        template = _template(smi)
        validate_stereo(template, _with_positions(template, entry.positions_3d), "Metal")
