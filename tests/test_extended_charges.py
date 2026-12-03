"""Parity with rdkit_ext_charges at 19ae726, using released parameter sets."""
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from rdkit import Chem

from mlxmolkit import eeem_charges_batch_mlx, eeem_charges_mlx, epeop_charges_batch_mlx, epeop_charges_mlx

DATA = Path(__file__).with_name("data")


def _conformer(record, conf_id=11):
    mol = Chem.AddHs(Chem.MolFromSmiles(record["smiles"]))
    conf = Chem.Conformer(mol.GetNumAtoms())
    conf.SetId(conf_id)
    for index, point in enumerate(record["coords"]):
        conf.SetAtomPosition(index, point)
    mol.AddConformer(conf)
    return mol


def test_eeem_gpu_matches_published_batch(monkeypatch):
    records = json.loads((DATA / "eeem_reference.json").read_text())
    mols = [_conformer(record, conf_id=2 * i + 1) for i, record in enumerate(records)]
    calls = []
    import mlxmolkit.extended_charges as charge_module

    gpu_solve = charge_module._solve_eeem

    def observed(matrix, rhs):
        calls.append(matrix.shape)
        return gpu_solve(matrix, rhs)

    def no_cpu_solve(*args, **kwargs):
        pytest.fail("eEEM unexpectedly used a CPU linear solve")

    monkeypatch.setattr(charge_module, "_solve_eeem", observed)
    monkeypatch.setattr(np.linalg, "solve", no_cpu_solve)
    charges = eeem_charges_batch_mlx(mols + [mols[1]],
                                    conf_ids=list(range(1, 2 * len(mols), 2)) + [3], batch_size=3)
    assert calls and any(batch > 1 for batch, _, _ in calls)
    for mol, record, vector in zip(mols, records, charges):
        assert isinstance(vector, mx.array)
        np.testing.assert_allclose(np.asarray(vector), record["eeem"], rtol=0, atol=2e-6)
        assert vector.sum().item() == pytest.approx(Chem.GetFormalCharge(mol), abs=2e-6)
    np.testing.assert_array_equal(np.asarray(charges[-1]), np.asarray(charges[1]))


@pytest.mark.parametrize("bcc", [False, True])
def test_epeop_gpu_matches_published_batch(bcc):
    examples = [example for example in json.loads((DATA / "epeop_reference.json").read_text())
                if example["bcc"] == bcc]
    mols = [Chem.MolFromSmiles(example["smiles"]) for example in examples]
    mols = [Chem.AddHs(mol) if example["explicit_h"] else mol for mol, example in zip(mols, examples)]
    charges = epeop_charges_batch_mlx([Chem.Mol(), *mols], bcc=bcc)
    assert charges[0].shape == (0,)
    for example, mol, vector in zip(examples, mols, charges[1:]):
        assert isinstance(vector, mx.array)
        np.testing.assert_allclose(np.asarray(vector), example["charges"], rtol=0, atol=6e-7)
        if example["explicit_h"]:
            assert vector.sum().item() == pytest.approx(Chem.GetFormalCharge(mol), abs=1e-6)


def test_single_charge_apis_and_invalid_inputs():
    record = json.loads((DATA / "eeem_reference.json").read_text())[0]
    mol = _conformer(record)
    np.testing.assert_allclose(np.asarray(eeem_charges_mlx(mol, conf_id=11)), record["eeem"], rtol=0, atol=2e-6)
    assert eeem_charges_batch_mlx([]) == []
    with pytest.raises(ValueError, match="one ID"):
        eeem_charges_batch_mlx([mol], conf_ids=[])
    with pytest.raises(KeyError, match="eEEM parameters"):
        eeem_charges_mlx(Chem.MolFromSmiles("[Hg]"))
    np.testing.assert_array_equal(np.asarray(epeop_charges_mlx(Chem.MolFromSmiles("[Na+]"))), [1])
    with pytest.raises(ValueError, match="non-negative integer"):
        epeop_charges_mlx(mol, -1)


def test_eeem_keeps_both_sides_of_the_reference_neighbor_cutoff():
    periodic_table = Chem.GetPeriodicTable()
    cutoff = 1.25 * (periodic_table.GetRcovalent(6) + periodic_table.GetRcovalent(8))
    molecules = []
    for delta in (-5e-8, 5e-8):
        separation = cutoff + delta
        mol = Chem.AddHs(Chem.MolFromSmiles("CO"))
        conf = Chem.Conformer(mol.GetNumAtoms())
        coords = [
            (0, 0, 0), (separation, 0, 0), (-0.55, 0.9, 0),
            (-0.55, -0.45, 0.78), (-0.55, -0.45, -0.78), (separation + 0.75, 0.57, 0),
        ]
        for atom, xyz in enumerate(coords):
            conf.SetAtomPosition(atom, xyz)
        mol.AddConformer(conf)
        molecules.append(mol)
    charges = eeem_charges_batch_mlx(molecules)
    # Reference CPU eEEM with published parameters, using the exact input bond distances.
    np.testing.assert_allclose([q[0].item() for q in charges], [-0.06925923, -0.15162702], atol=2e-6)
