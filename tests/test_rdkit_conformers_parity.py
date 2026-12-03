from itertools import combinations

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem, TorsionFingerprints, rdMolAlign

from mlxmolkit import conformer_rmsd_matrix_mlx, torsion_fingerprint_deviation


def test_conformer_metrics_with_noncontiguous_ids():
    mol = Chem.AddHs(Chem.MolFromSmiles("CCCC"))
    assert len(AllChem.EmbedMultipleConfs(mol, 4, randomSeed=42)) == 4
    expected = TorsionFingerprints.GetTFDMatrix(mol)
    np.testing.assert_allclose(torsion_fingerprint_deviation(mol), expected, atol=3e-7)
    mol.RemoveConformer(1)
    ids = [conf.GetId() for conf in mol.GetConformers()]
    coords = np.stack([conf.GetPositions() for conf in mol.GetConformers()])
    rmsd = np.asarray(conformer_rmsd_matrix_mlx(coords, block_size=2))
    for a, b in combinations(range(len(ids)), 2):
        rms = rdMolAlign.GetAlignmentTransform(mol, mol, ids[a], ids[b])[0]
        assert rmsd[a, b] == pytest.approx(rms, abs=2e-6)


@pytest.mark.parametrize("variant", ("ETKDGv3", "ETKDGv4"))
def test_rdkit_embedding_including_pruning_and_all_in_one(variant):
    from rdkit.Chem import rdDistGeom
    from mlxmolkit import embed_conformers_rdkit

    if not hasattr(rdDistGeom, variant):
        pytest.skip(f"installed RDKit has no {variant}")
    source = Chem.AddHs(Chem.MolFromSmiles("CC[C@H](F)CO"))
    expected = Chem.Mol(source)
    params = getattr(rdDistGeom, variant)()
    params.randomSeed = 13
    params.pruneRmsThresh = 0.2
    params.useLegacyImplementation = False
    expected_ids = tuple(rdDistGeom.EmbedMultipleConfs(expected, 6, params))
    actual = embed_conformers_rdkit([source], count=6, variant=variant, seed=13, prune_rms_threshold=0.2,
                                    all_in_one=True, output="mlx")[0]
    assert actual.conformer_ids == expected_ids
    assert not source.GetNumConformers()
    for row, conf_id in zip(np.asarray(actual.coordinates), expected_ids):
        np.testing.assert_allclose(row, expected.GetConformer(conf_id).GetPositions(), atol=3e-7, rtol=0)


def test_first_conformer_rmsd_matches_rdkit_on_linear_and_flexible_cases():
    for smile in ("C#C", "CCCC"):
        mol = Chem.AddHs(Chem.MolFromSmiles(smile))
        ids = list(AllChem.EmbedMultipleConfs(mol, 5, randomSeed=41))
        coords = np.stack([mol.GetConformer(i).GetPositions() for i in ids])
        expected = np.asarray(AllChem.GetConformerRMSMatrix(Chem.Mol(mol)))
        actual = np.asarray(conformer_rmsd_matrix_mlx(coords, block_size=2, alignment="first-conformer"))
        np.testing.assert_allclose(actual[np.tril_indices(len(ids), -1)], expected, atol=2e-6)


@pytest.mark.parametrize("model", ("UFF", "MMFF94"))
def test_batch_forcefield_matches_rdkit_with_relative_constraints(model):
    from rdkit.Chem import rdForceFieldHelpers as ff
    from mlxmolkit import ForcefieldJob, optimize_forcefield_batch

    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    assert AllChem.EmbedMolecule(mol, randomSeed=37) == 0
    original = mol.GetConformer().GetPositions()
    expected = Chem.Mol(mol)
    if model == "UFF":
        reference = ff.UFFGetMoleculeForceField(expected)
        reference.UFFAddDistanceConstraint(0, 1, True, -0.01, 0.01, 200.0)
        reference.UFFAddPositionConstraint(0, 0.01, 200.0)
    else:
        reference = ff.MMFFGetMoleculeForceField(expected, ff.MMFFGetMoleculeProperties(expected))
        reference.MMFFAddDistanceConstraint(0, 1, True, -0.01, 0.01, 200.0)
        reference.MMFFAddPositionConstraint(0, 0.01, 200.0)
    reference.Initialize()
    reference.Minimize(maxIts=300)
    job = ForcefieldJob(mol, distances=((0, 1, True, -0.01, 0.01, 200.0),), positions=((0, 0.01, 200.0),))
    result = optimize_forcefield_batch([job], model=model, max_iters=300)[0]
    assert result.energy == pytest.approx(reference.CalcEnergy(), abs=1e-10)
    np.testing.assert_allclose(result.coordinates, expected.GetConformer().GetPositions(), atol=1e-9)
    np.testing.assert_array_equal(mol.GetConformer().GetPositions(), original)
    fire = optimize_forcefield_batch([job], model=model, minimizer="fire", max_iters=700)[0]
    assert fire.energy == pytest.approx(result.energy, abs=2e-4)



def test_pairwise_rmsd_retains_rdkit_rotation_on_nearly_linear_molecules():
    mol = Chem.AddHs(Chem.MolFromSmiles("C#C"))
    ids = list(AllChem.EmbedMultipleConfs(mol, 5, randomSeed=41))
    coords = np.stack([mol.GetConformer(i).GetPositions() for i in ids])
    actual = np.asarray(conformer_rmsd_matrix_mlx(coords, block_size=2))
    for ref, probe in combinations(range(len(ids)), 2):
        rmsd, _ = rdMolAlign.GetAlignmentTransform(mol, mol, ids[probe], ids[ref])
        assert actual[probe, ref] == pytest.approx(rmsd, abs=2e-6)


def test_parallel_embedding_preserves_rdkit_seed_and_input_order():
    from mlxmolkit import embed_conformers_rdkit

    molecules = [Chem.AddHs(Chem.MolFromSmiles("C" * n + "O")) for n in range(2, 10)]
    serial = embed_conformers_rdkit(molecules, count=1, seed=73, num_threads=1)
    parallel = embed_conformers_rdkit(molecules, count=1, seed=73, num_threads=4)
    assert len(serial) == len(parallel) == len(molecules)
    for expected, actual in zip(serial, parallel):
        assert actual.conformer_ids == expected.conformer_ids
        np.testing.assert_array_equal(actual.coordinates, expected.coordinates)
