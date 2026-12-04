import numpy as np
import mlx.core as mx
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem, rdForceFieldHelpers

from mlxmolkit.mmff_energy_mlx import mmff_energy_batch, params_to_mlx
from mlxmolkit.mmff_minimize import mmff_minimize_nk
from mlxmolkit.mmff_params import MMFFParams, extract_mmff_params


def _optimized_mol(smiles: str) -> Chem.Mol:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = 7
    AllChem.EmbedMolecule(mol, params)
    rdForceFieldHelpers.MMFFOptimizeMolecule(mol, maxIters=200)
    return mol


def _positions(mol: Chem.Mol) -> np.ndarray:
    conf = mol.GetConformer()
    return np.asarray(conf.GetPositions(), dtype=np.float32)


def test_mmff_minimize_nk_initial_energy_matches_mlx_energy():
    mol = _optimized_mol("c1ccccc1")
    pos = _positions(mol)
    mmff_params = extract_mmff_params(mol)

    expected = mmff_energy_batch(params_to_mlx(mmff_params), mx.array(pos[None, :, :]))
    _, got, converged = mmff_minimize_nk(
        [mmff_params],
        [1],
        pos.reshape(-1),
        max_iters=0,
        use_lbfgs=False,
    )
    mx.eval(expected)

    np.testing.assert_allclose(got, np.asarray(expected), atol=1.0e-3)
    assert not converged[0]


def test_bfgs_accepts_a_start_within_the_gradient_tolerance():
    bond = MMFFParams(
        n_atoms=2,
        bond_idx1=np.array([0], dtype=np.int32),
        bond_idx2=np.array([1], dtype=np.int32),
        bond_kb=np.array([0.5], dtype=np.float32),
        bond_r0=np.array([1.5], dtype=np.float32),
    )
    start = np.array([0, 0, 0, 1.501, 0, 0], dtype=np.float32)

    output, energy, converged = mmff_minimize_nk([bond], [1], start, max_iters=1, grad_tol=0.1)

    assert converged[0]
    assert energy[0] > 0.0
    np.testing.assert_array_equal(output, start)


def test_bfgs_resolves_an_allyl_acetate_line_search_stall():
    mol = Chem.AddHs(Chem.MolFromSmiles('CC(=O)OCC=C'))
    embed = AllChem.ETKDGv3()
    embed.randomSeed = 42
    embed.useRandomCoords = True
    conf_id = int(AllChem.EmbedMultipleConfs(mol, 5, embed)[4])
    start = mol.GetConformer(conf_id).GetPositions().ravel()
    props = rdForceFieldHelpers.MMFFGetMoleculeProperties(mol)
    reference = rdForceFieldHelpers.MMFFGetMoleculeForceField(mol, props, confId=conf_id)

    output, _, converged = mmff_minimize_nk([extract_mmff_params(mol)], [1], start)

    coords = tuple(output.astype(np.float64))
    force = np.linalg.norm(np.asarray(reference.CalcGrad(coords)).reshape(-1, 3), axis=1)
    assert converged[0]
    assert force.max() < 0.005
    assert reference.Minimize(maxIts=1000) == 0
    assert reference.CalcEnergy(coords) == pytest.approx(reference.CalcEnergy(), abs=0.1)


def test_mmff_minimize_nk_aspirin_remains_in_rdkit_energy_range():
    mol = _optimized_mol("CC(=O)OC1=CC=CC=C1C(=O)O")
    pos = _positions(mol)
    mmff_params = extract_mmff_params(mol)

    out_pos, got, converged = mmff_minimize_nk(
        [mmff_params],
        [1],
        pos.reshape(-1),
        max_iters=100,
        use_lbfgs=False,
    )
    assert converged.shape == (1,)
    assert np.isfinite(got[0])
    assert got[0] < 50.0
    assert out_pos.shape == pos.reshape(-1).shape


def test_mmff_minimize_nk_electrostatic_force_matches_rdkit():
    """The header kernel's ele_g scales dE/dr by ele_diel_model.

    extract_mmff_params used to set it to 0, which keeps the electrostatic
    energy but zeroes its force; the kernel then reports converged on the
    wrong surface (glycine zwitterion: 4.9 kcal/mol above RDKit's minimum,
    RDKit gradient 30 kcal/mol/A at the returned geometry).
    """
    mol = Chem.AddHs(Chem.MolFromSmiles("[NH3+]CC(=O)[O-]"))
    params = AllChem.ETKDGv3()
    params.randomSeed = 7
    AllChem.EmbedMolecule(mol, params)
    mmff_params = extract_mmff_params(mol)
    assert mmff_params.ele_diel_model == 1  # RDKit's constant dielectric

    out_pos, got, converged = mmff_minimize_nk(
        [mmff_params], [1], _positions(mol).reshape(-1), max_iters=2000,
    )
    assert converged[0]

    ref = Chem.Mol(mol)
    ff = rdForceFieldHelpers.MMFFGetMoleculeForceField(
        ref, rdForceFieldHelpers.MMFFGetMoleculeProperties(ref)
    )
    ff.Minimize(maxIts=5000)
    np.testing.assert_allclose(got[0], ff.CalcEnergy(), atol=1e-2)

    conf = mol.GetConformer()
    for i, xyz in enumerate(out_pos.reshape(-1, 3)):
        conf.SetAtomPosition(i, xyz.astype(float).tolist())
    ff_at_result = rdForceFieldHelpers.MMFFGetMoleculeForceField(
        mol, rdForceFieldHelpers.MMFFGetMoleculeProperties(mol)
    )
    assert np.abs(ff_at_result.CalcGrad()).max() < 0.1


def test_mmff_minimize_nk_rejects_unknown_dielectric_model():
    mol = _optimized_mol("CCO")
    mmff_params = extract_mmff_params(mol)
    mmff_params.ele_diel_model = 0
    with pytest.raises(ValueError, match="ele_diel_model"):
        mmff_minimize_nk([mmff_params], [1], _positions(mol).reshape(-1))


def test_mmff_rejects_hessian_overflow_before_allocating_gpu_buffers():
    from mlxmolkit.mmff_params import MMFFParams

    params = MMFFParams(n_atoms=50_000)
    with pytest.raises(ValueError, match="workspace indexing limits"):
        mmff_minimize_nk([params], [1], np.empty(0, dtype=np.float32))


def test_mmff_invalid_iter_counts_and_empty_batch():
    with pytest.raises(ValueError, match="max_iters"):
        mmff_minimize_nk([], [], np.empty(0), max_iters=-1)
    assert all(array.shape == (0,) for array in mmff_minimize_nk([], [], np.empty(0)))


def test_dense_bfgs_fused_direction_remains_on_the_rdkit_surface():
    mol = Chem.AddHs(Chem.MolFromSmiles("CCCOCCOCCOCC(O)C"))
    embedding = AllChem.ETKDGv3()
    embedding.randomSeed = 773
    ids = list(AllChem.EmbedMultipleConfs(mol, 2, embedding))
    assert len(ids) == 2
    positions = np.ascontiguousarray(
        [mol.GetConformer(cid).GetPositions() for cid in ids], dtype=np.float32,
    )
    params = extract_mmff_params(mol)
    properties = rdForceFieldHelpers.MMFFGetMoleculeProperties(mol)
    optimized, energies, _ = mmff_minimize_nk(
        [params], [len(ids)], positions.reshape(-1), max_iters=1500, use_lbfgs=False,
    )
    for initial, final, energy, cid in zip(positions, optimized.reshape(positions.shape), energies, ids):
        reference = rdForceFieldHelpers.MMFFGetMoleculeForceField(mol, properties, confId=cid)
        pose = tuple(final.reshape(-1).astype(np.float64))
        initial_energy = reference.CalcEnergy(tuple(initial.reshape(-1).astype(np.float64)))
        final_energy = reference.CalcEnergy(pose)
        assert float(energy) == pytest.approx(final_energy, abs=1e-3)
        assert final_energy < initial_energy
        assert np.max(np.abs(reference.CalcGrad(pose))) < 0.1


@pytest.mark.parametrize(("tag", "hand"), [("@@", "R"), ("@", "S")])
def test_ibuprofen_pipeline_matches_rdkit_mmff_from_identical_starts(tag, hand):
    from rdkit.Chem import rdMolAlign

    from mlxmolkit import generate_conformers_nk

    smiles = f"CC(C)Cc1ccc([C{tag}H](C)C(=O)O)cc1"
    count = 6
    settings = dict(variant="ETKDGv2", seed=42, max_rounds=1, oversample=0)
    start = generate_conformers_nk([smiles], count, **settings).molecules[0]
    metal = generate_conformers_nk(
        [smiles], count, run_mmff=True, mmff_max_iters=1000, **settings,
    ).molecules[0]
    assert start.n_attempted == metal.n_attempted == count
    assert len(start.positions_3d) == len(metal.positions_3d) == count
    assert metal.mmff_applied

    initial = Chem.AddHs(Chem.MolFromSmiles(smiles))
    for xyz in start.positions_3d:
        conf = Chem.Conformer(initial.GetNumAtoms())
        conf.SetPositions(xyz.astype(np.float64))
        initial.AddConformer(conf, assignId=True)
    reference = Chem.Mol(initial)
    result = rdForceFieldHelpers.MMFFOptimizeMoleculeConfs(reference, numThreads=1, maxIters=1000)
    assert all(status == 0 for status, _ in result)

    probe = Chem.Mol(initial)
    props = rdForceFieldHelpers.MMFFGetMoleculeProperties(initial)
    for cid, (xyz, (_, ref_energy)) in enumerate(zip(metal.positions_3d, result)):
        probe.GetConformer(cid).SetPositions(xyz.astype(np.float64))
        Chem.AssignStereochemistryFrom3D(probe, confId=cid, replaceExistingTags=True)
        assert [label for _, label in Chem.FindMolChiralCenters(probe)] == [hand]
        field = rdForceFieldHelpers.MMFFGetMoleculeForceField(initial, props, confId=cid)
        energy = field.CalcEnergy(tuple(xyz.ravel().astype(np.float64)))
        assert energy == pytest.approx(ref_energy, abs=0.001)

    ref_heavy = Chem.RemoveHs(reference)
    probe_heavy = Chem.RemoveHs(probe)
    for cid in range(count):
        rmsd, _, _ = rdMolAlign.GetBestAlignmentTransform(probe_heavy, ref_heavy, cid, cid)
        assert rmsd < 0.025


def test_packed_mmff_keeps_torsion_gradient_when_cosine_rounds_to_one():
    from mlxmolkit.mmff_minimize import _MSL_HEADER

    # Both nearly planar geometries have a cosine that rounds to ±1 in float32.
    # For V2=20 and V1=V3=0 the exact energy is 20 * z² / (1 + z²).
    z = 1e-4
    positions = np.asarray([
        [(0, 1, 0), (0, 0, 0), (1, 0, 0), (1, 1, z)],
        [(0, 1, 0), (0, 0, 0), (1, 0, 0), (1, -1, -z)],
        [(0, 1, 0), (0, 0, 0), (1, 0, 0), (1, 1, 0)],
    ], dtype=np.float32)
    kernel = mx.fast.metal_kernel(
        name="mmff_test_nearly_planar_torsion",
        header=_MSL_HEADER,
        input_names=["positions"],
        output_names=["serial", "gather"],
        source="""
int base = 4 * int(thread_position_in_grid.x);
for (int i = 0; i < 12; ++i) serial[3 * base + i] = 0.0f;
torsion_g(positions, serial, base, base + 1, base + 2, base + 3, 0.0f, 20.0f, 0.0f);
for (int role = 0; role < 4; ++role) {
    float acc[3] = {0.0f, 0.0f, 0.0f};
    torsion_g_role(positions, acc, role, base, base + 1, base + 2, base + 3, 0.0f, 20.0f, 0.0f);
    for (int axis = 0; axis < 3; ++axis) gather[3 * (base + role) + axis] = acc[axis];
}
""",
    )
    serial, gather = kernel(
        inputs=[mx.array(positions)], grid=(3, 1, 1), threadgroup=(3, 1, 1),
        output_shapes=[positions.shape, positions.shape], output_dtypes=[mx.float32, mx.float32],
    )
    expected = 40 * positions[:, 3, 2] / (1 + positions[:, 3, 2] ** 2) ** 2
    np.testing.assert_allclose(np.asarray(serial)[:, 3, 2], expected, atol=1e-7)
    np.testing.assert_array_equal(np.asarray(gather), np.asarray(serial))
