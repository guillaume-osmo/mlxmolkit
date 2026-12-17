"""Compare MLX optimization with an independent evaluation of the final geometry."""

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdForceFieldHelpers as ff

from mlxmolkit.conformer_pipeline_v2 import generate_conformers_nk
from mlxmolkit.mmff_minimize import mmff_minimize_nk
from mlxmolkit.mmff_params import MMFFParams, extract_mmff_params


@pytest.fixture(scope="module")
def conformers():
    smiles = [
        "CCO", "c1ccccc1", "CC(=O)OC1=CC=CC=C1C(=O)O",
        "CCCNC(=O)c1ccccc1CN1CCOCC1", "CC#N", "C[C@H](O)C(=O)O",
    ]
    results = generate_conformers_nk(
        smiles, n_confs_per_mol=3, seed=72, variant="ETKDGv3", run_mmff=False,
    )
    params, counts, coordinates, fields = [], [], [], []
    for smi, result in zip(smiles, results.molecules):
        mol = Chem.AddHs(Chem.MolFromSmiles(smi))
        conf = Chem.Conformer(mol.GetNumAtoms())
        conf.SetPositions(np.array(result.positions_3d[0], dtype=float))
        mol.AddConformer(conf)
        params.append(extract_mmff_params(mol))
        counts.append(len(result.positions_3d))
        coordinates.extend(result.positions_3d)
        fields.append(ff.MMFFGetMoleculeForceField(mol, ff.MMFFGetMoleculeProperties(mol)))
    return params, counts, np.concatenate(coordinates).ravel(), fields


@pytest.mark.parametrize("lbfgs", [False, True])
def test_mixed_conformers(conformers, lbfgs):
    params, counts, coordinates, fields = conformers
    kwargs = dict(max_iters=500, use_lbfgs=lbfgs, return_gradients=True, max_force_tol=0.005)
    parallel = mmff_minimize_nk(params, counts, coordinates, **kwargs)
    serial = mmff_minimize_nk(params, counts, coordinates, parallel_grad=False, **kwargs)
    for lhs, rhs in zip(parallel, serial):
        np.testing.assert_array_equal(lhs, rhs)
    xyz, energies, converged, gradients = parallel
    sizes = np.repeat([p.n_atoms * 3 for p in params], counts)
    assert converged.all()
    assert np.max(np.abs(gradients)) <= 0.005
    offsets = np.cumsum(sizes)[:-1]
    for pos, gpu, energy, field in zip(
        np.split(xyz, offsets), np.split(gradients, offsets), energies, np.repeat(fields, counts),
    ):
        # CalcEnergy refreshes the distance cache before each CalcGrad.
        reference = field.CalcEnergy(pos.tolist())
        grad = np.asarray(field.CalcGrad(pos.tolist()))
        assert np.sqrt(np.mean(grad**2)) < 0.005
        np.testing.assert_allclose(gpu, grad, atol=5e-4)
        np.testing.assert_allclose(energy, reference, atol=5e-4)


@pytest.mark.parametrize("lbfgs", [False, True])
def test_nearly_collinear_ether(lbfgs):
    """An ETK output with an almost straight C–O–C can have a singular torsion."""
    smi = "COc1ccccc1"
    result = generate_conformers_nk(
        [smi], n_confs_per_mol=1, seed=755, variant="ETKDGv3", run_mmff=False,
    ).molecules[0]
    x = result.positions_3d[0].copy()
    x[1] = (x[0] + x[2]) * 0.5 + np.array([2e-6, -1e-6, 3e-6])
    mol = Chem.AddHs(Chem.MolFromSmiles(smi))
    conf = Chem.Conformer(mol.GetNumAtoms())
    conf.SetPositions(x.astype(float))
    mol.AddConformer(conf)
    field = ff.MMFFGetMoleculeForceField(mol, ff.MMFFGetMoleculeProperties(mol))
    initial = field.CalcEnergy()
    assert np.max(np.abs(field.CalcGrad())) > 1000.0
    xyz, energy, converged, gradient = mmff_minimize_nk(
        [extract_mmff_params(mol)], [1], x.ravel(), max_iters=750,
        max_force_tol=0.005, use_lbfgs=lbfgs, return_gradients=True,
    )
    assert converged[0] and np.max(np.abs(gradient)) <= 0.005
    final = field.CalcEnergy(xyz.tolist())
    assert final < initial
    np.testing.assert_allclose(energy[0], final, atol=5e-4)
    np.testing.assert_allclose(gradient, field.CalcGrad(xyz.tolist()), atol=5e-4)


@pytest.mark.parametrize("lbfgs", [False, True])
@pytest.mark.parametrize("force_tol", [None, 0.005])
def test_stalled_and_exhausted_searches_are_not_convergence(lbfgs, force_tol):
    p = MMFFParams(
        n_atoms=2, bond_idx1=np.array([0]), bond_idx2=np.array([1]),
        bond_kb=np.array([4.5]), bond_r0=np.array([1.5]),
    )
    # The float32 grid at this offset cannot represent the equilibrium separation.
    # Include a second conformer that can move and a third already at equilibrium.
    x = np.array([
        [1e8, 0, 0, 1e8 + 8, 0, 0],
        [0, 0, 0, 4, 0, 0],
        [0, 0, 0, 1.5, 0, 0],
    ], dtype=np.float32)
    for budget in (0, 1, 100):
        xyz, energies, status, grad = mmff_minimize_nk(
            [p], [3], x.ravel(), max_iters=budget, use_lbfgs=lbfgs,
            return_gradients=True, max_force_tol=force_tol,
        )
        np.testing.assert_array_equal(status, [False, budget == 100, budget > 0])
        np.testing.assert_array_equal(xyz[:6], x[0])
        assert np.max(np.abs(grad[:6])) > 1e3
        # Returned gradients and energies must describe exactly the returned positions.
        _, check_energy, _, check_grad = mmff_minimize_nk(
            [p], [3], xyz, max_iters=0, use_lbfgs=lbfgs, return_gradients=True,
        )
        np.testing.assert_array_equal(energies, check_energy)
        np.testing.assert_array_equal(grad, check_grad)


@pytest.mark.parametrize("lbfgs", [False, True])
@pytest.mark.parametrize("parallel", [False, True])
def test_almost_linear_gradient_at_float32_cosine_endpoint(lbfgs, parallel):
    # The cosine rounds to -1. The y-derivative of k*(1+cos) is still k*y
    # at each outer atom to leading order. The centre balances both forces.
    p = MMFFParams(
        n_atoms=3, angle_idx1=np.array([0]), angle_idx2=np.array([1]), angle_idx3=np.array([2]),
        angle_ka=np.array([1.0]), angle_theta0=np.array([180.0]), angle_is_linear=np.array([1]),
    )
    y = 1e-4
    x = np.array([-1, 0, 0, 0, 0, 0, 1, y, 0], dtype=np.float32)
    _, _, _, gradient = mmff_minimize_nk(
        [p], [1], x, max_iters=0, use_lbfgs=lbfgs, parallel_grad=parallel, return_gradients=True,
    )
    expected = 143.9325 * y * np.array([1, -2, 1])
    np.testing.assert_allclose(gradient[1::3], expected, atol=1e-7)


def test_force_options_and_empty_batch():
    empty = mmff_minimize_nk([], [], np.empty(0), return_gradients=True)
    assert len(empty) == 4 and all(value.shape == (0,) for value in empty)
    for tol in (0, -1, np.inf, np.nan):
        with pytest.raises(ValueError, match="max_force_tol"):
            mmff_minimize_nk([], [], np.empty(0), max_force_tol=tol)
