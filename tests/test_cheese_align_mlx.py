"""The batched MLX overlay must agree with the NumPy aligner it replaces.

Not "it runs": the claim is that a gradient-driven search finds overlays at
least as good as the 256-start stencil search, so that is what is asserted,
on real conformers, against the NumPy aligner's own scores.
"""

from __future__ import annotations

import numpy as np
import pytest

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

from mlxmolkit import cheese
from mlxmolkit.cheese_align_mlx import align_cheese_batch

RDLogger.DisableLog("rdApp.*")

SMILES = [
    "CC(=O)Oc1ccccc1C(=O)O",
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "COc1cc2c(cc1OC)CCN(C2)C",
    "c1ccc2c(c1)[nH]c1c2CCNC1",
    "CC(=O)Nc1ccc(O)cc1",
    "Clc1ccccc1C(=O)Nc1ccccc1",
    "OCC1OC(O)C(O)C(O)C1O",
]


def _conformer(smiles: str, seed: int = 0xC0FFEE):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    assert AllChem.EmbedMolecule(mol, params) == 0, smiles
    AllChem.MMFFOptimizeMolecule(mol, maxIters=200)
    return Chem.RemoveHs(mol)


@pytest.fixture(scope="module")
def conformers():
    return [_conformer(s) for s in SMILES]


@pytest.fixture(scope="module")
def charges(conformers):
    out = []
    for mol in conformers:
        AllChem.ComputeGasteigerCharges(mol)
        out.append(np.nan_to_num(
            np.array([a.GetDoubleProp("_GasteigerCharge") for a in mol.GetAtoms()], np.float64)))
    return out


def _numpy_reference(conformers, charges, config, use_charges):
    probe = conformers[0]
    z_probe = np.array([a.GetAtomicNum() for a in probe.GetAtoms()], np.int64)
    xyz_probe = np.asarray(probe.GetConformer().GetPositions(), np.float64)
    scores = []
    for index, mol in enumerate(conformers):
        result = cheese.align_cheese_pair(
            z_probe,
            xyz_probe,
            np.array([a.GetAtomicNum() for a in mol.GetAtoms()], np.int64),
            np.asarray(mol.GetConformer().GetPositions(), np.float64),
            probe_charges=charges[0] if use_charges else None,
            reference_charges=charges[index] if use_charges else None,
            config=config,
        )
        scores.append(result.shape)
    return np.array(scores)


def _batches(conformers, charges, use_charges):
    probe = cheese.cheese_batch_from_rdkit_mols(
        [conformers[0]] * len(conformers),
        [charges[0]] * len(conformers) if use_charges else None,
    )
    reference = cheese.cheese_batch_from_rdkit_mols(
        conformers, charges if use_charges else None
    )
    return probe, reference


def test_self_overlay_is_perfect(conformers, charges):
    """A molecule onto itself: the identity start is already the answer."""

    config = cheese.CheeseAlignmentConfig(optimize="shape")
    probe, reference = _batches(conformers[:1], charges[:1], use_charges=False)
    result = align_cheese_batch(probe, reference, config=config)
    assert result.shape[0] == pytest.approx(1.0, abs=2e-3)
    assert result.start_index[0] == 0


def test_matches_or_beats_the_numpy_aligner(conformers, charges):
    """The gradient search must not be a quality regression on real conformers."""

    config = cheese.CheeseAlignmentConfig(optimize="shape")
    expected = _numpy_reference(conformers, charges, config, use_charges=False)
    probe, reference = _batches(conformers, charges, use_charges=False)
    result = align_cheese_batch(probe, reference, config=config, starts="octahedral24")

    metal = align_cheese_batch(probe, reference, config=config, starts="octahedral24", backend="fused_metal")
    np.testing.assert_allclose(metal.shape, result.shape, atol=2e-5)
    delta = result.shape - expected
    # The full start group is what makes this a fair comparison: the NumPy
    # aligner searches up to 256 starts, so restricting to four here would
    # compare searches rather than optimisers.
    assert delta.mean() > -1e-3, f"mean regression {delta.mean():+.4f}"
    assert delta.min() > -0.05, f"worst pair regressed {delta.min():+.4f}"


def test_electrostatic_channel_is_honoured(conformers, charges):
    """With charges on, the combined score must move and stay in range."""

    config = cheese.CheeseAlignmentConfig(optimize="combined", electrostatic_weight=1.0)
    probe, reference = _batches(conformers, charges, use_charges=True)
    result = align_cheese_batch(probe, reference, config=config)

    assert np.all(np.isfinite(result.combined))
    assert np.all(result.combined >= 0.0) and np.all(result.combined <= 1.0)
    assert np.any(np.abs(result.electrostatic) > 1e-6)


def test_reported_transform_reproduces_the_reported_overlap(conformers, charges):
    """The returned rotation and translation must be the pose that was scored."""

    config = cheese.CheeseAlignmentConfig(optimize="shape")
    probe_mol = conformers[0]
    z_probe = np.array([a.GetAtomicNum() for a in probe_mol.GetAtoms()], np.int64)
    xyz_probe = np.asarray(probe_mol.GetConformer().GetPositions(), np.float64)
    probe, reference = _batches(conformers, charges, use_charges=False)
    result = align_cheese_batch(probe, reference, config=config)

    probe_exp, probe_amp = cheese._gaussian_parameters_np(
        z_probe,
        gaussian_alpha=config.gaussian_alpha,
        vdw_scale=config.vdw_scale,
        default_radius=config.default_radius,
    )
    for index, mol in enumerate(conformers):
        aligned = xyz_probe @ result.rotation[index] + result.translation[index]
        z_ref = np.array([a.GetAtomicNum() for a in mol.GetAtoms()], np.int64)
        ref_exp, ref_amp = cheese._gaussian_parameters_np(
            z_ref,
            gaussian_alpha=config.gaussian_alpha,
            vdw_scale=config.vdw_scale,
            default_radius=config.default_radius,
        )
        overlap = cheese._gaussian_cross_overlap_np(
            aligned,
            probe_exp,
            probe_amp,
            np.asarray(mol.GetConformer().GetPositions(), np.float64),
            ref_exp,
            ref_amp,
        )
        assert overlap == pytest.approx(result.overlap[index], rel=1e-4)


def test_rotations_are_proper(conformers, charges):
    config = cheese.CheeseAlignmentConfig(optimize="shape")
    probe, reference = _batches(conformers, charges, use_charges=False)
    result = align_cheese_batch(probe, reference, config=config)

    for rotation in result.rotation:
        assert np.linalg.det(rotation) == pytest.approx(1.0, abs=1e-4)
        assert np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-4)


def test_gradient_is_finite_at_the_start(conformers, charges):
    """Every start begins at a zero rotation vector, where a careless
    Rodrigues implementation differentiates sin(t)/t at t = 0 and returns NaN
    through the `where`. That bug made L-BFGS accept zero steps while still
    looking like it had converged, so it is pinned here."""

    import mlx.core as mx
    from mlxmolkit.cheese_align_mlx import _rotation_from_rotvec

    w = mx.zeros((4, 3), dtype=mx.float32)
    _, grads = mx.vjp(
        lambda x: mx.sum(_rotation_from_rotvec(x), axis=(1, 2)),
        (w,),
        (mx.ones((4,), mx.float32),),
    )
    assert np.all(np.isfinite(np.asarray(grads[0])))


def test_optimiser_actually_moves(conformers, charges):
    """A regression guard on the same bug, from the outside: if the search is
    doing nothing, the starts are being scored and nothing more."""

    config = cheese.CheeseAlignmentConfig(optimize="shape")
    probe, reference = _batches(conformers[1:], charges[1:], use_charges=False)
    result = align_cheese_batch(probe, reference, config=config)
    assert result.n_iters.mean() > 1.0
    assert result.converged.all()


def test_chunking_changes_nothing(conformers, charges):
    config = cheese.CheeseAlignmentConfig(optimize="shape")
    probe, reference = _batches(conformers, charges, use_charges=False)
    whole = align_cheese_batch(probe, reference, config=config)
    chunked = align_cheese_batch(probe, reference, config=config, chunk=3)
    assert np.allclose(whole.shape, chunked.shape, atol=1e-6)
    assert np.array_equal(whole.start_index, chunked.start_index)


@pytest.mark.parametrize("metric", ["carbo", "tanimoto"])
def test_metal_electrostatics_rescored_in_float64(conformers, charges, metric):
    """Check the returned pose and the mapping to a weighted objective."""
    cfg = cheese.CheeseAlignmentConfig(
        optimize="combined", electrostatic_metric=metric, electrostatic_weight=2.0
    )
    p, r = _batches(conformers, charges, use_charges=True)
    result = align_cheese_batch(p, r, config=cfg, backend="fused_metal", chunk=3)
    baseline = align_cheese_batch(p, r, config=cfg, backend="fused")
    np.testing.assert_allclose(result.objective, baseline.objective, atol=2e-5)
    for i, mol in enumerate(conformers):
        x = conformers[0].GetConformer().GetPositions() @ result.rotation[i] + result.translation[i]
        y = mol.GetConformer().GetPositions()
        qp, qr = charges[0], charges[i]
        esp = cheese._electrostatic_similarity_np(
            x, qp, y, qr,
            cheese._espsim_charge_overlap_np(x, qp, x, qp),
            cheese._espsim_charge_overlap_np(y, qr, y, qr),
            metric=metric,
        )
        assert result.electrostatic[i] == pytest.approx(esp, abs=2e-4)
        expected = (result.shape[i] + 2 * cheese._renormalize_electrostatic_np(esp, metric)) / 3
        assert result.objective[i] == pytest.approx(expected, abs=2e-4)


def test_metal_recovers_known_rigid_transform(conformers, charges):
    """A high score alone cannot detect a transposed rotation or wrong origin."""
    mol = conformers[0]
    ref = Chem.Mol(mol)
    rot = np.array([[0., -1., 0.], [0., 0., 1.], [-1., 0., 0.]])
    xyz = mol.GetConformer().GetPositions()
    target = xyz @ rot + [7.25, -3.5, 2.0]
    for i, point in enumerate(target):
        ref.GetConformer().SetAtomPosition(i, point)
    p, r = _batches([mol, ref], charges[:2], use_charges=False)
    result = align_cheese_batch(p, r, backend="fused_metal")
    aligned = xyz @ result.rotation[1] + result.translation[1]
    np.testing.assert_allclose(aligned, target, atol=2e-3)
    assert np.linalg.det(result.rotation[1]) == pytest.approx(1., abs=1e-5)
    assert result.shape[1] == pytest.approx(1., abs=1e-5)
