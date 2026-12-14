"""The hand-derived pose gradient must equal the one autodiff computes.

A hand-written derivative is worth only the check behind it, and the check
worth having is a second, independent derivation of the same quantity. The
kernel accumulates ``dO/dM`` and ``dO/dT`` in registers from the closed form;
the reference differentiates the MLX expression for the overlap. They share no
code, so agreement is evidence.

The poses are random rotations and translations, not the identity: a gradient
bug that only shows away from the start would otherwise pass.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

from mlxmolkit import cheese
from mlxmolkit.cheese_align_fused import fused_overlap_pose_grad, pack_align_inputs
from mlxmolkit.cheese_align_mlx import align_cheese_batch

RDLogger.DisableLog("rdApp.*")

SMILES = [
    "CC(=O)Oc1ccccc1C(=O)O",
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "COc1cc2c(cc1OC)CCN(C2)C",
    "CC(=O)Nc1ccc(O)cc1",
    "OCC1OC(O)C(O)C(O)C1O",
]

_ESP_A = [float(v) for v in cheese._ESPSIM_GAUSS_A_NP.reshape(-1)]
_ESP_B = [float(v) for v in cheese._ESPSIM_GAUSS_B_NP.reshape(-1)]


def _conformer(smiles: str, seed: int = 0xC0FFEE):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    assert AllChem.EmbedMolecule(mol, params) == 0, smiles
    AllChem.MMFFOptimizeMolecule(mol, maxIters=200)
    mol = Chem.RemoveHs(mol)
    AllChem.ComputeGasteigerCharges(mol)
    return mol


@pytest.fixture(scope="module")
def setup():
    mols = [_conformer(s) for s in SMILES]
    charges = [
        np.nan_to_num(np.array([a.GetDoubleProp("_GasteigerCharge") for a in m.GetAtoms()]))
        for m in mols
    ]
    probe = cheese.cheese_batch_from_rdkit_mols([mols[0]] * len(mols), [charges[0]] * len(mols))
    reference = cheese.cheese_batch_from_rdkit_mols(mols, charges)
    return mols, charges, probe, reference


def _random_poses(n, seed=0):
    rng = np.random.default_rng(seed)
    mats = np.zeros((n, 3, 3))
    for i in range(n):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        mats[i] = q * np.sign(np.linalg.det(q))
    return (
        mx.array(mats.astype(np.float32)),
        mx.array(rng.normal(scale=2.0, size=(n, 3)).astype(np.float32)),
    )


def _reference_overlaps(probe, reference, centroid):
    """The overlap as an MLX expression, for autodiff to differentiate."""

    body = mx.array(
        (np.asarray(probe.coords).astype(np.float64) - centroid[:, None, :]).astype(np.float32)
    )
    p_exp, p_amp = cheese.atom_gaussian_parameters_mlx(probe.atomic_numbers)
    r_exp, r_amp = cheese.atom_gaussian_parameters_mlx(reference.atomic_numbers)
    p_amp = p_amp * probe.mask
    r_amp = r_amp * reference.mask
    p_q = probe.charges * probe.mask
    r_q = reference.charges * reference.mask
    ref_xyz = reference.coords

    def overlaps(mats, trans):
        placed = mx.matmul(body, mats) + trans[:, None, :]
        aa = mx.sum(placed * placed, -1)[..., :, None]
        bb = mx.sum(ref_xyz * ref_xyz, -1)[..., None, :]
        dist2 = mx.maximum(aa + bb - 2.0 * mx.matmul(placed, mx.swapaxes(ref_xyz, -1, -2)), 0.0)
        exp_sum = mx.maximum(p_exp[:, :, None] + r_exp[:, None, :], 1e-12)
        pref = (mx.array(np.pi, dtype=mx.float32) / exp_sum) ** 1.5
        shape = mx.sum(
            p_amp[:, :, None] * r_amp[:, None, :] * pref
            * mx.exp(-(p_exp[:, :, None] * r_exp[:, None, :] / exp_sum) * dist2),
            axis=(1, 2),
        )
        qq = p_q[:, :, None] * r_q[:, None, :]
        esp = mx.zeros_like(shape)
        for a_k, b_k in zip(_ESP_A, _ESP_B):
            esp = esp + a_k * mx.sum(qq * mx.exp(b_k * dist2), axis=(1, 2))
        return shape, esp

    return overlaps


def test_kernel_values_match_the_mlx_expression(setup):
    mols, _, probe, reference = setup
    probe_packed, centroid = pack_align_inputs(probe, centre=True)
    ref_packed, _ = pack_align_inputs(reference)
    mats, trans = _random_poses(len(mols))
    row_pair = mx.array(np.arange(len(mols), dtype=np.uint32))

    so, eo, *_ = fused_overlap_pose_grad(probe_packed, ref_packed, row_pair, mats, trans)
    shape_ref, esp_ref = _reference_overlaps(probe, reference, centroid)(mats, trans)
    mx.eval(so, eo, shape_ref, esp_ref)

    assert np.allclose(np.asarray(so), np.asarray(shape_ref), rtol=1e-5)
    assert np.allclose(np.asarray(eo), np.asarray(esp_ref), rtol=1e-5)


@pytest.mark.parametrize("channel,index", [("shape", 0), ("electrostatic", 1)])
def test_hand_derived_gradient_matches_autodiff(setup, channel, index):
    mols, _, probe, reference = setup
    probe_packed, centroid = pack_align_inputs(probe, centre=True)
    ref_packed, _ = pack_align_inputs(reference)
    mats, trans = _random_poses(len(mols), seed=index + 1)
    row_pair = mx.array(np.arange(len(mols), dtype=np.uint32))

    _, _, d_so_dt, d_so_dm, d_eo_dt, d_eo_dm = fused_overlap_pose_grad(
        probe_packed, ref_packed, row_pair, mats, trans
    )
    kernel_dm, kernel_dt = (d_so_dm, d_so_dt) if index == 0 else (d_eo_dm, d_eo_dt)

    overlaps = _reference_overlaps(probe, reference, centroid)
    _, grads = mx.vjp(
        lambda m, t: overlaps(m, t)[index],
        (mats, trans),
        (mx.ones((len(mols),), mx.float32),),
    )
    auto_dm, auto_dt = grads
    mx.eval(kernel_dm, kernel_dt, auto_dm, auto_dt)

    def worst(a, b):
        b = np.asarray(b)
        return float(np.max(np.abs(np.asarray(a) - b)) / max(float(np.max(np.abs(b))), 1e-9))

    assert worst(kernel_dm, auto_dm) < 1e-5, f"{channel} dO/dM"
    assert worst(kernel_dt, auto_dt) < 1e-5, f"{channel} dO/dT"


def test_backends_reach_the_same_overlays(setup):
    """End to end: the two backends must agree on the overlays they find."""

    _, _, probe, reference = setup
    for optimize, weight in (("shape", None), ("combined", 1.0)):
        config = cheese.CheeseAlignmentConfig(optimize=optimize, electrostatic_weight=weight)
        fused = align_cheese_batch(probe, reference, config=config, backend="fused")
        fast = align_cheese_batch(probe, reference, config=config, backend="fused_lbfgs")
        np.testing.assert_allclose(fast.objective, fused.objective, atol=1e-5)
        auto = align_cheese_batch(probe, reference, config=config, backend="autodiff")
        assert np.allclose(fused.shape, auto.shape, atol=2e-3), optimize
        assert np.allclose(fused.combined, auto.combined, atol=2e-3), optimize


@pytest.mark.parametrize("mode,metric", [("shape", "carbo"), ("combined", "carbo"),
                                         ("combined", "tanimoto")])
def test_default_preserves_fused_results(setup, mode, metric):
    from inspect import signature

    assert signature(align_cheese_batch).parameters["backend"].default == "fused_state"
    _, _, probe, reference = setup
    config = cheese.CheeseAlignmentConfig(
        optimize=mode, electrostatic_metric=metric, electrostatic_weight=1.0
    )
    # Include a partial last chunk and an iteration-limited result.
    opts = dict(config=config, chunk=4, max_iters=5)
    default = align_cheese_batch(probe, reference, **opts)
    fused = align_cheese_batch(probe, reference, backend="fused", **opts)
    for field, expected in vars(fused).items():
        np.testing.assert_array_equal(getattr(default, field), expected, err_msg=field)


def test_unknown_backend_is_refused(setup):
    _, _, probe, reference = setup
    with pytest.raises(ValueError, match="backend"):
        align_cheese_batch(probe, reference, backend="cuda")


def test_padding_is_dropped_not_carried(setup):
    """A batch padded to its largest molecule must score as its own size.

    The kernel walks CSR ranges, so padded atoms are not visited at all; this
    fails loudly if the packing ever starts including them.
    """

    mols, charges, _, _ = setup
    small = cheese.cheese_batch_from_rdkit_mols(mols[:1], charges[:1])
    padded = cheese.cheese_batch_from_rdkit_mols(
        mols[:1], charges[:1], pad_to=int(small.coords.shape[1]) + 17
    )
    for batch in (small, padded):
        packed, centroid = pack_align_inputs(batch, centre=True)
        ref_packed, _ = pack_align_inputs(batch)
        mats, trans = _random_poses(1, seed=7)
        so, _, *_ = fused_overlap_pose_grad(
            packed, ref_packed, mx.array(np.zeros(1, np.uint32)), mats, trans
        )
        mx.eval(so)
        batch.__dict__.setdefault("_so", float(so[0]))
    assert small.__dict__["_so"] == pytest.approx(padded.__dict__["_so"], rel=1e-5)


def test_pose_direction_mixed_history():
    """Compare all history lengths against dense inverse BFGS updates."""
    from mlxmolkit._pose_direction import pose_direction

    rng = np.random.default_rng(42)
    g = rng.normal(size=(11, 6))
    s = rng.normal(size=(11, 10, 6))
    y = s * np.arange(1, 7)
    rho = 1 / (s * y).sum(axis=-1)
    actual = pose_direction(
        *(mx.array(x, dtype=mx.float32) for x in (g, s, y, rho)),
        mx.arange(11, dtype=mx.int32),
    )
    expected = []
    for i in range(11):
        h = np.eye(6)
        if i:
            h *= (s[i, 0] @ y[i, 0]) / (y[i, 0] @ y[i, 0])
        for j in reversed(range(i)):
            v = np.eye(6) - rho[i, j] * np.outer(s[i, j], y[i, j])
            h = v @ h @ v.T + rho[i, j] * np.outer(s[i, j], s[i, j])
        expected.append(-h @ g[i])
    np.testing.assert_allclose(np.asarray(actual), expected, atol=2e-6)


@pytest.mark.parametrize("backend", ["fused_compact", "fused_metal", "fused_state"])
def test_active_pose_order_and_history(setup, backend):
    mols, charges, _, _ = setup
    # A non-contiguous majority of self pairs finishes early. Vary both
    # sides to exercise the original pair IDs after gathering active rows.
    i = np.arange(300) % len(mols)
    j = i.copy()
    j[::5] = (j[::5] + 1) % len(mols)

    def batch(ids):
        return cheese.cheese_batch_from_rdkit_mols(
            [mols[k] for k in ids], [charges[k] for k in ids]
        )

    p, r = batch(i), batch(j)
    cfg = cheese.CheeseAlignmentConfig(optimize="combined", electrostatic_weight=1.)
    reference = "fused" if backend == "fused_state" else "fused_lbfgs"
    baseline = align_cheese_batch(p, r, config=cfg, backend=reference)
    result = align_cheese_batch(p, r, config=cfg, backend=backend)
    for key, value in vars(baseline).items():
        np.testing.assert_array_equal(getattr(result, key), value, err_msg=key)


def test_shape_specialization_keeps_values_and_derivatives(setup):
    _, _, probe, reference = setup
    p, _ = pack_align_inputs(probe, centre=True)
    r, _ = pack_align_inputs(reference)
    rows = mx.arange(len(probe.coords), dtype=mx.uint32)
    rotation, translation = _random_poses(len(rows), seed=12)
    args = (p, r, rows, rotation, translation)
    full = fused_overlap_pose_grad(*args)
    shape = fused_overlap_pose_grad(*args, with_esp=False)
    for i in (0, 2, 3):
        np.testing.assert_array_equal(np.asarray(shape[i]), np.asarray(full[i]))
    for i in (1, 4, 5):
        np.testing.assert_array_equal(np.asarray(shape[i]), 0.0)


def test_esp_reuse_preserves_nine_term_accumulation():
    from mlxmolkit.cheese_align_mlx import _esp_sum

    rng = np.random.default_rng(46)
    qq = mx.array(rng.normal(size=(35, 11, 17)), dtype=mx.float32)
    d2 = mx.array(rng.uniform(0, 400, size=qq.shape), dtype=mx.float32)
    expected = mx.zeros((len(qq),), dtype=mx.float32)
    for a, b in zip(_ESP_A, _ESP_B):
        expected = expected + a * mx.sum(qq * mx.exp(b * d2), axis=(1, 2))
    np.testing.assert_array_equal(np.asarray(_esp_sum(qq, d2)), np.asarray(expected))


def test_self_overlap_reuse_distinguishes_all_inputs():
    from mlxmolkit.cheese_align_mlx import _self_esp, _self_overlap, _self_terms

    # Five rows differ by just one field, repeated in non-contiguous order.
    rng = np.random.default_rng(87)
    xyz = np.tile(rng.normal(size=(1, 7, 3)), (5, 1, 1))
    exp = np.ones((5, 7))
    amp = np.ones((5, 7))
    q = np.tile(rng.normal(size=(1, 7)), (5, 1))
    xyz[1, 0, 0] += 1
    exp[2, 0] += 1
    amp[3, 0] += 1
    q[4, 0] += 1
    ids = rng.integers(0, 5, size=4103)
    x, e, a, c = [mx.array(v[ids], dtype=mx.float32) for v in (xyz, exp, amp, q)]
    shape, esp = _self_terms(x, e, a, c)
    np.testing.assert_array_equal(np.asarray(shape), np.asarray(_self_overlap(x, e, a)))
    np.testing.assert_array_equal(np.asarray(esp), np.asarray(_self_esp(x, c)))


@pytest.mark.parametrize("transpose", [False, True])
def test_pose_product_and_both_gradients_match_matmul(transpose):
    from mlxmolkit._pose_product import product

    rng = np.random.default_rng(76)
    x, y, cot = [mx.array(rng.normal(size=(4097, 3, 3)), dtype=mx.float32)
                 for _ in range(3)]
    if transpose:
        x, y = mx.swapaxes(x, 1, 2), mx.swapaxes(y, 1, 2)
    expected, derivatives = mx.vjp(mx.matmul, (x, y), (cot,))
    actual, gradients = mx.vjp(product, (x, y), (cot,))
    for a, b in zip((*actual, *gradients), (*expected, *derivatives)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_pose_rotation_vjp_matches_at_zero_and_taylor_boundary():
    from mlxmolkit._pose_product import product
    from mlxmolkit.cheese_align_mlx import _rotation_from_rotvec

    rng = np.random.default_rng(31)
    params = rng.normal(size=(4097, 6)).astype(np.float32)
    params[:4, :3] = [[0, 0, 0], [1e-6, 0, 0], [9.99e-5, 0, 0], [1.001e-4, 0, 0]]
    params = mx.array(params)
    base, cot = [mx.array(rng.normal(size=(len(params), 3, 3)), dtype=mx.float32)
                 for _ in range(2)]

    def evaluate(multiply):
        def pose(x):
            return multiply(_rotation_from_rotvec(x[:, :3], multiply), base)
        values, grads = mx.vjp(pose, (params,), (cot,))
        return np.asarray(values[0]), np.asarray(grads[0])

    for a, b in zip(evaluate(product), evaluate(mx.matmul)):
        assert np.isfinite(a).all()
        np.testing.assert_array_equal(a, b)


def test_large_pose_batch_matches_reference_through_compaction(setup):
    mols, charges, _, _ = setup
    i = np.arange(1031) % len(mols)
    j = i.copy()
    j[::8] = (j[::8] + 1) % len(mols)

    def batch(ids):
        return cheese.cheese_batch_from_rdkit_mols(
            [mols[k] for k in ids], [charges[k] for k in ids]
        )

    probe, ref = batch(i), batch(j)
    config = cheese.CheeseAlignmentConfig(optimize="combined", electrostatic_weight=1.)
    expected = align_cheese_batch(probe, ref, config=config, backend="fused")
    actual = align_cheese_batch(probe, ref, config=config, backend="fused_state")
    for field, value in vars(expected).items():
        np.testing.assert_array_equal(getattr(actual, field), value, err_msg=field)
