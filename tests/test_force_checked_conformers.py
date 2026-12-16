"""The optional force check governs acceptance, not just diagnostics."""
import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from mlxmolkit import conformer_pipeline_v2 as pipeline
from mlxmolkit.conformer_gate import EmbedFailureCause as Cause

TOL = 0.005


def generate(smiles, k, **kwargs):
    return pipeline.generate_conformers_nk(
        smiles, k, variant="ETKDGv3", seed=755, oversample=0,
        run_mmff=True, mmff_max_force=TOL, **kwargs,
    )


@pytest.mark.parametrize("tol", [False, True, 0, -1, np.nan, np.inf])
def test_invalid_force_tolerance(tol):
    with pytest.raises(ValueError, match="mmff_max_force"):
        pipeline.generate_conformers_nk([], run_mmff=True, mmff_max_force=tol)


def test_force_check_requires_mmff():
    with pytest.raises(ValueError, match="run_mmff"):
        pipeline.generate_conformers_nk([], mmff_max_force=TOL)


def test_missing_parameters_do_not_consume_attempts_or_discard_siblings():
    a, b = generate(["OB(O)c1ccccc1", "CCO"], 2).molecules
    assert not a.mmff_applied and a.mmff_error
    assert a.n_requested == 2 and a.n_attempted == 0
    assert a.positions_3d == a.max_abs_force == []
    assert b.mmff_applied and b.converged == [True, True]
    assert all(0 <= f <= TOL for f in b.max_abs_force)


def test_force_check_retries_only_short_molecules(monkeypatch):
    seen = []

    def minimize(params, counts, positions, **opts):
        assert opts["max_force_tol"] == TOL and opts["return_gradients"]
        seen.append(counts)
        n = sum(counts)
        gradient = np.zeros_like(positions)
        # Simulate an optimizer that reports success despite a large residual
        # on the last coordinate of only the second molecule.
        if len(seen) == 1:
            gradient[-1] = 2 * TOL
        return positions, np.zeros(n), np.ones(n, bool), gradient

    monkeypatch.setattr(pipeline, "mmff_minimize_nk", minimize)
    a, b = generate(["CC", "CCO"], 1, max_attempts=2, return_failed=True).molecules
    assert seen == [[1, 1], [1]]
    assert a.max_abs_force == [0.] and a.n_attempted == 1
    assert b.max_abs_force == pytest.approx([2*TOL, 0.])
    assert b.n_failed_by_cause == {"MMFF_MINIMIZATION": 1}
    assert b.fail_stage == ["mmff", None]
    assert b.fail_cause == [Cause.MMFF_MINIMIZATION, None]
    assert b.converged == [False, True]
    assert b.stereo_ok == [True, True]


@pytest.mark.parametrize("failure", ["energy", "gradient", "solver"])
def test_rollback_or_exhaustion_cannot_supply_a_conformer(monkeypatch, failure):
    def minimize(params, counts, positions, **kwargs):
        gradient = np.zeros_like(positions)
        if failure == "gradient":
            gradient[0] = np.nan
        energy = np.array([np.nan if failure == "energy" else 0.])
        return positions, energy, np.array([failure != "solver"]), gradient

    monkeypatch.setattr(pipeline, "mmff_minimize_nk", minimize)
    mol, = generate(["CCO"], 1, max_attempts=1).molecules
    assert mol.positions_3d == [] and mol.n_attempted == 1
    assert mol.n_failed_by_cause == {
        "NON_FINITE" if failure == "energy" else "MMFF_MINIMIZATION": 1,
    }


@pytest.mark.parametrize("stage", ["dg", "collapse", "etk"])
def test_each_stage_can_reject_an_attempt(monkeypatch, stage):
    dg = pipeline.dg_minimize_shared
    etk = pipeline.etk_minimize_shared
    etk_calls = []

    def dg_result(*args, **opts):
        xyz, e, status = dg(*args, **opts)
        if stage == ("collapse" if opts["fourth_dim_weight"] == 1.0 else "dg"):
            status = np.ones_like(status)
        return xyz, e, status

    def etk_result(*args, **opts):
        xyz, e, status = etk(*args, **opts)
        etk_calls.append(opts["max_iters"])
        if stage == "etk":
            status = np.ones_like(status)
        return xyz, e, status

    monkeypatch.setattr(pipeline, "dg_minimize_shared", dg_result)
    monkeypatch.setattr(pipeline, "etk_minimize_shared", etk_result)
    mol, = generate(["CCO"], 1, max_attempts=1, etk_max_iters=500).molecules
    reason = {"dg": "FIRST_MINIMIZATION", "collapse": "MINIMIZE_FOURTH_DIMENSION",
              "etk": "ETK_MINIMIZATION"}[stage]
    assert mol.positions_3d == [] and mol.n_failed_by_cause == {reason: 1}
    if stage == "etk":
        assert etk_calls == [500]  # an explicit budget disables auto-continuation


def test_warm_start_only_retries_unfinished_etk_with_original_bounds(monkeypatch):
    etk = pipeline.etk_minimize_shared
    calls = []

    def minimize(batch, pos, **opts):
        calls.append((batch, pos.copy()))
        xyz, e, status = etk(batch, pos, **opts)
        if len(calls) == 1:
            # Ethanol may begin at a stationary point. Move only the
            # unfinished geometry so a cold restart would be detectable.
            xyz = xyz.copy()
            xyz[len(xyz)//2] += 0.03
            status = np.array([0, 1])
        return xyz, e, status

    monkeypatch.setattr(pipeline, "etk_minimize_shared", minimize)
    mol, = generate(["CCO"], 2, max_attempts=2).molecules
    assert len(mol.positions_3d) == 2
    (first, start), (second, warm) = calls
    assert len(start) == 2 * len(warm)
    assert not np.array_equal(start[len(warm):], warm)
    for term in ("etk_dist12_lb", "etk_dist13_ub"):
        bounds = getattr(second, term)
        assert len(bounds)
        np.testing.assert_array_equal(bounds, getattr(first, term)[-len(bounds):])


def test_force_checked_geometries_are_chunk_invariant_and_auditable(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected external embedding or minimization")

    for name in ("EmbedMolecule", "EmbedMultipleConfs", "MMFFOptimizeMolecule", "UFFOptimizeMolecule"):
        monkeypatch.setattr(AllChem, name, forbidden)
    smiles = ["CCO", "C[C@H](O)C(=O)O", "CC#N", "COc1ccccc1"]
    one = generate(smiles, 3, max_confs_per_batch=64)
    split = generate(smiles, 3, max_confs_per_batch=2)
    for smi, a, b in zip(smiles, one.molecules, split.molecules):
        assert a.converged == b.converged == [True] * 3
        assert a.n_attempted == b.n_attempted
        assert a.max_abs_force == b.max_abs_force
        np.testing.assert_array_equal(a.positions_3d, b.positions_3d)
        mol = Chem.AddHs(Chem.MolFromSmiles(smi))
        props = AllChem.MMFFGetMoleculeProperties(mol)
        for xyz, peak, energy in zip(a.positions_3d, a.max_abs_force, a.energies):
            assert 0 <= peak <= TOL
            conf = Chem.Conformer(len(xyz))
            conf.SetPositions(xyz.astype(float))
            mol.RemoveAllConformers()
            mol.AddConformer(conf)
            oracle = AllChem.MMFFGetMoleculeForceField(mol, props)
            assert abs(oracle.CalcEnergy() - energy) < 0.002
            assert np.max(np.abs(oracle.CalcGrad())) == pytest.approx(peak, abs=0.0005)


@pytest.mark.parametrize("cause", [Cause.BOND_LENGTH, Cause.LINEAR_ANGLE])
@pytest.mark.parametrize("repaired", [False, True])
def test_only_the_intermediate_strain_can_be_repaired(monkeypatch, cause, repaired):
    check = pipeline.cg.check_final
    stages = []

    def strained(*args, after_mmff=False):
        result = check(*args, after_mmff=after_mmff)
        stages.append(after_mmff)
        if not (after_mmff and repaired):
            result.cause[:] = cause
        return result

    monkeypatch.setattr(pipeline.cg, "check_final", strained)
    mol, = generate(["CCO"], 1, max_attempts=1).molecules
    assert stages == [False, True]
    assert len(mol.positions_3d) == int(repaired)
    assert mol.n_failed_by_cause == ({} if repaired else {cause.name: 1})
