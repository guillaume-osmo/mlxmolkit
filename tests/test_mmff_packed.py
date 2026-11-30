"""Tests for cross-molecule (packed) MLX MMFF energy.

The packed path has to be the same potential as the single-molecule path and
as RDKit's MMFF94. The bugs worth guarding against only show up when the packed
molecules differ in size or in geometry count, so nothing here packs equals.
"""
import numpy as np
import mlx.core as mx
import pytest
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdForceFieldHelpers

from mlxmolkit.mmff_params import extract_mmff_params
from mlxmolkit.mmff_energy_mlx import params_to_mlx, mmff_energy_batch
from mlxmolkit.mmff_energy_packed import (
    make_packed_energy_and_grad_fn,
    make_packed_energy_fn,
    mmff_energy_packed,
    mmff_energy_ragged,
    pack_molecules,
    pack_positions,
)

RDLogger.DisableLog("rdApp.*")

# 13, 24 and 51 atoms with hydrogens: deliberately unequal.
SIZED = [
    ("c1ccccc1O", 13),
    ("CN1C=NC2=C1C(=O)N(C(=O)N2C)C", 24),
    ("CN1CCN(CC1)c1ccc(Nc2nccc(n2)Nc2ccccc2)cc1", 51),
]

PARITY_SMILES = [
    "CCCCO", "c1ccccc1O", "CC(=O)Nc1ccc(O)cc1",
    "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",
    "CN1CCN(CC1)c1ccc(Nc2nccc(n2)Nc2ccccc2)cc1", "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "NC(=O)c1ccccc1", "CSCC[C@H](N)C(=O)O", "c1ccc2[nH]ccc2c1", "OCCN(CCO)CCO",
]


def _embed(smiles: str, n_confs: int, optimise: bool = False):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=n_confs, randomSeed=7))
    assert len(cids) == n_confs
    if optimise:
        AllChem.MMFFOptimizeMoleculeConfs(mol, numThreads=0, maxIters=400)
    pos = np.stack([mol.GetConformer(c).GetPositions() for c in cids]).astype(np.float32)
    return mol, pos


def _single(params, pos: np.ndarray) -> np.ndarray:
    return np.asarray(mmff_energy_batch(params_to_mlx(params), mx.array(pos)))


def _rdkit(mol) -> np.ndarray:
    props = rdForceFieldHelpers.MMFFGetMoleculeProperties(mol)
    return np.array([
        rdForceFieldHelpers.MMFFGetMoleculeForceField(mol, props, confId=c.GetId()).CalcEnergy()
        for c in mol.GetConformers()
    ])


@pytest.fixture(scope="module")
def sized():
    """Three molecules of 13/24/51 atoms with 5/2/3 geometries (ragged)."""
    reps = [5, 2, 3]
    mols, params, pos = [], [], []
    for (smi, n_expected), r in zip(SIZED, reps):
        mol, x = _embed(smi, r)
        assert mol.GetNumAtoms() == n_expected
        mols.append(mol)
        params.append(extract_mmff_params(mol))
        pos.append(x)
    packed = pack_molecules(params, reps)
    return mols, params, pos, reps, packed


class TestPackedLayout:
    def test_shapes_and_slots(self, sized):
        _, _, _, reps, packed = sized
        assert packed.n_mols == 3
        assert packed.n_slots == sum(reps)
        assert packed.n_atoms == 5 * 13 + 2 * 24 + 3 * 51
        assert [packed.mol_slots(m) for m in range(3)] == [
            slice(0, 5), slice(5, 7), slice(7, 10)
        ]

    def test_no_term_crosses_a_slot_boundary(self, sized):
        sized[-1].validate()

    def test_validate_catches_a_leaking_term(self, sized):
        """validate() must actually fail on the bug it exists to catch."""
        _, params, _, reps, _ = sized
        bad = pack_molecules(params, reps)
        idx = np.array(bad.params.vdw_idx2)
        idx[0] = bad.n_atoms - 1  # first slot's vdW pair now reaches the last slot
        bad.params.vdw_idx2 = mx.array(idx)
        with pytest.raises(AssertionError, match="slot boundary"):
            bad.validate()

    def test_term_counts_are_exactly_the_sum(self, sized):
        """No padding terms: packed term count == sum over slots, per family."""
        _, params, _, reps, packed = sized
        for name in ("bond_idx1", "angle_idx1", "strbend_idx1", "oop_idx1",
                     "torsion_idx1", "vdw_idx1", "ele_idx1"):
            want = sum(getattr(p, name).shape[0] * r for p, r in zip(params, reps))
            assert getattr(packed.params, name).shape[0] == want, name

    def test_rejects_bad_input(self, sized):
        _, params, pos, reps, packed = sized
        with pytest.raises(ValueError):
            pack_molecules([])
        with pytest.raises(ValueError):
            pack_molecules(params, [1, 0, 1])
        with pytest.raises(ValueError):
            pack_positions(packed, pos[:2])
        with pytest.raises(ValueError):
            pack_positions(packed, [pos[0][:2], pos[1], pos[2]])
        with pytest.raises(ValueError):
            mmff_energy_packed(packed, mx.zeros((packed.n_atoms - 1, 3)))


class TestPackedMatchesSingleMolecule:
    def test_mixed_sizes_ragged_counts(self, sized):
        """13-, 24- and 51-atom molecules, 5/2/3 geometries, in one call."""
        _, params, pos, _, packed = sized
        e = mmff_energy_packed(packed, pack_positions(packed, pos))
        assert e.shape == (packed.n_slots,)
        for m, got in enumerate(packed.split(e)):
            want = _single(params[m], pos[m])
            np.testing.assert_allclose(
                got, want, rtol=2e-5, atol=1e-4,
                err_msg=f"molecule {m} ({params[m].n_atoms} atoms)",
            )

    @pytest.mark.parametrize("order", [(0, 1, 2), (2, 0, 1), (1, 2, 0), (2, 1, 0)])
    def test_independent_of_pack_order(self, sized, order):
        """Each molecule's energy must not depend on where it sits in the pack."""
        _, params, pos, reps, _ = sized
        packed = pack_molecules([params[i] for i in order], [reps[i] for i in order])
        e = packed.split(mmff_energy_packed(
            packed, pack_positions(packed, [pos[i] for i in order])))
        for k, i in enumerate(order):
            np.testing.assert_allclose(e[k], _single(params[i], pos[i]), rtol=2e-5, atol=1e-4)

    def test_alone_equals_in_company(self, sized):
        """A molecule packed alone and packed with others gives the same bits-ish."""
        _, params, pos, reps, packed = sized
        full = packed.split(mmff_energy_packed(packed, pack_positions(packed, pos)))
        for m in range(3):
            solo = pack_molecules([params[m]], [reps[m]])
            e = np.asarray(mmff_energy_packed(solo, pack_positions(solo, [pos[m]])))
            np.testing.assert_allclose(e, full[m], rtol=2e-5, atol=1e-4)

    def test_leading_batch_axis(self, sized):
        """(B, A, 3) positions -> (B, n_slots), each row its own evaluation."""
        _, params, pos, _, packed = sized
        x0 = pack_positions(packed, pos)
        rng = np.random.default_rng(0)
        x1 = x0 + mx.array(rng.normal(0, 0.02, x0.shape).astype(np.float32))
        e = np.asarray(mmff_energy_packed(packed, mx.stack([x0, x1])))
        assert e.shape == (2, packed.n_slots)
        np.testing.assert_allclose(e[0], np.asarray(mmff_energy_packed(packed, x0)), rtol=1e-6)
        np.testing.assert_allclose(e[1], np.asarray(mmff_energy_packed(packed, x1)), rtol=1e-6)

    def test_compiled_matches_eager(self, sized):
        _, _, pos, _, packed = sized
        x = pack_positions(packed, pos)
        np.testing.assert_allclose(
            np.asarray(make_packed_energy_fn(packed)(x)),
            np.asarray(mmff_energy_packed(packed, x)), rtol=1e-5, atol=1e-4,
        )


@pytest.fixture(scope="module")
def ragged():
    """13/24/51-atom molecules with 7/3/11 distorted geometries."""
    counts = [7, 3, 11]
    params, pos = [], []
    rng = np.random.default_rng(3)
    for (smi, _), g in zip(SIZED, counts):
        mol, x = _embed(smi, 1)
        x = x + rng.normal(0, 0.05, (g, *x.shape[1:])).astype(np.float32)
        params.append(extract_mmff_params(mol))
        pos.append(x)
    return params, pos, counts


class TestRagged:
    """mmff_energy_ragged: per-molecule geometry counts that share no divisor."""

    @pytest.mark.parametrize("batch", [None, 1, 2, 4, 5, 16])
    def test_matches_single_molecule(self, ragged, batch):
        params, pos, counts = ragged
        out = mmff_energy_ragged(params, pos, batch=batch)
        assert [e.shape for e in out] == [(g,) for g in counts]
        for p, x, e in zip(params, pos, out):
            np.testing.assert_allclose(e, _single(p, x), rtol=2e-5, atol=1e-4)

    def test_fill_geometries_do_not_reach_the_output(self, ragged):
        """The fill re-evaluates the last geometry; changing which geometry is
        last must change only that geometry's own energy."""
        params, pos, _ = ragged
        base = mmff_energy_ragged(params, pos, batch=4)
        moved = [x.copy() for x in pos]
        # A real distortion: a rigid shift would leave the energy unchanged.
        moved[0][-1] += np.random.default_rng(5).normal(0, 0.2, moved[0][-1].shape).astype(np.float32)
        out = mmff_energy_ragged(params, moved, batch=4)
        assert np.array_equal(out[0][:-1], base[0][:-1])
        assert abs(out[0][-1] - base[0][-1]) > 1e-2
        assert np.array_equal(out[1], base[1]) and np.array_equal(out[2], base[2])

    def test_chunking_does_not_change_results(self, ragged):
        params, pos, _ = ragged
        whole = mmff_energy_ragged(params, pos, batch=4)
        for limit in (1, 8, 12):  # forces 3, 2-3 and 2 chunks
            parts = mmff_energy_ragged(params, pos, batch=4, max_energies=limit)
            for a, b in zip(parts, whole):
                np.testing.assert_allclose(a, b, rtol=2e-5, atol=1e-4)

    def test_rejects_empty(self, ragged):
        params, pos, _ = ragged
        with pytest.raises(ValueError):
            mmff_energy_ragged(params, [pos[0][:0], pos[1], pos[2]])


class TestNoCrossTalk:
    """The failure that yields plausible-but-wrong energies: one slot's atoms
    contributing to another slot's sum. Checked by behaviour, not by layout."""

    def test_moving_one_slot_changes_only_that_slot(self, sized):
        _, _, pos, _, packed = sized
        x0 = np.asarray(pack_positions(packed, pos))
        e0 = np.asarray(mmff_energy_packed(packed, mx.array(x0)))
        rng = np.random.default_rng(1)
        for s in range(packed.n_slots):
            a, n = int(packed.slot_atom_start[s]), int(packed.slot_n_atoms[s])
            x = x0.copy()
            x[a:a + n] += rng.normal(0, 0.3, (n, 3)).astype(np.float32)
            e = np.asarray(mmff_energy_packed(packed, mx.array(x)))
            others = np.arange(packed.n_slots) != s
            # Exactly zero, not small: other slots see bit-identical inputs.
            assert np.array_equal(e[others], e0[others]), f"slot {s} leaked"
            assert abs(e[s] - e0[s]) > 1e-2, f"slot {s} did not respond"

    def test_translating_slots_onto_each_other_changes_nothing(self, sized):
        """Stack every slot at the same place in space. If any vdW/electrostatic
        pair spanned two slots, the overlapping atoms would blow the energy up."""
        _, _, pos, _, packed = sized
        x0 = np.asarray(pack_positions(packed, pos))
        e0 = np.asarray(mmff_energy_packed(packed, mx.array(x0)))
        x = x0.copy()
        for s in range(packed.n_slots):
            a, n = int(packed.slot_atom_start[s]), int(packed.slot_n_atoms[s])
            x[a:a + n] -= x[a:a + n].mean(axis=0)  # all centroids at the origin
        e = np.asarray(mmff_energy_packed(packed, mx.array(x)))
        np.testing.assert_allclose(e, e0, rtol=2e-5, atol=2e-4)

    def test_gradient_is_block_diagonal(self, sized):
        """d E_slot / d x is zero outside the slot's own atoms, exactly."""
        _, _, pos, _, packed = sized
        x = pack_positions(packed, pos)
        for s in (0, 5, packed.n_slots - 1):
            g = np.asarray(mx.grad(lambda p: mmff_energy_packed(packed, p)[s])(x))
            a, n = int(packed.slot_atom_start[s]), int(packed.slot_n_atoms[s])
            outside = np.ones(packed.n_atoms, dtype=bool)
            outside[a:a + n] = False
            assert np.all(g[outside] == 0.0)
            assert np.abs(g[a:a + n]).max() > 1e-3

    def test_energy_and_grad_fn(self, sized):
        _, params, pos, _, packed = sized
        x = pack_positions(packed, pos)
        e, g = make_packed_energy_and_grad_fn(packed)(x)
        np.testing.assert_allclose(
            np.asarray(e), np.asarray(mmff_energy_packed(packed, x)), rtol=1e-5, atol=1e-4)
        # First slot's gradient equals the single-molecule autodiff gradient.
        p0 = params_to_mlx(params[0])
        g0 = mx.grad(lambda p: mx.sum(mmff_energy_batch(p0, p)))(mx.array(pos[0][:1]))
        np.testing.assert_allclose(
            np.asarray(g)[:13], np.asarray(g0)[0], rtol=1e-3, atol=1e-3)


class TestPackedMatchesRDKit:
    """The correctness gate: the packed energy IS RDKit's MMFF94 energy."""

    def test_parity_ten_molecules_six_conformers_one_call(self):
        mols, params, pos = [], [], []
        for smi in PARITY_SMILES:
            mol, x = _embed(smi, 6, optimise=True)
            mols.append(mol)
            params.append(extract_mmff_params(mol))
            pos.append(x)
        sizes = {p.n_atoms for p in params}
        assert len(sizes) > 5  # the pack really is heterogeneous

        packed = pack_molecules(params, 6)
        packed.validate()
        e = packed.split(mmff_energy_packed(packed, pack_positions(packed, pos)))

        for m, mol in enumerate(mols):
            ref = _rdkit(mol)
            gap = e[m].astype(np.float64) - ref
            centred = gap - gap.mean()
            # Float32 floor. Measured 4e-5 centred / 7e-5 raw against RDKit
            # 2025.09.4 and 2026.09.2 once the angle-bend constants matched
            # RDKit's; with the old rounded ones this was 1.3e-3 / 4e-3.
            assert np.abs(centred).max() < 2e-4, (PARITY_SMILES[m], centred)
            assert np.abs(gap).max() < 3e-4, (PARITY_SMILES[m], gap)


LINEAR_SMILES = ["CC#N", "C#CCN", "CC#CC", "N#Cc1ccc(O)cc1", "C=C=C", "O=C=O",
                 "CN=[N+]=[N-]", "C[N+]#[C-]", "CC#CC#N"]


@pytest.fixture(scope="module")
def linear_set():
    rng = np.random.default_rng(0)
    mols, params, pos = [], [], []
    for smi in LINEAR_SMILES:
        mol = Chem.AddHs(Chem.MolFromSmiles(smi))
        assert AllChem.EmbedMolecule(mol, randomSeed=7) >= 0
        AllChem.MMFFOptimizeMolecule(mol)
        x0 = mol.GetConformer().GetPositions()
        x = np.stack([x0 + (rng.normal(0, 0.08, x0.shape) if k else 0) for k in range(6)])
        mols.append(mol)
        params.append(extract_mmff_params(mol))
        pos.append(x)
    return mols, params, pos


class TestLinearAngles:
    """Nitriles, alkynes, allenes, azides, isonitriles: RDKit evaluates angles at
    these centres as 143.9325 * ka * (1 + cos). Using the ordinary bent form
    there was wrong by 0.2-1.2 kcal/mol, varying between conformers."""

    @staticmethod
    def _rdkit_at(mol, x):
        ff = rdForceFieldHelpers.MMFFGetMoleculeForceField(
            mol, rdForceFieldHelpers.MMFFGetMoleculeProperties(mol))
        return np.array([ff.CalcEnergy(g.ravel().tolist()) for g in x])

    def test_every_molecule_has_a_linear_angle(self, linear_set):
        for smi, p in zip(LINEAR_SMILES, linear_set[1]):
            assert p.angle_is_linear.sum() >= 1, smi

    def test_packed_energy_matches_rdkit_on_distorted_geometries(self, linear_set):
        mols, params, pos = linear_set
        packed = pack_molecules(params, 6)
        e = packed.split(mmff_energy_packed(
            packed, pack_positions(packed, [x.astype(np.float32) for x in pos])))
        for smi, mol, x, got in zip(LINEAR_SMILES, mols, pos, e):
            gap = got.astype(np.float64) - self._rdkit_at(mol, x)
            assert np.abs(gap).max() < 5e-4, (smi, gap)

    def test_numpy_reference_matches_rdkit(self, linear_set):
        from mlxmolkit.mmff_energy_vectorized import mmff_energy_grad_batch
        mols, params, pos = linear_set
        for smi, mol, p, x in zip(LINEAR_SMILES, mols, params, pos):
            gap = mmff_energy_grad_batch(p, x)[0] - self._rdkit_at(mol, x)
            assert np.abs(gap).max() < 1e-4, (smi, gap)

    def test_metal_kernel_matches_rdkit(self, linear_set):
        from mlxmolkit.mmff_metal_kernel import mmff_energy_grad_metal, pack_params_for_metal
        mols, params, pos = linear_set
        for smi, mol, p, x in zip(LINEAR_SMILES, mols, params, pos):
            e, _ = mmff_energy_grad_metal(*pack_params_for_metal(p), mx.array(x.astype(np.float32)))
            gap = np.asarray(e).ravel().astype(np.float64) - self._rdkit_at(mol, x)
            assert np.abs(gap).max() < 5e-4, (smi, gap)

    def test_gradients_agree_across_implementations(self, linear_set):
        """Analytic NumPy, MLX autodiff and the Metal kernel give one gradient."""
        from mlxmolkit.mmff_energy_vectorized import mmff_energy_grad_batch
        from mlxmolkit.mmff_metal_kernel import mmff_energy_grad_metal, pack_params_for_metal
        _, params, pos = linear_set
        for smi, p, x in zip(LINEAR_SMILES, params, pos):
            x32 = mx.array(x.astype(np.float32))
            g_np = np.asarray(mmff_energy_grad_batch(p, x)[1]).reshape(x.shape)
            pm = params_to_mlx(p)
            g_ad = np.asarray(mx.grad(lambda q: mx.sum(mmff_energy_batch(pm, q)))(x32))
            g_k = np.asarray(mmff_energy_grad_metal(*pack_params_for_metal(p), x32)[1]).reshape(x.shape)
            scale = np.abs(g_np).max()
            assert np.abs(g_ad - g_np).max() < 2e-5 * scale + 2e-3, smi
            assert np.abs(g_k - g_np).max() < 2e-5 * scale + 2e-3, smi

    def test_exactly_linear_geometry_is_finite(self):
        """theta = 180 degrees exactly: energy and gradient must not be NaN."""
        mol = Chem.AddHs(Chem.MolFromSmiles("O=C=O"))
        AllChem.EmbedMolecule(mol, randomSeed=7)
        p = extract_mmff_params(mol)
        c = int(p.angle_idx2[0])
        x = np.zeros((1, 3, 3), dtype=np.float32)
        ends = [i for i in range(3) if i != c]
        x[0, ends[0], 0], x[0, ends[1], 0] = -1.16, 1.16
        pm = params_to_mlx(p)
        e = np.asarray(mmff_energy_batch(pm, mx.array(x)))
        g = np.asarray(mx.grad(lambda q: mx.sum(mmff_energy_batch(pm, q)))(mx.array(x)))
        assert np.isfinite(e).all() and np.isfinite(g).all()
