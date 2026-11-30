"""Guards for the shortcuts extract_mmff_params takes to avoid Python loops.

Each shortcut replaces a per-atom or per-pair RDKit call with something
cheaper; each test checks the cheap thing against the call it replaced.
Atom order is scrambled so that "neighbours in bond order" cannot pass by
coinciding with "neighbours in index order".
"""
import numpy as np
import pytest
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdForceFieldHelpers

from mlxmolkit.mmff_params import LINEAR_ATOM_TYPES, extract_mmff_params

RDLogger.DisableLog("rdApp.*")

SMILES = [
    "CN1CCN(CC1)c1ccc(Nc2nccc(n2)Nc2ccccc2)cc1",
    "CC(=O)OC1=CC=CC=C1C(=O)O",
    "CC#CC#N", "C#CCN", "C=C=C", "O=C=O", "CN=[N+]=[N-]", "C[N+]#[C-]",
    "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",
    "C[N+](C)(C)CCO", "CC(=O)[O-].[Na+]", "CCO.O",
    "FC(F)(F)c1ccc(Br)cc1I", "CC1(C)S[C@@H]2[C@H](NC(=O)Cc3ccccc3)C(=O)N2[C@H]1C(=O)O",
]


def _mols():
    for smi in SMILES:
        mol = Chem.AddHs(Chem.MolFromSmiles(smi))
        perm = np.random.default_rng(len(smi)).permutation(mol.GetNumAtoms()).tolist()
        for m in (mol, Chem.RenumberAtoms(mol, perm)):
            if AllChem.EmbedMolecule(m, randomSeed=3) >= 0:
                yield smi, m


MOLS = list(_mols())
IDS = [f"{smi}{'/renumbered' if k % 2 else ''}" for k, (smi, _) in enumerate(MOLS)]


@pytest.mark.parametrize("smi,mol", MOLS, ids=IDS)
def test_bond_order_is_neighbor_order(smi, mol):
    nbrs = [[] for _ in range(mol.GetNumAtoms())]
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        nbrs[i].append(j)
        nbrs[j].append(i)
    for atom in mol.GetAtoms():
        assert nbrs[atom.GetIdx()] == [x.GetIdx() for x in atom.GetNeighbors()]


@pytest.mark.parametrize("smi,mol", MOLS, ids=IDS)
def test_linear_flag_follows_the_mmff_atom_type(smi, mol):
    """angle_is_linear is RDKit's rule (MMFFPROP linh of the centre), not
    hybridisation; and RDKit gives a linear centre no stretch-bend term."""
    p = extract_mmff_params(mol, backend="python")
    mp = rdForceFieldHelpers.MMFFGetMoleculeProperties(mol)
    centre_linear = [mp.GetMMFFAtomType(int(c)) in LINEAR_ATOM_TYPES for c in p.angle_idx2]
    assert p.angle_is_linear.tolist() == [int(v) for v in centre_linear]
    for c in p.strbend_idx2.tolist():
        assert mp.GetMMFFAtomType(c) not in LINEAR_ATOM_TYPES


def test_linear_centres_are_found():
    for smi, n_linear in [("CC#N", 1), ("CC#CC", 2), ("C=C=C", 1), ("O=C=O", 1),
                          ("CN=[N+]=[N-]", 1), ("C[N+]#[C-]", 1), ("CCO", 0)]:
        mol = Chem.AddHs(Chem.MolFromSmiles(smi))
        AllChem.EmbedMolecule(mol, randomSeed=3)
        p = extract_mmff_params(mol, backend="python")
        assert int(p.angle_is_linear.sum()) == n_linear, smi


@pytest.mark.parametrize("smi,mol", MOLS, ids=IDS)
def test_vdw_by_type_pair_equals_per_pair_lookup(smi, mol):
    """The memoised vdW table must give what a lookup on that exact pair gives."""
    p = extract_mmff_params(mol)
    mp = rdForceFieldHelpers.MMFFGetMoleculeProperties(mol)
    assert p.vdw_idx1.size > 0 or mol.GetNumAtoms() < 4
    for i, j, r, e in zip(p.vdw_idx1.tolist(), p.vdw_idx2.tolist(), p.vdw_R_star, p.vdw_eps):
        vdw = mp.GetMMFFVdWParams(i, j)
        assert np.float32(vdw[2]) == r and np.float32(vdw[3]) == e


@pytest.mark.parametrize("smi,mol", MOLS, ids=IDS)
def test_nonbonded_pairs_are_exactly_the_1_4_and_beyond(smi, mol):
    p = extract_mmff_params(mol)
    dm = Chem.GetDistanceMatrix(mol)
    mp = rdForceFieldHelpers.MMFFGetMoleculeProperties(mol)
    n = mol.GetNumAtoms()
    want_vdw = [(i, j) for i in range(n) for j in range(i + 1, n)
                if int(dm[i, j]) not in (1, 2) and mp.GetMMFFVdWParams(i, j)]
    assert list(zip(p.vdw_idx1.tolist(), p.vdw_idx2.tolist())) == want_vdw
    q = [mp.GetMMFFPartialCharge(i) for i in range(n)]
    want_ele = [(i, j, int(int(dm[i, j]) == 3)) for i in range(n) for j in range(i + 1, n)
                if int(dm[i, j]) not in (1, 2) and abs(q[i]) > 1e-10 and abs(q[j]) > 1e-10]
    assert list(zip(p.ele_idx1.tolist(), p.ele_idx2.tolist(), p.ele_is_1_4.tolist())) == want_ele


def test_distance_cutoff_drops_far_pairs():
    mol = MOLS[0][1]
    full = extract_mmff_params(mol)
    cut = extract_mmff_params(mol, non_bonded_thresh=5.0)
    xyz = mol.GetConformer().GetPositions()
    d = np.linalg.norm(xyz[full.vdw_idx1] - xyz[full.vdw_idx2], axis=1)
    assert 0 < cut.vdw_idx1.size == int((d <= 5.0).sum()) < full.vdw_idx1.size


# --- C++ extractor (optional; built from mlxmolkit/cpp/mmff_extract) -------------------
import dataclasses

from mlxmolkit import mmff_params as _mp
from mlxmolkit.mmff_params import extract_mmff_params_many

needs_cpp = pytest.mark.skipif(
    not _mp.HAVE_CPP_EXTRACT,
    reason="C++ MMFF extractor not built for this Python/RDKit",
)


def _assert_same(a, b, tag=""):
    for f in dataclasses.fields(a):
        x, y = getattr(a, f.name), getattr(b, f.name)
        if isinstance(x, np.ndarray):
            assert x.dtype == y.dtype and x.shape == y.shape, (tag, f.name)
            assert np.array_equal(x, y), (tag, f.name)
        else:
            assert x == y, (tag, f.name)


@needs_cpp
@pytest.mark.parametrize("smi,mol", MOLS, ids=IDS)
@pytest.mark.parametrize("variant", ["MMFF94", "MMFF94s"])
@pytest.mark.parametrize("thresh", [100.0, 5.0])
def test_cpp_is_bit_identical_to_python(smi, mol, variant, thresh):
    kw = dict(non_bonded_thresh=thresh, mmff_variant=variant)
    _assert_same(
        extract_mmff_params(mol, backend="python", **kw),
        extract_mmff_params(mol, backend="cpp", **kw),
    )


@needs_cpp
@pytest.mark.parametrize("n_threads", [1, 2, 4, 0])
def test_cpp_threads_match_python_in_order(n_threads):
    mols = [Chem.Mol(MOLS[i % len(MOLS)][1]) for i in range(300)]
    ref = [extract_mmff_params(m, backend="python") for m in mols]
    for _ in range(3):  # a race would not show every time
        got = extract_mmff_params_many(mols, n_threads=n_threads, backend="cpp")
        assert len(got) == len(ref)
        for k, (a, b) in enumerate(zip(ref, got)):
            _assert_same(a, b, k)


@needs_cpp
def test_cpp_same_molecule_object_listed_twice():
    """Extraction mutates its molecule, so repeats must not run concurrently."""
    mol = Chem.Mol(MOLS[0][1])
    AllChem.EmbedMultipleConfs(mol, 2, randomSeed=5)
    mols, cids = [mol] * 8, [0, 1] * 4
    got = extract_mmff_params_many(mols, cids, n_threads=4, backend="cpp")
    for k, cid in enumerate(cids):
        _assert_same(extract_mmff_params(mol, conf_id=cid, backend="python"), got[k], k)


@needs_cpp
def test_linear_atom_types_match_rdkit_table():
    """The hard-coded set equals RDKit's own MMFFPROP table."""
    assert set(_mp._CPP.linear_atom_types()) == set(LINEAR_ATOM_TYPES)


@needs_cpp
def test_cpp_errors_match_python():
    mol = MOLS[0][1]
    for backend in ("python", "cpp"):
        with pytest.raises(ValueError):
            extract_mmff_params(mol, conf_id=99, backend=backend)
    with pytest.raises(TypeError):
        _mp._CPP_EXTRACT("not a molecule", 0, 100.0, "MMFF94")


@pytest.mark.parametrize("backend", ["python", pytest.param("cpp", marks=needs_cpp)])
def test_many_reports_the_failing_molecule(backend):
    bad = Chem.AddHs(Chem.MolFromSmiles("[Fe]"))
    AllChem.EmbedMolecule(bad, randomSeed=1)
    with pytest.raises(ValueError, match="molecule 1"):
        extract_mmff_params_many([MOLS[0][1], bad, MOLS[1][1]], backend=backend)


def test_many_python_fallback_equals_single_calls():
    mols = [m for _, m in MOLS[:6]]
    got = extract_mmff_params_many(mols, backend="python")
    for m, g in zip(mols, got):
        _assert_same(extract_mmff_params(m, backend="python"), g)
    assert extract_mmff_params_many([], backend="python") == []
    with pytest.raises(ValueError):
        extract_mmff_params_many(mols, conf_ids=[0, 0])


def test_backend_argument_is_validated():
    with pytest.raises(ValueError):
        extract_mmff_params(MOLS[0][1], backend="fortran")
    if not _mp.HAVE_CPP_EXTRACT:
        with pytest.raises(RuntimeError):
            extract_mmff_params(MOLS[0][1], backend="cpp")
