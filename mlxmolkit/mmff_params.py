"""
Extract MMFF94 force field parameters from RDKit into numpy arrays.

This is the Python equivalent of nvMolKit's mmff_flattened_builder.cpp.
Parameters are extracted ONCE and stored as flat numpy arrays that can be
sent to Metal kernels. No RDKit callback is needed during optimization.

MMFF94 energy terms (Halgren, J. Comput. Chem. 1996, 17, 490-519):
  1. Bond stretch    2. Angle bend    3. Stretch-bend coupling
  4. Out-of-plane    5. Torsion       6. Van der Waals
  7. Electrostatic

Reference: https://www.charmm-gui.org/charmmdoc/mmff.html
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdForceFieldHelpers


RELATION_1_2 = 0
RELATION_1_3 = 1
RELATION_1_4 = 2
RELATION_1_X = 3

# MMFF atom types whose MMFFPROP.PAR "linh" flag is set: CSP (4), =N= (53) and
# NR% (61). RDKit evaluates angles centred on these with the linear form
# E = 143.9325 * ka * (1 + cos(theta)) and gives them no stretch-bend term.
# tests/test_mmff_params_extract.py checks this set against RDKit's own table.
LINEAR_ATOM_TYPES = frozenset({4, 53, 61})


@dataclass
class MMFFParams:
    """All MMFF94 parameters for a molecule, stored as flat numpy arrays."""

    n_atoms: int

    bond_idx1: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    bond_idx2: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    bond_kb: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))
    bond_r0: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))

    angle_idx1: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    angle_idx2: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    angle_idx3: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    angle_ka: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))
    angle_theta0: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))
    angle_is_linear: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))

    strbend_idx1: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    strbend_idx2: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    strbend_idx3: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    strbend_kba_ijk: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))
    strbend_kba_kji: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))
    strbend_r0_ij: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))
    strbend_r0_kj: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))
    strbend_theta0: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))

    oop_idx1: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    oop_idx2: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    oop_idx3: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    oop_idx4: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    oop_koop: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))

    torsion_idx1: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    torsion_idx2: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    torsion_idx3: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    torsion_idx4: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    torsion_V1: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))
    torsion_V2: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))
    torsion_V3: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))

    vdw_idx1: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    vdw_idx2: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    vdw_R_star: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))
    vdw_eps: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))

    ele_idx1: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    ele_idx2: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    ele_charge_term: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))
    # RDKit's DielModel: 1 = constant, 2 = distance-dependent. Only the
    # mmff_minimize kernels read it; the other evaluators are constant-only.
    ele_diel_model: int = 1
    ele_is_1_4: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))


def _build_neighbor_matrix(mol: Chem.Mol) -> np.ndarray:
    """Build neighbor relationship matrix using RDKit's shortest path distances."""
    dm = Chem.GetDistanceMatrix(mol).astype(np.int64)
    rel = np.full(dm.shape, RELATION_1_X, dtype=np.int8)
    rel[dm == 1] = RELATION_1_2
    rel[dm == 2] = RELATION_1_3
    rel[dm == 3] = RELATION_1_4
    return rel


def _load_cpp_extract():
    """The optional C++ extractor, or None.

    It is used only when it was compiled against the very RDKit release that
    Python has imported: the extension reaches into RDKit's C++ objects, so a
    module built for another release must not be handed this one's molecules.
    Build it with mlxmolkit/cpp/mmff_extract/CMakeLists.txt.
    """
    try:
        from mlxmolkit import _mmff_extract_cpp as ext
        from rdkit import rdBase
    except ImportError:
        return None
    if ext.RDKIT_VERSION != rdBase.rdkitVersion:
        return None
    return ext


_CPP = _load_cpp_extract()
_CPP_EXTRACT = _CPP.extract if _CPP is not None else None
HAVE_CPP_EXTRACT = _CPP is not None


def extract_mmff_params(
    mol: Chem.Mol,
    conf_id: int = 0,
    non_bonded_thresh: float = 100.0,
    mmff_variant: str = "MMFF94",
    backend: str = "auto",
) -> MMFFParams:
    """
    Extract MMFF94 or MMFF94s parameters from an RDKit molecule.

    Args:
        mol: RDKit molecule with at least one conformer.
        conf_id: conformer ID for distance-based VdW/ele filtering.
        non_bonded_thresh: distance threshold for non-bonded terms.
        mmff_variant: 'MMFF94' (default) or 'MMFF94s'.
        backend: 'auto' uses the C++ extractor when it is built for the
            running RDKit (``HAVE_CPP_EXTRACT``) and Python otherwise;
            'python' and 'cpp' force one. Both return identical arrays.

    Returns:
        MMFFParams with all force field parameters.
    """
    if backend not in ("auto", "python", "cpp"):
        raise ValueError(f"backend must be 'auto', 'python' or 'cpp', got {backend!r}")
    if backend == "cpp" and _CPP_EXTRACT is None:
        raise RuntimeError(
            "C++ MMFF extractor unavailable: not built, or built for another RDKit "
            "release (see mlxmolkit/cpp/mmff_extract/CMakeLists.txt)"
        )
    if backend != "python" and _CPP_EXTRACT is not None:
        return MMFFParams(
            **_CPP_EXTRACT(mol, int(conf_id), float(non_bonded_thresh), mmff_variant)
        )
    return _extract_mmff_params_py(mol, conf_id, non_bonded_thresh, mmff_variant)


def extract_mmff_params_many(
    mols,
    conf_ids=0,
    non_bonded_thresh: float = 100.0,
    mmff_variant: str = "MMFF94",
    n_threads: int = 0,
    backend: str = "auto",
) -> list[MMFFParams]:
    """
    ``extract_mmff_params`` for many molecules, on C++ threads when available.

    With the C++ extractor the molecules are processed by a ``std::thread``
    pool with the GIL released, so throughput scales with cores. Without it
    this is a plain Python loop. Either way the result equals calling
    ``extract_mmff_params`` on each molecule, in order.

    Args:
        mols: sequence of RDKit molecules, each with the requested conformer.
        conf_ids: one conformer id for all molecules, or one per molecule.
        non_bonded_thresh, mmff_variant: as ``extract_mmff_params``.
        n_threads: worker threads for the C++ path; 0 = all cores.
        backend: 'auto', 'python' or 'cpp'.

    Raises:
        ValueError: if any molecule fails (the message names its position).

    RDKit log output is suppressed while the C++ pool runs (RDKit's loggers may
    be routed into Python, which worker threads cannot call), so the "molecule
    does not have explicit Hs" warning is not shown on this path.
    """
    mols = list(mols)
    if isinstance(conf_ids, (int, np.integer)):
        conf_ids = [int(conf_ids)] * len(mols)
    else:
        conf_ids = [int(c) for c in conf_ids]
    if len(conf_ids) != len(mols):
        raise ValueError("need one conformer id per molecule")
    if backend not in ("auto", "python", "cpp"):
        raise ValueError(f"backend must be 'auto', 'python' or 'cpp', got {backend!r}")
    if backend == "cpp" and _CPP is None:
        raise RuntimeError(
            "C++ MMFF extractor unavailable: not built, or built for another RDKit "
            "release (see mlxmolkit/cpp/mmff_extract/CMakeLists.txt)"
        )
    if backend != "python" and _CPP is not None:
        raw = _CPP.extract_many(
            mols, conf_ids, float(non_bonded_thresh), mmff_variant, int(n_threads)
        )
        return [MMFFParams(**d) for d in raw]
    out = []
    for k, (mol, cid) in enumerate(zip(mols, conf_ids)):
        try:
            out.append(_extract_mmff_params_py(mol, cid, non_bonded_thresh, mmff_variant))
        except ValueError as exc:
            raise ValueError(f"molecule {k}: {exc}") from exc
    return out


def _extract_mmff_params_py(
    mol: Chem.Mol,
    conf_id: int = 0,
    non_bonded_thresh: float = 100.0,
    mmff_variant: str = "MMFF94",
) -> MMFFParams:
    """
    Pure-Python extraction: the reference the C++ extractor is tested against.

    This mirrors nvMolKit's constructForcefieldContribs(). Parameters are
    extracted ONCE and stored as flat arrays for GPU computation.

    Args:
        mol: RDKit molecule with at least one conformer.
        conf_id: conformer ID for distance-based VdW/ele filtering.
        non_bonded_thresh: distance threshold for non-bonded terms.
        mmff_variant: 'MMFF94' (default) or 'MMFF94s' (softer torsion
            barriers for conjugated/aromatic systems).

    Returns:
        MMFFParams with all force field parameters.
    """
    mp = rdForceFieldHelpers.MMFFGetMoleculeProperties(mol, mmffVariant=mmff_variant)
    if mp is None:
        raise ValueError("Could not compute MMFF properties for molecule")

    n_atoms = mol.GetNumAtoms()
    params = MMFFParams(n_atoms=n_atoms)

    # One pass over the bonds gives everything the bonded terms need. Walking
    # atoms through GetAtomWithIdx/GetNeighbors costs more than the parameter
    # lookups themselves. An atom's neighbours come out in bond order, which is
    # the order GetNeighbors() yields them, so term order is unchanged.
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    nbrs: list[list[int]] = [[] for _ in range(n_atoms)]
    for i, j in bonds:
        nbrs[i].append(j)
        nbrs[j].append(i)
    # A centre is linear when its MMFF atom type says so (MMFFPROP "linh"):
    # the rule RDKit's force-field builder uses to pick the linear angle form
    # and to skip stretch-bend. Hybridisation is not the same thing.
    atom_type_list = [mp.GetMMFFAtomType(i) for i in range(n_atoms)]
    is_linear = [t in LINEAR_ATOM_TYPES for t in atom_type_list]

    # --- 1. Bond stretch ---
    get_bond = mp.GetMMFFBondStretchParams
    b_idx1, b_idx2, b_kb, b_r0 = [], [], [], []
    bond_r0_map = {}
    for i, j in bonds:
        res = get_bond(mol, i, j)
        if res:
            _, kb, r0 = res
            b_idx1.append(i)
            b_idx2.append(j)
            b_kb.append(kb)
            b_r0.append(r0)
            bond_r0_map[(i, j)] = r0
            bond_r0_map[(j, i)] = r0
    params.bond_idx1 = np.array(b_idx1, dtype=np.int32)
    params.bond_idx2 = np.array(b_idx2, dtype=np.int32)
    params.bond_kb = np.array(b_kb, dtype=np.float32)
    params.bond_r0 = np.array(b_r0, dtype=np.float32)

    # --- 2 & 3. Angle bend and stretch-bend ---
    # Both run over the same (neighbour, centre, neighbour) triples in the same
    # order, and stretch-bend needs the angle's theta0, so one loop and one
    # angle lookup serve both.
    get_angle = mp.GetMMFFAngleBendParams
    get_strbend = mp.GetMMFFStretchBendParams
    r0_of = bond_r0_map.get
    a_idx1, a_idx2, a_idx3, a_ka, a_theta0, a_linear = [], [], [], [], [], []
    sb_idx1, sb_idx2, sb_idx3 = [], [], []
    sb_kba_ijk, sb_kba_kji, sb_r0_ij, sb_r0_kj, sb_theta0 = [], [], [], [], []
    for center in range(n_atoms):
        cn = nbrs[center]
        deg = len(cn)
        if deg < 2:
            continue
        linear = is_linear[center]
        is_lin = 1 if linear else 0
        for ii in range(deg):
            i = cn[ii]
            for jj in range(ii + 1, deg):
                j = cn[jj]
                res_ang = get_angle(mol, i, center, j)
                if res_ang:
                    _, ka, theta0 = res_ang
                    a_idx1.append(i)
                    a_idx2.append(center)
                    a_idx3.append(j)
                    a_ka.append(ka)
                    a_theta0.append(theta0)
                    a_linear.append(is_lin)
                if linear:
                    continue
                res_sb = get_strbend(mol, i, center, j)
                if res_sb and res_ang:
                    _, kba_ijk, kba_kji = res_sb
                    sb_idx1.append(i)
                    sb_idx2.append(center)
                    sb_idx3.append(j)
                    sb_kba_ijk.append(kba_ijk)
                    sb_kba_kji.append(kba_kji)
                    sb_r0_ij.append(r0_of((i, center), 1.5))
                    sb_r0_kj.append(r0_of((j, center), 1.5))
                    sb_theta0.append(res_ang[2])
    params.angle_idx1 = np.array(a_idx1, dtype=np.int32)
    params.angle_idx2 = np.array(a_idx2, dtype=np.int32)
    params.angle_idx3 = np.array(a_idx3, dtype=np.int32)
    params.angle_ka = np.array(a_ka, dtype=np.float32)
    params.angle_theta0 = np.array(a_theta0, dtype=np.float32)
    params.angle_is_linear = np.array(a_linear, dtype=np.int32)
    params.strbend_idx1 = np.array(sb_idx1, dtype=np.int32)
    params.strbend_idx2 = np.array(sb_idx2, dtype=np.int32)
    params.strbend_idx3 = np.array(sb_idx3, dtype=np.int32)
    params.strbend_kba_ijk = np.array(sb_kba_ijk, dtype=np.float32)
    params.strbend_kba_kji = np.array(sb_kba_kji, dtype=np.float32)
    params.strbend_r0_ij = np.array(sb_r0_ij, dtype=np.float32)
    params.strbend_r0_kj = np.array(sb_r0_kj, dtype=np.float32)
    params.strbend_theta0 = np.array(sb_theta0, dtype=np.float32)

    # --- 4. Out-of-plane bending ---
    get_oop = mp.GetMMFFOopBendParams
    o_idx1, o_idx2, o_idx3, o_idx4, o_koop = [], [], [], [], []
    for center in range(n_atoms):
        cn = nbrs[center]
        if len(cn) != 3:
            continue
        n0, n1, n2 = cn
        koop = get_oop(mol, n0, center, n1, n2)
        if koop is None:
            continue
        o_idx1 += (n0, n0, n1)
        o_idx2 += (center, center, center)
        o_idx3 += (n1, n2, n2)
        o_idx4 += (n2, n1, n0)
        o_koop += (koop, koop, koop)
    params.oop_idx1 = np.array(o_idx1, dtype=np.int32)
    params.oop_idx2 = np.array(o_idx2, dtype=np.int32)
    params.oop_idx3 = np.array(o_idx3, dtype=np.int32)
    params.oop_idx4 = np.array(o_idx4, dtype=np.int32)
    params.oop_koop = np.array(o_koop, dtype=np.float32)

    # --- 5. Torsion ---
    get_torsion = mp.GetMMFFTorsionParams
    t_idx1, t_idx2, t_idx3, t_idx4, t_V1, t_V2, t_V3 = [], [], [], [], [], [], []
    for i2, i3 in bonds:
        n3 = nbrs[i3]
        for i1 in nbrs[i2]:
            if i1 == i3:
                continue
            for i4 in n3:
                if i4 == i2 or i4 == i1:
                    continue
                res = get_torsion(mol, i1, i2, i3, i4)
                if res:
                    t_idx1.append(i1)
                    t_idx2.append(i2)
                    t_idx3.append(i3)
                    t_idx4.append(i4)
                    t_V1.append(res[1])
                    t_V2.append(res[2])
                    t_V3.append(res[3])
    params.torsion_idx1 = np.array(t_idx1, dtype=np.int32)
    params.torsion_idx2 = np.array(t_idx2, dtype=np.int32)
    params.torsion_idx3 = np.array(t_idx3, dtype=np.int32)
    params.torsion_idx4 = np.array(t_idx4, dtype=np.int32)
    params.torsion_V1 = np.array(t_V1, dtype=np.float32)
    params.torsion_V2 = np.array(t_V2, dtype=np.float32)
    params.torsion_V3 = np.array(t_V3, dtype=np.float32)

    # --- 6 & 7. Non-bonded (VdW + Electrostatic) ---
    # Fully vectorised. triu_indices walks (i, j > i) in the same row-major
    # order as a nested loop, so term order is unchanged.
    topo = Chem.GetDistanceMatrix(mol)
    xyz = np.asarray(mol.GetConformer(conf_id).GetPositions(), dtype=np.float64)
    pi_all, pj_all = np.triu_indices(n_atoms, k=1)
    pair_topo = topo[pi_all, pj_all].astype(np.int64)
    delta = xyz[pi_all] - xyz[pj_all]
    dist = np.sqrt(np.einsum("ij,ij->i", delta, delta))
    # 1-2 and 1-3 pairs carry no non-bonded term.
    keep = (pair_topo != 1) & (pair_topo != 2) & ~(dist > non_bonded_thresh)
    pi_all, pj_all, pair_topo = pi_all[keep], pj_all[keep], pair_topo[keep]

    # vdW parameters are a function of the two MMFF atom types alone, so one
    # RDKit lookup per distinct ordered type pair serves every atom pair that
    # shares it; the lookup uses the first atom pair of that type pair.
    atom_type = np.array(atom_type_list, dtype=np.int64)
    if pi_all.size:
        n_types = int(atom_type.max()) + 1
        key = atom_type[pi_all] * n_types + atom_type[pj_all]
        # First pair of each type pair: assign in reverse so the earliest wins.
        first = np.full(n_types * n_types, -1, dtype=np.int64)
        first[key[::-1]] = np.arange(key.size - 1, -1, -1)
        present = np.nonzero(first >= 0)[0]
        r_star = np.zeros(n_types * n_types, dtype=np.float64)
        eps = np.zeros(n_types * n_types, dtype=np.float64)
        has_vdw = np.zeros(n_types * n_types, dtype=bool)
        get_vdw = mp.GetMMFFVdWParams
        rep = first[present]
        for k, i, j in zip(present.tolist(), pi_all[rep].tolist(), pj_all[rep].tolist()):
            vdw = get_vdw(i, j)
            if vdw:
                # slots [2],[3] are the donor-acceptor SCALED R*/eps that RDKit's MMFF actually
                # applies (DARAD=0.8, DAEPS=0.5 for D-A H-bond pairs); [0],[1] are unscaled.
                r_star[k] = vdw[2]
                eps[k] = vdw[3]
                has_vdw[k] = True
        sel = has_vdw[key]
        key = key[sel]
        params.vdw_idx1 = pi_all[sel].astype(np.int32)
        params.vdw_idx2 = pj_all[sel].astype(np.int32)
        params.vdw_R_star = r_star[key].astype(np.float32)
        params.vdw_eps = eps[key].astype(np.float32)

    charges = np.array(
        [mp.GetMMFFPartialCharge(i) for i in range(n_atoms)],
        dtype=np.float64,
    )
    charged = (np.abs(charges[pi_all]) > 1e-10) & (np.abs(charges[pj_all]) > 1e-10)
    e_idx1 = pi_all[charged]
    e_idx2 = pj_all[charged]
    params.ele_idx1 = e_idx1.astype(np.int32)
    params.ele_idx2 = e_idx2.astype(np.int32)
    params.ele_charge_term = (charges[e_idx1] * charges[e_idx2]).astype(np.float32)
    params.ele_is_1_4 = (pair_topo[charged] == 3).astype(np.int32)
    # RDKit's MMFF default, constant dielectric. The value is also the exponent
    # n in 1/(r+0.05)^n: RDKit's EleContrib::getGrad, and the header kernel
    # that ports it, multiply dE/dr by it, so 0 would keep the energy but
    # zero the electrostatic force.
    params.ele_diel_model = 1

    return params
