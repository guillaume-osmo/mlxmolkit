"""Validate mlxmolkit's semiempirical (AM1/PM3/PM6/RM1) atomic charges against OpenMOPAC v23.2.5 at
IDENTICAL geometry, plus the CSV-augmentation element coverage (PM6 full d-orbital, PM3 full sp-only,
sp-only PM6 removed).

MOPAC is optional: set MOPAC_BIN to the openmopac binary (default: the conda `mopacenv` env). Parity tests
skip if it isn't present. The injected d-orbital elements (As/Si) are an @expectedFailure — mlxmolkit's
native d-two-center Fock is knowingly incomplete (see scf.py _pm6d_via_pyseqm); when that is completed the
xfail flips to XPASS, signalling the decorator should be removed.

Run:  python -m unittest tests.test_semiempirical_mopac_parity -v
"""
import os
import re
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace

import numpy as np

# use the repo's mlxmolkit, not a stale site-packages install (which shadows data files)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MOPAC_BIN = os.environ.get(
    "MOPAC_BIN", "/Users/tgg/miniforge3/envs/mopacenv/bin/mopac"
)

try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    RDLogger.DisableLog("rdApp.*")
    from mlxmolkit.rm1 import nddo_energy
    from mlxmolkit.rm1.methods import METHOD_PARAMS, get_params
    from mlxmolkit.rm1.params import heat_of_formation_ev
    from mlxmolkit.am1bcc import am1_bcc_charges_from_rdkit_mol
    _IMPORTS_OK = True
except Exception as _e:  # pragma: no cover
    _IMPORTS_OK = False
    _IMPORT_ERR = str(_e)

_HAVE_MOPAC = os.path.exists(MOPAC_BIN)


# --------------------------------------------------------------------------- helpers
def _prep(smiles, seed=42):
    """RDKit mol with an MMFF-optimised 3D conformer (single geometry for both engines)."""
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    if AllChem.EmbedMolecule(m, randomSeed=seed) != 0:
        return None
    AllChem.MMFFOptimizeMolecule(m)
    return m


def _mopac_charges(mol, method, workdir):
    """OpenMOPAC 1SCF NET ATOMIC CHARGES at the mol's current geometry, aligned to atom index."""
    conf = mol.GetConformer()
    mop = os.path.join(workdir, "m.mop")
    with open(mop, "w") as fh:
        fh.write(f"{method} 1SCF CHARGE={Chem.GetFormalCharge(mol)} PRECISE\nparity\n\n")
        for a in mol.GetAtoms():
            p = conf.GetAtomPosition(a.GetIdx())
            fh.write(f"{a.GetSymbol()} {p.x:.6f} {p.y:.6f} {p.z:.6f}\n")
    for ext in ("out", "arc"):
        f = os.path.join(workdir, f"m.{ext}")
        if os.path.exists(f):
            os.remove(f)
    subprocess.run([MOPAC_BIN, "m.mop"], cwd=workdir, capture_output=True,
                   timeout=240, env=dict(os.environ, OMP_NUM_THREADS="2"))
    out = os.path.join(workdir, "m.out")
    if not os.path.exists(out):
        return None
    lines = open(out).read().splitlines()
    hdr = next((k for k, l in enumerate(lines) if "ATOM NO." in l and "CHARGE" in l), None)
    if hdr is None:
        return None
    q = {}
    for ln in lines[hdr + 1:]:
        p = ln.split()
        if len(p) >= 3 and p[0].isdigit():
            try:
                q[int(p[0]) - 1] = float(p[2])
            except ValueError:
                break
        elif q:
            break
    n = mol.GetNumAtoms()
    return np.array([q[i] for i in range(n)]) if len(q) == n else None


def _mopac_heat(workdir):
    """Heat of formation (kcal/mol) printed by the last _mopac_charges run in workdir."""
    text = open(os.path.join(workdir, "m.out")).read()
    return float(re.search(r"FINAL HEAT OF FORMATION =\s+(-?[\d.]+)", text).group(1))


def _mlx_charges(mol, method):
    r = am1_bcc_charges_from_rdkit_mol(
        Chem.Mol(mol), am1_method=method, add_hs=False,
        validate_bcc_coverage=False, require_scf_convergence=False,
    )
    return np.asarray(r.am1_charges)


# common-element molecules (all four methods parameterise these)
_COMMON = {
    "water": "O", "methanol": "CO", "acetamide": "CC(N)=O", "fluoromethane": "CF",
    "aspirin": "CC(=O)Oc1ccccc1C(=O)O", "imidazole": "c1c[nH]cn1", "thiophene": "c1ccsc1",
    "dimethylphosphate": "COP(=O)(O)OC", "chloroform": "ClC(Cl)Cl", "pyridine": "c1ccncc1",
    "methanethiol": "CS", "bromoethane": "CCBr",
}
# one or two molecules for every other main-group element
_MAIN_GROUP = """[Li]C C[Be]C CB(C)C C[Na] C[Mg]C C[Al](C)C C[Si](C)(C)C CP(C)C CSC C[K] C[Ca]C C[Zn]C
Cl[Zn]Cl C[Ga](C)C C[Ge](C)(C)C C[As](C)C C[Se]C C[Rb] C[Sr]C C[Cd]C Cl[Cd]Cl C[In](C)C C[Sn](C)(C)C
C[Sb](C)C C[Te]C CI FP(F)F""".split()
# the atom without d orbitals is the heavier one
_HEAVY_SP_LIGHT_D = """Cl[Ca]Cl Cl[Ga](Cl)Cl Cl[Ge](Cl)(Cl)Cl Cl[Se]Cl C[Se]S Cl[Sr]Cl Cl[In](Cl)Cl
Cl[Sn](Cl)(Cl)Cl Cl[Te]Cl [Rb]Br""".split()
# fluorine and phosphorus, a twisted and a flat amide, triple bonds, flat nitrogens, Si-O
_ORGANIC = """FC(F)(F)F CP(C)C COP(=O)(OC)OC CC(=O)N(C)C O=C1CCN1 C#C CC#CC CC#N Nc1ccccc1 c1cc[nH]c1
C[N+](=O)[O-] ClC=C IC BrC=C CS(C)(=O)=O""".split()
_SILICON = "C[Si](C)(C)O C[Si](C)(C)O[Si](C)(C)C CO[Si](OC)(OC)OC".split()
_TOL = 5e-4  # MOPAC prints 6 decimals; same-geometry charges agree to print precision


@unittest.skipUnless(_IMPORTS_OK, "mlxmolkit/rdkit not importable")
class TestElementCoverage(unittest.TestCase):
    """The CSV-augmentation fixes: element counts + sp-only PM6 removal."""

    def test_counts(self):
        self.assertEqual(len(METHOD_PARAMS["RM1"]), 10, "RM1 = full published set (Rocha 2006)")
        self.assertEqual(len(METHOD_PARAMS["AM1"]), 11, "AM1 base + Si from MOPAC CSV")
        self.assertEqual(len(METHOD_PARAMS["PM3"]), 25, "PM3 full main-group (sp-only)")
        self.assertEqual(len(METHOD_PARAMS["PM6"]), 60, "PM6 main group and transition metals (d-orbital)")

    def test_pm6_covers_se_as_b(self):
        for z in (34, 33, 5):  # Se, As, B
            self.assertIn(z, METHOD_PARAMS["PM6"])

    def test_pm6_has_d_orbitals(self):
        d = [z for z, p in METHOD_PARAMS["PM6"].items() if getattr(p, "has_d", False)]
        for z in (15, 16, 17, 33, 35, 53):  # P, S, Cl, As, Br, I
            self.assertIn(z, d)

    def test_pm6_sp_only_removed(self):
        with self.assertRaises(ValueError):
            get_params("PM6_SP")

    def test_no_garbage_zero_param_elements(self):
        for meth in ("PM3", "PM6"):
            for z, p in METHOD_PARAMS[meth].items():
                self.assertGreater(abs(p.Uss), 1e-6, f"{meth} Z={z} has zero U_ss (garbage)")

    def test_every_element_has_a_heat_of_formation_or_says_so(self):
        for meth, table in METHOD_PARAMS.items():
            self.assertEqual([z for z, p in table.items() if not np.isfinite(p.eisol + p.eheat)], [], meth)
            self.assertFalse([z for z, p in table.items() if p.eisol == 0 or p.eheat == 0], meth)
        table = dict(get_params("PM6"))
        table[29] = replace(table[29], eheat=float("nan"))
        with self.assertWarnsRegex(RuntimeWarning, "No heat of formation: .* for Cu"):
            heat = heat_of_formation_ev(-100.0, [29, 17], np.array([[0, 0, 0], [0, 0, 2.05]]), table, "PM6")
        self.assertTrue(np.isnan(heat))

    def test_pm6_maingroup_d_elements_have_tail_exponents(self):
        """ROOT-CAUSE GUARD (the As/Si/Al/Sb bug): every MAIN-GROUP PM6 d-orbital
        element must have a PM6_TAIL_EXPONENTS entry. A missing entry silently falls
        back to the zeta OVERLAP exponents, corrupting the diffuse-d Slater-Condon
        integrals (Si zdn=0.71 -> zeta_d=2.13 over-fills the d-shell). This guard
        makes a future d-element that lacks tail exponents fail loudly instead of
        silently mis-charging. Transition metals keep theirs in TRANSITION_METAL_EXPONENTS."""
        from mlxmolkit.rm1.params import TRANSITION_METAL_EXPONENTS, is_transition_metal
        from mlxmolkit.rm1.tetci_multipole_pyseqm import PM6_TAIL_EXPONENTS
        metals = {z for z in METHOD_PARAMS["PM6"] if is_transition_metal(z)}
        self.assertEqual(metals - set(TRANSITION_METAL_EXPONENTS), set())
        mg_d = [z for z, p in METHOD_PARAMS["PM6"].items()
                if getattr(p, "has_d", False) and z not in metals]
        missing = sorted(z for z in mg_d if z not in PM6_TAIL_EXPONENTS)
        self.assertEqual(missing, [],
                         f"main-group PM6 d-elements missing tail exponents "
                         f"(will silently fall back to zeta): {missing}")


@unittest.skipUnless(_IMPORTS_OK and _HAVE_MOPAC, f"OpenMOPAC not at {MOPAC_BIN}")
class TestMopacParity(unittest.TestCase):
    """mlxmolkit charges must equal OpenMOPAC at identical geometry."""

    @classmethod
    def setUpClass(cls):
        cls.wd = tempfile.mkdtemp(prefix="mopac_parity_")
        cls.mols = {n: _prep(s) for n, s in _COMMON.items()}

    @classmethod
    def tearDownClass(cls):
        import shutil
        shutil.rmtree(cls.wd, ignore_errors=True)

    def _assert_method(self, method):
        worst = 0.0
        for name, m in self.mols.items():
            if m is None:
                continue
            qm = _mopac_charges(m, method, self.wd)
            qx = _mlx_charges(m, method)
            self.assertIsNotNone(qm, f"MOPAC produced no charges for {name}/{method}")
            d = float(np.abs(qm - qx).max())
            worst = max(worst, d)
            self.assertLess(d, _TOL, f"{method} {name}: max|Δ|={d:.5f} vs MOPAC")
        self.assertLess(worst, _TOL)

    def _assert_charges_and_heats(self, method, smiles, heat_delta=0.5):
        for smi in smiles:
            with self.subTest(method=method, smiles=smi):
                m = _prep(smi)
                if any(a.GetAtomicNum() not in METHOD_PARAMS[method] for a in m.GetAtoms()):
                    continue  # PM3 has no boron
                xyz = np.round(m.GetConformer().GetPositions(), 6)
                qm = _mopac_charges(m, method, self.wd)
                r = nddo_energy([a.GetAtomicNum() for a in m.GetAtoms()], xyz, method=method, max_iter=300)
                self.assertLess(float(np.abs(qm - r["charges"]).max()), 1e-3)
                self.assertAlmostEqual(r["heat_of_formation_kcal"], _mopac_heat(self.wd), delta=heat_delta)

    def test_heats_of_formation_main_group(self):
        self._assert_charges_and_heats("PM6", _MAIN_GROUP)
        self._assert_charges_and_heats("PM3", _MAIN_GROUP)

    def test_heats_of_formation_organic(self):
        """RM1 had wrong atomic heats for F and P; PM6 lacked MOPAC's C#C, planar N and Si-O terms."""
        for method in ("RM1", "AM1", "PM3", "PM6"):
            self._assert_charges_and_heats(method, _ORGANIC, heat_delta=0.15)
        self._assert_charges_and_heats("PM6", _SILICON, heat_delta=0.15)

    def test_pm6_heavy_sp_atom_with_lighter_d_atom(self):
        """The d-orbital integrals were dropped when the d atom was the lighter one."""
        self._assert_charges_and_heats("PM6", _HEAVY_SP_LIGHT_D)

    def test_am1(self):
        self._assert_method("AM1")

    def test_pm3(self):
        self._assert_method("PM3")

    def test_pm6(self):
        self._assert_method("PM6")

    def test_rm1(self):
        self._assert_method("RM1")

    def _atom_delta(self, smiles, z, method="PM6"):
        m = _prep(smiles)
        self.assertIsNotNone(m)
        qm = _mopac_charges(m, method, self.wd)
        qx = _mlx_charges(m, method)
        self.assertIsNotNone(qm)
        i = next(a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == z)
        return abs(float(qx[i] - qm[i]))

    def test_pm6_injected_sp_elements_exact(self):
        """Injected sp-only elements (Se, B) must match MOPAC exactly."""
        self.assertLess(self._atom_delta("C[Se]C", 34), _TOL, "Se")
        self.assertLess(self._atom_delta("OB(O)c1ccccc1", 5), _TOL, "B")

    def test_pm3_injected_se_as_exact(self):
        """PM3 (sp-only) Se + As match MOPAC exactly."""
        self.assertLess(self._atom_delta("C[Se]C", 34, "PM3"), _TOL, "PM3 Se")
        self.assertLess(self._atom_delta("C[As](C)C", 33, "PM3"), _TOL, "PM3 As")

    def test_pm6_injected_d_elements_exact(self):
        """Main-group PM6 d-orbital elements (Si, As, Al, Sb) match MOPAC for standard
        bonding (C/N/O/H/S/Cl neighbors).

        Fixed by adding these elements to PM6_TAIL_EXPONENTS: the d-orbital Slater-
        Condon integrals require MOPAC's internal two-electron exponents (zsn/zpn/zdn),
        but Si/As/Al/Sb were absent from the table and silently fell back to the zeta
        OVERLAP exponents. Si zdn=0.71 (diffuse) became zeta_d=2.13, over-stabilising
        the d-shell (d-population 2.80 vs MOPAC 0.77) and pushing q(As) 0.27 e off
        (AlCl3 0.28, SbCl3 0.033 likewise). With the correct tail exponents (+ the As
        g_p2 transcription fix) these are bit-exact. The residual d-orbital+fluorine
        case is a separate, pre-existing limitation — see
        test_pm6_d_orbital_fluorine_residual_KNOWN."""
        for smi, z, label in [
            ("C[As](=O)(O)O", 33, "As methylarsonic"),
            ("C[As](C)C", 33, "As trimethylarsine"),
            ("C[As](C)(=O)O", 33, "As cacodylic"),
            ("C[Si](C)(C)C", 14, "Si TMS"),
            ("Cl[Si](Cl)(Cl)Cl", 14, "Si SiCl4"),
            ("[SiH4]", 14, "Si SiH4"),
            ("Cl[Al](Cl)Cl", 13, "Al AlCl3"),
            ("C[Al](C)C", 13, "Al Me3Al"),
            ("Cl[Sb](Cl)Cl", 51, "Sb SbCl3"),
            ("C[Sb](C)C", 51, "Sb Me3Sb"),
            ("[SbH3]", 51, "Sb stibine"),
        ]:
            self.assertLess(self._atom_delta(smi, z), _TOL, label)

    def test_pm6_d_orbital_fluorine_exact(self):
        """A d-orbital atom bonded to FLUORINE now matches MOPAC bit-exact (was a
        ~0.003-0.045 e/M-F residual, the center always too positive; SiF4 +0.019,
        SF6 +0.045).

        ROOT CAUSE (fixed): the d-path pp-quadrupole additive term (rho_2d in
        _pyseqm_port/two_elec_two_center_int_np.py) was computed as
        POIJ(2, qq*sqrt(2), hppd) with the UNCLAMPED hppd = 0.5*(gpp-gp2). Fluorine
        is the only common neighbour with gpp < gp2 (8.42 < 12.18), so hppd is
        NEGATIVE (-1.88); POIJ's golden-section objective ev8*g(y)-fg is then monotone
        toward its a2=5.0 rail, so rho_2d clamped to 5.0. That collapsed the Si-dd x
        F-pp quadrupole-quadrupole two-center integral ~478x (0.0132 -> 2.8e-5 eV),
        under-attracting the d-shell over each M-F bond -> Si d-shell under-populated
        by 0.016 e -> Si too positive. The sp-path additive (rho_2, same molecule) was
        already correct because it uses hpp = max(0.5*(gpp-gp2), 0.1) (clamped): POIJ(2,
        DD3, 0.1) = 0.86542 = MOPAC's PO3(F)=0.86543. FIX: rho_2d now uses the same
        clamped hpp. Cl/O/N have gpp>gp2 so hpp==hppd (untouched) -> inherently
        F-specific, verified against the compiled OpenMOPAC fordd/charg oracle.

        The controls pin it F-AND-d specific: it must stay exact on a non-d center
        (CF4) and a non-F d center (SiCl4)."""
        for smi, z, label in [
            ("F[Si](F)(F)F", 14, "SiF4"),
            ("FP(F)F", 15, "PF3"),
            ("F[Sb](F)F", 51, "SbF3"),
            ("O=S(=O)(F)F", 16, "SO2F2"),
            ("FS(F)(F)(F)(F)F", 16, "SF6 (hypervalent, was worst ~0.045)"),
            ("FC(F)(F)F", 6, "CF4 control (non-d center)"),
            ("Cl[Si](Cl)(Cl)Cl", 14, "SiCl4 control (non-F d center)"),
        ]:
            self.assertLess(self._atom_delta(smi, z), _TOL, f"{label} d+F not bit-exact")


if __name__ == "__main__":
    unittest.main(verbosity=2)
