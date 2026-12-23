"""
RM1 semi-empirical parameters extracted from MOPAC (Apache 2.0 license).

Source: openmopac/mopac/src/models/parameters_for_RM1_C.F90
Reference: Rocha et al., J. Comput. Chem. 2006, 27, 1101-1111.

Parameters for: H, C, N, O, F, P, S, Cl, Br, I
Units: eV (energies), Bohr^-1 (orbital exponents), Angstrom^-1 (alpha)
"""
from __future__ import annotations

import warnings

import numpy as np
from dataclasses import dataclass
from typing import Dict


@dataclass
class ElementParams:
    """NDDO parameters for one element (sp or spd basis)."""
    Z: int              # atomic number
    symbol: str
    n_basis: int        # 1 (H), 4 (sp), or 9 (spd)

    # One-electron one-center integrals (eV)
    Uss: float          # s orbital
    Upp: float          # p orbital (0 for H)

    # Slater orbital exponents (Bohr^-1)
    zeta_s: float
    zeta_p: float       # 0 for H

    # Resonance integrals (eV)
    beta_s: float
    beta_p: float       # 0 for H

    # One-center two-electron integrals (eV)
    gss: float          # (ss|ss)
    gsp: float          # (ss|pp) — 0 for H
    gpp: float          # (pp|pp) — 0 for H
    gp2: float          # (pp'|pp') — 0 for H
    hsp: float          # (sp|sp) — 0 for H

    # Core-core repulsion parameter (Angstrom^-1)
    alpha: float

    # Gaussian correction terms: K, L, M for up to 4 Gaussians
    gauss_K: list       # [K1, K2, K3, K4]
    gauss_L: list       # [L1, L2, L3, L4]
    gauss_M: list       # [M1, M2, M3, M4]

    # Derived: number of valence electrons
    n_valence: int = 0

    # Derived: electron heat of formation (kcal/mol)
    eheat: float = 0.0

    # Isolated atom electronic energy (eV)
    eisol: float = 0.0

    # --- d-orbital parameters (PM6 full) ---
    Udd: float = 0.0         # d orbital one-electron integral (eV)
    zeta_d: float = 0.0      # d orbital Slater exponent (Bohr^-1)
    beta_d: float = 0.0      # d orbital resonance integral (eV)
    F0SD: float = 0.0        # Slater-Condon F0 for s-d interaction
    G2SD: float = 0.0        # Slater-Condon G2 for s-d interaction
    has_d: bool = False       # True if element uses d-orbitals in PM6
    rho_core: float = 0.0     # additive term of the atom's core (Bohr); 0 = same as its electrons


# RM1 parameters from MOPAC (Apache 2.0)
# Atomic number → ElementParams
RM1_PARAMS: Dict[int, ElementParams] = {
    # Hydrogen (Z=1): 1s → 1 basis function, 1 valence electron
    1: ElementParams(
        Z=1, symbol="H", n_basis=1, n_valence=1, eheat=52.102,
        Uss=-11.9606770, Upp=0.0,
        zeta_s=1.0826737, zeta_p=0.0,
        beta_s=-5.7654447, beta_p=0.0,
        gss=13.9832130, gsp=0.0, gpp=0.0, gp2=0.0, hsp=0.0,
        alpha=3.0683595,
        gauss_K=[0.1028888, 0.0645745, -0.0356739, 0.0],
        gauss_L=[5.9017227, 6.4178567, 2.8047313, 0.0],
        gauss_M=[1.1750118, 1.9384448, 1.6365524, 0.0],
    ),
    # Carbon (Z=6): 2s,2px,2py,2pz → 4 basis functions, 4 valence electrons
    6: ElementParams(
        Z=6, symbol="C", n_basis=4, n_valence=4, eheat=170.89,
        Uss=-51.7255603, Upp=-39.4072894,
        zeta_s=1.8501880, zeta_p=1.7683009,
        beta_s=-15.4593243, beta_p=-8.2360864,
        gss=13.0531244, gsp=11.3347939, gpp=10.9511374, gp2=9.7239510, hsp=1.5521513,
        alpha=2.7928208,
        gauss_K=[0.0746227, 0.0117705, 0.0372066, -0.0027066],
        gauss_L=[5.7392160, 6.9240173, 6.2615894, 9.0000373],
        gauss_M=[1.0439698, 1.6615957, 1.6315872, 2.7955790],
    ),
    # Nitrogen (Z=7): 4 basis functions, 5 valence electrons
    7: ElementParams(
        Z=7, symbol="N", n_basis=4, n_valence=5, eheat=113.00,
        Uss=-70.8512372, Upp=-57.9773092,
        zeta_s=2.3744716, zeta_p=1.9781257,
        beta_s=-20.8712455, beta_p=-16.6717185,
        gss=13.0873623, gsp=13.2122683, gpp=13.6992432, gp2=11.9410395, hsp=5.0000085,
        alpha=2.9642254,
        gauss_K=[0.0607338, 0.0243856, -0.0228343, 0.0],
        gauss_L=[4.5889295, 4.6273052, 2.0527466, 0.0],
        gauss_M=[1.3787388, 2.0837070, 1.8676382, 0.0],
    ),
    # Oxygen (Z=8): 4 basis functions, 6 valence electrons
    8: ElementParams(
        Z=8, symbol="O", n_basis=4, n_valence=6, eheat=59.559,
        Uss=-96.9494807, Upp=-77.8909298,
        zeta_s=3.1793691, zeta_p=2.5536191,
        beta_s=-29.8510121, beta_p=-29.1510131,
        gss=14.0024279, gsp=14.9562504, gpp=14.1451514, gp2=12.7032550, hsp=3.9321716,
        alpha=4.1719672,
        gauss_K=[0.2309355, 0.0585987, 0.0, 0.0],
        gauss_L=[5.2182874, 7.4293293, 0.0, 0.0],
        gauss_M=[0.9036356, 1.5175461, 0.0, 0.0],
    ),
    # Fluorine (Z=9): 4 basis functions, 7 valence electrons
    9: ElementParams(
        Z=9, symbol="F", n_basis=4, n_valence=7, eheat=18.86,
        Uss=-134.1836959, Upp=-107.8466092,
        zeta_s=4.4033791, zeta_p=2.6484156,
        beta_s=-70.0000051, beta_p=-32.6798271,
        gss=16.7209132, gsp=16.7614263, gpp=15.2258103, gp2=14.8657868, hsp=1.9976617,
        alpha=6.0000006,
        gauss_K=[0.4030203, 0.0708583, 0.0, 0.0],
        gauss_L=[7.2044196, 9.0000156, 0.0, 0.0],
        gauss_M=[0.8165301, 1.4380238, 0.0, 0.0],
    ),
    # Phosphorus (Z=15): 4 basis functions, 5 valence electrons
    15: ElementParams(
        Z=15, symbol="P", n_basis=4, n_valence=5, eheat=75.42,
        Uss=-41.8153318, Upp=-34.3834253,
        zeta_s=2.1224012, zeta_p=1.7432795,
        beta_s=-6.1351497, beta_p=-5.9444213,
        gss=11.0805926, gsp=5.6833920, gpp=7.6041756, gp2=7.4026518, hsp=1.1618179,
        alpha=1.9099329,
        gauss_K=[-0.4106347, -0.1629929, -0.0488713, 0.0],
        gauss_L=[6.0875283, 7.0947260, 8.9997931, 0.0],
        gauss_M=[1.3165026, 1.9072132, 2.6585778, 0.0],
    ),
    # Sulfur (Z=16): 4 basis functions, 6 valence electrons
    16: ElementParams(
        Z=16, symbol="S", n_basis=4, n_valence=6, eheat=66.40,
        Uss=-55.1677512, Upp=-46.5293042,
        zeta_s=2.1334431, zeta_p=1.8746065,
        beta_s=-1.9591072, beta_p=-8.7743065,
        gss=12.4882841, gsp=8.5691057, gpp=8.5230117, gp2=7.6686330, hsp=3.8897893,
        alpha=2.4401564,
        gauss_K=[-0.7460106, -0.0651929, -0.0065598, 0.0],
        gauss_L=[4.8103800, 7.2076086, 9.0000018, 0.0],
        gauss_M=[0.5938013, 1.2949201, 1.8006015, 0.0],
    ),
    # Chlorine (Z=17): 4 basis functions, 7 valence electrons
    17: ElementParams(
        Z=17, symbol="Cl", n_basis=4, n_valence=7, eheat=28.99,
        Uss=-118.4730692, Upp=-76.3533034,
        zeta_s=3.8649107, zeta_p=1.8959314,
        beta_s=-19.9243043, beta_p=-11.5293520,
        gss=15.3602310, gsp=13.3067117, gpp=12.5650264, gp2=9.6639708, hsp=1.7648990,
        alpha=3.6935883,
        gauss_K=[0.1294711, 0.0028890, 0.0, 0.0],
        gauss_L=[2.9772442, 7.0982759, 0.0, 0.0],
        gauss_M=[1.4674978, 2.5000272, 0.0, 0.0],
    ),
    # Bromine (Z=35): 4 basis functions, 7 valence electrons
    35: ElementParams(
        Z=35, symbol="Br", n_basis=4, n_valence=7, eheat=26.74,
        Uss=-113.4839818, Upp=-76.1872002,
        zeta_s=5.7315721, zeta_p=2.0314758,
        beta_s=-1.3413984, beta_p=-8.2022599,
        gss=17.1156307, gsp=15.6241925, gpp=10.7354629, gp2=8.8605620, hsp=2.2351276,
        alpha=2.8671053,
        gauss_K=[0.9868994, -0.9273125, 0.0, 0.0],
        gauss_L=[4.2848419, 4.5400591, 0.0, 0.0],
        gauss_M=[2.0001970, 2.0161770, 0.0, 0.0],
    ),
    # Iodine (Z=53): 4 basis functions, 7 valence electrons
    53: ElementParams(
        Z=53, symbol="I", n_basis=4, n_valence=7, eheat=25.517,
        Uss=-74.8999784, Upp=-51.4102380,
        zeta_s=2.5300375, zeta_p=2.3173868,
        beta_s=-4.1931615, beta_p=-4.4003841,
        gss=19.9997413, gsp=7.6895767, gpp=7.3048834, gp2=6.8542461, hsp=1.4160294,
        alpha=2.1415709,
        gauss_K=[-0.0814772, 0.0591499, 0.0, 0.0],
        gauss_L=[1.5606507, 5.7611127, 0.0, 0.0],
        gauss_M=[2.0000206, 2.2048880, 0.0, 0.0],
    ),
}

# Convenience: symbol → Z mapping
SYMBOL_TO_Z = {p.symbol: p.Z for p in RM1_PARAMS.values()}

# Physical constants (matching MOPAC conventions)
EV_TO_KCAL = 23.061      # 1 eV = 23.061 kcal/mol
BOHR_TO_ANG = 0.529167   # 1 bohr = 0.529167 Angstrom
ANG_TO_BOHR = 1.0 / BOHR_TO_ANG


def principal_qn(Z: int) -> int:
    """Principal quantum number for the valence shell of element Z.

    Matches PYSEQM's ``constants.qn`` table (periodic-table row number).
    Earlier mlxmolkit code hardcoded ``qn = 2 if Z > 2 else 1`` which
    silently used qn=2 for S/P/Cl (correct qn=3), Br (correct qn=4) and
    I (correct qn=5). That made all multipole charge separations on
    those atoms wrong by ~30-50%, which broke H2S native SCF
    convergence (q_S landed at +1.84 instead of -0.36).
    """
    if Z <= 0:
        return 0
    if Z <= 2:    # H, He
        return 1
    if Z <= 10:   # Li-Ne
        return 2
    if Z <= 18:   # Na-Ar (incl. P, S, Cl)
        return 3
    if Z <= 36:   # K-Kr (incl. Br)
        return 4
    if Z <= 54:   # Rb-Xe (incl. I)
        return 5
    return 6


def is_transition_metal(Z: int) -> bool:
    """True for Sc-Cu, Y-Ag and La-Au: elements whose d shell is part of the valence."""
    return 21 <= Z <= 29 or 39 <= Z <= 47 or 57 <= Z <= 79


def d_principal_qn(Z: int) -> int:
    """Principal quantum number of the d orbitals.

    A transition metal fills the d shell below its s shell (Ti: 4s 3d). In a main-group
    element the d orbitals are polarization functions of the valence shell (S: 3s 3d).
    """
    return principal_qn(Z) - 1 if is_transition_metal(Z) else principal_qn(Z)


# ================================================================
# Compute Eisol for each element using PYSEQM/MOPAC coefficients
# Eisol = ussc*Uss + uppc*Upp + gssc*gss + gppc*gpp + gspc*gsp
#         + gp2c*gp2 + hspc*hsp
# Coefficients from PYSEQM Constants (calpar.f90):
# ================================================================
# Occupation coefficients, taken verbatim from PYSEQM Constants (const.{ussc,uppc,gssc,
# gppc,gspc,gp2c,hspc}[Z]) — which match MOPAC calpar.f. The eisol formula is identical to
# PYSEQM's elec_energy_isolated_atom(), so with matching params eisol matches PYSEQM exactly.
# The p^5 shell (F/Cl/Br/I) MUST use gppc=0.0, gp2c=10.0 — the previous 0.5/9.5 was a
# mis-transcription that under-shot eisol by 0.5*(gpp-gp2) per halogen (~16 kcal/mol on Cl)
# and had been papered over with hardcoded MOPAC correction constants (now removed).
# One row per ground-state shell; elements of a group share it.
_EISOL_SHELLS = {
    # shell: (ussc, uppc, gssc, gppc, gspc, gp2c, hspc)
    "s1":   (1.0,  0.0,  0.0,   0.0,   0.0,  0.0,   0.0),
    "s2":   (2.0,  0.0,  1.0,   0.0,   0.0,  0.0,   0.0),
    "s2p1": (2.0,  1.0,  1.0,   0.0,   2.0,  0.0,  -1.0),
    "s2p2": (2.0,  2.0,  1.0,  -0.5,   4.0,  1.5,  -2.0),
    "s2p3": (2.0,  3.0,  1.0,  -1.5,   6.0,  4.5,  -3.0),
    "s2p4": (2.0,  4.0,  1.0,  -0.5,   8.0,  6.5,  -4.0),
    "s2p5": (2.0,  5.0,  1.0,   0.0,  10.0, 10.0,  -5.0),
}
_EISOL_COEFFICIENTS = {
    z: _EISOL_SHELLS[shell]
    for shell, elements in {
        "s1": (1, 3, 11, 19, 37),            # H Li Na K Rb
        "s2": (4, 12, 20, 30, 38, 48, 80),   # Be Mg Ca Zn Sr Cd Hg
        "s2p1": (5, 13, 31, 49),             # B Al Ga In
        "s2p2": (6, 14, 32, 50),             # C Si Ge Sn
        "s2p3": (7, 15, 33, 51),             # N P As Sb
        "s2p4": (8, 16, 34, 52),             # O S Se Te
        "s2p5": (9, 17, 35, 53),             # F Cl Br I
    }.items()
    for z in elements
}

# Transition metals: (s electrons, d electrons, then how often F0(sd), F0(dd), G2(sd),
# F2(dd) and F4(dd) occur in the ground state of the atom). From OpenMOPAC
# src/models/parameters_C.F90 (ios, iod) and src/integrals/mndod.F90 (eiscor).
_EISOL_D_SHELLS = {
    21: (2, 1, 2, 0, 1, 0, 0), 22: (2, 2, 4, 1, 2, 8, 1), 23: (2, 3, 6, 3, 3, 15, 8),
    24: (1, 5, 5, 10, 5, 35, 35), 25: (2, 5, 10, 10, 5, 35, 35), 26: (2, 6, 12, 15, 6, 35, 35),
    27: (2, 7, 14, 21, 7, 43, 36), 28: (2, 8, 16, 28, 8, 50, 43), 29: (1, 10, 10, 45, 5, 70, 70),
    39: (2, 1, 2, 0, 1, 0, 0), 40: (2, 2, 4, 1, 2, 8, 1), 41: (1, 4, 4, 6, 4, 21, 21),
    42: (1, 5, 5, 10, 5, 35, 35), 43: (2, 5, 10, 10, 5, 35, 35), 44: (1, 7, 7, 21, 5, 43, 36),
    45: (1, 8, 8, 28, 5, 50, 43), 46: (0, 10, 0, 45, 0, 70, 70), 47: (1, 10, 10, 45, 5, 70, 70),
    57: (2, 1, 2, 0, 1, 0, 0), 71: (2, 1, 2, 0, 1, 0, 0), 72: (2, 2, 4, 1, 2, 8, 1),
    73: (2, 3, 6, 3, 3, 15, 8), 74: (1, 5, 5, 10, 5, 35, 35), 75: (2, 5, 10, 10, 5, 35, 35),
    76: (2, 6, 12, 15, 6, 35, 35), 77: (2, 7, 14, 21, 7, 43, 36), 78: (1, 9, 9, 36, 5, 56, 56),
    79: (1, 10, 10, 45, 5, 70, 70),
}

# Internal d-shell exponents (s, p, d) of the transition metals, filled in by methods.py.
TRANSITION_METAL_EXPONENTS: Dict[int, tuple] = {}

# Heats of formation of the gaseous atoms (kcal/mol), from OpenMOPAC
# src/models/parameters_C.F90 (eheat). MOPAC uses the same values for every method.
ATOMIC_HEAT_KCAL = {
    1: 52.102, 3: 38.41, 4: 76.96, 5: 135.7, 6: 170.89, 7: 113.0, 8: 59.559, 9: 18.89,
    11: 25.65, 12: 35.0, 13: 79.49, 14: 108.39, 15: 75.57, 16: 66.4, 17: 28.99,
    19: 21.42, 20: 42.6, 21: 90.3, 22: 112.3, 23: 122.9, 24: 95.0, 25: 67.7, 26: 99.3,
    27: 102.4, 28: 102.8, 29: 80.7, 30: 31.17, 31: 65.4, 32: 89.5, 33: 72.3, 34: 54.3, 35: 26.74,
    37: 19.6, 38: 39.1, 39: 101.5, 40: 145.5, 41: 172.4, 42: 157.3, 43: 162.0, 44: 155.5,
    45: 133.0, 46: 90.0, 47: 68.1, 48: 26.72, 49: 58.0, 50: 72.2, 51: 63.2, 52: 47.0, 53: 25.517,
    57: 103.011, 71: 102.199, 72: 148.0, 73: 186.9, 74: 203.1, 75: 185.0, 76: 188.0,
    77: 160.0, 78: 135.2, 79: 88.0, 80: 14.69,
}


def _transition_metal_eisol(p: ElementParams) -> float:
    """Energy of an isolated transition-metal atom in its ground state (MOPAC eiscor)."""
    from .w_integrals import slater_condon_parameter as slater

    n_s, n_d, f0sd, f0dd, g2sd, f2dd, f4dd = _EISOL_D_SHELLS[p.Z]
    zs, _, zd = TRANSITION_METAL_EXPONENTS[p.Z]
    n, m = principal_qn(p.Z), d_principal_qn(p.Z)
    F0SD = p.F0SD if p.F0SD > 1e-3 else slater(0, n, zs, n, zs, m, zd, m, zd)
    G2SD = p.G2SD if p.G2SD > 1e-3 else slater(2, n, zs, m, zd, n, zs, m, zd)
    F0DD, F2DD, F4DD = (slater(k, m, zd, m, zd, m, zd, m, zd) for k in (0, 2, 4))
    return (n_s * p.Uss + n_d * p.Udd + max(n_s - 1, 0) * p.gss + f0sd * F0SD + f0dd * F0DD
            - g2sd * G2SD / 5.0 - f2dd * F2DD / 49.0 - f4dd * F4DD / 49.0)


def _compute_eisol(p: ElementParams) -> float:
    """Compute isolated atom electronic energy using MOPAC/PYSEQM coefficients.

    NaN for elements without coefficients, so that a missing value cannot pass for a real
    heat of formation.
    """
    if p.Z in _EISOL_D_SHELLS and p.has_d:
        return _transition_metal_eisol(p)
    if p.Z not in _EISOL_COEFFICIENTS:
        return float("nan")
    ussc, uppc, gssc, gppc, gspc, gp2c, hspc = _EISOL_COEFFICIENTS[p.Z]
    return (ussc * p.Uss + uppc * p.Upp
            + gssc * p.gss + gppc * p.gpp + gspc * p.gsp
            + gp2c * p.gp2 + hspc * p.hsp)


def set_atomic_energies(table: Dict[int, ElementParams]) -> None:
    """Give every element of a method its isolated-atom energy and atomic heat."""
    for z, p in table.items():
        p.eisol = _compute_eisol(p)
        p.eheat = ATOMIC_HEAT_KCAL.get(z, float("nan"))


def heat_of_formation_ev(E_total: float, atoms, coords, table: Dict[int, ElementParams],
                         method: str) -> float:
    """Heat of formation in eV: E_total - sum(eisol) + sum(eheat) + MOPAC's corrections.

    Returns NaN, with a warning, when an element has no atomic reference energy.
    """
    from .heat_corrections import heat_correction_kcal

    missing = sorted({table[z].symbol for z in atoms if np.isnan(table[z].eisol + table[z].eheat)})
    if missing:
        warnings.warn(
            f"No heat of formation: {method} has no atomic reference energy for {', '.join(missing)}.",
            RuntimeWarning, stacklevel=3,
        )
    return (E_total - sum(table[z].eisol for z in atoms)
            + (sum(table[z].eheat for z in atoms)
               + heat_correction_kcal(atoms, coords, method)) / EV_TO_KCAL)


set_atomic_energies(RM1_PARAMS)
