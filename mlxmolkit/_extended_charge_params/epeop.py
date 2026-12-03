# Atom typing and parameters from guillaume-osmo/rdkit_ext_charges (19ae726).
# Copyright (c) 2026 Guillaume Godin. See the bundled MIT license.
"""Published ePEOP atom types, parameters and formal-charge initialization."""

from rdkit.Chem import HybridizationType as _H

IONXH, DAMP, DAMP_SCALE, EPS = 20.02, 0.5, 0.5, 1e-8

# (element, mode) -> (a, b, c)  — transcribed EXACTLY from GasteigerParams.cpp (default + additional)
PEOE_PARAMS = {
    ("H","*"):(7.17,6.24,-0.56),
    ("C","sp3"):(7.98,9.18,1.88),("C","sp2"):(8.79,9.32,1.51),("C","sp"):(10.39,9.45,0.73),
    ("N","sp3"):(11.54,10.82,1.36),("N","sp2"):(12.87,11.15,0.85),("N","sp"):(15.68,11.7,-0.27),
    ("O","sp3"):(14.18,12.92,1.39),("O","sp2"):(17.07,13.79,0.47),
    ("F","sp3"):(14.66,13.85,2.31),("Cl","sp3"):(11.00,9.69,1.35),
    ("Br","sp3"):(10.08,8.47,1.16),("I","sp3"):(9.9,7.96,0.96),
    ("S","sp3"):(10.14,9.13,1.38),("S","so"):(10.14,9.13,1.38),("S","so2"):(12.00,10.81,1.20),("S","sp2"):(10.88,9.49,1.33),
    ("P","sp3"):(8.90,8.24,0.96),("P","sp2"):(9.665,8.530,0.735),
    ("Si","sp3"):(7.300,6.567,0.657),("Si","sp2"):(7.905,6.748,0.443),("Si","sp"):(9.065,7.027,-0.002),
    ("B","sp3"):(5.980,6.820,1.605),("B","sp2"):(6.420,6.807,1.322),
    ("Be","sp3"):(3.845,6.755,3.165),("Be","sp2"):(4.005,6.725,3.035),
    ("Mg","sp2"):(3.565,5.572,2.197),("Mg","sp3"):(3.300,5.587,2.447),("Mg","sp"):(4.040,5.472,1.823),
    ("Al","sp3"):(5.375,4.953,0.867),("Al","sp2"):(5.795,5.020,0.695),
    ("X","*"):(0.0,0.0,0.0),
}

# ---- EXTENSION: (element,mode) params FITTED to Espaloma (AM1-BCC surrogate) reference charges.
# P(V): firmed up on 496 REAL Papyrus molecules (was hand-curated), 5-fold-CV held-out MAE 0.093 e (vs
# RDKit generic-sp3 fallback 1.18 e). Mode = element + #O-neighbors (po=phosphine oxide, po2=phosphinate,
# po3=phosphonate, po4=phosphate).
PV_FITTED = {
    ("P","po"): (2.00, 2.00, 2.83),
    ("P","po2"):(2.55, 2.00, 2.90),
    ("P","po3"):(2.00, 2.00, 3.16),
    ("P","po4"):(2.00, 2.00, 3.09),
}
# Se (34) & As (33): MISSING entirely from RDKit (-> NaN). Fitted to Espaloma (validated vs GFN2-xTB:
# r=0.97 Se / 0.95 As). Well-sampled modes (Se-sp3 n=19, As-sp3/aso3 n=5) held-out MAE ~0.15 e; modes
# marked PROVISIONAL had only 1 training example (exact-fit, unvalidated — firm up with more data).
SE_AS_FITTED = {
    ("Se","sp3"):(10.86,15.22,6.00),                                  # selenides (119 mols, held-out 0.058 e)
    ("As","aso3"):(11.02,2.00,-3.00),                                 # arsonic acids (23 mols, held-out 0.059 e)
    ("As","sp3"):(9.77, 2.85, 6.00),                                  # arsines
    ("As","aso2"):(7.93, 7.55, 0.62),                                 # arsinic acids
    ("Se","seo"):(8.43,7.28, 0.26),  ("Se","seo2"):(7.42,6.69,-0.12), # PROVISIONAL (n=1)
    ("Se","seo3"):(6.99,7.32,-1.65), ("As","aso4"):(7.07,6.59,-0.09), # PROVISIONAL (n=1)
}
# BORON: RDKit's boron is miscalibrated AND Espaloma UNDER-polarizes it (its AM1-BCC teacher has no boron).
# Fit to PM6 (d-orbital, GPU) — validated by g-xTB — on 63 Papyrus boron mols, held-out MAE 0.048 e. PM6/g-xTB
# agree trigonal boronic-acid B ~+0.55 (sp2) but tetrahedral boronate ~0 (sp3); the earlier Espaloma fit had
# both inverted (sp2 -0.08 / sp3 +0.36). Overrides base B only when extend=True (parity kept for extend=False).
B_FITTED = {("B","sp2"):(2.04,17.88,-3.00), ("B","sp3"):(10.90,2.00,1.03)}
EXTENDED_PARAMS = {**PEOE_PARAMS, **PV_FITTED, **SE_AS_FITTED, **B_FITTED}   # peoe_charges(..., extend=True)

_HYB = {_H.SP3:"sp3", _H.SP2:"sp2", _H.SP:"sp"}

def base_mode(atom):
    """RDKit's EXACT mode assignment (for parity). SP3/SP2/SP by hybridization; S without hybridization by
    O-neighbor count (so/so2); H -> '*'. Returns None for genuinely unassigned (RDKit would throw)."""
    h = atom.GetHybridization()
    if h in _HYB: return _HYB[h]
    z = atom.GetAtomicNum()
    if z == 1: return "*"
    if z == 16:                                                  # S, no hybridization info
        no = sum(1 for n in atom.GetNeighbors() if n.GetAtomicNum() == 8)
        return "so2" if no == 2 else ("so" if no == 1 else "sp3")
    return None

def oxo_mode(atom, base):
    """EXTENSION mode resolver: for hypervalent oxo-centers, return an oxidation-state-aware mode string
    (elem prefix + number of O neighbors) IFF a fitted param exists for it; else fall back to `base`.
    Mirrors RDKit's S so/so2 trick, generalized to P (po/po2/po3/po4), Se, As, etc."""
    z = atom.GetAtomicNum()
    # number of oxygen neighbors (any bond order) — the recognizable oxo signature.
    # ONLY the elements we are ADDING (P/As/Se). S is deliberately EXCLUDED: RDKit already parameterizes
    # sulfur (so/so2 via its own hybridization logic), and reclassifying it here silently broke parity
    # on sulfonamides/sulfones (extend!=base). Restricting to P/As/Se keeps parity exact off the new atoms.
    no = sum(1 for n in atom.GetNeighbors() if n.GetAtomicNum() == 8)
    pref = {15:"po", 33:"aso", 34:"seo"}.get(z)
    if pref and no >= 1:
        return f"{pref}{no}" if no > 1 else pref                 # e.g. P + 4 O-> 'po4'; P + 1 O -> 'po'
    return base

def get_abc(atom, params, use_oxo):
    sym = atom.GetSymbol(); bm = base_mode(atom)
    if use_oxo:
        m = oxo_mode(atom, bm)
        if (sym, m) in params: return params[(sym, m)], m
    if (sym, bm) in params: return params[(sym, bm)], bm
    # missing-element / missing-mode: try any mode for this element (sp3 first), then X (zero) fallback
    for mm in ("sp3","sp2","sp","*"):
        if (sym, mm) in params: return params[(sym, mm)], mm
    return params[("X","*")], "X"

def split_charge_conjugated(mol, charges):
    """Pre-distribute formal charges over same-element atoms in a conjugated system (benzamidine -> 0.5/0.5)."""
    for at in mol.GetAtoms():
        aix = at.GetIdx(); formal = at.GetFormalCharge()
        if abs(formal) > EPS and abs(charges[aix]) < EPS:
            marker = [aix]
            for b1 in at.GetBonds():
                if not b1.GetIsConjugated(): continue
                aax = b1.GetOtherAtomIdx(aix); aat = mol.GetAtomWithIdx(aax)
                for b2 in aat.GetBonds():
                    if b2.GetIdx() == b1.GetIdx() or not b2.GetIsConjugated(): continue
                    yax = b2.GetOtherAtomIdx(aax); yat = mol.GetAtomWithIdx(yax)
                    if at.GetAtomicNum() == yat.GetAtomicNum():
                        formal += yat.GetFormalCharge(); marker.append(yax)
            for mci in marker: charges[mci] = formal / len(marker)
