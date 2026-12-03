# Atom typing and parameters from guillaume-osmo/rdkit_ext_charges (19ae726).
# Copyright (c) 2026 Guillaume Godin. See the bundled MIT license.
"""Published ePEOP-BCC SMARTS and atom typing."""

from rdkit import Chem
from .epeop import base_mode, oxo_mode

# ---- BCC atom-type SMARTS, ordered specific->general per element (first match wins) ----
# names carry a human tag; the SMARTS are the exact fragments extracted from the AM1-BCC SMIRKS table.
BCC_SMARTS = [
    ("H",        "[#1]"),
    # --- Carbon (8) ---
    ("C.carbonyl","[#6X3$(*=[#8,#16])]"),      # C=O / C=S  (carbonyl, carboxyl, amide, thio)
    ("C.sp2=NP",  "[#6X3$(*=[#7,#15])]"),       # C=N / C=P  (imine, amidine)
    ("C.sp2=C",   "[#6X3$(*=[#6])]"),           # C=C  (alkene)
    ("C.aro_het", "[#6a$(*~[#7aX2,#8aX2])]"),   # aromatic C adjacent to aromatic N/O
    ("C.aro",     "[#6a]"),                      # aromatic C
    ("C.sp2",     "[#6X3]"),                     # other trigonal C
    ("C.sp",      "[#6X1,#6X2]"),                # sp / allene C
    ("C.sp3",     "[#6X4]"),                     # sp3 C
    # --- Nitrogen (9) ---
    ("N.nitro",   "[$([#7X3](-[#8X1])=[#8X1]),$([#7X3](=[#8X1])=[#8X1])]"),
    ("N.quat",    "[#7X4+1]"),                   # quaternary ammonium
    ("N.plus",    "[#7X3+1]"),                   # protonated / cationic
    ("N.aro",     "[#7a]"),                      # aromatic N
    ("N.nitrile", "[#7X1,#7X2+1]"),              # nitrile / diazo
    ("N.imine",   "[#7X2+0,#7X2-1]"),            # imine / pyridine-like divalent
    ("N.amine",   "[#7X4,#7X3,#7X2-1]"),         # amine / amide (broad X3/X4)
    ("N.other",   "[#7X3]"),                     # generic trivalent N fallback
    # --- Oxygen (8) ---
    ("O.oxplus",  "[#8X3+1]"),
    ("O.plus",    "[#8X2+1]"),
    ("O.anion",   "[#8X1-1]"),                   # carboxylate / oxo-anion
    ("O.amideO",  "[#8X1$(*=[#6r]@[#7r,#8r])]"), # ring-carbonyl O (lactam/lactone)
    ("O.esterO",  "[#8X1$(*=[#6X3]-[#8X2])]"),   # ester carbonyl O
    ("O.carbonyl","[#8X1]"),                     # generic =O (ketone/aldehyde/sulfonyl/phosphoryl)
    ("O.ether",   "[#8X2]"),                     # ether / hydroxyl (divalent)
    # --- Sulfur (6) ---
    ("S.anion",   "[#16X1-1]"),
    ("S.sulfone", "[#16X4]"),                    # SO2
    ("S.sulfoxide","[#16X3]"),                   # S=O
    ("S.thione",  "[#16X1]"),                    # =S
    ("S.thioeth", "[#16X2]"),                    # thioether / thiol
    # --- Boron (finer: O-ligand boronic/borate vs borane; PEOE charge is very ligand-dependent) ---
    ("B.tetra.oxy", "[#5X4$(*~[#8])]"), ("B.tetra", "[#5X4]"),
    ("B.tri.oxy",   "[#5X3$(*~[#8])]"), ("B.tri", "[#5X3]"),
    # --- Arsenic (finer: arsonate As(V) with >=3 O vs the rest) ---
    ("As.penta.o3", "[#33X4$(*(~[#8])(~[#8])~[#8])]"), ("As.penta", "[#33X4]"),
    ("As.tri", "[#33X3]"), ("As.di", "[#33X2]"),
    # --- Selenium (4) ---
    ("Se.high",   "[#34X4]"), ("Se.mid", "[#34X3]"), ("Se.aro", "[#34a]"), ("Se.low", "[#34X1,#34X2]"),
    # --- Silicon (finer: silanol/siloxane Si-O vs silane; non-oxy Si falls to Si.sp*/base_mode) ---
    ("Si.oxy",    "[#14X4$(*~[#8])]"),
]
_COMPILED = [(nm, Chem.MolFromSmarts(sm)) for nm, sm in BCC_SMARTS]
_HALO = {9: "F", 17: "Cl", 35: "Br", 53: "I"}

def bcc_type_mol(mol):
    """Per-atom AM1-BCC-style type string. SMARTS first-match-wins for H/C/N/O/S/B/As/Se; P via oxo modes,
    Si via hybridisation, halogens split aryl/alkyl; element+X fallback for anything uncovered."""
    n = mol.GetNumAtoms(); types = [None] * n
    for nm, patt in _COMPILED:
        if patt is None: continue
        for m in mol.GetSubstructMatches(patt):
            i = m[0]
            if types[i] is None: types[i] = nm
    for i, a in enumerate(mol.GetAtoms()):
        if types[i] is not None: continue
        z = a.GetAtomicNum()
        if z == 15:   types[i] = "P." + oxo_mode(a, base_mode(a) or "sp3")     # po/po2/po3/po4/sp2/sp3
        elif z == 14: types[i] = "Si." + (base_mode(a) or "sp3")
        elif z in _HALO:
            aryl = any(nb.GetIsAromatic() for nb in a.GetNeighbors())
            types[i] = f"{_HALO[z]}.{'ar' if aryl else 'al'}"
        else:         types[i] = f"{a.GetSymbol()}.X{a.GetTotalDegree()}"       # rare-element fallback
    return types
