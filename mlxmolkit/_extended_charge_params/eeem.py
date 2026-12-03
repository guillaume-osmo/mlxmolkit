# Atom typing and parameters from guillaume-osmo/rdkit_ext_charges (19ae726).
# Copyright (c) 2026 Guillaume Godin. See the bundled MIT license.
"""eEEM atom types and released g-xTB parameter tables."""

import json
from pathlib import Path

import numpy as np
KAPPA = 0.5125
_PARAM_FILE = Path(__file__).parent / "data" / "eeem_params.json"


# --------------------------------------------------------------------------- atom types
def _max_order_type(atom):
    """RDKit EEM atom type: highest bond order, aromatic counted as 2, capped at 3."""
    t = 1
    for b in atom.GetBonds():
        order = b.GetBondTypeAsDouble()
        if order == 1.5:
            order = 2.0
        t = max(t, int(order))
    return min(t, 3)


def _has_double_bonded_o(atom):
    return any(b.GetOtherAtom(atom).GetAtomicNum() == 8 and b.GetBondTypeAsDouble() > 1.1 for b in atom.GetBonds())


def _is_carbonyl_like(atom):
    return atom.GetAtomicNum() == 6 and any(
        b.GetOtherAtom(atom).GetAtomicNum() in (8, 16) and b.GetBondTypeAsDouble() > 1.1 for b in atom.GetBonds())


def _max_order(atom):
    return max((b.GetBondTypeAsDouble() for b in atom.GetBonds()), default=1.0)


def neutral_type(atom):
    """Environment type of an atom, ignoring formal charge."""
    z = atom.GetAtomicNum()
    nz = {n.GetAtomicNum() for n in atom.GetNeighbors()}
    if z == 53:  # iodine: alkyl 1, aryl 2, on a ring atom 3
        nbrs = atom.GetNeighbors()
        if not nbrs:
            return 1
        return 2 if nbrs[0].GetIsAromatic() else (3 if nbrs[0].IsInRing() else 1)
    if z == 14:  # silicon: C/H 1, O 2, halogen 3, N 4, unsaturated 5
        if _max_order(atom) > 1.1:
            return 5
        if 8 in nz:
            return 2
        if nz & {9, 17, 35, 53}:
            return 3
        return 4 if 7 in nz else 1
    if z == 7:  # amine 11, aniline 12, amide 13, sulfonamide 14, N-O 15, imine 16, nitrile 17, aromatic 18
        if atom.GetIsAromatic():
            return 18
        if _max_order(atom) >= 2.9:
            return 17
        if 8 in nz:
            return 15
        if any(n.GetAtomicNum() in (15, 16) and _has_double_bonded_o(n) for n in atom.GetNeighbors()):
            return 14
        if any(_is_carbonyl_like(n) for n in atom.GetNeighbors()):
            return 13
        if _max_order(atom) > 1.1:
            return 16
        if any(n.GetAtomicNum() == 6 and n.GetIsAromatic() for n in atom.GetNeighbors()):
            return 12
        return 11
    if z == 8:  # single 21, carbonyl 22, N-O 23, S/P-O 24, Si-O 25, other double 26
        if any(b.GetOtherAtom(atom).GetAtomicNum() == 6 and b.GetBondTypeAsDouble() > 1.1 for b in atom.GetBonds()):
            return 22
        if 7 in nz:
            return 23
        if nz & {15, 16}:
            return 24
        if 14 in nz:
            return 25
        return 26 if _max_order(atom) > 1.1 else 21
    if z == 16:  # sulfide 31, sulfonyl 32, thiocarbonyl 33
        if _has_double_bonded_o(atom):
            return 32
        return 33 if _max_order(atom) > 1.1 else 31
    if z == 15:
        return 41 if 8 in nz else (42 if 6 in nz else 43)
    return _max_order_type(atom)


def charged_sites(mol):
    """Atoms carrying a net formal charge (charge-separated pairs excluded)."""
    return [a.GetFormalCharge() != 0 and not any(n.GetFormalCharge() * a.GetFormalCharge() < 0 for n in a.GetNeighbors())
            for a in mol.GetAtoms()]


def atom_types(mol, known=None):
    """(Z, type) per atom, with charged-site types. `known` restricts charged types to
    those that have parameters; others fall back to the neutral type.

    Types use RDKit's default aromaticity. RDKit's MMFF setup switches a molecule to MMFF
    aromaticity in place, so type a molecule before optimising it with MMFF, or re-sanitize."""
    base = [(a.GetAtomicNum(), neutral_type(a)) for a in mol.GetAtoms()]
    out = list(base)
    for a in mol.GetAtoms():
        q = a.GetFormalCharge()
        if q == 0 or any(n.GetFormalCharge() * q < 0 for n in a.GetNeighbors()):
            continue  # neutral, or a charge-separated pair (nitro, N-oxide): keep the neutral type
        i, (z, t) = a.GetIdx(), base[a.GetIdx()]
        partners = []
        for bc in a.GetBonds():
            c = bc.GetOtherAtom(a)
            for bp in c.GetBonds():
                p = bp.GetOtherAtom(c)
                if p.GetIdx() == i or p.GetFormalCharge() != 0:
                    continue
                zp, o = p.GetAtomicNum(), bp.GetBondTypeAsDouble()
                if q < 0 and z in (8, 16) and zp in (8, 16) and o > 1.1 and p.GetDegree() == 1:
                    partners.append(p.GetIdx())  # X(=O)[O-]
                if q > 0 and z == 7 and zp == 7 and c.GetAtomicNum() == 6 and bc.GetBondTypeAsDouble() > 1.1:
                    partners.append(p.GetIdx())  # N-C=[N+]
        if partners and q > 0 and any(abs(b.GetBondTypeAsDouble() - 1.5) < 1e-6 for b in a.GetBonds()):
            partners = []  # aromatic cation keeps its own site type
        if partners:
            code = 250 if q < 0 else 150
            out[i] = (z, code)
            for p in partners:
                out[p] = (base[p][0], code)
        else:
            out[i] = (z, (200 if q < 0 else 100) + t)
    if known is not None:
        out = [k if k in known else b for k, b in zip(out, base)]
    return out


# --------------------------------------------------------------------------- parameters
def load_params(path=_PARAM_FILE):
    raw = json.loads(Path(path).read_text())
    keys = [tuple(k) for k in raw["keys"]]
    K, P = len(keys), len(raw["pairs"])
    x = np.asarray(raw["x"], float)
    A = dict(zip(keys, x[:K]))
    B = dict(zip(keys, x[K:2 * K]))
    a1, b1, a2, b2 = {}, {}, {}, {}
    for n, p in enumerate(raw["pairs"]):
        if p[0] == "2":
            a2[(tuple(p[1]), tuple(p[2]))] = x[2 * K + n]
            b2[(tuple(p[1]), tuple(p[2]))] = x[2 * K + P + n]
        else:
            a1[(tuple(p[0]), tuple(p[1]))] = x[2 * K + n]
            b1[(tuple(p[0]), tuple(p[1]))] = x[2 * K + P + n]
    return dict(A=A, B=B, a1=a1, b1=b1, a2=a2, b2=b2, kappa=raw.get("kappa", KAPPA))
