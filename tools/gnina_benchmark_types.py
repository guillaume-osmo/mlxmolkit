"""Open Babel adapters for frozen GNINA benchmark poses.

Uses the index conventions of gnina/libmolgrid's GninaIndexTyper (atom_typer.cpp).
Requires Open Babel 3 Python bindings. The caller supplies prepared, single-model
receptors and poses in the same coordinate frame. No alignment, protonation-state
selection, residue filtering or geometry optimization is performed here.
"""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
from openbabel import openbabel as ob

from mlxmolkit.gnina_grid import _ATOM

_Source = str | Path | bytes

# Se shares the S index in the historical GNINA typing convention.
_FIXED = {
    34: 14,
    15: 16,
    9: 17,
    17: 18,
    35: 19,
    53: 20,
    12: 21,
    25: 22,
    30: 23,
    20: 24,
    26: 25,
    5: 27,
}


def _type(atom):
    z = atom.GetAtomicNum()
    if z == 6:
        polar = any(n.GetAtomicNum() not in (1, 6) for n in ob.OBAtomAtomIter(atom))
        return (4 if atom.IsAromatic() else 2) + int(polar)
    if z in (7, 8):
        donor = any(n.GetAtomicNum() == 1 for n in ob.OBAtomAtomIter(atom))
        if z == 8:
            # GNINA marks all oxygens as acceptors for this lookup.
            return 12 if donor else 13
        if atom.IsHbondAcceptor():
            return 8 if donor else 9
        return 7 if donor else 6
    if z == 16:
        return 15 if atom.IsHbondAcceptor() else 14
    if not z:
        raise ValueError("Unknown or dummy atom in benchmark coordinates")
    return _FIXED.get(z, 26)  # GenericMetal fallback in GninaIndexTyper


def typed_atoms(mol: ob.OBMol) -> np.ndarray:
    """Return heavy atom coordinates and GNINA indices, preserving atom order.

    Add missing hydrogens on a copy to perceive donor types. Open Babel infers
    bonding and hydrogen counts from the input format and explicit atoms.
    """
    copy = ob.OBMol(mol)
    if not copy.NumHvyAtoms():
        raise ValueError("Expected at least one heavy atom")
    copy.AddHydrogens()
    atoms = np.empty(copy.NumHvyAtoms(), dtype=_ATOM)
    heavy = (a for a in ob.OBMolAtomIter(copy) if a.GetAtomicNum() != 1)
    for i, atom in enumerate(heavy):
        atoms[i] = ((atom.GetX(), atom.GetY(), atom.GetZ()), _type(atom))
    if not np.isfinite(atoms["xyz"]).all():
        raise ValueError("Nonfinite heavy atom coordinates")
    return atoms


def _text(source):
    data = source if isinstance(source, bytes) else Path(source).read_bytes()
    return data.decode("utf-8", errors="replace").replace("\r\n", "\n")


def _read(text, fmt):
    parser = ob.OBConversion()
    mol = ob.OBMol()
    if not parser.SetInFormat(fmt):
        raise RuntimeError(f"Open Babel {fmt} reader unavailable")
    if not parser.ReadString(mol, text):
        raise ValueError(f"Cannot read {fmt} record")
    return typed_atoms(mol)


def _receptor(source, fmt):
    text = _text(source)
    if sum(line.startswith("MODEL ") for line in text.splitlines()) > 1:
        raise ValueError("Expected a single receptor model")
    return _read(text, fmt)


def pdb_atoms(source: _Source) -> np.ndarray:
    """Read one prepared PDB receptor from a path or file bytes."""
    return _receptor(source, "pdb")


def pdbqt_atoms(source: _Source) -> np.ndarray:
    """Read one prepared PDBQT receptor from a path or file bytes."""
    return _receptor(source, "pdbqt")


def iter_sdf_atoms(source: _Source) -> Iterator[np.ndarray]:
    """Type each SDF pose in order, failing on malformed intermediate records."""
    # Preserve blank molecule title lines and do not let a bad record silently
    # shift all following pose indices relative to their benchmark labels.
    lines = []
    for line in _text(source).splitlines(keepends=True):
        if line.strip() == "$$$$":
            yield _read("".join(lines), "sdf")
            lines.clear()
        else:
            lines.append(line)
    if "".join(lines).strip():
        yield _read("".join(lines), "sdf")


def sdf_atoms(source: _Source) -> np.ndarray:
    """Read exactly one SDF pose from a path or file bytes."""
    records = iter_sdf_atoms(source)
    pose = next(records, None)
    if pose is None or next(records, None) is not None:
        raise ValueError("Expected exactly one SDF pose")
    return pose
