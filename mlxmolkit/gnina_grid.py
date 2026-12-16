"""NumPy gridding of prepared CrossDocked2020 atoms for CrossDock 2018 v1.3.

This reader handles GNINA's binary atom records, not raw PDB or SDF files.
Conventions follow gnina/libmolgrid's atom_typer.cpp, coord_cache.cpp and
grid_maker.cu with the default channel maps embedded in the checkpoints.
"""

from pathlib import Path

import numpy as np

_ATOM = np.dtype([("xyz", "<f4", (3,)), ("type", "<i4")])

# Indexed by GninaIndexTyper, not atomic number. Keep each atom's XS radius
# even when the model maps multiple atom types into the same channel.
# fmt: off
_RADII = np.array([
    0.37, 0.37,                      # H, polar H (unmapped)
    1.9, 1.9, 1.9, 1.9,             # aliphatic and aromatic C
    1.8, 1.8, 1.8, 1.8,             # N, donor, donor/acceptor, acceptor
    1.7, 1.7, 1.7, 1.7,             # O, donor, donor/acceptor, acceptor
    2.0, 2.0, 2.1,                   # S, S acceptor, P
    1.5, 1.8, 2.0, 2.2,             # F, Cl, Br, I
    1.2, 1.2, 1.2, 1.2, 1.2, 1.2,   # Mg, Mn, Zn, Ca, Fe, generic metal
    1.92,                            # B
], dtype=np.float32)
_REC = np.array([
    -1, -1, 0, 1, 2, 3, 5, 6, 6, 5, 7, 8, 8, 7,
    9, 9, 10, 4, 4, 4, 4, 13, 13, 12, 11, 13, 13, 13,
])
_LIG = np.array([
    -1, -1, 0, 1, 2, 3, 7, 8, 8, 7, 9, 10, 10, 9,
    11, 11, 12, 6, 5, 4, 4, 13, 13, 13, 13, 13, 13, 13,
])
# fmt: on
_STEP = np.float32(0.5)
_SIZE = 48
_AXIS = np.arange(_SIZE, dtype=np.float32) * _STEP
# For a unit Gaussian radius multiplier, the quadratic tail is
# exp(-2) * (2*d/r - 3)^2. Match libmolgrid's float32 polynomial.
_A, _B, _C = np.float32(np.exp(-2.0) * np.array([4, -12, 9]))


def read_gninatypes(source: str | Path | bytes) -> np.ndarray:
    """Read an uncompressed path or its bytes as XYZ and raw GNINA types."""
    data = source if isinstance(source, bytes) else Path(source).read_bytes()
    if not data or len(data) % _ATOM.itemsize:
        raise ValueError("Expected complete, nonempty 16-byte .gninatypes records")
    atoms = np.frombuffer(data, dtype=_ATOM)
    _validate(atoms)
    return atoms


def _validate(atoms):
    if atoms.ndim != 1 or atoms.dtype != _ATOM or not atoms.size:
        raise ValueError("Expected a nonempty atom array from read_gninatypes")
    if not np.isfinite(atoms["xyz"]).all():
        raise ValueError("Non-finite .gninatypes coordinates")
    types = atoms["type"]
    if types.min() < 0 or types.max() >= len(_RADII):
        raise ValueError("Unsupported GNINA atom type, expected 0 to 27")


def _mapped_atoms(source):
    if isinstance(source, np.ndarray):
        _validate(source)
        atoms = source
    else:
        atoms = read_gninatypes(source)
    # libmolgrid CoordCache drops unmapped atoms before centering the grid.
    return atoms[atoms["type"] >= 2]


def _deposit(grid, atoms, mapping, axes):
    # Clip each atom's support before evaluating distances. The receptor
    # can include thousands of atoms that are entirely outside the box.
    xyz = atoms["xyz"]
    radii = _RADII[atoms["type"]]
    reach = 1.5 * radii[:, None]
    lo = np.clip(np.floor((xyz - reach - axes[:, 0]) / _STEP), 0, _SIZE).astype(int)
    hi = np.clip(np.ceil((xyz + reach - axes[:, 0]) / _STEP) + 1, 0, _SIZE).astype(int)
    for i in np.flatnonzero((lo < hi).all(axis=1)):
        x, y, z = (slice(a, b) for a, b in zip(lo[i], hi[i], strict=True))
        dx = axes[0, x] - xyz[i, 0]
        dy = axes[1, y] - xyz[i, 1]
        dz = axes[2, z] - xyz[i, 2]
        dist = np.sqrt((dx * dx)[:, None, None] + (dy * dy)[None, :, None] + dz * dz)
        r = radii[i]
        dr = dist / r
        tail = (_A * dr + _B) * dr + _C
        density = np.where(
            dist <= r, np.exp(-2 * dist * dist / (r * r)), np.maximum(0, tail)
        )
        density[dist > 1.5 * r] = 0
        grid[mapping[atoms["type"][i]], x, y, z] += density


def gnina_grid(receptor, ligand, *, center=None) -> np.ndarray:
    """Build one float32 (28, 48, 48, 48) density grid in channel, X, Y, Z order.

    Both sources accept paths, raw bytes or arrays from read_gninatypes.
    Coordinates and optional center are in Å. The default center is the
    centroid of mapped ligand atoms. No rotation or translation is applied.
    """
    rec, lig = _mapped_atoms(receptor), _mapped_atoms(ligand)
    if not len(lig):
        raise ValueError("No mapped ligand atoms")
    if center is None:
        center = lig["xyz"].mean(axis=0)
    center = np.asarray(center, dtype=np.float32)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("Expected three finite center coordinates")
    axes = (center[:, None] - _AXIS[-1] / 2) + _AXIS
    grid = np.zeros((28, _SIZE, _SIZE, _SIZE), dtype=np.float32)
    _deposit(grid[:14], rec, _REC, axes)
    _deposit(grid[14:], lig, _LIG, axes)
    return grid
