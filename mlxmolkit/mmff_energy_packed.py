"""
Cross-molecule batching for the MLX/Metal MMFF94 energy.

``mmff_energy_batch`` evaluates C conformers of ONE molecule: its index arrays
address a single topology. Real conformer work is the other shape -- many
molecules, a handful of geometries each -- and at a few dozen geometries the GPU
never amortises its dispatch cost. This module packs many molecules into one
call.

Layout
------
Atoms are CONCATENATED, not padded. Molecule ``m`` with ``N_m`` atoms and
``r_m`` requested geometries occupies ``r_m`` consecutive *slots*, each a
contiguous block of ``N_m`` rows of the packed atom axis::

    slot:      0        1        2      3 ...
    molecule:  0        0        1      2 ...
    atoms:   [0,N0)  [N0,2N0)  [..+N1)  ...

Every term index is shifted by its slot's atom offset, so the packed system is
block-diagonal: a term only ever addresses atoms of its own slot. There are no
padding atoms, hence nothing that could leak into the vdW or electrostatic
sums; the equivalent hazard here is a wrong offset reaching into a neighbour's
block, and ``PackedMMFFParams.validate`` checks exactly that.

The number of geometries per molecule is ragged by construction (``repeats``).
A leading batch axis on ``positions`` is also accepted, for the case where
every molecule in the pack gets the same number of extra geometries.

Per-slot energies are a segment sum of per-term energies. It is NOT done with
a scatter-add: Metal's scatter-add with repeated indices accumulates in a
non-deterministic order, so the same call returns different float32 sums run to
run (~2e-4 kcal/mol here, and it breaks "untouched slots are bit-identical").
Instead each family's terms -- already contiguous per slot -- are gathered into
dense (slots, width) blocks and summed along the row, which is deterministic.
Slots are bucketed by term count so a 13-atom molecule is not padded out to a
51-atom one's width; a short row is filled by gathering a literal 0.0 appended
to the term-energy vector, so the fill contributes exactly zero by construction
and never touches the term math.

The term math itself is ``mmff_energy_mlx.mmff_term_energies`` -- the same code
the single-molecule path reduces -- so the two paths cannot disagree by more
than float32 summation order.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import mlx.core as mx
import numpy as np

from mlxmolkit.mmff_energy_mlx import MMFFParamsMLX, mmff_term_energies
from mlxmolkit.mmff_params import MMFFParams

# family -> (index fields, per-term coefficient fields) of MMFFParams (numpy side).
_FAMILIES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "bond": (("bond_idx1", "bond_idx2"), ("bond_kb", "bond_r0")),
    "angle": (
        ("angle_idx1", "angle_idx2", "angle_idx3"),
        ("angle_ka", "angle_theta0", "angle_is_linear"),
    ),
    "strbend": (
        ("strbend_idx1", "strbend_idx2", "strbend_idx3"),
        (
            "strbend_kba_ijk",
            "strbend_kba_kji",
            "strbend_r0_ij",
            "strbend_r0_kj",
            "strbend_theta0",
        ),
    ),
    "oop": (("oop_idx1", "oop_idx2", "oop_idx3", "oop_idx4"), ("oop_koop",)),
    "torsion": (
        ("torsion_idx1", "torsion_idx2", "torsion_idx3", "torsion_idx4"),
        ("torsion_V1", "torsion_V2", "torsion_V3"),
    ),
    "vdw": (("vdw_idx1", "vdw_idx2"), ("vdw_R_star", "vdw_eps")),
    "ele": (("ele_idx1", "ele_idx2"), ("ele_charge_term", "ele_is_1_4")),
}

_DEG_TO_RAD = np.float32(np.pi / 180.0)

# Slots whose term counts fall within this ratio share one dense block, which
# bounds the gathered fill to < _BUCKET_RATIO x the real term count.
_BUCKET_RATIO = 1.5


@dataclass
class _SegmentSum:
    """Deterministic per-slot sum of one family's contiguous term energies."""

    n_terms: int
    n_slots: int
    uniform_width: int  # > 0: every slot has this many terms -> plain reshape
    gather: list[mx.array]  # per bucket: (n_b, W_b) indices, fill == n_terms
    to_slot_order: mx.array | None  # (n_slots,) undoes the bucket ordering

    @staticmethod
    def build(counts: np.ndarray) -> "_SegmentSum":
        n_slots = counts.shape[0]
        n_terms = int(counts.sum())
        if (counts == counts[0]).all():
            return _SegmentSum(n_terms, n_slots, int(counts[0]), [], None)
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        key = np.ceil(
            np.log(np.maximum(counts, 1)) / np.log(_BUCKET_RATIO) - 1e-9
        ).astype(np.int64)
        gather, order = [], []
        for k in np.unique(key):
            slots = np.nonzero(key == k)[0]
            width = max(int(counts[slots].max()), 1)
            col = np.arange(width)[None, :]
            idx = starts[slots, None] + col
            idx = np.where(col < counts[slots, None], idx, n_terms)
            gather.append(mx.array(idx.astype(np.int32)))
            order.append(slots)
        inverse = np.empty(n_slots, dtype=np.int32)
        inverse[np.concatenate(order)] = np.arange(n_slots, dtype=np.int32)
        return _SegmentSum(n_terms, n_slots, 0, gather, mx.array(inverse))

    def __call__(self, e: mx.array) -> mx.array:
        """(..., n_terms) -> (..., n_slots)."""
        lead = e.shape[:-1]
        if self.uniform_width:
            return mx.sum(e.reshape(*lead, self.n_slots, self.uniform_width), axis=-1)
        padded = mx.concatenate([e, mx.zeros((*lead, 1), dtype=e.dtype)], axis=-1)
        parts = [mx.sum(mx.take(padded, g, axis=-1), axis=-1) for g in self.gather]
        return mx.take(mx.concatenate(parts, axis=-1), self.to_slot_order, axis=-1)


@dataclass
class PackedMMFFParams:
    """Many molecules' MMFF terms laid out block-diagonally on one atom axis.

    Attributes:
        params: the packed system as an ordinary ``MMFFParamsMLX``. Its index
            arrays address the packed atom axis. (Fed to ``mmff_energy_batch``
            it yields the sum over all slots.)
        term_slot: family -> (T_family,) int32 numpy, the slot each term
            belongs to (non-decreasing: a slot's terms are contiguous).
        reducers: family -> the deterministic per-slot sum for that family.
        n_slots: total number of (molecule, geometry) slots, ``sum(repeats)``.
        n_atoms: length of the packed atom axis.
        slot_mol: (n_slots,) index into the input molecule list.
        slot_atom_start: (n_slots,) first packed atom row of each slot.
        slot_n_atoms: (n_slots,) atom count of each slot.
        mol_slot_start: (n_mols + 1,) slots of molecule ``m`` are
            ``mol_slot_start[m]:mol_slot_start[m + 1]``.
    """

    params: MMFFParamsMLX
    term_slot: dict[str, np.ndarray]
    reducers: dict[str, _SegmentSum]
    n_slots: int
    n_atoms: int
    slot_mol: np.ndarray
    slot_atom_start: np.ndarray
    slot_n_atoms: np.ndarray
    mol_slot_start: np.ndarray

    @property
    def n_mols(self) -> int:
        return len(self.mol_slot_start) - 1

    def mol_slots(self, m: int) -> slice:
        """Slots (rows of the energy output) that belong to molecule ``m``."""
        return slice(int(self.mol_slot_start[m]), int(self.mol_slot_start[m + 1]))

    def split(self, energies) -> list[np.ndarray]:
        """Cut a (..., n_slots) energy array into one (..., r_m) array per molecule."""
        e = np.asarray(energies)
        return [e[..., self.mol_slots(m)] for m in range(self.n_mols)]

    def validate(self) -> None:
        """Assert that no term addresses an atom outside its own slot.

        This is the packed layout's version of "padding must contribute zero":
        a term whose atoms straddle two slots would add a plausible-looking
        cross-molecule interaction to both energies.
        """
        atom_slot = np.repeat(np.arange(self.n_slots), self.slot_n_atoms)
        assert atom_slot.shape[0] == self.n_atoms
        for family, (idx_fields, _) in _FAMILIES.items():
            if family not in self.term_slot:
                continue
            slot = self.term_slot[family]
            for name in idx_fields:
                idx = np.asarray(getattr(self.params, name))
                if idx.min() < 0 or idx.max() >= self.n_atoms:
                    raise AssertionError(f"{name}: index outside the packed atom axis")
                if not np.array_equal(atom_slot[idx], slot):
                    raise AssertionError(f"{name}: a term reaches across a slot boundary")


def pack_molecules(
    params_list: Sequence[MMFFParams],
    repeats: Sequence[int] | int | None = None,
) -> PackedMMFFParams:
    """Pack several molecules' MMFF parameters for one cross-molecule energy call.

    Args:
        params_list: one ``MMFFParams`` (numpy, from ``extract_mmff_params``) per
            molecule. Sizes may differ freely.
        repeats: geometries per molecule -- an int for all, or one int per
            molecule (ragged). Defaults to 1. Molecule ``m`` gets ``repeats[m]``
            consecutive slots.

    Returns:
        PackedMMFFParams. Pure numpy concatenation plus one upload; it does not
        touch RDKit.
    """
    n_mols = len(params_list)
    if n_mols == 0:
        raise ValueError("pack_molecules needs at least one molecule")
    if repeats is None:
        repeats = 1
    reps = np.broadcast_to(np.asarray(repeats, dtype=np.int64), (n_mols,))
    if (reps < 1).any():
        raise ValueError("repeats must be >= 1 for every molecule")

    n_atoms_mol = np.array([p.n_atoms for p in params_list], dtype=np.int64)
    slot_mol = np.repeat(np.arange(n_mols), reps)
    slot_n_atoms = n_atoms_mol[slot_mol]
    slot_atom_start = np.concatenate([[0], np.cumsum(slot_n_atoms)[:-1]])
    n_slots = int(reps.sum())
    n_atoms = int(slot_n_atoms.sum())
    if n_atoms >= 2**31:
        raise ValueError("packed atom axis exceeds int32 indexing")
    mol_slot_start = np.concatenate([[0], np.cumsum(reps)])

    fields: dict[str, np.ndarray] = {}
    term_slot: dict[str, np.ndarray] = {}
    reducers: dict[str, _SegmentSum] = {}
    for family, (idx_fields, coef_fields) in _FAMILIES.items():
        n_terms = np.array(
            [getattr(p, idx_fields[0]).shape[0] for p in params_list], dtype=np.int64
        )
        total = int((n_terms * reps).sum())
        if total == 0:
            for name in idx_fields:
                fields[name] = np.empty(0, dtype=np.int32)
            for name in coef_fields:
                fields[name] = np.empty(0, dtype=np.float32)
            continue

        # Slot id and atom offset of every packed term, in slot order.
        slot_counts = n_terms[slot_mol]
        slot_of_term = np.repeat(np.arange(n_slots), slot_counts)
        offset = slot_atom_start[slot_of_term]
        for name in idx_fields:
            base = np.concatenate(
                [np.tile(getattr(p, name), r) for p, r in zip(params_list, reps)]
            )
            fields[name] = (base.astype(np.int64) + offset).astype(np.int32)
        for name in coef_fields:
            fields[name] = np.concatenate(
                [np.tile(getattr(p, name), r) for p, r in zip(params_list, reps)]
            )
        term_slot[family] = slot_of_term.astype(np.int32)
        reducers[family] = _SegmentSum.build(slot_counts)

    f = mx.float32
    ele_scale = np.where(fields["ele_is_1_4"] > 0, 0.75, 1.0).astype(np.float32)
    kw = {}
    for family, (idx_fields, coef_fields) in _FAMILIES.items():
        for name in idx_fields:
            kw[name] = mx.array(fields[name])
        for name in coef_fields:
            if name == "ele_is_1_4":
                continue
            # MMFFParamsMLX stores equilibrium angles in radians; the conversion
            # is done in float32 exactly as params_to_mlx does it.
            if name.endswith("theta0"):
                kw[name + "_rad"] = mx.array(
                    fields[name].astype(np.float32) * _DEG_TO_RAD, dtype=f
                )
            else:
                kw[name] = mx.array(fields[name], dtype=f)
    kw["ele_scale"] = mx.array(ele_scale, dtype=f)
    params = MMFFParamsMLX(n_atoms=n_atoms, **kw)

    return PackedMMFFParams(
        params=params,
        term_slot=term_slot,
        reducers=reducers,
        n_slots=n_slots,
        n_atoms=n_atoms,
        slot_mol=slot_mol,
        slot_atom_start=slot_atom_start,
        slot_n_atoms=slot_n_atoms,
        mol_slot_start=mol_slot_start,
    )


def pack_positions(packed: PackedMMFFParams, positions_list: Sequence) -> mx.array:
    """Concatenate per-molecule geometries onto the packed atom axis.

    Args:
        packed: from ``pack_molecules``.
        positions_list: one array per molecule, shape (repeats[m], N_m, 3), or
            (N_m, 3) when that molecule has a single slot.

    Returns:
        (packed.n_atoms, 3) float32 MLX array.
    """
    if len(positions_list) != packed.n_mols:
        raise ValueError(
            f"expected {packed.n_mols} position arrays, got {len(positions_list)}"
        )
    chunks = []
    for m, pos in enumerate(positions_list):
        sl = packed.mol_slots(m)
        n = int(packed.slot_n_atoms[sl.start])
        arr = np.asarray(pos, dtype=np.float32).reshape(-1, n, 3)
        if arr.shape[0] != sl.stop - sl.start:
            raise ValueError(
                f"molecule {m}: {arr.shape[0]} geometries given, "
                f"{sl.stop - sl.start} slots packed"
            )
        chunks.append(arr.reshape(-1, 3))
    return mx.array(np.concatenate(chunks, axis=0))


def mmff_energy_packed(packed: PackedMMFFParams, positions: mx.array) -> mx.array:
    """MMFF94 energy of every slot in a pack, in one Metal call.

    Args:
        packed: from ``pack_molecules``.
        positions: (A, 3) or (B, A, 3) float32, ``A == packed.n_atoms``
            (see ``pack_positions``).

    Returns:
        (n_slots,) or (B, n_slots) float32 energies, kcal/mol. Molecule ``m``'s
        geometries are ``[..., packed.mol_slots(m)]``.
    """
    if positions.shape[-2] != packed.n_atoms or positions.shape[-1] != 3:
        raise ValueError(
            f"positions must be (..., {packed.n_atoms}, 3), got {positions.shape}"
        )
    lead = positions.shape[:-2]
    energies = mx.zeros((*lead, packed.n_slots), dtype=mx.float32)
    for family, e in mmff_term_energies(packed.params, positions):
        energies = energies + packed.reducers[family](e)
    return energies


def mmff_energy_ragged(
    params_list: Sequence[MMFFParams],
    positions_list: Sequence,
    batch: int | None = None,
    max_energies: int = 8192,
) -> list[np.ndarray]:
    """Energies for many molecules with a different number of geometries each.

    The convenient entry point for scan-like work (molecule ``m`` has ``G_m``
    trial geometries, 12 for one and 150 for its neighbour). Giving every
    geometry its own slot would work but replicates the term arrays ``G_m``
    times, and building those costs several times the energy evaluation. So
    instead the geometries are cut into rows of ``batch``: molecule ``m`` gets
    ``ceil(G_m / batch)`` slots and the rows ride the leading batch axis of
    ``positions``. A molecule's last, partial row is filled by re-evaluating its
    final geometry; those fill evaluations are dropped, never summed.

    Args:
        params_list: one ``MMFFParams`` per molecule.
        positions_list: one (G_m, N_m, 3) array per molecule, G_m >= 1.
        batch: geometries per slot. Default: the smallest G_m (no fill for
            it; at most ``batch - 1`` wasted evaluations for any other).
        max_energies: molecules are processed in consecutive chunks of about
            this many evaluations (~150 kB of peak GPU memory each for
            drug-sized molecules). Per-energy cost is flat from a few thousand
            up, so raising it buys nothing.

    MLX's buffer cache is cleared after every chunk. Each chunk has its own
    shapes, so cached buffers are never reused and otherwise pile up (18 GB
    over eight 32k-energy chunks, measured), which costs 3-4x in throughput
    once the machine is under memory pressure.

    Returns:
        One (G_m,) float32 numpy array per molecule.
    """
    pos = [np.asarray(x, dtype=np.float32).reshape(-1, p.n_atoms, 3)
           for x, p in zip(positions_list, params_list)]
    counts = np.array([x.shape[0] for x in pos], dtype=np.int64)
    if len(pos) != len(params_list) or len(pos) == 0 or (counts < 1).any():
        raise ValueError("need one non-empty (G_m, N_m, 3) array per molecule")
    b = int(counts.min()) if batch is None else int(batch)
    if b < 1:
        raise ValueError("batch must be >= 1")
    reps = -(-counts // b)

    out: list[np.ndarray] = []
    start = 0
    cum = np.cumsum(reps * b)
    while start < len(pos):
        done = cum[start - 1] if start else 0
        stop = max(int(np.searchsorted(cum, done + max_energies, side="right")), start + 1)
        packed = pack_molecules(params_list[start:stop], reps[start:stop])
        chunks = []
        for x, r, g in zip(pos[start:stop], reps[start:stop], counts[start:stop]):
            take = np.minimum(np.arange(r * b), g - 1)  # fill = last geometry
            # (r, b, N, 3) -> (b, r * N, 3): slot k, row j holds geometry k * b + j.
            chunks.append(
                x[take].reshape(r, b, -1, 3).transpose(1, 0, 2, 3).reshape(b, -1, 3))
        e = np.asarray(mmff_energy_packed(packed, mx.array(np.concatenate(chunks, axis=1))))
        out.extend(np.ascontiguousarray(part.T).reshape(-1)[:g]
                   for part, g in zip(packed.split(e), counts[start:stop]))
        start = stop
        del packed, e
        mx.clear_cache()
    return out


def make_packed_energy_fn(packed: PackedMMFFParams) -> Callable[[mx.array], mx.array]:
    """``mx.compile``d ``positions -> energies`` for one pack.

    Worth it only when the same pack is evaluated many times (a torsion scan,
    an optimiser): the trace is specific to this pack's shapes.
    """
    return mx.compile(lambda positions: mmff_energy_packed(packed, positions))


def make_packed_energy_and_grad_fn(
    packed: PackedMMFFParams,
) -> Callable[[mx.array], tuple[mx.array, mx.array]]:
    """Compiled ``positions -> (per-slot energies, d(sum E)/d positions)``.

    Slots share no atoms, so the gradient of the summed energy is each slot's
    own gradient laid out on the packed atom axis.
    """

    def total(positions: mx.array) -> tuple[mx.array, mx.array]:
        e = mmff_energy_packed(packed, positions)
        return mx.sum(e), e

    vg = mx.compile(mx.value_and_grad(total))

    def energy_and_grad(positions: mx.array) -> tuple[mx.array, mx.array]:
        (_, e), g = vg(positions)
        return e, g

    return energy_and_grad
