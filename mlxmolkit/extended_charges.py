"""GPU eEEM, ePEOP and ePEOP-BCC charges using the published parameters."""
from __future__ import annotations

import json
from functools import lru_cache
from numbers import Integral
from pathlib import Path

import mlx.core as mx
import numpy as np

from . import _eeem_precision
from ._extended_charge_params import eeem, epeop

_PIVOTED_SOLVE = """
uint lane = thread_position_in_threadgroup.x;
uint system = threadgroup_position_in_grid.x;
uint n = matrix_shape[1];
uint width = n + 1;
size_t base = (size_t)system * n * width;
size_t matrix_base = (size_t)system * n * n;
size_t solution_base = (size_t)system * n;

for (size_t i = lane; i < (size_t)n * width; i += 64) {
    uint row = i / width;
    uint col = i % width;
    work[base + i] = col == n ? rhs[solution_base + row] : matrix[matrix_base + (size_t)row * n + col];
}
threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

threadgroup uint pivot;
threadgroup bool singular;
for (uint k = 0; k < n; ++k) {
    if (lane == 0) {
        pivot = k;
        float largest = 0.0f;
        for (uint row = k; row < n; ++row) {
            float magnitude = fabs(work[base + (size_t)row * width + k]);
            if (magnitude > largest) {
                largest = magnitude;
                pivot = row;
            }
        }
        singular = largest == 0.0f || !isfinite(largest);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (singular) {
        for (uint row = lane; row < n; row += 64) {
            solution[solution_base + row] = NAN;
        }
        return;
    }
    for (uint col = k + lane; col < width; col += 64) {
        size_t row_a = base + (size_t)k * width + col;
        size_t row_b = base + (size_t)pivot * width + col;
        float value = work[row_a];
        work[row_a] = work[row_b];
        work[row_b] = value;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    float diagonal = work[base + (size_t)k * width + k];
    uint remaining = n - k;
    for (size_t index = lane; index < (size_t)(remaining - 1) * remaining; index += 64) {
        uint row = k + 1 + index / remaining;
        uint col = k + 1 + index % remaining;
        size_t row_base = base + (size_t)row * width;
        float factor = work[row_base + k] / diagonal;
        work[row_base + col] = fma(-factor, work[base + (size_t)k * width + col], work[row_base + col]);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
}

if (lane == 0) {
    for (int row = int(n) - 1; row >= 0; --row) {
        size_t row_base = base + (size_t)row * width;
        float value = work[row_base + n];
        for (uint col = uint(row) + 1; col < n; ++col) {
            value = fma(-work[row_base + col], solution[solution_base + col], value);
        }
        solution[solution_base + row] = value / work[row_base + row];
    }
}
"""


@lru_cache(maxsize=1)
def _eeem_solver():
    return mx.fast.metal_kernel(
        name="eeem_pivoted_solve",
        input_names=["matrix", "rhs"],
        output_names=["work", "solution"],
        source=_PIVOTED_SOLVE,
        ensure_row_contiguous=True,
    )


def _solve_eeem(matrix: mx.array, rhs: mx.array) -> mx.array:
    systems, width, _ = matrix.shape
    _, solution = _eeem_solver()(
        inputs=[matrix, rhs],
        grid=(systems * 64, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(systems, width, width + 1), (systems, width)],
        output_dtypes=[mx.float32, mx.float32],
        stream=mx.gpu,
    )
    return solution


@lru_cache(maxsize=1)
def _eeem_tables():
    from rdkit.Chem import GetPeriodicTable

    params = eeem.load_params()
    indices = {atom_type: i for i, atom_type in enumerate(params["A"])}
    periodic_table = GetPeriodicTable()
    radii = [periodic_table.GetRcovalent(z) for z, _ in indices]
    atomic = [[params["A"][key], params["B"][key]] for key in indices]
    offsets = np.zeros((len(indices), len(indices), 4), dtype=np.float64)
    for col, table in enumerate(("a1", "b1", "a2", "b2")):
        for (left, right), value in params[table].items():
            offsets[indices[left], indices[right], col] = value
    return (
        indices, np.asarray(radii), _eeem_precision.pack_pairs(atomic),
        _eeem_precision.pack_pairs(offsets), _eeem_precision.pack_pairs([params["kappa"]]),
    )


def _eeem_system(coords64, ids, total_charges):
    _, table_radii, atomic, offsets, kappa = _eeem_tables()
    radii = table_radii[ids]
    coords = mx.array(coords64, dtype=mx.float32)
    ids = mx.array(ids)
    size = coords.shape[1]
    separation = coords[:, :, None] - coords[:, None, :]
    distance = mx.sqrt(mx.sum(separation * separation, axis=-1))
    diag = mx.eye(size, dtype=mx.bool_)
    gpu_radii = mx.array(radii, dtype=mx.float32)
    cutoff = 1.25 * (gpu_radii[:, :, None] + gpu_radii[:, None, :])
    bonded = (distance < cutoff) & (distance > 0)
    # Reclassify pairs near the discontinuous cutoff using the original
    # float64 inputs. All continuous matrix assembly and solving stays on GPU.
    near_cutoff = ~diag & (mx.abs(distance - cutoff) < 2e-5)
    if mx.any(near_cutoff).item():
        m, i, j = np.nonzero(np.asarray(near_cutoff))
        exact = np.linalg.norm(coords64[m, i] - coords64[m, j], axis=1)
        bonded[mx.array(m), mx.array(i), mx.array(j)] = mx.array(
            (exact < 1.25 * (radii[m, i] + radii[m, j])) & (exact > 0)
        )
    path = bonded.astype(mx.float32)
    second = (path @ path > 0) & ~bonded & ~diag
    return _eeem_precision.assemble(coords64, ids, atomic, offsets, kappa, bonded, second, total_charges)


def _bounded_positive(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def eeem_charges_batch_mlx(mols, *, conf_ids=None, batch_size: int = 32) -> list[mx.array]:
    """Bulk eEEM for explicit-hydrogen RDKit conformers, with a Metal pivoted solve.

    Conformer IDs default to each molecule's first conformer. Results are
    float32 MLX arrays in input and atom order.
    """
    from rdkit.Chem import GetFormalCharge

    _bounded_positive(batch_size, "batch_size")
    molecules = list(mols)
    conf_ids = [-1] * len(molecules) if conf_ids is None else list(conf_ids)
    if len(conf_ids) != len(molecules):
        raise ValueError("conf_ids must contain one ID per molecule")
    if not molecules:
        return []
    indices, _, _, _, _ = _eeem_tables()
    grouped = {}
    for i, (mol, conf_id) in enumerate(zip(molecules, conf_ids)):
        keys = eeem.atom_types(mol, known=indices)
        if not keys:
            raise ValueError(f"eEEM requires at least one atom in molecule {i}")
        missing = sorted(set(keys).difference(indices))
        if missing:
            raise KeyError(f"no eEEM parameters for atom types {missing} in molecule {i}")
        xyz = mol.GetConformer(conf_id).GetPositions()
        if not np.isfinite(xyz).all():
            raise ValueError(f"eEEM requires finite conformer coordinates in molecule {i}")
        grouped.setdefault(len(keys), []).append((
            i, [indices[key] for key in keys], xyz - xyz[0], GetFormalCharge(mol),
        ))
    results = {}
    with mx.stream(mx.gpu):
        for size, group in grouped.items():
            for start in range(0, len(group), batch_size):
                rows, ids, coords, charges = zip(*group[start:start + batch_size])
                matrix, matrix_lo, rhs, rhs_lo = _eeem_system(np.stack(coords), np.asarray(ids), charges)
                solution = _solve_eeem(matrix, rhs)
                correction = _eeem_precision.residual(matrix, matrix_lo, rhs, rhs_lo, solution)
                solution = solution + _solve_eeem(matrix, correction)
                residual = mx.max(mx.abs(
                    _eeem_precision.residual(matrix, matrix_lo, rhs, rhs_lo, solution),
                ), axis=1)
                scale = (mx.max(mx.sum(mx.abs(matrix), axis=2), axis=1)
                         * mx.max(mx.abs(solution), axis=1) + mx.max(mx.abs(rhs), axis=1))
                stable = mx.all(mx.isfinite(solution), axis=1) & (residual <= 5e-6 * mx.maximum(scale, 1.0))
                if not mx.all(stable).item():
                    failed = np.asarray(rows)[~np.asarray(stable)].tolist()
                    raise ValueError(f"eEEM charge system is singular or numerically unstable for molecules {failed}")
                results.update(zip(rows, solution[:, :size]))
    return [results[i] for i in range(len(molecules))]


def eeem_charges_mlx(mol, conf_id: int = -1) -> mx.array:
    """eEEM partial charges for one explicit-hydrogen RDKit conformer."""
    return eeem_charges_batch_mlx([mol], conf_ids=[conf_id])[0]


@lru_cache(maxsize=1)
def _bcc_parameters():
    file = Path(__file__).with_name("_extended_charge_params") / "data" / "epeop_bcc_params.json"
    return json.loads(file.read_text(encoding="utf-8"))["params"]


def epeop_charges_batch_mlx(mols, n_iter: int = 12, *, bcc: bool = False) -> list[mx.array]:
    """Graph-only ePEOP or ePEOP-BCC charges with GPU Jacobi updates.

    Implicit-hydrogen charge is tracked during iteration. The result contains
    explicit atoms only. Add hydrogens first to get all atomic charges.
    """
    if isinstance(n_iter, bool) or not isinstance(n_iter, Integral) or n_iter < 0:
        raise ValueError("n_iter must be a non-negative integer")
    if bcc:
        from ._extended_charge_params.epeop_bcc import bcc_type_mol

        params = _bcc_parameters()
        hydrogen_params = params["H"]
    else:
        params = epeop.EXTENDED_PARAMS
        hydrogen_params = params[("H", "*")]
    coefficients, ion, implicit_h, initial = [], [], [], []
    edge_from, edge_to, starts = [], [], [0]
    for mol in mols:
        atoms = list(mol.GetAtoms())
        count = len(atoms)
        start = starts[-1]
        if bcc:
            abc = [params.get(key, params["X"]) for key in bcc_type_mol(mol)]
        else:
            abc = [epeop.get_abc(atom, params, True)[0] for atom in atoms]
        coefficients.extend(abc)
        initial_charge = np.zeros(count)
        epeop.split_charge_conjugated(mol, initial_charge)
        initial.extend(initial_charge.tolist())
        for atom, atom_parameters in zip(atoms, abc):
            h_count = atom.GetTotalNumHs()
            strength = epeop.IONXH if atom.GetAtomicNum() == 1 else sum(atom_parameters)
            if strength == 0 and (h_count or atom.GetDegree()):
                raise KeyError(f"no ePEOP parameters for bonded atom {atom.GetIdx()} ({atom.GetSymbol()})")
            ion.append(strength)
            implicit_h.append(h_count)
        for bond in mol.GetBonds():
            a, b = start + bond.GetBeginAtomIdx(), start + bond.GetEndAtomIdx()
            edge_from.extend((a, b))
            edge_to.extend((b, a))
        starts.append(start + count)

    with mx.stream(mx.gpu):
        if not initial:
            return [mx.zeros((0,), dtype=mx.float32) for _ in starts[1:]]
        a, b, c = mx.array(coefficients, dtype=mx.float32).T
        q = mx.array(initial, dtype=mx.float32)
        ion = mx.array(ion, dtype=mx.float32)
        n_h = mx.array(implicit_h, dtype=mx.float32)
        neighbors_i = mx.array(edge_from, dtype=mx.int32)
        neighbors_j = mx.array(edge_to, dtype=mx.int32)
        h_q = mx.zeros_like(q)
        h_a, h_b, h_c = hydrogen_params
        for iteration in range(n_iter):
            damping = epeop.DAMP * epeop.DAMP_SCALE ** iteration
            chi = a + q * (b + c * q)
            bond_diff = chi[neighbors_j] - chi[neighbors_i]
            bond_denominator = mx.where(bond_diff >= 0, ion[neighbors_i], ion[neighbors_j])
            bond_transfer = mx.zeros_like(q).at[neighbors_i].add(bond_diff / bond_denominator)
            per_h = h_q / mx.maximum(n_h, 1)
            h_diff = h_a + per_h * (h_b + h_c * per_h) - chi
            h_denominator = mx.where(h_diff >= 0, ion, epeop.IONXH)
            h_transfer = n_h * h_diff / mx.where(n_h > 0, h_denominator, 1)
            q = q + damping * (bond_transfer + h_transfer)
            h_q = h_q - damping * h_transfer
        mx.eval(q)
        return [q[left:right] for left, right in zip(starts, starts[1:])]


def epeop_charges_mlx(mol, n_iter: int = 12, *, bcc: bool = False) -> mx.array:
    """GPU ePEOP or ePEOP-BCC partial charges for one RDKit molecule."""
    return epeop_charges_batch_mlx([mol], n_iter=n_iter, bcc=bcc)[0]
