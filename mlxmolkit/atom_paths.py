"""Atom-Atom-Path similarity from Gobbi et al. (2015), using RDKit graphs."""
from __future__ import annotations

from functools import lru_cache

import mlx.core as mx
import numpy as np

from ._packed import _positive_int


def _rooted_paths(mol, max_length):
    from rdkit.Chem import BondType

    types = np.fromiter(
        (2 * atom.GetAtomicNum() + atom.GetIsAromatic() for atom in mol.GetAtoms()),
        dtype=np.uint16, count=mol.GetNumAtoms(),
    )
    bond_type = {BondType.SINGLE: 1, BondType.DOUBLE: 2, BondType.TRIPLE: 3, BondType.AROMATIC: 4}
    graph = [[] for _ in types]
    for bond in mol.GetBonds():
        kind = bond_type.get(bond.GetBondType())
        if kind is None:
            raise ValueError(f"AAP does not support {bond.GetBondType()} bonds")
        left, right = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        # RDKit stores the atomic number as a byte. Reserve one extra
        # bit for its aromaticity flag and three for the bond type.
        graph[left].append((right, (kind << 9) | int(types[right])))
        graph[right].append((left, (kind << 9) | int(types[left])))

    descriptors = []
    for root in range(len(types)):
        paths = []
        stack = [(root, 1 << root, 0, 0)]
        while stack:
            atom, visited, code, depth = stack.pop()
            if code:
                paths.append(code)
            if depth < max_length:
                for neighbor, step in graph[atom]:
                    neighbor_bit = 1 << neighbor
                    if not visited & neighbor_bit:
                        # Python integers grow with path length, preserving
                        # every bond and atom type in the path code.
                        stack.append((neighbor, visited | neighbor_bit, (code << 12) | step, depth + 1))
        descriptors.append(paths)
    return types, descriptors


def _encode_paths(paths, vocabulary):
    codes = [sorted(vocabulary.setdefault(path, len(vocabulary)) for path in row) for row in paths]
    offsets = np.r_[0, np.cumsum([len(row) for row in codes])].astype(np.int32)
    flat = np.array([key for row in codes for key in row], dtype=np.int32)
    return offsets, flat if len(flat) else np.zeros(1, dtype=np.int32)


@lru_cache(maxsize=1)
def _common_path_kernel():
    return mx.fast.metal_kernel(
        name="rooted_path_multiset_intersection",
        input_names=["left_offsets", "right_offsets", "left", "right", "left_types", "right_types"],
        output_names=["common"],
        source="""
int i = thread_position_in_grid.y;
int j = thread_position_in_grid.x;
if (i + 1 >= left_offsets_shape[0] || j + 1 >= right_offsets_shape[0]) { return; }
size_t output = (size_t)i * right_types_shape[0] + j;
if (left_types[i] != right_types[j]) {
    common[output] = 0;
    return;
}
int a = left_offsets[i], b = right_offsets[j];
int end_a = left_offsets[i + 1], end_b = right_offsets[j + 1];
int count = 0;
while (a < end_a && b < end_b) {
    int x = left[a], y = right[b];
    count += (x == y);
    a += (x <= y);
    b += (y <= x);
}
common[output] = count;
""",
    )


def aap_similarity(left, right, *, max_path_length: int = 7) -> float:
    """Score a molecule pair using the published AAP greedy atom assignment.

    RDKit defines atom and bond types. Metal counts shared rooted paths
    without 16-bit hash collisions. Greedy assignment and ratios use
    float64 on the host. Atom-order ties follow the published method.
    """
    _positive_int(max_path_length, "max_path_length")
    left_types, left_paths = _rooted_paths(left, max_path_length)
    right_types, right_paths = _rooted_paths(right, max_path_length)
    n, m = len(left_types), len(right_types)
    if not n or not m:
        raise ValueError("AAP requires two nonempty molecules")
    vocabulary = {}
    left_offsets, left_codes = _encode_paths(left_paths, vocabulary)
    right_offsets, right_codes = _encode_paths(right_paths, vocabulary)
    common = np.asarray(_common_path_kernel()(
        inputs=[mx.array(left_offsets), mx.array(right_offsets), mx.array(left_codes), mx.array(right_codes),
                mx.array(left_types), mx.array(right_types)],
        grid=(m, n, 1), threadgroup=(16, 16, 1),
        output_shapes=[(n, m)], output_dtypes=[mx.int32], stream=mx.gpu,
    )[0])
    match = left_types[:, None] == right_types[None, :]
    largest = np.maximum(np.diff(left_offsets)[:, None], np.diff(right_offsets)[None, :])
    scores = np.where(match, (common + 1) / (2.0 * largest - common + 1), 0.0)
    total = 0.0
    for _ in range(min(n, m)):
        i, j = divmod(int(scores.argmax()), m)
        score = float(scores[i, j])
        if score <= 0.0:
            break
        total += score
        scores[i, :] = -np.inf
        scores[:, j] = -np.inf
    return total / (2.0 * max(n, m) - total)
