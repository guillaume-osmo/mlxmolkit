"""Pack RDKit's sparse Morgan environments into Metal-friendly dense words."""
from __future__ import annotations

from array import array
from functools import lru_cache
from numbers import Integral
from os import cpu_count

import mlx.core as mx
import numpy as np


@lru_cache(maxsize=1)
def _fold_kernel():
    return mx.fast.metal_kernel(
        name="fold_morgan_environments",
        input_names=["offsets", "environments", "bit_count"],
        output_names=["words"],
        atomic_outputs=True,
        source="""
uint row = threadgroup_position_in_grid.x;
uint lane = thread_position_in_threadgroup.x;
uint count = bit_count[0];
size_t stride = ((size_t)count + 31) / 32;
for (size_t entry = offsets[row] + lane; entry < offsets[row + 1]; entry += 32) {
    uint bit = uint(environments[entry] % count);
    atomic_fetch_or_explicit(&words[(size_t)row * stride + bit / 32], 1u << (bit % 32), memory_order_relaxed);
}
""",
    )


def morgan_fingerprints_mlx(molecules, *, radius: int = 2, nbits: int = 2048,
                            use_chirality: bool = True, num_threads: int | None = None) -> mx.array:
    """Return packed uint32 Morgan bits in RDKit bit order.

    RDKit generates sparse environments on CPU, including its chirality and
    duplicate-environment rules. Small batches use RDKit's compiled packing;
    larger batches fold and pack the identifiers on Metal. Pass num_threads
    to set the RDKit thread count explicitly. Fingerprints store presence
    bits without count simulation.
    """
    from rdkit.Chem import rdFingerprintGenerator

    if isinstance(nbits, bool) or not isinstance(nbits, Integral) or not 0 < nbits <= np.iinfo(np.uint32).max:
        raise ValueError("nbits must be a positive uint32-sized integer")
    if isinstance(radius, bool) or not isinstance(radius, Integral) or radius < 0:
        raise ValueError("radius must be a non-negative integer")
    if num_threads is not None and (
        isinstance(num_threads, bool) or not isinstance(num_threads, Integral) or num_threads < 1
    ):
        raise ValueError("num_threads must be a positive integer")
    mols = list(molecules)
    size = len(mols)
    nbits = int(nbits)
    shape = (size, (nbits + 31) // 32)
    if not size:
        return mx.zeros(shape, dtype=mx.uint32)
    threads = min(cpu_count() or 1, 8, max(1, size // 32)) if num_threads is None else int(num_threads)
    if size <= 64:
        from rdkit import DataStructs

        generator = rdFingerprintGenerator.GetMorganGenerator(
            radius=int(radius), fpSize=nbits, includeChirality=use_chirality, countSimulation=False,
        )
        packed = b"".join(DataStructs.BitVectToBinaryText(fp) for fp in generator.GetFingerprints(
            mols, numThreads=threads,
        ))
        width = (nbits + 7) // 8
        rows = np.frombuffer(packed, dtype=np.uint8).reshape(size, width)
        if width % 4:
            words = np.zeros(shape, dtype=np.uint32)
            words.view(np.uint8)[:, :width] = rows
        else:
            words = rows.view(np.uint32)
        return mx.array(words)

    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=int(radius), includeChirality=use_chirality, countSimulation=False,
    )
    identifiers = array("Q")
    offsets = np.empty(size + 1, dtype=np.uint64)
    offsets[0] = 0
    for row, fp in enumerate(generator.GetSparseCountFingerprints(mols, numThreads=threads), start=1):
        identifiers.extend(fp.GetNonzeroElements())
        offsets[row] = len(identifiers)
    if not identifiers:
        return mx.zeros(shape, dtype=mx.uint32)
    return _fold_kernel()(
        inputs=[mx.array(offsets), mx.array(np.frombuffer(identifiers, dtype=np.uint64)),
                mx.array([nbits], dtype=mx.uint32)],
        grid=(size * 32, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[shape], output_dtypes=[mx.uint32], init_value=0, stream=mx.gpu,
    )[0]
