"""Access newer RDKit embedding presets with an optional MLX result."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import chain
from numbers import Integral
from os import cpu_count

import numpy as np


@dataclass(frozen=True)
class EmbeddedConformers:
    molecule: object
    conformer_ids: tuple[int, ...]
    coordinates: object


def embed_conformers_rdkit(molecules, *, count: int = 1, variant: str = "ETKDGv3",
                            seed: int = 42, prune_rms_threshold: float | None = None,
                            all_in_one: bool | None = None, num_threads: int = 1,
                            output: str = "numpy") -> list[EmbeddedConformers]:
    """Embed cloned RDKit molecules using the chosen RDKit preset.

    This entry point uses RDKit's embedding and pruning on CPU. Selecting
    output='mlx' leaves the computed coordinate arrays available to MLX.
    With one conformer per molecule, num_threads can run independent
    molecules concurrently. Otherwise RDKit parallelizes conformers.
    """
    from rdkit import Chem
    from rdkit.Chem import rdDistGeom

    if variant not in ("ETKDG", "ETKDGv2", "ETKDGv3", "srETKDGv3", "ETKDGv4"):
        raise ValueError(f"unsupported RDKit embedding preset: {variant}")
    factory = getattr(rdDistGeom, variant, None)
    if factory is None:
        raise ValueError(f"installed RDKit does not provide the {variant} preset")
    if isinstance(count, bool) or not isinstance(count, Integral) or count < 0:
        raise ValueError("count must be a non-negative integer")
    if isinstance(num_threads, bool) or not isinstance(num_threads, Integral) or num_threads < 0:
        raise ValueError("num_threads must be a non-negative integer (zero uses all threads)")
    if output not in ("numpy", "mlx"):
        raise ValueError("output must be numpy or mlx")
    if prune_rms_threshold is not None and (not np.isfinite(prune_rms_threshold) or prune_rms_threshold < 0):
        raise ValueError("prune_rms_threshold must be finite and non-negative")

    inputs = enumerate(molecules)
    first = next(inputs, None)
    if first is None:
        return []
    jobs = chain((first,), inputs)
    count, num_threads = int(count), int(num_threads)
    workers = (num_threads or cpu_count() or 1) if count == 1 else 1

    def make_parameters(threads):
        params = factory()
        params.randomSeed = int(seed)
        params.numThreads = threads
        if prune_rms_threshold is not None:
            params.pruneRmsThresh = float(prune_rms_threshold)
        if all_in_one is not None:
            if not hasattr(params, "useLegacyImplementation"):
                raise ValueError("installed RDKit does not support selecting all-in-one refinement")
            params.useLegacyImplementation = not all_in_one
        return params

    if output == "mlx":
        import mlx.core as mx

    def embed(record, params):
        i, input_mol = record
        mol = Chem.Mol(input_mol)
        atoms = mol.GetNumAtoms()
        if not atoms:
            raise ValueError(f"molecule {i} has no atoms")
        ids = tuple(rdDistGeom.EmbedMultipleConfs(mol, count, params)) if count else ()
        if len(ids) == 1:
            coords = mol.GetConformer(ids[0]).GetPositions()[None]
        elif ids:
            coords = np.stack([mol.GetConformer(conf).GetPositions() for conf in ids])
        else:
            coords = np.empty((0, atoms, 3), dtype=np.float64)
        if output == "mlx":
            coords = mx.array(coords, dtype=mx.float32)
        return EmbeddedConformers(mol, ids, coords)

    if workers > 1:
        # Give every call its own RDKit parameters and molecule copy.
        def embed_job(record):
            return embed(record, make_parameters(1))

        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(embed_job, jobs))
    params = make_parameters(num_threads)
    return [embed(record, params) for record in jobs]
