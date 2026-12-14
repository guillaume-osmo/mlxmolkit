"""Run with PYTHONPATH=. python tools/benchmark_pose_metal.py 4000 lib4000.sdf 4."""
import sys
import time

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from mlxmolkit import cheese
from mlxmolkit.cheese_align_mlx import align_cheese_batch

n = int(sys.argv[1])
mols = [m for m in Chem.SDMolSupplier(sys.argv[2]) if m is not None][:n]
if len(mols) != n:
    raise ValueError("Insufficient valid molecules in SDF")
for m in mols:
    AllChem.ComputeGasteigerCharges(m)
q = [np.nan_to_num([x.GetDoubleProp('_GasteigerCharge') for x in m.GetAtoms()])
     for m in mols]
p = cheese.cheese_batch_from_rdkit_mols([mols[0]] * n, [q[0]] * n)
r = cheese.cheese_batch_from_rdkit_mols(mols, q)
variants = ['fused_compact', 'fused_metal', 'fused']
for mode in ['shape', 'combined']:
    cfg = cheese.CheeseAlignmentConfig(optimize=mode, electrostatic_weight=1.)
    for trial in range(int(sys.argv[3]) + 1):
        offset = trial % len(variants)
        for variant in variants[offset:] + variants[:offset]:
            start = time.perf_counter()
            out = align_cheese_batch(p, r, config=cfg, backend=variant)
            elapsed = time.perf_counter() - start
            if trial == 0 and variant == 'fused_compact':
                ref = out
            changed = [key for key in vars(ref)
                       if not np.array_equal(getattr(ref, key), getattr(out, key))]
            print(mode, trial, variant, round(n/elapsed), out.n_evals,
                  changed, np.max(abs(out.objective-ref.objective)),
                  np.count_nonzero(out.start_index != ref.start_index), flush=True)
