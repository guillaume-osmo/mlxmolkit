"""Check exact backend parity on SDFs with an active property (1 or 0)."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from mlxmolkit import cheese
from mlxmolkit.cheese_align_mlx import align_cheese_batch


def inputs(path, used_pairs):
    pools = {1: [], 0: []}
    limits = {1: 8, 0: 4000}
    seen = set()
    for mol in Chem.SDMolSupplier(str(path)):
        if mol is None:
            continue
        label = int(mol.GetProp("active"))
        if len(pools[label]) == limits[label]:
            continue
        key = Chem.MolToSmiles(mol, isomericSmiles=True)
        if key in seen or not np.isfinite(mol.GetConformer().GetPositions()).all():
            continue
        AllChem.ComputeGasteigerCharges(mol)
        q = np.array([atom.GetDoubleProp("_GasteigerCharge") for atom in mol.GetAtoms()])
        if not np.isfinite(q).all():
            continue
        seen.add(key)
        pools[label].append((key, mol, q))
        if len(seen) == 4008:
            break
    if len(seen) != 4008:
        raise ValueError(f"{path} needs 8 distinct probes and 4000 disjoint references")
    pairs = {tuple(sorted((a[0], b[0]))) for a in pools[1] for b in pools[0]}
    if len(pairs) != 32000 or pairs & used_pairs:
        raise ValueError(f"Repeated pair in {path} or earlier SDF")
    used_pairs.update(pairs)
    order = '\n'.join(row[0] for label in (1, 0) for row in pools[label])
    print(json.dumps(dict(target=path.stem, unique=len(pairs),
                          order_sha256=hashlib.sha256(order.encode()).hexdigest())), flush=True)

    def batch(rows):
        return cheese.cheese_batch_from_rdkit_mols([x[1] for x in rows], [x[2] for x in rows])

    return batch([a for a in pools[1] for _ in pools[0]]), batch(pools[0]*8)


def run(path, used_pairs, reverse):
    p, r = inputs(path, used_pairs)
    passed = True
    for mode in ("shape", "combined"):
        config = cheese.CheeseAlignmentConfig(optimize=mode, electrostatic_weight=1.0)
        results, rates = {}, {}
        backends = ["fused", "fused_state"]
        for name in backends[::-1] if reverse else backends:
            start = time.perf_counter()
            results[name] = align_cheese_batch(p, r, config=config, backend=name)
            rates[name] = round(32000 / (time.perf_counter()-start))
        a, b = (results[k] for k in backends)
        changed = {}
        for field, value in vars(a).items():
            x, y = np.asarray(value), np.asarray(getattr(b, field))
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError(f"Nonfinite {field} in {path}")
            if x.dtype != y.dtype or x.shape != y.shape or not np.array_equal(x, y):
                changed[field] = int(np.count_nonzero(x != y))
        passed &= not changed
        print(json.dumps(dict(target=path.stem, mode=mode, **rates, changed=changed,
                              fields=len(vars(a)), max_abs=float(abs(a.objective-b.objective).max()),
                              converged=[int(x.converged.sum()) for x in (a, b)],
                              evaluations=[a.n_evals, b.n_evals])), flush=True)
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sdfs", nargs="+", type=Path)
    args = parser.parse_args()
    used = set()
    checks = [run(path, used, i % 2) for i, path in enumerate(args.sdfs)]
    raise SystemExit(0 if all(checks) else 1)
