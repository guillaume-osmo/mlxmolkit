"""Compare openCHEESE-like backends with paired timings and pose diagnostics."""
import argparse
import json
import time
from itertools import islice

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from mlxmolkit import cheese
from mlxmolkit.cheese_align_mlx import align_cheese_batch


def compare(a, b, blocks):
    gap = b.objective - a.objective
    rmsd = np.empty(len(gap))
    for sl, xyz in blocks:
        diff = xyz @ (b.rotation[sl] - a.rotation[sl])
        diff += (b.translation[sl] - a.translation[sl])[:, None, :]
        rmsd[sl] = np.sqrt(np.mean(np.sum(diff ** 2, axis=-1), axis=-1))
    return dict(
        worst_loss=float(gap.min()), best_gain=float(gap.max()),
        worst_row=int(np.argmin(gap)), largest_move_row=int(np.argmax(rmsd)),
        max_abs=float(np.max(np.abs(gap))), mean_delta=float(gap.mean()),
        losses_1e5=int(np.sum(gap < -1e-5)), gains_1e5=int(np.sum(gap > 1e-5)),
        start_changes=int(np.sum(a.start_index != b.start_index)),
        convergence_changes=int(np.sum(a.converged != b.converged)),
        converged=[int(a.converged.sum()), int(b.converged.sum())],
        iter_changes=int(np.sum(a.n_iters != b.n_iters)),
        max_rmsd=float(rmsd.max()), rmsd_over_01=int(np.sum(rmsd > .1)),
        max_shape_delta=float(np.max(np.abs(a.shape - b.shape))),
        max_esp_delta=float(np.max(np.abs(a.electrostatic - b.electrostatic))),
        top100_overlap=len(set(np.argsort(-a.objective)[:100]) & set(np.argsort(-b.objective)[:100])),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sdf")
    parser.add_argument("--sizes", nargs="+", type=int, default=[4000, 8000, 16000, 32000])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--probes", nargs="+", type=int, default=[0]*8)
    parser.add_argument("--references", type=int, default=4000)
    parser.add_argument("--candidate", choices=["fused_metal", "fused_state"], default="fused_metal")
    args = parser.parse_args()
    count = args.references
    if min(args.sizes) < 1 or max(args.sizes) > count * len(args.probes):
        parser.error("provide enough probes and references for the largest batch")
    if min(args.probes) < 0 or max(args.probes) >= count or args.runs < 1:
        parser.error("invalid probe or run count")
    mols = list(islice((m for m in Chem.SDMolSupplier(args.sdf) if m is not None), count))
    if len(mols) != count:
        raise ValueError("Insufficient valid molecules")
    charges = []
    for mol in mols:
        AllChem.ComputeGasteigerCharges(mol)
        charges.append(np.nan_to_num([a.GetDoubleProp("_GasteigerCharge") for a in mol.GetAtoms()]))
    for n in args.sizes:
        blocks, probes, refs = [], [], []
        for i, start in zip(args.probes, range(0, n, count)):
            end = min(n, start + count)
            blocks.append((slice(start, end), mols[i].GetConformer().GetPositions()))
            probes.extend([i] * (end-start))
            refs.extend(range(end-start))

        def batch(ids):
            return cheese.cheese_batch_from_rdkit_mols([mols[i] for i in ids],
                                                       [charges[i] for i in ids])

        p, r = batch(probes), batch(refs)
        for mode in ("shape", "combined"):
            cfg = cheese.CheeseAlignmentConfig(optimize=mode, electrostatic_weight=1.)
            for trial in range(args.runs):
                results, rates = {}, {}
                variants = ["fused", args.candidate]
                for backend in variants[::-1] if trial % 2 else variants:
                    start = time.perf_counter()
                    out = align_cheese_batch(p, r, config=cfg, backend=backend)
                    rates[backend] = round(n / (time.perf_counter()-start))
                    results[backend] = out
                stats = compare(*(results[k] for k in variants), blocks)
                print(json.dumps(dict(n=n, mode=mode, trial=trial, probes=args.probes[:len(blocks)],
                                      **rates, **stats), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
