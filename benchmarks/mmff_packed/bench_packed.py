"""ms per MMFF energy: packed cross-molecule Metal path vs RDKit.

The single-molecule Metal path only beats RDKit's reused force field at
batch >= ~512 geometries of ONE molecule. Conformer work is many molecules x a
few geometries, so this measures the packed path at those shapes, and -- because
a fast kernel is no use if setup eats it -- the per-molecule setup costs too.

    python benchmarks/mmff_packed/bench_packed.py

Molecules: 48 distinct drug-like SMILES (20-77 atoms with H), cycled to fill
larger packs. Cycling repeats topologies but not work: every slot is evaluated.
"""
from __future__ import annotations

import time

import numpy as np
import mlx.core as mx
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdForceFieldHelpers

from mlxmolkit.mmff_energy_mlx import mmff_energy_batch, params_to_mlx
from mlxmolkit.mmff_energy_packed import (
    make_packed_energy_fn, mmff_energy_packed, mmff_energy_ragged, pack_molecules,
    pack_positions,
)
from mlxmolkit.mmff_params import (
    HAVE_CPP_EXTRACT, extract_mmff_params, extract_mmff_params_many,
)

RDLogger.DisableLog("rdApp.*")

DRUGS = [
    "CC(=O)OC1=CC=CC=C1C(=O)O", "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O",
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "CC(=O)NC1=CC=C(O)C=C1",
    "CN1CCN(CC1)c1ccc(Nc2nccc(n2)Nc2ccccc2)cc1",
    "OC(=O)CC1=CC=CC=C1NC1=C(Cl)C=CC=C1Cl", "CC12CCC3C(CCC4=CC(=O)CCC34C)C1CCC2O",
    "CN1CCC[C@H]1c1cccnc1", "CC(C)NCC(O)COc1cccc2ccccc12",
    "COc1ccc2[nH]cc(CCNC(C)=O)c2c1", "CN(C)CCCN1c2ccccc2CCc2ccccc21",
    "Clc1ccc2c(c1)C(=NCc1nncn1-2)c1ccccc1", "CC(C)(C)NCC(O)c1ccc(O)c(CO)c1",
    "O=C(O)c1ccccc1Nc1cccc(C(F)(F)F)c1", "CCN(CC)CCNC(=O)c1ccc(N)cc1",
    "CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21", "COc1cc2c(cc1OC)C(Cc1ccc(OC)c(OC)c1)=NCC2",
    "CC(CN1c2ccccc2Sc2ccccc21)N(C)C", "NC(=O)N1c2ccccc2C=Cc2ccccc21",
    "CCOC(=O)C1=C(C)NC(C)=C(C(=O)OC)C1c1cccc([N+](=O)[O-])c1",
    "CN1CCN(C2=Nc3cc(Cl)ccc3Nc3ccccc32)CC1", "CC(C)n1c(/C=C/C(O)CC(O)CC(=O)O)c(-c2ccc(F)cc2)c2ccccc21",
    "CCCc1nn(C)c2c1nc([nH]c2=O)-c1cc(ccc1OCC)S(=O)(=O)N1CCN(C)CC1",
    "Cc1ccc(cc1)-c1cc(nn1-c1ccc(cc1)S(N)(=O)=O)C(F)(F)F",
    "CN(C)CCOC(c1ccccc1)c1ccccc1", "OC(=O)c1cn(C2CC2)c2cc(N3CCNCC3)c(F)cc2c1=O",
    "CC1(C)S[C@@H]2[C@H](NC(=O)Cc3ccccc3)C(=O)N2[C@H]1C(=O)O",
    "CNCCC(Oc1ccc(cc1)C(F)(F)F)c1ccccc1", "CN1C2CCC1CC(C2)OC(=O)C(CO)c1ccccc1",
    "COc1ccc(CCN(C)CCCC(C#N)(C(C)C)c2ccc(OC)c(OC)c2)cc1OC",
    "Cc1nnc2CN=C(c3ccccc3Cl)c3cc(Cl)ccc3-n12", "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)NO",
    "NS(=O)(=O)c1cc2c(cc1Cl)NCNS2(=O)=O", "CCC(=O)N(c1ccccc1)C1CCN(CCc2ccccc2)CC1",
    "O=C1CC[C@@]2(O)[C@H]3Cc4ccc(O)c5O[C@@H]1[C@]2(CCN3CC=C)c45",
    "CN1CCC(=C2c3ccccc3CCc3cccnc32)CC1", "Fc1ccc(cc1)C(=O)CCCN1CCC(O)(CC1)c1ccc(Cl)cc1",
    "COC(=O)C1=C(C)NC(C)=C(C(=O)OC)C1c1ccccc1[N+](=O)[O-]",
    "CC(C)(C)c1ccc(cc1)C(O)CCCN1CCC(CC1)C(O)(c1ccccc1)c1ccccc1",
    "Cc1cn(C2CC(N=[N+]=[N-])C(CO)O2)c(=O)[nH]c1=O", "NCC1(CC(=O)O)CCCCC1",
    "CCCCc1oc2ccccc2c1C(=O)c1cc(I)c(OCCN(CC)CC)c(I)c1",
    "CC(=O)Nc1nnc(s1)S(N)(=O)=O", "c1ccc2c(c1)[nH]c1ccccc12", "OCCN(CCO)CCO",
    "CSCC[C@H](N)C(=O)O", "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O", "CCCCO",
]
N_CONF = 4


def timeit(fn, repeat=7, warm=2):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(repeat):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts))


def build_library():
    lib = []
    for smi in DRUGS:
        mol = Chem.AddHs(Chem.MolFromSmiles(smi))
        cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=N_CONF, randomSeed=7))
        if len(cids) != N_CONF or not rdForceFieldHelpers.MMFFHasAllMoleculeParams(mol):
            continue
        pos = np.stack([mol.GetConformer(c).GetPositions() for c in cids]).astype(np.float32)
        lib.append((mol, pos))
    return lib


def main() -> None:
    lib = build_library()
    n_atoms = np.array([m.GetNumAtoms() for m, _ in lib])
    from rdkit import rdBase
    print(f"rdkit {rdBase.rdkitVersion}, mlx {mx.__version__}")
    print(f"library: {len(lib)} molecules, atoms min/median/max "
          f"{n_atoms.min()}/{int(np.median(n_atoms))}/{n_atoms.max()}, {N_CONF} conformers each\n")

    # ---- per-molecule setup costs -------------------------------------------------
    mols = [m for m, _ in lib]
    params = [extract_mmff_params(m) for m in mols]
    t_py = timeit(lambda: [extract_mmff_params(m, backend="python") for m in mols], 5, 1) / len(lib)
    t_extract = t_py
    t_cpp1 = t_cppN = None
    if HAVE_CPP_EXTRACT:
        t_cpp1 = timeit(lambda: [extract_mmff_params(m) for m in mols], 5, 1) / len(lib)
        # Distinct molecule objects, as in a real run over a library.
        many = [Chem.Mol(mols[i % len(mols)]) for i in range(2000)]
        t_cppN = timeit(lambda: extract_mmff_params_many(many), 5, 1) / len(many)
        t_extract = t_cppN
    t = time.perf_counter()
    for p in params:
        params_to_mlx(p)
    t_to_mlx = (time.perf_counter() - t) / len(lib)

    t = time.perf_counter()
    ffs = []
    for m, _ in lib:
        props = rdForceFieldHelpers.MMFFGetMoleculeProperties(m)
        ffs.append(rdForceFieldHelpers.MMFFGetMoleculeForceField(m, props, confId=0))
    t_rd_setup = (time.perf_counter() - t) / len(lib)

    # ---- RDKit baseline: force field reused, new coordinates per call --------------
    flat = [[x.astype(np.float64).ravel().tolist() for x in pos] for _, pos in lib]

    def rd_all():
        for ff, xs in zip(ffs, flat):
            for x in xs:
                ff.CalcEnergy(x)

    t_rd = timeit(rd_all) / (len(lib) * N_CONF)

    print("per-MOLECULE setup (ms)")
    print(f"  rdkit: MMFF properties + force field           {t_rd_setup*1e3:8.3f}")
    print(f"  mlx:   extract_mmff_params, Python             {t_py*1e3:8.3f}")
    if HAVE_CPP_EXTRACT:
        print(f"  mlx:   extract_mmff_params, C++ one at a time  {t_cpp1*1e3:8.3f}")
        print(f"  mlx:   extract_mmff_params_many, C++ threads   {t_cppN*1e3:8.3f}"
              "   <- used in the end-to-end table")
    else:
        print("  (C++ extractor not built here; end-to-end table uses Python extraction)")
    print(f"  mlx:   params_to_mlx (single-molecule path)    {t_to_mlx*1e3:8.3f}")
    print()
    print("ms per ENERGY evaluation")
    print(f"  rdkit, force field reused (this library)       {t_rd*1e3:8.4f}")

    # ---- single-molecule Metal path at the workload's real shape -------------------
    pm = [params_to_mlx(p) for p in params]
    xm = [mx.array(pos) for _, pos in lib]

    def single_all():
        mx.eval([mmff_energy_batch(p, x) for p, x in zip(pm, xm)])

    def single_seq():
        for p, x in zip(pm, xm):
            mx.eval(mmff_energy_batch(p, x))

    print(f"  mlx single-molecule, {N_CONF} conf/call, one eval each  "
          f"{timeit(single_seq, 3, 1)/(len(lib)*N_CONF)*1e3:8.4f}")
    print(f"  mlx single-molecule, {N_CONF} conf/call, one lazy graph "
          f"{timeit(single_all, 3, 1)/(len(lib)*N_CONF)*1e3:8.4f}")
    print()

    # ---- packed path ---------------------------------------------------------------
    hdr = (f"{'molecules':>9s} {'trials':>6s} {'layout':>7s} {'energies':>9s} "
           f"{'pack ms/mol':>11s} {'upload ms/E':>11s} {'eager ms/E':>10s} "
           f"{'compiled ms/E':>13s} {'compile s':>9s} {'vs rdkit':>8s}")
    print("packed path. E = one energy; 'vs rdkit' is eager kernel time only.")
    print("layout 'axis': pack holds molecules x conformers, trial geometries ride the")
    print("leading batch axis of positions. 'repeat': every trial is its own slot.")
    print(hdr)
    rows = []
    configs = [(8, 1, "axis"), (64, 1, "axis"), (512, 1, "axis"), (4096, 1, "axis"),
               (8, 12, "axis"), (64, 12, "axis"), (512, 12, "axis"),
               (64, 36, "axis"), (64, 150, "axis"),
               (64, 12, "repeat"), (64, 150, "repeat")]
    for n_mols, trials, layout in configs:
        sel = [i % len(lib) for i in range(n_mols)]
        plist = [params[i] for i in sel]
        rng = np.random.default_rng(0)
        if layout == "axis":
            reps = N_CONF
            base = [lib[i][1] for i in sel]
            make_pack = lambda: pack_molecules(plist, reps)
            packed = make_pack()
            flat0 = np.asarray(pack_positions(packed, base))
            xs = flat0[None] + rng.normal(0, 0.01, (trials, *flat0.shape)).astype(np.float32)
            upload = lambda: mx.array(xs)
            n_e = packed.n_slots * trials
            mean_trials = trials
        else:
            # 'ragged': each molecule draws its own trial count in [12, 150].
            per_mol = (rng.integers(12, 151, n_mols) if layout == "ragged"
                       else np.full(n_mols, trials))
            reps = (N_CONF * per_mol).tolist()
            poslist = []
            for i, t in zip(sel, per_mol):
                b = np.repeat(lib[i][1], t, axis=0)
                poslist.append(b + rng.normal(0, 0.01, b.shape).astype(np.float32))
            make_pack = lambda: pack_molecules(plist, reps)
            packed = make_pack()
            upload = lambda: pack_positions(packed, poslist)
            n_e = packed.n_slots
            mean_trials = float(per_mol.mean())

        t_pack = timeit(lambda: mx.eval(make_pack().params.vdw_idx1), 3, 1)
        t_up = timeit(lambda: mx.eval(upload()), 3, 1)
        x = upload()
        mx.eval(x)
        t_eager = timeit(lambda: mx.eval(mmff_energy_packed(packed, x)))
        fn = make_packed_energy_fn(packed)
        t0 = time.perf_counter()
        mx.eval(fn(x))
        t_compile = time.perf_counter() - t0
        t_comp = timeit(lambda: mx.eval(fn(x)))
        tl = "12-150" if layout == "ragged" else str(trials)
        print(f"{n_mols:9d} {tl:>6s} {layout:>7s} {n_e:9d} "
              f"{t_pack/n_mols*1e3:11.4f} {t_up/n_e*1e3:11.5f} {t_eager/n_e*1e3:10.5f} "
              f"{t_comp/n_e*1e3:13.5f} {t_compile:9.2f} {t_rd/(t_eager/n_e):7.1f}x")
        rows.append((n_mols, tl, layout, N_CONF * mean_trials,
                     t_pack / n_mols, t_up / n_e, t_eager / n_e))
        del packed, x, fn
        mx.clear_cache()

    # ---- ragged helper: whole call (pack + upload + evaluate + split) ---------------
    print("\nmmff_energy_ragged, whole call, trial counts drawn from [12, 150] x "
          f"{N_CONF} conformers (so 48-600 geometries per molecule)")
    print(f"{'molecules':>9s} {'batch':>6s} {'energies':>9s} {'evaluated':>9s} "
          f"{'ms/E all-in':>11s} {'vs rdkit':>8s}")
    ragged_rows = []
    for n_mols, batch in [(64, None), (64, 12), (512, 12)]:
        rng = np.random.default_rng(0)
        sel = [i % len(lib) for i in range(n_mols)]
        per_mol = rng.integers(12, 151, n_mols) * N_CONF
        plist = [params[i] for i in sel]
        poslist = []
        for i, g in zip(sel, per_mol):
            b = np.repeat(lib[i][1], g // N_CONF, axis=0)
            poslist.append(b + rng.normal(0, 0.01, b.shape).astype(np.float32))
        t = timeit(lambda: mmff_energy_ragged(plist, poslist, batch=batch), 3, 1)
        bb = int(per_mol.min()) if batch is None else batch
        n_e = int(per_mol.sum())
        n_eval = int((-(-per_mol // bb) * bb).sum())
        print(f"{n_mols:9d} {bb:6d} {n_e:9d} {n_eval:9d} {t/n_e*1e3:11.5f} "
              f"{t_rd/(t/n_e):7.1f}x")
        ragged_rows.append((n_mols, bb, per_mol.mean(), t / n_mols))
        mx.clear_cache()

    # ---- end to end, per molecule, including every setup cost ----------------------
    print("\nend to end, ms per MOLECULE (setup + pack + upload + evaluate once), "
          f"{N_CONF} conformers x T trial geometries")
    print(f"{'molecules':>9s} {'T':>6s} {'layout':>7s} {'rdkit':>9s} {'mlx packed':>11s} "
          f"{'of which extract':>17s} {'speedup':>8s}")
    for n_mols, tl, layout, n_geom, pk, up, ev in rows:
        rd = t_rd_setup + n_geom * t_rd
        ml = t_extract + pk + n_geom * (up + ev)
        print(f"{n_mols:9d} {tl:>6s} {layout:>7s} {rd*1e3:9.3f} {ml*1e3:11.3f} "
              f"{t_extract/ml*100:16.0f}% {rd/ml:7.2f}x")
    for n_mols, bb, n_geom, t_call in ragged_rows:
        rd = t_rd_setup + n_geom * t_rd
        ml = t_extract + t_call
        print(f"{n_mols:9d} {'12-150':>6s} {'ragged':>7s} {rd*1e3:9.3f} {ml*1e3:11.3f} "
              f"{t_extract/ml*100:16.0f}% {rd/ml:7.2f}x   (mmff_energy_ragged, batch {bb})")


if __name__ == "__main__":
    main()
