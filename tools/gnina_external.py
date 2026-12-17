"""External five-pose reranking on frozen Runs N' Poses benchmark outputs."""

import argparse
import csv
import hashlib
import io
import json
import math
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from mlxmolkit.gnina_grid import gnina_grid
from tools.gnina_external_split import select_external

METHODS = ("gnina", "vina")
ARCHIVES = {
    "docking_poses_gnina": "107e48b760d1ce75a9b466311989d1cf26074e72d8f3f42238de926e001235cb",
    "docking_poses_vina": "282968164adf5d7d0ed3cbd77a1afed72173cff9e2147f532a144a6598aaddbd",
    "ground_truth": "1b9f778bc3150f246c0f37b48215588c48369e39e6603c2b15975f0ec1b18d51",
    "results_tables": "f27674c1de4d0e388854a7fa6033207ffd3456209e72ccf0ed90c0d2b1bf19e7",
}


def members(root, name, suffix):
    path = root / (name + ".tar.gz")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ARCHIVES[name]:
            raise ValueError(f"Unexpected archive digest for {path}")
    with tarfile.open(path, "r|gz") as archive:
        for item in archive:
            if item.isfile() and item.name.endswith(suffix):
                yield item.name, archive.extractfile(item).read()


def match(method, rows, poses):
    """Only use complete, unambiguously matched rank sets. Vina repeats pose numbers."""
    if sorted(int(r["rank"]) for r in rows) != [1, 2, 3, 4, 5]:
        raise ValueError("incomplete ranks")
    pairs = []
    used = set()
    for row in sorted(rows, key=lambda r: int(r["rank"])):
        rmsd = float(row["rmsd"] or "nan")
        if not math.isfinite(rmsd) or rmsd < 0:
            raise ValueError("missing RMSD")
        score = abs(float(row["score"] or "nan"))
        matches = []
        for filename in poses:
            tag = re.search(r"_score(-?\d+(?:\.\d+)?)\.sdf$", filename)
            correct_rank = method == "vina" or filename.startswith(
                "rank" + row["rank"] + "_"
            )
            if tag and abs(float(tag[1])) == score and correct_rank:
                matches.append(filename)
        if len(matches) != 1 or matches[0] in used:
            raise ValueError("ambiguous score")
        used.add(matches[0])
        pairs.append(
            (rmsd, poses[matches[0]], float(row["centroid_distance"] or "nan"))
        )
    return pairs


def reference_atoms(cif):
    """Assign template bond orders on protein ATOM records before Open Babel typing."""
    import gemmi
    from rdkit import Chem

    from tools.gnina_benchmark_types import sdf_atoms

    st = gemmi.make_structure_from_block(gemmi.cif.read_string(cif).sole_block())
    if len(st) != 1:
        raise ValueError("Expected one receptor model")
    st.remove_alternative_conformations()
    st.shorten_chain_names()
    pdb = (
        "\n".join(
            l for l in st.make_pdb_string().splitlines() if l.startswith("ATOM  ")
        )
        + "\nEND\n"
    )
    mol = Chem.MolFromPDBBlock(pdb, removeHs=True)
    if mol is None:
        raise ValueError("Receptor sanitization failed")
    return sdf_atoms(Chem.MolToMolBlock(mol, forceV3000=True).encode())


def centroid(record):
    """Heavy-atom mean for the benchmark V2000 SDFs (no alignment)."""
    lines = record.splitlines()
    count = int(lines[3][:3])
    xyz = [
        [float(line[i : i + 10]) for i in (0, 10, 20)]
        for line in lines[4 : 4 + count]
        if line[31:34].strip() != b"H"
    ]
    if not xyz or not np.isfinite(xyz).all():
        raise ValueError("Invalid SDF geometry")
    return np.mean(xyz, axis=0)


def prepare(root, selected):
    receptors = {}
    ligands = {}
    for name, data in members(root, "ground_truth", ("/receptor.cif", ".sdf")):
        key = name.split("/")[1]
        if key in selected:
            store = receptors if name.endswith(".cif") else ligands
            if key in store:
                raise ValueError("Repeated structure")
            store[key] = data
    tables = {}
    for name, data in members(root, "results_tables", "_runsNposes_0_results.csv"):
        method = Path(name).name.split("_")[0]
        if method in METHODS:
            table = defaultdict(list)
            for row in csv.DictReader(io.StringIO(data.decode())):
                if row["protein"] in selected:
                    table[row["protein"]].append(row)
            tables[method] = table
    for method in METHODS:
        poses = defaultdict(dict)
        for name, data in members(root, "docking_poses_" + method, ".sdf"):
            key, filename = name.split("/")[-2:]
            if key in selected:
                if filename in poses[key]:
                    raise ValueError("Repeated pose file")
                poses[key][filename] = data
        rejected = Counter()
        for key in sorted(selected):
            if key not in receptors or key not in ligands:
                rejected["no receptor"] += 1
                continue
            try:
                matched = match(method, tables[method][key], poses[key])
                # Check joins against the published heavy-atom distances.
                # No reference coordinates are used for inference.
                native = centroid(ligands[key])
                for _, payload, dist in matched:
                    if (
                        not math.isfinite(dist)
                        or abs(np.linalg.norm(centroid(payload) - native) - dist)
                        > 0.001
                    ):
                        raise ValueError("centroid mismatch")
            except ValueError as e:
                rejected[str(e)] += 1
                continue
            yield method, key, receptors[key], matched
        print(method, "excluded", dict(rejected), flush=True)


def _typed(cif):
    try:
        return reference_atoms(cif)
    except ValueError as exc:
        return str(exc)


def _affinity(fast, candidate, *, measure_affinity_drift=False):
    """Preserve exact equality for pose-only heads. Save pairs for shared CNNs."""
    if not measure_affinity_drift:
        np.testing.assert_array_equal(fast, candidate)
        return None
    return {"fast": fast.tolist(), "candidate": candidate.tolist()}


def _affinity_drift(records):
    """Agreement with fast over all poses, independent of pose selection."""
    if not all("affinity" in row for row in records):
        raise ValueError("Missing affinity predictions")
    values = np.asarray(
        [[r["affinity"][k] for r in records] for k in ("fast", "candidate")],
        dtype=float,
    )
    if values.shape != (2, len(records), 5) or not np.isfinite(values).all():
        raise ValueError("Expected five finite affinities per system and scorer")
    fast, candidate = values.reshape(2, -1)
    diff = candidate - fast
    return {
        "mae": float(np.abs(diff).mean()),
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "max_abs": float(np.abs(diff).max()),
        "pearson_r": float(np.corrcoef(fast, candidate)[0, 1])
        if np.ptp(fast) and np.ptp(candidate)
        else None,
    }


def run(root, pilot, selected, workers=4, *, measure_affinity_drift=False):
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    import mlx.core as mx

    from mlxmolkit.gnina import CrossDock2018
    from tools.gnina_benchmark_types import sdf_atoms

    weights = {
        name: pilot / (name + ".npz") for name in ["fast", "candidate", "crossdock"]
    }
    print(
        "frozen",
        {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in weights.items()},
        flush=True,
    )
    models = {k: CrossDock2018(p) for k, p in weights.items()}
    results = []
    jobs = list(prepare(root, selected))
    # Only typed protein arrays cross process boundaries. Avoid repeatedly
    # preparing a receptor when the two sources share the same complex.
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        proteins = {}
        for _, key, rec, _ in jobs:
            if key not in proteins:
                proteins[key] = pool.submit(_typed, rec)
        for method, key, _, matched in jobs:
            protein = proteins[key].result()
            if isinstance(protein, str):
                print("receptor error", method, key, protein, flush=True)
                continue
            try:
                grids = np.stack(
                    [gnina_grid(protein, sdf_atoms(data)) for _, data, _ in matched]
                )
            except ValueError as exc:
                print("typing error", method, key, exc, flush=True)
                continue
            if (
                not np.isfinite(grids).all()
                or not grids[:, :14].any(axis=(1, 2, 3, 4)).all()
            ):
                print("grid error", method, key, flush=True)
                continue
            x = mx.array(grids)
            predictions = {k: m(x) for k, m in models.items()}
            mx.eval(list(predictions.values()))
            affinity = _affinity(
                np.asarray(predictions["fast"].affinity),
                np.asarray(predictions["candidate"].affinity),
                measure_affinity_drift=measure_affinity_drift,
            )
            scores = {
                k: np.asarray(v.cnn_score).tolist() for k, v in predictions.items()
            }
            scores["blend"] = np.mean(
                [scores["fast"], scores["crossdock"]], axis=0
            ).tolist()
            results.append(
                {
                    "method": method,
                    "system": key,
                    "cluster": selected[key]["cluster"],
                    "strict": selected[key]["strict"],
                    "rmsd": [d for d, _, _ in matched],
                    "scores": scores,
                }
            )
            if affinity is not None:
                results[-1]["affinity"] = affinity
            if len(results) % 25 == 0:
                print(len(results), method, key, flush=True)
    (root / "scores.json").write_text(json.dumps(results, allow_nan=False) + "\n")
    return results


def summarize(records):
    """Report system-weighted estimates and paired intervals resampling RnP clusters."""
    from sklearn.metrics import roc_auc_score

    if not records:
        raise ValueError("No complete systems")
    n = len(records)
    systems = sorted(row["system"] for row in records)
    if len(set(systems)) != n:
        raise ValueError("Duplicate systems within a pose source")
    rmsd = np.asarray([row["rmsd"] for row in records], dtype=float)
    if rmsd.shape != (n, 5) or not np.isfinite(rmsd).all() or (rmsd < 0).any():
        raise ValueError("Expected five finite nonnegative RMSDs per system")
    correct = rmsd <= 2.0
    available = correct.any(axis=1)
    clusters, idx = np.unique([row["cluster"] for row in records], return_inverse=True)
    groups = len(clusters)
    # Resample the same clusters for every scorer, keeping systems together.
    draws = np.random.default_rng(28).integers(groups, size=(10000, groups))
    size = np.bincount(idx)[draws].sum(axis=1)

    def estimate(values):
        means = np.bincount(idx, weights=values)[draws].sum(axis=1) / size
        return {
            "mean": float(np.mean(values)),
            "ci95": np.quantile(means, [0.025, 0.975]).tolist(),
        }

    top = {}
    picks = {}
    losses = {}
    metrics = {}
    for name in ("fast", "candidate", "crossdock", "blend"):
        probs = np.array([row["scores"][name] for row in records])
        if (
            probs.shape != (n, 5)
            or not np.isfinite(probs).all()
            or np.any((probs < 0) | (probs > 1))
        ):
            raise ValueError("Invalid probabilities")
        picks[name] = probs.argmax(axis=1)
        top[name] = correct[np.arange(n), picks[name]].astype(float)
        losses[name] = -np.log(
            np.maximum(1e-12, np.where(correct, probs, 1 - probs))
        ).mean(axis=1)
        metrics[name] = {
            "top1": float(top[name].mean()),
            "hits": int(top[name].sum()),
            "logloss": float(losses[name].mean()),
            "brier": float(np.mean((probs - correct) ** 2)),
            "mean_probability": float(probs.mean()),
            "pose_auc": float(roc_auc_score(correct.ravel(), probs.ravel()))
            if correct.any() and not correct.all()
            else None,
        }
    delta = top["candidate"] - top["fast"]
    result = {
        "systems": n,
        "systems_sha256": hashlib.sha256("\n".join(systems).encode()).hexdigest(),
        "clusters": groups,
        "poses": n * 5,
        "positive_poses": int(correct.sum()),
        "rank1_as_published": float(correct[:, 0].mean()),
        "oracle_top5": float(available.mean()),
        "mixed": int((available & ~correct.all(axis=1)).sum()),
        "metrics": metrics,
        "changed_pick": int(np.count_nonzero(picks["candidate"] != picks["fast"])),
        "wins": int((delta > 0).sum()),
        "losses": int((delta < 0).sum()),
        "delta_top1": estimate(delta),
        "delta_logloss": estimate(losses["candidate"] - losses["fast"]),
    }
    if any("affinity" in row for row in records):
        result["affinity_drift"] = _affinity_drift(records)
    return result


def report(results):
    return {
        method: {
            scope: summarize(
                [
                    r
                    for r in results
                    if r["method"] == method and (scope == "broad" or r["strict"])
                ]
            )
            for scope in ("strict", "broad")
        }
        for method in METHODS
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    selection = select_external(args.root, args.pilot)
    results = run(args.root, args.pilot, selection, args.workers)
    text = json.dumps(report(results), indent=2, allow_nan=False)
    (args.root / "report.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
