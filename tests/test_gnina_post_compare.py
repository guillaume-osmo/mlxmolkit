"""Synthetic chronological panels. No structures, training or external data."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

from tools import gnina_post_compare as bench


def test_frozen_temporal_panel():
    path = Path(__file__).resolve().parents[1] / "docs" / "gnina-post-panel.json"
    rows = json.loads(path.read_text())
    records, groups = bench.metadata(rows)
    assert len(records) == len({r["ccd"] for r in rows}) == 126
    assert all("2025-06-30" < r["date"] <= "2026-12-16" for r in rows)
    proteins = Counter(r["uniprot"] for r in rows)
    assert len(proteins) == 80 and max(proteins.values()) == 2
    assert len({f for r in rows for f in r["pfam"]}) == 54
    assert groups == {r["pdb"]: r["dependence_group"] for r in rows}
    assert len(set(groups.values())) == 45
    assert max(Counter(groups.values()).values()) == 33
    subsets = bench.compare(rows, [], [])["matched"]
    assert {k: v["manifest"] for k, v in subsets.items()} == {
        "all": 126,
        "unseen_uniprot": 90,
        "strict": 83,
        "unseen_pfam_scaffold": 42,
        "unseen_selection": 71,
        "unseen_development": 26,
        "unseen_development_family": 6,
        "without_largest_group": 93,
        "msa_eligible": 106,
        "msa_exact_core": 73,
        "msa_exact_construct": 23,
    }


@pytest.mark.parametrize("mode", ["single", "msa"])
def test_replay_published_outcomes(mode):
    """Regenerate paired statistics without checkpoints or structure files."""
    docs = Path(__file__).resolve().parents[1] / "docs"
    panel_rows = json.loads((docs / "gnina-post-panel.json").read_text())
    manifest = [r for r in panel_rows if mode == "single" or r["msa_eligible"]]
    records, clusters = bench.metadata(manifest)
    complete = {g: {} for g in bench.ALL_GENERATORS}
    with (docs / "gnina-post-outcomes.csv").open() as f:
        for row in csv.DictReader(f):
            if row["inputs"] != mode:
                continue
            p, g = row["pdb"], row["generator"]
            assert p in records and p not in complete[g]
            n = int(row["positive_poses"])
            methods = ("native", "first", "iptm", *bench.MODELS, "oracle5")
            hits = {k: int(row[k]) for k in methods}
            whole = {k: int(row["whole_" + k]) for k in ("native", "ensemble")}
            assert 0 <= n <= 5 and hits["oracle5"] == (n > 0)
            assert set(hits.values()) | set(whole.values()) <= {0, 1}
            assert (n > 0 or not any(hits.values())) and (n < 5 or all(hits.values()))
            complete[g][p] = (hits, whole, n)
    for g, data in complete.items():
        assert set(records) - set(data) == ({"9SZO"} if g == "sf2" else set())
    # Build the same independent subsets from the complete manifest.
    cohorts = bench.subsets_for(records, clusters)
    replay = {
        k: bench.panel(v, complete, records, clusters) for k, v in cohorts.items()
    }
    keys = set()
    with (docs / "gnina-post-results.csv").open() as f:
        for row in csv.DictReader(f):
            if row["inputs"] != mode:
                continue
            subset, g, method = row["scope"], row["generator"], row["ranking"]
            assert (subset, g, method) not in keys
            keys.add((subset, g, method))
            s = replay[subset]
            x = s["generators"][g][method]
            assert [s[k] for k in ("systems", "proteins", "clusters")] == [
                int(row[k]) for k in ("systems", "proteins", "groups")
            ]
            assert x["hits"] == int(row["hits"])
            assert x["top1"] == pytest.approx(float(row["fraction"]), abs=1e-6)
            assert x["macro_top1"] == pytest.approx(
                float(row["protein_mean"]), abs=1e-6
            )
            if method != "native":
                change = x["vs_native"]
                assert (change["wins"], change["losses"]) == (
                    int(row["wins"]),
                    int(row["losses"]),
                )
                assert change["ci95"] == pytest.approx(
                    [float(row["ci_low"]), float(row["ci_high"])], abs=1e-6
                )
                assert change["signflip_p"] == pytest.approx(float(row["p"]), abs=1e-6)
    assert len(keys) == len(cohorts) * len(complete) * 8


@pytest.fixture
def panel():
    # 1–2 share a protein, 2–3 share B and 3–4 share C. Entries 5 and 6
    # have no Pfam assignment, so each forms its own independent cluster.
    proteins = ["U1", "U1", "U2", "U3", "U4", "U5"]
    families = [["A"], ["B"], ["B", "C"], ["C"], [], []]
    correct = {
        "ob0": [{2}, {2}, {1}, set(), {2}, {1, 2}],
        "sf2": [{1}, {1}, {1, 2}, set(), {1}, set()],
    }
    manifest, labels, scores = [], [], []
    for i, protein in enumerate(proteins):
        pdb = f"{i + 1}ABC"
        manifest.append(
            {
                "pdb": pdb,
                "uniprot": protein,
                "pfam": families[i],
                "uniprot_match": i < 2,
                "scaffold_match": i == 2,
            }
        )
        for generator in bench.GENERATORS:
            for pose in bench.POSES:
                key = {"system": pdb, "generator": generator, "pose": pose}
                # Ties for native must choose pose 1 regardless of JSONL order.
                labels.append(
                    {
                        **key,
                        "native": 0.5,
                        "iptm": 0.9 if pose == 2 else 0.1,
                        "rmsd": 2.0 if pose in correct[generator][i] else 2.001,
                        "global_rmsd": 1.0 if pose == 1 else 3.0,
                    }
                )
                scores.append(
                    {
                        **key,
                        "scores": {
                            "fast": 0.1,
                            "previous": 0.2,
                            "joint": 0.3,
                            "ensemble": 0.9 if pose == 2 else 0.1,
                        },
                    }
                )
    return manifest, labels, scores


def test_matched_endpoints_and_transitive_clusters(panel):
    manifest, labels, scores = panel
    result = bench.compare(manifest, labels[::-1], scores)
    assert result == bench.compare(manifest[::-1], labels, scores[::-1])
    assert not result["coverage"]["partial"]
    assert "available" not in result
    matched = result["matched"]
    assert matched["unseen_uniprot"]["systems"] == 4
    assert matched["strict"]["systems"] == 3
    all_rows = matched["all"]
    assert (all_rows["systems"], all_rows["proteins"], all_rows["clusters"]) == (
        6,
        5,
        3,
    )
    a = all_rows["generators"]["ob0"]
    assert a["no_positive"] == 1
    assert a["oracle5"]["hits"] == 5
    assert a["native"]["hits"] == 2
    assert a["ensemble"]["top1"] == pytest.approx(4 / 6)
    assert a["ensemble"]["macro_top1"] == pytest.approx(3 / 5)
    for name in ("fast", "previous", "joint", "first"):
        assert a[name]["hits"] == a["native"]["hits"]
    assert a["iptm"] == a["ensemble"]
    change = a["ensemble"]["vs_native"]
    assert (change["wins"], change["losses"], change["ties"]) == (3, 1, 2)
    assert change["delta_top1"] == pytest.approx(2 / 6)
    assert change["delta_macro_top1"] == pytest.approx(1 / 5)
    # The three component totals are +1/4, +1/1 and 0/1. Sampling
    # three copies of either singleton captures the 2.5% or 97.5% tail.
    assert change["ci95"] == [0, 1]
    assert change["macro_ci95"] == [0, 1]
    assert change["signflip_p"] == 0.5
    assert all_rows["global_rmsd"]["ob0"]["ensemble"]["vs_native"]["losses"] == 6
    assert all_rows["sf2_minus_ob0"]["native"]["delta_top1"] == pytest.approx(2 / 6)
    assert all_rows["sf2_minus_ob0"]["oracle5"]["delta_top1"] == pytest.approx(-1 / 6)


def test_unmatched_pose_and_no_positive_systems(panel):
    manifest, labels, scores = panel
    scores = [
        r
        for r in scores
        if (r["system"], r["generator"], r["pose"]) != ("3ABC", "sf2", 2)
    ]
    result = bench.compare(manifest, labels, scores)
    coverage = result["coverage"]
    assert coverage["partial"] and coverage["matched"] == 5
    assert coverage["sf2"]["incomplete"] == {"3ABC": {"labels": [], "scores": [2]}}
    assert coverage["ob0"]["systems"] == 6
    assert coverage["ob0"]["yield_per_manifest"]["native"] == pytest.approx(2 / 6)
    assert coverage["sf2"]["yield_per_manifest"]["native"] == pytest.approx(3 / 6)
    assert result["available"]["ob0"]["systems"] == 6
    matched = result["matched"]["all"]
    # The missing bridge must not split clusters 1–2 and 4.
    assert matched["clusters"] == 3
    assert matched["manifest"] == 6
    assert matched["generators"]["sf2"]["no_positive"] == 2
    assert matched["generators"]["sf2"]["positive_histogram"] == [2, 3, 0, 0, 0, 0]
    mixed = matched["generators"]["sf2"]["mixed"]
    assert mixed["systems"] == 3 and mixed["clusters"] == 2
    assert mixed["hits"]["native"] == 3 and mixed["hits"]["ensemble"] == 0
    assert matched["generators"]["ob0"]["native"]["top1"] == pytest.approx(1 / 5)


def test_zero_coverage_and_one_cluster(panel):
    manifest, labels, scores = panel
    result = bench.compare(manifest, [], scores, generator="sf2")
    assert result["coverage"]["matched"] == 0
    assert result["coverage"]["sf2"]["incomplete"]["1ABC"]["labels"] == list(
        bench.POSES
    )
    assert result["matched"]["all"]["generators"] == {}
    part = bench.compare(manifest, labels[:40], scores, generator="ob0")
    assert part["matched"]["all"]["clusters"] == 1
    change = part["matched"]["all"]["generators"]["ob0"]["ensemble"]["vs_native"]
    assert change["ci95"] is None and change["macro_ci95"] is None


def test_optional_three_arm_and_novelty(panel):
    manifest, labels, scores = panel
    for i, row in enumerate(manifest):
        row.update(pfam_match=i == 3, cluster30=["X"] if i > 3 else [])
    for rows in (labels, scores):
        rows.extend([dict(r, generator="p2") for r in rows if r["generator"] == "ob0"])
    report = bench.compare(manifest, labels, scores, include_preview2=True)
    extra = report["exploratory"]
    # The synthetic preview arm duplicates OB0. Ties between generators
    # select the SF2 winner, while the oracle can use every pose.
    assert extra["systems"] == 6
    assert extra["pool15"]["oracle"]["hits"] == 5
    assert extra["pool15"]["fast"]["hits"] == 4
    assert extra["pool15"]["ensemble"]["hits"] == 1
    assert extra["sf2_and_gnina_vs_sf2_top2"]["hits"] == 4
    assert extra["sf2_and_ob0_vs_sf2_top2"]["hits"] == 5
    assert extra["one_per_generator_vs_sf2_top3"]["control_hits"] == 4

    for row in labels:
        row["rmsd"] = 1.0 if (row["generator"], row["pose"]) == ("p2", 5) else 3.0
    # Every balanced pool includes each pose with probability 5/15.
    tested = bench.compare(manifest, labels, scores, include_preview2=True)
    balanced = tested["exploratory"]["balanced_five"]
    assert balanced["oracle"]["mean_fraction"] == pytest.approx(1 / 3)
    assert balanced["fast"]["mean_fraction"] == 0
    assert report["coverage"]["matched"] == 6
    assert report["matched"]["all"]["clusters"] == 2
    unseen = report["matched"]["unseen_pfam_scaffold"]
    assert (unseen["systems"], unseen["proteins"], unseen["clusters"]) == (2, 2, 1)
    assert unseen["ob0_minus_p2"]["native"]["delta_top1"] == 0
    assert unseen["sf2_minus_p2"] == unseen["sf2_minus_ob0"]
    scores.pop()
    assert bench.compare(manifest, labels, scores)["coverage"]["matched"] == 6
    assert (
        bench.compare(manifest, labels, scores, include_preview2=True)["coverage"][
            "matched"
        ]
        == 5
    )


def test_duplicate_ligand_groups_and_bad_clusters(panel):
    manifest = panel[0]
    manifest[0]["canonical"] = manifest[-1]["canonical"] = "shared"
    assert bench.compare(*panel)["matched"]["all"]["clusters"] == 2
    manifest[0]["cluster30"] = "not_a_list"
    with pytest.raises(ValueError, match="cluster30"):
        bench.compare(*panel)


def test_secondary_splits_are_frozen_before_coverage(panel):
    for i, row in enumerate(panel[0]):
        row.update(
            selection_match=i < 3,
            development_match=i < 4,
            development_family_match=i < 5,
        )
    matched = bench.compare(*panel)["matched"]
    assert matched["without_largest_group"]["pdb"] == ["5ABC", "6ABC"]
    assert matched["unseen_selection"]["systems"] == 3
    assert matched["unseen_development"]["systems"] == 2
    assert matched["unseen_development_family"]["systems"] == 1
    panel[0][2].pop("development_match")
    with pytest.raises(ValueError, match="development_match"):
        bench.compare(*panel)


@pytest.mark.parametrize("duplicate", ["system", "score", "label"])
def test_ambiguous_join_rejected(panel, duplicate):
    manifest, labels, scores = panel
    source = {"system": manifest, "score": scores, "label": labels}[duplicate]
    source.append(source[0])
    with pytest.raises(ValueError, match="duplicate"):
        bench.compare(*panel)


def test_invalid_values(panel):
    manifest, labels, scores = panel
    labels[0]["rmsd"] = -1
    with pytest.raises(ValueError, match="rmsd"):
        bench.compare(*panel)
    labels[0]["rmsd"] = 1
    scores[0]["scores"]["joint"] = float("nan")
    with pytest.raises(ValueError, match="joint"):
        bench.compare(*panel)
    manifest[0].pop("scaffold_match")
    with pytest.raises(ValueError, match="scaffold_match"):
        bench.compare(*panel)


def test_single_generator_cli(panel, tmp_path, monkeypatch):
    manifest, labels, scores = panel
    paths = [
        tmp_path / name
        for name in ("manifest.json", "labels.jsonl", "scores.jsonl", "summary.json")
    ]
    paths[0].write_text(json.dumps(manifest))
    for path, rows in zip(paths[1:3], (labels, scores), strict=True):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(
        sys, "argv", ["compare", *map(str, paths), "--generator", "sf2"]
    )
    bench.main()
    result = json.loads(paths[-1].read_text())
    assert result["requested"] == ["sf2"]
    assert "sf2_minus_ob0" not in result["matched"]["all"]
    assert set(result["matched"]["all"]["generators"]) == {"sf2"}
