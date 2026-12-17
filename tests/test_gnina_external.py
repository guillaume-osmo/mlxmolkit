"""Joining, missingness and paired evaluation checks for external poses."""

import numpy as np
import pytest

from tools.gnina_external import centroid, match, summarize


def inputs():
    return [
        {"rank": str(i), "score": str(i), "rmsd": "1.0", "centroid_distance": "0.0"}
        for i in range(1, 6)
    ]


def test_match_gnina():
    rows = inputs()
    rows[1]["score"] = "1"
    files = {f"rank{r['rank']}_score{r['score']}.00.sdf": int(r["rank"]) for r in rows}
    assert [p[1] for p in match("gnina", rows[::-1], files)] == [1, 2, 3, 4, 5]
    rows[0]["rmsd"] = ""
    with pytest.raises(ValueError, match="missing RMSD"):
        match("gnina", rows, files)
    with pytest.raises(ValueError, match="incomplete"):
        match("gnina", rows[:3], files)


def test_match_vina():
    files = {f"case_pose1_score-{i}.00.sdf": i for i in range(1, 6)}
    assert [p[1] for p in match("vina", inputs(), files)] == [1, 2, 3, 4, 5]
    files["case_pose2_score-2.00.sdf"] = 6
    with pytest.raises(ValueError, match="ambiguous"):
        match("vina", inputs(), files)


def test_heavy_atom_center():
    record = b"pose\n\n\n  2  0  0  0  0  0  0  0  0  0999 V2000\n    1.0000    2.0000    3.0000 C  \n    4.0000    5.0000    6.0000 H  \n"
    np.testing.assert_array_equal(centroid(record), [1, 2, 3])


def test_paired_metrics_keep_unrecoverable_systems():
    pytest.importorskip("sklearn")
    first = [0.9, 0.5, 0.4, 0.3, 0.2]
    second = [0.8, 0.9, 0.3, 0.2, 0.1]
    rows = [
        {
            "system": f"s{i}",
            "cluster": "a",
            "rmsd": r,
            "scores": {
                "fast": first,
                "candidate": second,
                "crossdock": first,
                "blend": first,
            },
        }
        for i, r in enumerate(([3, 2, 4, 5, 6], [4, 5, 6, 7, 8], [1, 1, 1, 1, 1]))
    ]
    out = summarize(rows)
    assert out["systems"] == 3 and out["mixed"] == 1
    assert out["wins"] == 1 and out["losses"] == 0
    assert out["changed_pick"] == 3 and out["positive_poses"] == 6
    assert out["metrics"]["fast"]["mean_probability"] == pytest.approx(np.mean(first))
    labels = np.array([row["rmsd"] for row in rows]) <= 2
    assert out["metrics"]["fast"]["brier"] == pytest.approx(
        np.mean((first - labels) ** 2)
    )
    assert out["metrics"]["candidate"]["top1"] == 2 / 3
    assert out["delta_top1"]["ci95"] == pytest.approx([1 / 3, 1 / 3])
    with pytest.raises(ValueError, match="Duplicate"):
        summarize(rows * 2)
    rows[0]["rmsd"][0] = np.nan
    with pytest.raises(ValueError, match="RMSDs"):
        summarize(rows)


def test_scaffolds():
    from tools.gnina_novelty import scaffold

    pytest.importorskip("rdkit")
    assert scaffold("Cc1ccccc1") == scaffold("CCc1ccccc1.Cl") == "c1ccccc1"
    assert not scaffold("CC(C)O")


def test_cluster_coverage():
    from tools.gnina_novelty import _clusters

    a = {
        "rcsb_polymer_entity_group_membership": [
            {"aggregation_method": "sequence_identity", "group_id": "100_30"},
            {"aggregation_method": "sequence_identity", "group_id": "200_50"},
        ]
    }
    b = {"rcsb_polymer_entity_group_membership": None}
    assert _clusters([a, b], require_all=False) == {"100_30"}
    with pytest.raises(ValueError, match="cluster"):
        _clusters([a, b])
