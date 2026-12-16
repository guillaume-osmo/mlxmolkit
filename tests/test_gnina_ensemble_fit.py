"""Check split isolation, validation weighting and reuse of held-out labels."""

import numpy as np
import pytest

pytest.importorskip("torch")
from tools import fit_gnina_ensemble as fit
from tools.gnina_ensemble_scores import gather, validation_rows


def test_validation_excludes_training_and_calibration():
    data = {
        "role": np.array(["train", "valid", "calibration", "valid"]),
        "group": np.array([5, 1, 3, 1]),
    }
    ids = validation_rows(data, "decoy")
    assert ids.tolist() == [1, 3]
    data["group"][2] = 1
    with pytest.raises(ValueError, match="Overlapping"):
        validation_rows(data, "decoy")


def test_gather_preserves_atom_boundaries():
    data = {
        "lig_offsets": np.array([0, 2, 3, 6]),
        "ligs": np.arange(6),
        "rec_offsets": np.array([0, 3, 5]),
        "recs": np.arange(5),
        "rec_id": np.array([1, 1, 0]),
        "center": np.zeros((3, 3)),
        "label": np.array([1, 1, 0]),
    }
    result = gather(data, np.array([2, 0]))
    assert result["ligs"].tolist() == [3, 4, 5, 0, 1]
    assert result["lig_offsets"].tolist() == [0, 3, 5]
    assert result["rec_id"].tolist() == [0, 1]
    assert result["label"].tolist() == [0, 1]


def test_selection_uses_frozen_lists_and_breaks_ties_by_loss():
    # The members make opposite mistakes. At equal weight both margins are 1.
    cross = {
        "index": fit.mix.conv.GroupIndex(
            {
                "group": np.array([1, 1]),
                "pocket": np.array([0, 0]),
                "label": np.array([1, 0]),
            }
        )
    }
    decoy = {"groups": [np.arange(6)], "label": np.array([1, 0, 0, 0, 0, 0])}
    x = np.array([[1, 3, -1], [0, 0, 0]], dtype=float)
    d = np.array(
        [
            [1, -1, 3],
            [0, 0, 0],
            [0, -100, -100],
            [0, -100, -100],
            [0, -100, -100],
            [-1, 10, 10],
        ],
        dtype=float,
    )
    # The last pose ranks first for either model and never enters a reference list.
    report = fit.select(cross, decoy, x, d)
    assert len(report["trials"]) == 11 and report["selected"]["weight"] == 0.5
    assert report["selected"]["top1"] == 1
    assert report["best_including_singles"] == report["selected"]
    assert report["trials"][0]["top1"] == report["trials"][-1]["top1"] == 0.5


def calibration_inputs():
    y = np.array([1, 0, 0, 0, 0])
    source = {"group": np.ones(5), "role": np.repeat("calibration", 5), "label": y}
    a = {
        "indices": np.tile(np.arange(5), 2),
        "labels": np.tile(y, 2),
        "logits": np.linspace(-1, 1, 10),
    }
    b = {**a, "logits": np.linspace(4, -2, 10)}
    return source, a, b


def test_calibrate_raw_logit_blend_only_once():
    data, a, b = calibration_inputs()
    result = fit.calibration(data, a, b, 0.8)
    z = 0.2 * a["logits"] + 0.8 * b["logits"]
    expected = fit.prob.fit_platt(z, a["labels"])
    assert (result["scale"], result["intercept"]) == pytest.approx(expected)
    assert result["scale"] > 0 and result["poses"] == 10


@pytest.mark.parametrize("key", ["labels", "indices"])
def test_rejects_mismatched_shortlist(key):
    data, a, b = calibration_inputs()
    b[key] = np.roll(b[key], 1)
    with pytest.raises(ValueError, match="Calibration"):
        fit.calibration(data, a, b, 0.5)


def test_rejects_swapped_member_calibration():
    hashes = {
        "fast.npz": "f",
        "previous.npz": "p",
        "joint.npz": "j",
        "decoy.npz": "d",
        "cross.npz": "c",
        "previous_cal.npz": "pc",
        "joint_cal.npz": "jc",
    }
    previous = {
        "fast.npz": "f",
        "raw.npz": "p",
        "train.npz": "d",
        "calibration.npz": "pc",
    }
    joint = {
        "fast.npz": "f",
        "raw.npz": "j",
        "decoy/train.npz": "d",
        "cross/valid.npz": "c",
        "start.npz": "p",
        "calibration.npz": "jc",
    }
    fit.check_members(hashes, previous, joint)
    hashes.update({"previous_cal.npz": "jc", "joint_cal.npz": "pc"})
    with pytest.raises(ValueError, match="Member digest"):
        fit.check_members(hashes, previous, joint)
