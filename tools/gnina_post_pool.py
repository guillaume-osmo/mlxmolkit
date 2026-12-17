"""Exploratory pooled-pose comparisons on the same complete three-way systems.

This is a post-hoc diagnostic. It fits no parameters. Each system contributes
one observation, including when averaging all possible balanced five-pose pools.
"""

from itertools import combinations, product

import numpy as np


def _pool_indices():
    """Sample one generator once and the others twice, without replacement."""
    pools = []
    for single in range(3):
        options = [
            combinations(range(5 * i, 5 * i + 5), 1 if i == single else 2)
            for i in range(3)
        ]
        pools.extend(a + b + c for a, b, c in product(*options))
    return np.asarray(pools)


def _balanced(truth, scores, reference, paired):
    """Average per complex first so overlapping subsets do not inflate N."""
    pools = _pool_indices()
    good = truth[:, pools]
    expected = {"oracle": good.any(axis=2).mean(axis=1)}
    for name, values in scores.items():
        pick = values[:, pools].argmax(axis=2)
        hit = np.take_along_axis(good, pick[..., None], axis=2)
        expected[name] = hit[..., 0].mean(axis=1)
    result = {}
    for name, rate in expected.items():
        base = truth[:, :5].any(axis=1) if name == "oracle" else reference
        delta = rate - base
        sums = np.bincount(paired.cluster, weights=delta)
        result[name] = {
            "mean_fraction": float(rate.mean()),
            "delta_vs_sf2": float(delta.mean()),
            "ci95": paired.interval(sums, paired.denominator),
        }
    return result


def pool(ids, labels, scores, paired):
    """Rank directly by saved scores. Exact ties prefer SF2, OB0, then P2."""
    order = ("sf2", "ob0", "p2")
    keys = [[(p, g, i) for g in order for i in range(1, 6)] for p in ids]

    def values(rows, field):
        return np.array([[rows[k][field] for k in group] for group in keys])

    truth = values(labels, "rmsd") <= 2.0
    confidence = values(labels, "native")
    predictions = {key: values(scores, key) for key in ("fast", "ensemble")}
    rows = np.arange(len(ids))
    native_idx = (-confidence[:, :5]).argsort(axis=1, kind="stable")
    sf = native_idx[:, 0]
    first = truth[rows, sf]
    sf_top2 = first | truth[rows, native_idx[:, 1]]
    sf_top3 = sf_top2 | truth[rows, native_idx[:, 2]]
    other = predictions["ensemble"][:, :5].copy().astype(float)
    other[rows, sf] = -np.inf
    sf_gnina = first | truth[rows, other.argmax(axis=1)]
    sf_ob = first | truth[rows, 5 + confidence[:, 5:10].argmax(axis=1)]
    three = sf_ob | truth[rows, 10 + confidence[:, 10:].argmax(axis=1)]

    def summary(hit, control):
        return {
            "hits": int(hit.sum()),
            "control_hits": int(control.sum()),
            "change": paired.compare(hit.astype(int), control.astype(int)),
        }

    result = {
        "systems": len(ids),
        "sf2_and_gnina_vs_sf2_top2": summary(sf_gnina, sf_top2),
        "sf2_and_ob0_vs_sf2_top2": summary(sf_ob, sf_top2),
        "one_per_generator_vs_sf2_top3": summary(three, sf_top3),
        "balanced_five": _balanced(truth, predictions, first, paired),
    }
    for n in (10, 15):
        selected = {
            name: truth[rows, pred[:, :n].argmax(axis=1)]
            for name, pred in predictions.items()
        }
        selected["oracle"] = truth[:, :n].any(axis=1)
        result[f"pool{n}"] = {
            **{name: summary(h, first) for name, h in selected.items()},
            "ensemble_vs_fast": summary(selected["ensemble"], selected["fast"]),
        }
    return result
