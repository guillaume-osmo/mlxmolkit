"""Monotone calibration for GNINA's positive minus negative pose logit."""

import numpy as np


def _inputs(logits, labels):
    z, y = (np.asarray(v, dtype=np.float64) for v in (logits, labels))
    if z.ndim != 1 or not len(z) or z.shape != y.shape:
        raise ValueError("Expected nonempty paired vectors of logits and labels")
    if not np.isfinite(z).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected finite logits and binary labels")
    return z, y


def _sigmoid(z):
    return np.exp(-np.logaddexp(0, -z))


def ece(probabilities, labels):
    """Ten equal-width bins, including exact zeros and ones without clipping."""
    p, y = _inputs(probabilities, labels)
    if (p < 0).any() or (p > 1).any():
        raise ValueError("Expected probabilities in [0, 1]")
    bins = np.minimum((10 * p).astype(int), 9)
    # Each bin's summed residual is its count times its mean calibration gap.
    gaps = np.bincount(bins, weights=p - y)
    return float(np.abs(gaps).sum() / len(y))


def metrics(logits, labels):
    """Per-pose probability quality with ten equal-width bins for ECE."""
    z, y = _inputs(logits, labels)
    p = _sigmoid(z)
    return {
        "logloss": float(np.logaddexp(0, (1 - 2 * y) * z).mean()),
        "brier": float(np.mean((p - y) ** 2)),
        "mean_probability": float(p.mean()),
        "positive_rate": float(y.mean()),
        "ece": ece(p, y),
    }


def fit_platt(logits, labels):
    """Fit on held-out poses in their natural proportions, without resampling.

    Minimize summed binary log loss plus ((scale - 1)^2 + intercept^2) / 2.
    The positive lower bound on scale keeps the original pose ordering.
    """
    z, y = _inputs(logits, labels)
    if y.min() == y.max():
        raise ValueError("Calibration requires both classes")
    x = np.column_stack((z, np.ones_like(z)))
    identity = np.array([1.0, 0.0])
    params = identity.copy()
    floor = 1e-3

    def objective(t):
        nll = np.logaddexp(0, (1 - 2 * y) * (x @ t)).sum()
        return nll + 0.5 * np.sum((t - identity) ** 2)

    for _ in range(80):
        p = _sigmoid(x @ params)
        grad = x.T @ (p - y) + (params - identity)
        h = (x.T * (p * (1 - p))) @ x + np.eye(2)
        step = np.linalg.solve(h, -grad)
        if params[0] + step[0] < floor:
            # Minimize the Newton quadratic along the feasible boundary.
            step[0] = floor - params[0]
            step[1] = -(grad[1] + h[1, 0] * step[0]) / h[1, 1]
        if np.max(np.abs(step)) < 1e-10:
            return float(params[0]), float(params[1])
        current = objective(params)
        for _ in range(50):
            trial = params + step
            trial[0] = max(trial[0], floor)
            if objective(trial) <= current + 1e-4 * (grad @ step) + 1e-12 * current:
                params = trial
                break
            step *= 0.5
        else:
            break
    raise ValueError("Pose calibration did not converge")


def calibrated_model(model, scale, intercept):
    """Return a copy with the affine map folded into only the positive row."""
    if not np.isfinite([scale, intercept]).all() or scale <= 0:
        raise ValueError("Expected a positive scale and finite calibration parameters")
    result = {k: np.array(v, copy=True) for k, v in model.items()}
    weight, bias = result["pose_output.weight"], result["pose_output.bias"]
    if weight.ndim != 2 or weight.shape[0] != 2 or bias.shape != (2,):
        raise ValueError("Expected a two-class pose readout")
    # Keep the negative logit fixed, so z1' = z0 + scale * (z1 - z0) + intercept.
    for value, shift in ((weight, 0.0), (bias, intercept)):
        if value.dtype.kind != "f":
            raise ValueError("Pose readout must be floating point")
        negative, positive = value.astype(np.float64)
        value[1] = negative + scale * (positive - negative) + shift
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError("Nonfinite checkpoint parameter")
    return result
