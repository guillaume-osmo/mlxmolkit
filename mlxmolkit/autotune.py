"""Tune execution settings subject to an explicit reference check."""
from __future__ import annotations

from dataclasses import dataclass
from operator import index
from statistics import median
from time import perf_counter


@dataclass(frozen=True)
class TuningResult:
    settings: dict
    median_seconds: float


@dataclass(frozen=True)
class TuningFailure:
    settings: dict
    reason: str


def tune_validated(run, configurations, *, matches_reference, synchronize,
                   repeats: int = 5, failures: list[TuningFailure] | None = None):
    """Return ordered timings for configurations that agree with the reference.

    synchronize(result) makes asynchronous work visible before timing stops.
    Invalid runs and failed reference checks are optionally recorded in failures.
    """
    try:
        repeats = 0 if isinstance(repeats, bool) else index(repeats)
    except TypeError as exc:
        raise ValueError("repeats must be a positive integer") from exc
    if repeats <= 0:
        raise ValueError("repeats must be a positive integer")
    results = []
    for config in configurations:
        settings = dict(config)
        samples = []
        try:
            for attempt in range(repeats + 1):
                start = perf_counter()
                value = run(**settings)
                synchronize(value)
                elapsed = perf_counter() - start
                if not matches_reference(value):
                    raise ValueError("output differs from the reference")
                if attempt:
                    samples.append(elapsed)
        except (ValueError, RuntimeError, MemoryError) as exc:
            if failures is not None:
                failures.append(TuningFailure(settings, str(exc)))
        else:
            results.append(TuningResult(settings, median(samples)))
    return sorted(results, key=lambda row: row.median_seconds)
