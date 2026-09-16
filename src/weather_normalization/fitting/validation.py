"""Shared chronological fold construction and precision weights."""

import numpy as np

from weather_normalization.models.config import FitWeighting, ValidationStrategy
from weather_normalization.weather.degree_days import FloatArray, IntervalTemperatures


def precision_weights(temps: IntervalTemperatures, weighting: FitWeighting) -> FloatArray:
    """Return weights normalized by the training mean interval duration."""
    return (
        temps.days / temps.days.mean() if weighting == FitWeighting.DURATION else np.ones(temps.n)
    )


def fold_indices(
    temps: IntervalTemperatures,
    strategy: ValidationStrategy,
    folds: int,
) -> list[tuple[list[int], list[int]]]:
    """Return disjoint training/test indices without inspecting responses."""
    n = temps.n
    if n < 2:
        msg = "Validation needs at least two observations."
        raise ValueError(msg)
    if strategy == ValidationStrategy.LEAVE_ONE_YEAR_OUT:
        if not temps.intervals:
            msg = "Year validation requires dated intervals."
            raise ValueError(msg)
        assignments = np.array([interval.start.year for interval in temps.intervals])
        if np.unique(assignments).size < 2:
            msg = "Leave-one-year-out validation requires at least two years."
            raise ValueError(msg)
    elif strategy == ValidationStrategy.BLOCKED:
        assignments = np.zeros(n, dtype=int)
        for i, indices in enumerate(np.array_split(np.arange(n), min(folds, n))):
            assignments[indices] = i
    else:
        assignments = np.arange(n) % min(folds, n)
    return [
        (np.flatnonzero(assignments != fold).tolist(), np.flatnonzero(assignments == fold).tolist())
        for fold in np.unique(assignments)
    ]
