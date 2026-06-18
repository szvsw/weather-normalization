"""Change-point model fitting, selection, and noise estimation."""

from weather_normalization.fitting.changepoint import (
    ChangePointFit,
    ModelSpec,
    fit_fixed,
    fit_free,
    solve_coefficients,
)
from weather_normalization.fitting.noise import estimate_noise
from weather_normalization.fitting.selection import ScoredFit, fit_fuel, select_fit

__all__ = [
    "ChangePointFit",
    "ModelSpec",
    "ScoredFit",
    "estimate_noise",
    "fit_fixed",
    "fit_free",
    "fit_fuel",
    "select_fit",
    "solve_coefficients",
]
