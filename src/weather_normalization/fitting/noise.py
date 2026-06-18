"""Residual noise estimation.

The noise model summarises the spread of the fit residuals so that predictions
can carry uncertainty bands. It can be disabled, pooled into a single standard
deviation (homoscedastic), or estimated separately per active regime
(heteroscedastic) -- for example a different spread when degree days are zero
versus when heating or cooling is active.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from weather_normalization.models.config import NoiseMode
from weather_normalization.models.fitted import NoiseModel

_FloatArray = npt.NDArray[np.float64]
#: Minimum group size required to estimate a per-regime standard deviation.
_MIN_REGIME_SAMPLES = 2


def _pooled_std(residuals: _FloatArray, n_parameters: int) -> float:
    """Return the pooled residual standard deviation with a dof correction.

    Args:
        residuals (_FloatArray): Fit residuals (daily energy).
        n_parameters (int): Number of free parameters consumed by the fit.

    Returns:
        float: The pooled standard deviation.
    """
    degrees_of_freedom = max(residuals.size - n_parameters, 1)
    return float(np.sqrt(float(residuals @ residuals) / degrees_of_freedom))


def estimate_noise(
    residuals: _FloatArray,
    regimes: Sequence[str],
    *,
    mode: NoiseMode,
    n_parameters: int,
) -> NoiseModel:
    """Estimate a residual noise model.

    Args:
        residuals (_FloatArray): Fit residuals (daily energy).
        regimes (Sequence[str]): Active regime label for each residual.
        mode (NoiseMode): Which noise model to estimate.
        n_parameters (int): Number of free parameters consumed by the fit.

    Returns:
        NoiseModel: The estimated noise model.

    Raises:
        ValueError: If ``regimes`` and ``residuals`` have different lengths.
    """
    if len(regimes) != residuals.size:
        msg = "regimes and residuals must have the same length."
        raise ValueError(msg)

    if mode == NoiseMode.NONE:
        return NoiseModel(mode=NoiseMode.NONE)

    pooled = _pooled_std(residuals, n_parameters)
    if mode == NoiseMode.HOMOSCEDASTIC:
        return NoiseModel(mode=NoiseMode.HOMOSCEDASTIC, sigma=pooled)

    labels = np.asarray(regimes)
    sigma_by_regime: dict[str, float] = {}
    for label in sorted(set(regimes)):
        group = residuals[labels == label]
        if group.size >= _MIN_REGIME_SAMPLES:
            sigma_by_regime[label] = float(np.std(group, ddof=1))
        else:
            sigma_by_regime[label] = pooled
    return NoiseModel(
        mode=NoiseMode.HETEROSCEDASTIC,
        sigma=pooled,
        sigma_by_regime=sigma_by_regime,
    )
