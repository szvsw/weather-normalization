"""Unit tests for residual noise estimation."""

from __future__ import annotations

import math

import numpy as np
import pytest

from weather_normalization import NoiseMode
from weather_normalization.fitting.noise import estimate_noise


def test_homoscedastic_pooled_standard_deviation() -> None:
    residuals = np.array([1.0, -1.0, 1.0, -1.0])
    noise = estimate_noise(
        residuals, ["baseload"] * 4, mode=NoiseMode.HOMOSCEDASTIC, n_parameters=1
    )
    assert noise.mode == NoiseMode.HOMOSCEDASTIC
    assert noise.sigma == pytest.approx(math.sqrt(4.0 / 3.0))
    assert noise.std_for("anything") == pytest.approx(math.sqrt(4.0 / 3.0))


def test_heteroscedastic_separates_regimes() -> None:
    residuals = np.array([0.1, -0.1, 2.0, -2.0])
    regimes = ["baseload", "baseload", "heating", "heating"]
    noise = estimate_noise(residuals, regimes, mode=NoiseMode.HETEROSCEDASTIC, n_parameters=1)

    assert noise.mode == NoiseMode.HETEROSCEDASTIC
    assert noise.sigma_by_regime is not None
    assert noise.std_for("heating") > noise.std_for("baseload")


def test_none_mode_has_zero_std() -> None:
    noise = estimate_noise(
        np.array([1.0, 2.0]), ["baseload"] * 2, mode=NoiseMode.NONE, n_parameters=1
    )
    assert noise.mode == NoiseMode.NONE
    assert noise.std_for("baseload") == 0.0


def test_length_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="same length"):
        estimate_noise(
            np.array([1.0, 2.0]), ["baseload"], mode=NoiseMode.HOMOSCEDASTIC, n_parameters=1
        )
