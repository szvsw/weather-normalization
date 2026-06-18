"""Tests for degree-day computation and design-matrix construction."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from weather_normalization import TemperatureUnit
from weather_normalization.exceptions import IntervalCoverageError
from weather_normalization.models.config import DegreeDayMethod
from weather_normalization.models.energy import DateInterval
from weather_normalization.synthetic import (
    constant_weather,
    in_memory_provider,
    interval_temps,
    month_intervals,
    seasonal_weather,
)
from weather_normalization.weather.degree_days import (
    build_design_matrix,
    convert_temperature,
    degree_days,
)


def test_constant_temperature_degree_days() -> None:
    # 10 C == 50 F, so HDD(65) == 15 and CDD(65) == 0 every day.
    provider = in_memory_provider(constant_weather(date(2021, 1, 1), date(2021, 2, 1), 10.0))
    intervals = [DateInterval(start=date(2021, 1, 1), end=date(2021, 2, 1))]
    temps = interval_temps(provider, intervals)

    hdd = degree_days(temps, 65.0, heating=True, method=DegreeDayMethod.HOURLY)
    cdd = degree_days(temps, 65.0, heating=False, method=DegreeDayMethod.HOURLY)

    assert hdd[0] == pytest.approx(15.0)
    assert cdd[0] == pytest.approx(0.0)
    assert temps.mean_temp[0] == pytest.approx(50.0)


def test_degree_days_below_balance_point_are_zero() -> None:
    provider = in_memory_provider(constant_weather(date(2021, 1, 1), date(2021, 2, 1), 10.0))
    intervals = [DateInterval(start=date(2021, 1, 1), end=date(2021, 2, 1))]
    temps = interval_temps(provider, intervals)

    # 50 F is above a 40 F heating base and below a 55 F cooling base.
    assert degree_days(temps, 40.0, heating=True, method=DegreeDayMethod.HOURLY)[
        0
    ] == pytest.approx(0.0)
    assert degree_days(temps, 55.0, heating=False, method=DegreeDayMethod.HOURLY)[
        0
    ] == pytest.approx(0.0)
    assert degree_days(temps, 55.0, heating=True, method=DegreeDayMethod.HOURLY)[
        0
    ] == pytest.approx(5.0)


def test_daily_method_matches_hourly_for_constant_temperature() -> None:
    provider = in_memory_provider(constant_weather(date(2021, 1, 1), date(2021, 2, 1), 10.0))
    intervals = [DateInterval(start=date(2021, 1, 1), end=date(2021, 2, 1))]
    temps = interval_temps(provider, intervals)

    hourly = degree_days(temps, 65.0, heating=True, method=DegreeDayMethod.HOURLY)
    daily = degree_days(temps, 65.0, heating=True, method=DegreeDayMethod.DAILY_MEAN)
    assert hourly[0] == pytest.approx(daily[0])


def test_convert_temperature_roundtrip() -> None:
    celsius = np.array([0.0, 100.0, 37.0])
    fahrenheit = convert_temperature(celsius, TemperatureUnit.CELSIUS, TemperatureUnit.FAHRENHEIT)
    assert fahrenheit[0] == pytest.approx(32.0)
    assert fahrenheit[1] == pytest.approx(212.0)
    back = convert_temperature(fahrenheit, TemperatureUnit.FAHRENHEIT, TemperatureUnit.CELSIUS)
    np.testing.assert_allclose(back, celsius)


def test_design_matrix_has_intercept_and_one_column_per_breakpoint() -> None:
    provider = in_memory_provider(seasonal_weather(date(2021, 1, 1), date(2022, 1, 1)))
    intervals = month_intervals(2021)
    temps = interval_temps(provider, intervals)

    design = build_design_matrix(temps, [60.0], [70.0], method=DegreeDayMethod.HOURLY)
    assert design.shape == (12, 3)
    np.testing.assert_allclose(design[:, 0], 1.0)


def test_missing_coverage_raises() -> None:
    provider = in_memory_provider(constant_weather(date(2021, 1, 1), date(2021, 2, 1), 10.0))
    intervals = [DateInterval(start=date(2022, 1, 1), end=date(2022, 2, 1))]
    with pytest.raises(IntervalCoverageError):
        interval_temps(provider, intervals)
