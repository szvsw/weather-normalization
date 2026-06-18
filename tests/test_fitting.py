"""Parameter-recovery and model-selection tests for the fitter."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from weather_normalization import (
    BalancePointConfig,
    BalancePointMode,
    BuildingConfig,
    BuildingEnergyData,
    EnergyUnit,
    FuelModelConfig,
    FuelSeries,
    FuelType,
    TemperatureUnit,
    fit_building,
)
from weather_normalization.models.config import DegreeDayMethod
from weather_normalization.synthetic import (
    LOCATION,
    in_memory_provider,
    interval_temps,
    meter_intervals,
    month_intervals,
    seasonal_weather,
)
from weather_normalization.weather.degree_days import FloatArray, degree_days
from weather_normalization.weather.provider import InMemoryWeatherProvider

_YEAR = 2021


def _dataset(
    provider: InMemoryWeatherProvider,
    fuel: FuelType,
    daily: FloatArray,
) -> BuildingEnergyData:
    intervals = month_intervals(_YEAR)
    series = FuelSeries(intervals=meter_intervals(intervals, daily))
    return BuildingEnergyData(
        location=LOCATION,
        fuels={fuel: series},
        energy_unit=EnergyUnit.KBTU_PER_SQFT,
        temperature_unit=TemperatureUnit.FAHRENHEIT,
    )


def test_recovers_free_heating_model() -> None:
    provider = in_memory_provider(seasonal_weather(date(_YEAR, 1, 1), date(_YEAR + 1, 1, 1)))
    temps = interval_temps(provider, month_intervals(_YEAR))
    base, slope, balance_point = 0.5, 0.08, 60.0
    daily = base + slope * degree_days(
        temps, balance_point, heating=True, method=DegreeDayMethod.HOURLY
    )

    model = fit_building(_dataset(provider, FuelType.NATURAL_GAS, daily), provider=provider)
    fitted = model.fuels[FuelType.NATURAL_GAS]

    assert fitted.heating_breakpoints == pytest.approx([balance_point], abs=0.6)
    assert fitted.cooling_breakpoints == []
    assert fitted.baseload == pytest.approx(base, abs=1e-3)
    assert fitted.heating_slopes[0] == pytest.approx(slope, abs=1e-3)
    assert fitted.gof.r2 == pytest.approx(1.0, abs=1e-6)


def test_recovers_free_cooling_model() -> None:
    provider = in_memory_provider(seasonal_weather(date(_YEAR, 1, 1), date(_YEAR + 1, 1, 1)))
    temps = interval_temps(provider, month_intervals(_YEAR))
    base, slope, balance_point = 0.4, 0.05, 70.0
    daily = base + slope * degree_days(
        temps, balance_point, heating=False, method=DegreeDayMethod.HOURLY
    )

    model = fit_building(_dataset(provider, FuelType.ELECTRICITY, daily), provider=provider)
    fitted = model.fuels[FuelType.ELECTRICITY]

    assert fitted.cooling_breakpoints == pytest.approx([balance_point], abs=0.6)
    assert fitted.heating_breakpoints == []
    assert fitted.baseload == pytest.approx(base, abs=1e-3)
    assert fitted.cooling_slopes[0] == pytest.approx(slope, abs=1e-3)


def test_recovers_separate_heating_and_cooling() -> None:
    provider = in_memory_provider(seasonal_weather(date(_YEAR, 1, 1), date(_YEAR + 1, 1, 1)))
    temps = interval_temps(provider, month_intervals(_YEAR))
    heating_bp, cooling_bp = 58.0, 72.0
    daily = (
        0.6
        + 0.07 * degree_days(temps, heating_bp, heating=True, method=DegreeDayMethod.HOURLY)
        + 0.04 * degree_days(temps, cooling_bp, heating=False, method=DegreeDayMethod.HOURLY)
    )

    model = fit_building(_dataset(provider, FuelType.ELECTRICITY, daily), provider=provider)
    fitted = model.fuels[FuelType.ELECTRICITY]

    assert fitted.heating_breakpoints == pytest.approx([heating_bp], abs=0.6)
    assert fitted.cooling_breakpoints == pytest.approx([cooling_bp], abs=0.6)
    assert fitted.gof.r2 == pytest.approx(1.0, abs=1e-6)


def test_baseload_only_when_no_weather_dependence() -> None:
    provider = in_memory_provider(seasonal_weather(date(_YEAR, 1, 1), date(_YEAR + 1, 1, 1)))
    intervals = month_intervals(_YEAR)
    daily = np.full(len(intervals), 0.9, dtype=np.float64)

    model = fit_building(_dataset(provider, FuelType.ELECTRICITY, daily), provider=provider)
    fitted = model.fuels[FuelType.ELECTRICITY]

    assert fitted.segments == []
    assert fitted.baseload == pytest.approx(0.9, abs=1e-6)
    assert fitted.n_parameters == 1


def test_fixed_balance_point_is_used_verbatim() -> None:
    provider = in_memory_provider(seasonal_weather(date(_YEAR, 1, 1), date(_YEAR + 1, 1, 1)))
    temps = interval_temps(provider, month_intervals(_YEAR))
    base, slope = 0.3, 0.06
    daily = base + slope * degree_days(temps, 65.0, heating=True, method=DegreeDayMethod.HOURLY)

    config = BuildingConfig(
        default=FuelModelConfig(
            balance_point=BalancePointConfig(mode=BalancePointMode.FIXED, heating=65.0),
            allow_cooling=False,
        )
    )
    model = fit_building(_dataset(provider, FuelType.NATURAL_GAS, daily), config, provider=provider)
    fitted = model.fuels[FuelType.NATURAL_GAS]

    assert fitted.balance_point_mode == BalancePointMode.FIXED
    assert fitted.heating_breakpoints == [65.0]
    assert fitted.baseload == pytest.approx(base, abs=1e-6)
    assert fitted.heating_slopes[0] == pytest.approx(slope, abs=1e-6)
