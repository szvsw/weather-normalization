"""Inference tests: prediction, the precomputed-degree-day path, and bands."""

from __future__ import annotations

from datetime import date

import numpy as np

from weather_normalization import (
    BuildingConfig,
    BuildingEnergyData,
    EnergyUnit,
    FuelModelConfig,
    FuelSeries,
    FuelType,
    NoiseMode,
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
from weather_normalization.weather.degree_days import degree_days
from weather_normalization.weather.provider import InMemoryWeatherProvider

_YEAR = 2021


def _heating_dataset(
    provider: InMemoryWeatherProvider,
) -> tuple[BuildingEnergyData, list[float]]:
    intervals = month_intervals(_YEAR)
    temps = interval_temps(provider, intervals)
    daily = 0.5 + 0.08 * degree_days(temps, 60.0, heating=True, method=DegreeDayMethod.HOURLY)
    series = FuelSeries(intervals=meter_intervals(intervals, daily))
    data = BuildingEnergyData(
        location=LOCATION,
        fuels={FuelType.NATURAL_GAS: series},
        energy_unit=EnergyUnit.KBTU_PER_SQFT,
        temperature_unit=TemperatureUnit.FAHRENHEIT,
    )
    return data, [interval.value for interval in series.intervals]


def test_prediction_reproduces_training_energy() -> None:
    provider = in_memory_provider(seasonal_weather(date(_YEAR, 1, 1), date(_YEAR + 1, 1, 1)))
    data, values = _heating_dataset(provider)
    model = fit_building(data, provider=provider)

    prediction = model.predict(month_intervals(_YEAR), provider=provider)
    predicted = [point.predicted for point in prediction.by_fuel[FuelType.NATURAL_GAS].points]
    np.testing.assert_allclose(predicted, values, atol=1e-6)


def test_precomputed_degree_days_match_weather_path() -> None:
    provider = in_memory_provider(seasonal_weather(date(_YEAR, 1, 1), date(_YEAR + 1, 1, 1)))
    data, _ = _heating_dataset(provider)
    model = fit_building(data, provider=provider)
    fitted = model.fuels[FuelType.NATURAL_GAS]

    intervals = month_intervals(_YEAR)
    temps = interval_temps(provider, intervals)
    columns = [
        degree_days(temps, bp, heating=True, method=DegreeDayMethod.HOURLY)
        for bp in fitted.heating_breakpoints
    ]
    columns += [
        degree_days(temps, bp, heating=False, method=DegreeDayMethod.HOURLY)
        for bp in fitted.cooling_breakpoints
    ]
    matrix = np.column_stack(columns) if columns else np.empty((len(intervals), 0))

    via_weather = fitted.predict(intervals, provider=provider, location=LOCATION)
    via_matrix = fitted.predict(intervals, precomputed_degree_days=matrix)

    np.testing.assert_allclose(
        [point.predicted for point in via_matrix.points],
        [point.predicted for point in via_weather.points],
        atol=1e-9,
    )


def test_prediction_intervals_bracket_estimate() -> None:
    provider = in_memory_provider(seasonal_weather(date(_YEAR, 1, 1), date(_YEAR + 1, 1, 1)))
    intervals = month_intervals(_YEAR)
    temps = interval_temps(provider, intervals)
    rng = np.random.default_rng(0)
    noise = rng.normal(0.0, 0.05, size=len(intervals))
    daily = (
        0.5 + 0.08 * degree_days(temps, 60.0, heating=True, method=DegreeDayMethod.HOURLY) + noise
    )
    daily = np.clip(daily, 0.0, None)
    series = FuelSeries(intervals=meter_intervals(intervals, daily))
    data = BuildingEnergyData(
        location=LOCATION,
        fuels={FuelType.NATURAL_GAS: series},
        energy_unit=EnergyUnit.KBTU_PER_SQFT,
        temperature_unit=TemperatureUnit.FAHRENHEIT,
    )
    config = BuildingConfig(
        default=FuelModelConfig(noise=NoiseMode.HOMOSCEDASTIC, allow_cooling=False)
    )
    model = fit_building(data, config, provider=provider)

    prediction = model.predict(
        intervals, provider=provider, prediction_intervals=True, coverage=0.9
    )
    fuel_prediction = prediction.by_fuel[FuelType.NATURAL_GAS]
    assert fuel_prediction.coverage == 0.9
    for point in fuel_prediction.points:
        assert point.lower is not None
        assert point.upper is not None
        assert point.lower >= 0.0
        assert point.lower <= point.predicted <= point.upper
