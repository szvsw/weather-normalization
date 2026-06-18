"""Smoke tests for diagnostic plotting helpers."""

from __future__ import annotations

from datetime import date

import matplotlib
import numpy as np

matplotlib.use("Agg")

from tests.test_fitting import _dataset
from weather_normalization import FuelType, fit_building, plotting
from weather_normalization.models.config import DegreeDayMethod
from weather_normalization.synthetic import (
    in_memory_provider,
    interval_temps,
    month_intervals,
    seasonal_weather,
)
from weather_normalization.weather.degree_days import (
    degree_days,
    resolve_interval_temperatures,
)

_YEAR = 2021


def test_plot_building_returns_figure() -> None:
    provider = in_memory_provider(seasonal_weather(date(_YEAR, 1, 1), date(_YEAR + 1, 1, 1)))
    temps = interval_temps(provider, month_intervals(_YEAR))
    daily = 0.5 + 0.08 * degree_days(temps, 60.0, heating=True, method=DegreeDayMethod.HOURLY)
    data = _dataset(provider, FuelType.NATURAL_GAS, daily)
    model = fit_building(data, provider=provider)

    fig = plotting.plot_building(model, data, provider=provider)
    assert fig.axes


def test_plot_building_timeseries_returns_figure() -> None:
    provider = in_memory_provider(seasonal_weather(date(_YEAR, 1, 1), date(_YEAR + 1, 1, 1)))
    temps = interval_temps(provider, month_intervals(_YEAR))
    daily = 0.5 + 0.08 * degree_days(temps, 60.0, heating=True, method=DegreeDayMethod.HOURLY)
    data = _dataset(provider, FuelType.NATURAL_GAS, daily)
    model = fit_building(data, provider=provider)

    fig = plotting.plot_building_timeseries(model, data, provider=provider)
    assert len(fig.axes) >= 1


def test_plot_building_combined_returns_figure() -> None:
    provider = in_memory_provider(seasonal_weather(date(_YEAR, 1, 1), date(_YEAR + 1, 1, 1)))
    temps = interval_temps(provider, month_intervals(_YEAR))
    daily = (
        0.45
        + 0.05 * degree_days(temps, 58.0, heating=True, method=DegreeDayMethod.HOURLY)
        + 0.03 * degree_days(temps, 72.0, heating=False, method=DegreeDayMethod.HOURLY)
    )
    data = _dataset(provider, FuelType.ELECTRICITY, daily)
    model = fit_building(data, provider=provider)

    fig = plotting.plot_building_combined(model, data, provider=provider)
    assert len(fig.axes) >= 2


def test_plot_fuel_timeseries_y_floor_defaults_to_zero() -> None:
    provider = in_memory_provider(seasonal_weather(date(_YEAR, 1, 1), date(_YEAR + 1, 1, 1)))
    temps = interval_temps(provider, month_intervals(_YEAR))
    daily = 0.5 + 0.08 * degree_days(temps, 60.0, heating=True, method=DegreeDayMethod.HOURLY)
    data = _dataset(provider, FuelType.NATURAL_GAS, daily)
    model = fit_building(data, provider=provider)
    fitted = model.fuels[FuelType.NATURAL_GAS]
    intervals = data.fuels[FuelType.NATURAL_GAS].ordered()
    prediction = fitted.predict(intervals, provider=provider, location=data.location)

    ax = plotting.plot_fuel_timeseries(fitted, intervals, prediction)
    ymin, _ = ax.get_ylim()
    assert ymin == 0.0


def test_plot_fuel_timeseries_y_floor_is_configurable() -> None:
    provider = in_memory_provider(seasonal_weather(date(_YEAR, 1, 1), date(_YEAR + 1, 1, 1)))
    temps = interval_temps(provider, month_intervals(_YEAR))
    daily = 0.5 + 0.08 * degree_days(temps, 60.0, heating=True, method=DegreeDayMethod.HOURLY)
    data = _dataset(provider, FuelType.NATURAL_GAS, daily)
    model = fit_building(data, provider=provider)
    fitted = model.fuels[FuelType.NATURAL_GAS]
    intervals = data.fuels[FuelType.NATURAL_GAS].ordered()
    prediction = fitted.predict(intervals, provider=provider, location=data.location)

    ax = plotting.plot_fuel_timeseries(fitted, intervals, prediction, y_floor=0.25)
    ymin, _ = ax.get_ylim()
    assert ymin == 0.25


def test_plot_fuel_fit_degree_days_aligns_with_predictions() -> None:
    provider = in_memory_provider(seasonal_weather(date(_YEAR, 1, 1), date(_YEAR + 1, 1, 1)))
    intervals = month_intervals(_YEAR)
    temps = interval_temps(provider, intervals)
    daily = 0.5 + 0.08 * degree_days(temps, 60.0, heating=True, method=DegreeDayMethod.HOURLY)
    data = _dataset(provider, FuelType.NATURAL_GAS, daily)
    model = fit_building(data, provider=provider)
    fitted = model.fuels[FuelType.NATURAL_GAS]
    meter_intervals = data.fuels[FuelType.NATURAL_GAS].ordered()
    prediction = fitted.predict(meter_intervals, provider=provider, location=data.location)
    weather = resolve_interval_temperatures(
        meter_intervals,
        temperature_unit=data.temperature_unit,
        provider=provider,
        location=data.location,
    )

    plotting.plot_fuel_fit_degree_days(fitted, weather, meter_intervals, prediction)
    design, _, predicted = plotting._design_matrix_and_predictions(fitted, weather, meter_intervals)
    np.testing.assert_allclose(
        predicted,
        [point.predicted_daily for point in prediction.points],
        rtol=1e-9,
    )
    assert design.shape[1] == 1 + len(fitted.segments)


def test_plot_fuel_diagnostic_combined_returns_figure() -> None:
    provider = in_memory_provider(seasonal_weather(date(_YEAR, 1, 1), date(_YEAR + 1, 1, 1)))
    intervals = month_intervals(_YEAR)
    temps = interval_temps(provider, intervals)
    daily = (
        0.45
        + 0.05 * degree_days(temps, 58.0, heating=True, method=DegreeDayMethod.HOURLY)
        + 0.03 * degree_days(temps, 72.0, heating=False, method=DegreeDayMethod.HOURLY)
    )
    data = _dataset(provider, FuelType.ELECTRICITY, daily)
    model = fit_building(data, provider=provider)
    fitted = model.fuels[FuelType.ELECTRICITY]
    meter_intervals = data.fuels[FuelType.ELECTRICITY].ordered()
    prediction = fitted.predict(meter_intervals, provider=provider, location=data.location)
    weather = resolve_interval_temperatures(
        meter_intervals,
        temperature_unit=data.temperature_unit,
        provider=provider,
        location=data.location,
    )

    fig = plotting.plot_fuel_diagnostic_combined(fitted, meter_intervals, prediction, weather)
    assert len(fig.axes) >= 3


def test_plot_building_diagnostic_combined_returns_figure() -> None:
    provider = in_memory_provider(seasonal_weather(date(_YEAR, 1, 1), date(_YEAR + 1, 1, 1)))
    intervals = month_intervals(_YEAR)
    temps = interval_temps(provider, intervals)
    daily = (
        0.45
        + 0.05 * degree_days(temps, 58.0, heating=True, method=DegreeDayMethod.HOURLY)
        + 0.03 * degree_days(temps, 72.0, heating=False, method=DegreeDayMethod.HOURLY)
    )
    data = _dataset(provider, FuelType.ELECTRICITY, daily)
    model = fit_building(data, provider=provider)

    fig = plotting.plot_building_diagnostic_combined(model, data, provider=provider)
    assert len(fig.axes) >= 2
