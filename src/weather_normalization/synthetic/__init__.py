"""Synthetic weather and meter data for offline examples, tests, and demos.

This submodule is intentionally **not** re-exported from :mod:`weather_normalization`.
Use it when you need deterministic hourly weather and meter readings to exercise
the pipeline without network access—for example in unit tests, demo scripts, or
local notebooks. Production integrations should supply real meter data and
weather via :class:`~weather_normalization.weather.MeteostatProvider` or your own
:class:`~weather_normalization.weather.WeatherProvider`.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from weather_normalization.models.energy import (
    DateInterval,
    MeterInterval,
    TemperatureUnit,
)
from weather_normalization.models.location import GeoLocation
from weather_normalization.weather.degree_days import (
    FloatArray,
    IntervalTemperatures,
    resolve_interval_temperatures,
)
from weather_normalization.weather.provider import (
    InMemoryWeatherProvider,
    build_weather_frame,
)

#: Default Boston-area location used across synthetic examples.
DEMO_LOCATION = GeoLocation(latitude=42.36, longitude=-71.06, elevation_m=5)

# Backwards-compatible alias used throughout the test suite.
LOCATION = DEMO_LOCATION


def seasonal_weather(
    start: date,
    end: date,
    *,
    mean_c: float = 12.0,
    seasonal_amplitude_c: float = 14.0,
    diurnal_amplitude_c: float = 4.0,
) -> pd.DataFrame:
    """Build an hourly weather frame with a seasonal and diurnal temperature cycle.

    Args:
        start (date): Inclusive start date.
        end (date): Exclusive end date.
        mean_c (float): Annual mean temperature in Celsius.
        seasonal_amplitude_c (float): Half the peak-to-peak seasonal swing.
        diurnal_amplitude_c (float): Half the peak-to-peak daily swing.

    Returns:
        pd.DataFrame: A canonical hourly weather frame.
    """
    index = pd.date_range(start, end, freq="1h", inclusive="left")
    day_of_year = np.array([stamp.timetuple().tm_yday for stamp in index], dtype=np.float64)
    hour = np.array([stamp.hour for stamp in index], dtype=np.float64)
    seasonal = mean_c - seasonal_amplitude_c * np.cos(2.0 * np.pi * (day_of_year - 15.0) / 365.0)
    diurnal = -diurnal_amplitude_c * np.cos(2.0 * np.pi * hour / 24.0)
    temp_c = seasonal + diurnal
    return build_weather_frame(index, temp_c.tolist())


def constant_weather(start: date, end: date, temp_c: float) -> pd.DataFrame:
    """Build an hourly weather frame at a single constant temperature.

    Args:
        start (date): Inclusive start date.
        end (date): Exclusive end date.
        temp_c (float): Constant temperature in Celsius.

    Returns:
        pd.DataFrame: A canonical hourly weather frame.
    """
    index = pd.date_range(start, end, freq="1h", inclusive="left")
    values = np.full(len(index), temp_c, dtype=np.float64)
    return build_weather_frame(index, values.tolist())


def in_memory_provider(frame: pd.DataFrame) -> InMemoryWeatherProvider:
    """Wrap a frame in an in-memory provider.

    Args:
        frame (pd.DataFrame): A canonical hourly weather frame.

    Returns:
        InMemoryWeatherProvider: A provider serving the frame.
    """
    return InMemoryWeatherProvider(frame)


def month_intervals(year: int) -> list[DateInterval]:
    """Build twelve monthly half-open date intervals for a calendar year.

    Args:
        year (int): The calendar year.

    Returns:
        list[DateInterval]: Twelve consecutive monthly intervals.
    """
    starts = [date(year, month, 1) for month in range(1, 13)]
    starts.append(date(year + 1, 1, 1))
    return [DateInterval(start=starts[i], end=starts[i + 1]) for i in range(12)]


def interval_temps(
    provider: InMemoryWeatherProvider,
    intervals: list[DateInterval],
    *,
    location: GeoLocation = DEMO_LOCATION,
    temperature_unit: TemperatureUnit = TemperatureUnit.FAHRENHEIT,
) -> IntervalTemperatures:
    """Resolve interval temperatures using the in-memory provider.

    Args:
        provider (InMemoryWeatherProvider): The weather source.
        intervals (list[DateInterval]): Intervals to align with weather.
        location (GeoLocation): Building location passed to the resolver.
        temperature_unit (TemperatureUnit): Output unit.

    Returns:
        IntervalTemperatures: Pre-computed per-interval temperatures.
    """
    return resolve_interval_temperatures(
        intervals,
        temperature_unit=temperature_unit,
        provider=provider,
        location=location,
    )


def meter_intervals(intervals: list[DateInterval], daily: FloatArray) -> list[MeterInterval]:
    """Turn per-day energy values into metered intervals.

    Args:
        intervals (list[DateInterval]): The date intervals.
        daily (FloatArray): Daily energy for each interval.

    Returns:
        list[MeterInterval]: Metered intervals whose totals equal
        ``daily * days``.
    """
    return [
        MeterInterval(start=interval.start, end=interval.end, value=float(daily[i]) * interval.days)
        for i, interval in enumerate(intervals)
    ]
