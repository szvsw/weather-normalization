"""Ready-made synthetic building datasets for demos and examples."""

from __future__ import annotations

from datetime import date

import numpy as np

from weather_normalization.models.config import DegreeDayMethod
from weather_normalization.models.energy import (
    BuildingEnergyData,
    EnergyUnit,
    FuelSeries,
    FuelType,
    TemperatureUnit,
)
from weather_normalization.synthetic import (
    DEMO_LOCATION,
    in_memory_provider,
    interval_temps,
    meter_intervals,
    month_intervals,
    seasonal_weather,
)
from weather_normalization.weather.degree_days import degree_days
from weather_normalization.weather.provider import InMemoryWeatherProvider

_DEMO_YEAR = 2021


def build_heating_demo(
    *,
    noise_scale: float = 0.04,
    seed: int = 7,
    year: int = _DEMO_YEAR,
) -> tuple[BuildingEnergyData, InMemoryWeatherProvider]:
    """Build a single-fuel gas dataset with heating degree-day structure.

    Args:
        noise_scale (float): Standard deviation of Gaussian noise on daily energy.
        seed (int): Random seed for reproducibility.
        year (int): Calendar year for monthly intervals and weather span.

    Returns:
        tuple[BuildingEnergyData, InMemoryWeatherProvider]: Metered data and weather.
    """
    start = date(year, 1, 1)
    end = date(year + 1, 1, 1)
    frame = seasonal_weather(start, end)
    provider = in_memory_provider(frame)
    intervals = month_intervals(year)
    temps = interval_temps(provider, intervals)
    base, slope, balance_point = 0.55, 0.075, 60.0
    daily = base + slope * degree_days(
        temps, balance_point, heating=True, method=DegreeDayMethod.HOURLY
    )
    rng = np.random.default_rng(seed)
    daily = daily + rng.normal(0.0, noise_scale, size=daily.shape)

    data = BuildingEnergyData(
        location=DEMO_LOCATION,
        fuels={
            FuelType.NATURAL_GAS: FuelSeries(intervals=meter_intervals(intervals, daily)),
        },
        energy_unit=EnergyUnit.KBTU_PER_SQFT,
        temperature_unit=TemperatureUnit.FAHRENHEIT,
    )
    return data, provider


def build_dual_fuel_demo(
    *,
    noise_scale: float = 0.035,
    seed: int = 11,
    year: int = _DEMO_YEAR,
) -> tuple[BuildingEnergyData, InMemoryWeatherProvider]:
    """Build gas (heating) and electricity (heating + cooling) synthetic data.

    Args:
        noise_scale (float): Standard deviation of Gaussian noise on daily energy.
        seed (int): Random seed for reproducibility.
        year (int): Calendar year for monthly intervals and weather span.

    Returns:
        tuple[BuildingEnergyData, InMemoryWeatherProvider]: Metered data and weather.
    """
    start = date(year, 1, 1)
    end = date(year + 1, 1, 1)
    frame = seasonal_weather(start, end)
    provider = in_memory_provider(frame)
    intervals = month_intervals(year)
    temps = interval_temps(provider, intervals)
    rng = np.random.default_rng(seed)

    gas_daily = (
        0.5
        + 0.08 * degree_days(temps, 60.0, heating=True, method=DegreeDayMethod.HOURLY)
        + rng.normal(0.0, noise_scale, size=temps.n)
    )
    elec_daily = (
        0.45
        + 0.05 * degree_days(temps, 58.0, heating=True, method=DegreeDayMethod.HOURLY)
        + 0.035 * degree_days(temps, 72.0, heating=False, method=DegreeDayMethod.HOURLY)
        + rng.normal(0.0, noise_scale, size=temps.n)
    )

    data = BuildingEnergyData(
        location=DEMO_LOCATION,
        fuels={
            FuelType.NATURAL_GAS: FuelSeries(intervals=meter_intervals(intervals, gas_daily)),
            FuelType.ELECTRICITY: FuelSeries(intervals=meter_intervals(intervals, elec_daily)),
        },
        energy_unit=EnergyUnit.KBTU_PER_SQFT,
        temperature_unit=TemperatureUnit.FAHRENHEIT,
    )
    return data, provider
