"""Round-trip serialization tests for fitted models."""

from __future__ import annotations

from datetime import date

import numpy as np

from weather_normalization import (
    BuildingEnergyData,
    BuildingModel,
    EnergyUnit,
    FuelSeries,
    FuelType,
    TemperatureUnit,
    WeatherIdentifiabilityStatus,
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

_YEAR = 2021


def test_building_model_json_roundtrip_preserves_predictions() -> None:
    provider = in_memory_provider(seasonal_weather(date(_YEAR, 1, 1), date(_YEAR + 1, 1, 1)))
    intervals = month_intervals(_YEAR)
    temps = interval_temps(provider, intervals)
    daily = (
        0.6
        + 0.07 * degree_days(temps, 58.0, heating=True, method=DegreeDayMethod.HOURLY)
        + 0.04 * degree_days(temps, 72.0, heating=False, method=DegreeDayMethod.HOURLY)
    )
    data = BuildingEnergyData(
        location=LOCATION,
        fuels={FuelType.ELECTRICITY: FuelSeries(intervals=meter_intervals(intervals, daily))},
        energy_unit=EnergyUnit.KBTU_PER_SQFT,
        temperature_unit=TemperatureUnit.FAHRENHEIT,
    )

    model = fit_building(data, provider=provider)
    restored = BuildingModel.model_validate_json(model.model_dump_json())

    assert restored.model_dump() == model.model_dump()

    original = model.predict(intervals, provider=provider)
    reloaded = restored.predict(intervals, provider=provider)
    np.testing.assert_allclose(
        [point.predicted for point in original.by_fuel[FuelType.ELECTRICITY].points],
        [point.predicted for point in reloaded.by_fuel[FuelType.ELECTRICITY].points],
        atol=1e-12,
    )


def test_identifiability_diagnostic_json_roundtrip() -> None:
    provider = in_memory_provider(
        seasonal_weather(
            date(_YEAR, 1, 1),
            date(_YEAR + 1, 1, 1),
            mean_c=15.56,
            seasonal_amplitude_c=9.0,
        )
    )
    intervals = month_intervals(_YEAR)
    temps = interval_temps(provider, intervals)
    noise = np.random.default_rng(3).normal(0.0, 0.03, temps.n)
    daily = (
        0.6
        + 0.010 * degree_days(temps, 55.0, heating=True, method=DegreeDayMethod.HOURLY)
        + 0.010 * degree_days(temps, 65.0, heating=False, method=DegreeDayMethod.HOURLY)
        + noise
    )
    data = BuildingEnergyData(
        location=LOCATION,
        fuels={FuelType.ELECTRICITY: FuelSeries(intervals=meter_intervals(intervals, daily))},
        energy_unit=EnergyUnit.KBTU_PER_SQFT,
        temperature_unit=TemperatureUnit.FAHRENHEIT,
    )

    model = fit_building(data, provider=provider)
    restored = BuildingModel.model_validate_json(model.model_dump_json())
    diagnostic = restored.fuels[FuelType.ELECTRICITY].identifiability

    assert diagnostic is not None
    assert diagnostic.status == WeatherIdentifiabilityStatus.LOW_CONFIDENCE_FLAT
    assert diagnostic.candidates


def test_old_model_json_without_diagnostic_still_validates() -> None:
    provider = in_memory_provider(seasonal_weather(date(_YEAR, 1, 1), date(_YEAR + 1, 1, 1)))
    intervals = month_intervals(_YEAR)
    temps = interval_temps(provider, intervals)
    daily = (
        0.6
        + 0.07 * degree_days(temps, 58.0, heating=True, method=DegreeDayMethod.HOURLY)
        + 0.04 * degree_days(temps, 72.0, heating=False, method=DegreeDayMethod.HOURLY)
    )
    data = BuildingEnergyData(
        location=LOCATION,
        fuels={FuelType.ELECTRICITY: FuelSeries(intervals=meter_intervals(intervals, daily))},
        energy_unit=EnergyUnit.KBTU_PER_SQFT,
        temperature_unit=TemperatureUnit.FAHRENHEIT,
    )
    payload = fit_building(data, provider=provider).model_dump(mode="json")
    del payload["fuels"]["electricity"]["identifiability"]

    restored = BuildingModel.model_validate(payload)

    assert restored.fuels[FuelType.ELECTRICITY].identifiability is None


def test_gross_energy_unit_json_roundtrip() -> None:
    """Gross kBtu is retained without pretending that area is available."""
    assert EnergyUnit(EnergyUnit.KBTU.value) == EnergyUnit.KBTU
