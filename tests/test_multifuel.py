"""Multi-fuel orchestration tests."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from weather_normalization import (
    BuildingConfig,
    BuildingEnergyData,
    ElectricityEndUsePrior,
    EnergyUnit,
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
from weather_normalization.weather.degree_days import degree_days

_YEAR = 2021


def test_multifuel_respects_default_eligibility() -> None:
    provider = in_memory_provider(seasonal_weather(date(_YEAR, 1, 1), date(_YEAR + 1, 1, 1)))
    intervals = month_intervals(_YEAR)
    temps = interval_temps(provider, intervals)

    gas_daily = 0.4 + 0.07 * degree_days(temps, 60.0, heating=True, method=DegreeDayMethod.HOURLY)
    electricity_daily = 0.6 + 0.05 * degree_days(
        temps, 72.0, heating=False, method=DegreeDayMethod.HOURLY
    )

    data = BuildingEnergyData(
        location=LOCATION,
        fuels={
            FuelType.NATURAL_GAS: FuelSeries(intervals=meter_intervals(intervals, gas_daily)),
            FuelType.ELECTRICITY: FuelSeries(
                intervals=meter_intervals(intervals, electricity_daily)
            ),
        },
        energy_unit=EnergyUnit.KBTU_PER_SQFT,
        temperature_unit=TemperatureUnit.FAHRENHEIT,
    )

    model = fit_building(data, provider=provider)

    assert set(model.fuels) == {FuelType.NATURAL_GAS, FuelType.ELECTRICITY}

    # Gas defaults to heating-only, so it must never grow a cooling segment.
    gas = model.fuels[FuelType.NATURAL_GAS]
    assert gas.cooling_breakpoints == []
    assert gas.heating_breakpoints == pytest.approx([60.0], abs=0.6)

    # Electricity is allowed both, and the data is cooling-driven.
    electricity = model.fuels[FuelType.ELECTRICITY]
    assert electricity.cooling_breakpoints == pytest.approx([72.0], abs=0.6)


def test_conditional_heating_requirement_does_not_apply_when_gas_present() -> None:
    provider = in_memory_provider(seasonal_weather(date(_YEAR, 1, 1), date(_YEAR + 1, 1, 1)))
    intervals = month_intervals(_YEAR)
    temps = interval_temps(provider, intervals)

    gas_daily = 0.4 + 0.07 * degree_days(temps, 60.0, heating=True, method=DegreeDayMethod.HOURLY)
    electricity_daily = np.full(len(intervals), 0.6, dtype=np.float64)
    data = BuildingEnergyData(
        location=LOCATION,
        fuels={
            FuelType.NATURAL_GAS: FuelSeries(intervals=meter_intervals(intervals, gas_daily)),
            FuelType.ELECTRICITY: FuelSeries(
                intervals=meter_intervals(intervals, electricity_daily)
            ),
        },
        energy_unit=EnergyUnit.KBTU_PER_SQFT,
        temperature_unit=TemperatureUnit.FAHRENHEIT,
    )
    config = BuildingConfig(
        electricity_end_use_prior=ElectricityEndUsePrior.REQUIRE_HEATING_IF_NO_HEATING_FUEL
    )

    model = fit_building(data, config, provider=provider)

    gas = model.fuels[FuelType.NATURAL_GAS]
    assert gas.cooling_breakpoints == []
    electricity = model.fuels[FuelType.ELECTRICITY]
    assert electricity.heating_breakpoints == []
    assert electricity.cooling_breakpoints == []


def test_known_all_electric_prior_only_changes_electricity_configuration() -> None:
    provider = in_memory_provider(seasonal_weather(date(_YEAR, 1, 1), date(_YEAR + 1, 1, 1)))
    intervals = month_intervals(_YEAR)
    temps = interval_temps(provider, intervals)

    gas_daily = 0.4 + 0.07 * degree_days(temps, 60.0, heating=True, method=DegreeDayMethod.HOURLY)
    electricity_daily = 0.6 + 0.05 * degree_days(
        temps, 72.0, heating=False, method=DegreeDayMethod.HOURLY
    )
    data = BuildingEnergyData(
        location=LOCATION,
        fuels={
            FuelType.NATURAL_GAS: FuelSeries(intervals=meter_intervals(intervals, gas_daily)),
            FuelType.ELECTRICITY: FuelSeries(
                intervals=meter_intervals(intervals, electricity_daily)
            ),
        },
        energy_unit=EnergyUnit.KBTU_PER_SQFT,
        temperature_unit=TemperatureUnit.FAHRENHEIT,
    )
    config = BuildingConfig(electricity_end_use_prior=ElectricityEndUsePrior.KNOWN_ALL_ELECTRIC)

    model = fit_building(data, config, provider=provider)

    gas = model.fuels[FuelType.NATURAL_GAS]
    assert gas.cooling_breakpoints == []
    assert gas.heating_breakpoints == pytest.approx([60.0], abs=0.6)
    electricity = model.fuels[FuelType.ELECTRICITY]
    assert len(electricity.heating_breakpoints) == 1
    assert len(electricity.cooling_breakpoints) == 1
