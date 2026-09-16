"""Regression tests for structural assumptions and diagnostic interpretation."""

from datetime import date

import numpy as np
import pytest

from weather_normalization import (
    BalancePointConfig,
    BalancePointMode,
    BuildingConfig,
    BuildingEnergyData,
    BuildingModel,
    ConfigurationError,
    ElectricityEndUsePrior,
    EnergyUnit,
    FuelModelConfig,
    FuelSeries,
    FuelType,
    SelectionCriterion,
    TemperatureUnit,
    WeatherIdentifiabilityStatus,
    fit_building,
)
from weather_normalization.synthetic import (
    LOCATION,
    in_memory_provider,
    meter_intervals,
    month_intervals,
    seasonal_weather,
)


def _data(
    n: int = 12,
    *,
    temperature_unit: TemperatureUnit = TemperatureUnit.FAHRENHEIT,
    noise_scale: float = 0.0,
) -> BuildingEnergyData:
    intervals = month_intervals(2021)[:n]
    daily = 0.9 + noise_scale * np.tile([-1.0, 1.0], 6)[:n]
    return BuildingEnergyData(
        location=LOCATION,
        fuels={FuelType.ELECTRICITY: FuelSeries(intervals=meter_intervals(intervals, daily))},
        temperature_unit=temperature_unit,
        energy_unit=EnergyUnit.KBTU_PER_SQFT,
    )


@pytest.mark.parametrize(
    ("prior", "n_heating", "n_cooling", "status"),
    [
        (ElectricityEndUsePrior.NONE, 0, 0, WeatherIdentifiabilityStatus.FLAT_IDENTIFIABLE),
        (
            ElectricityEndUsePrior.REQUIRE_HEATING_IF_NO_HEATING_FUEL,
            1,
            0,
            WeatherIdentifiabilityStatus.WEATHER_REQUIRED,
        ),
        (
            ElectricityEndUsePrior.KNOWN_ALL_ELECTRIC,
            1,
            1,
            WeatherIdentifiabilityStatus.WEATHER_REQUIRED,
        ),
    ],
)
def test_flat_profile_distinguishes_required_weather_terms(
    prior: ElectricityEndUsePrior,
    n_heating: int,
    n_cooling: int,
    status: WeatherIdentifiabilityStatus,
) -> None:
    provider = in_memory_provider(seasonal_weather(date(2021, 1, 1), date(2022, 1, 1)))
    model = fit_building(
        _data(), BuildingConfig(electricity_end_use_prior=prior), provider=provider
    )
    fitted = model.fuels[FuelType.ELECTRICITY]
    assert len(fitted.heating_breakpoints) == n_heating
    assert len(fitted.cooling_breakpoints) == n_cooling
    assert all(abs(segment.slope) < 1e-12 for segment in fitted.segments)
    assert fitted.identifiability is not None
    assert fitted.identifiability.status == status
    restored = BuildingModel.model_validate_json(model.model_dump_json())
    assert restored.fuels[FuelType.ELECTRICITY].identifiability == fitted.identifiability


@pytest.mark.parametrize("n", [3, 4, 5])
def test_sparse_all_electric_data_cannot_silently_drop_required_terms(n: int) -> None:
    provider = in_memory_provider(seasonal_weather(date(2021, 1, 1), date(2022, 1, 1)))
    config = BuildingConfig(electricity_end_use_prior=ElectricityEndUsePrior.KNOWN_ALL_ELECTRIC)
    with pytest.raises(
        ConfigurationError, match=rf"required heating/cooling.*{n} observations.*aicc"
    ):
        fit_building(_data(n), config, provider=provider)


def test_sparse_unconstrained_data_retains_baseload_fallback() -> None:
    provider = in_memory_provider(seasonal_weather(date(2021, 1, 1), date(2022, 1, 1)))
    fitted = fit_building(_data(2), provider=provider).fuels[FuelType.ELECTRICITY]
    assert fitted.segments == []
    assert fitted.identifiability is not None
    assert fitted.identifiability.status == WeatherIdentifiabilityStatus.INSUFFICIENT_OBSERVATIONS


@pytest.mark.parametrize(
    ("amplitude_c", "status"),
    [
        (0.1, WeatherIdentifiabilityStatus.INSUFFICIENT_WEATHER_RANGE),
        (0.45, WeatherIdentifiabilityStatus.FLAT_IDENTIFIABLE),
    ],
)
def test_diagnostic_is_invariant_to_temperature_units(
    amplitude_c: float, status: WeatherIdentifiabilityStatus
) -> None:
    provider = in_memory_provider(
        seasonal_weather(
            date(2021, 1, 1),
            date(2022, 1, 1),
            mean_c=16.0,
            seasonal_amplitude_c=amplitude_c,
            diurnal_amplitude_c=0.0,
        )
    )
    diagnostics = []
    for unit, balance_point in [
        (TemperatureUnit.FAHRENHEIT, 65.0),
        (TemperatureUnit.CELSIUS, 55 / 3),
    ]:
        config = BuildingConfig(
            default=FuelModelConfig(
                allow_cooling=False,
                balance_point=BalancePointConfig(
                    mode=BalancePointMode.FIXED, heating=balance_point
                ),
            )
        )
        fitted = fit_building(
            _data(temperature_unit=unit, noise_scale=0.005), config, provider=provider
        ).fuels[FuelType.ELECTRICITY]
        assert fitted.segments == []
        assert fitted.identifiability is not None
        assert fitted.identifiability.status == status
        diagnostics.append(fitted.identifiability)
    fahrenheit, celsius = diagnostics
    if status == WeatherIdentifiabilityStatus.FLAT_IDENTIFIABLE:
        assert celsius.min_detectable_weather_swing_pct == pytest.approx(
            fahrenheit.min_detectable_weather_swing_pct
        )
        assert fahrenheit.min_detectable_heating_slope is not None
        assert celsius.min_detectable_heating_slope == pytest.approx(
            fahrenheit.min_detectable_heating_slope * 1.8
        )
    else:
        assert celsius.min_detectable_weather_swing_pct is None
        assert fahrenheit.min_detectable_weather_swing_pct is None


@pytest.mark.parametrize("criterion", list(SelectionCriterion))
def test_score_gap_screen_only_applies_to_information_criteria(
    criterion: SelectionCriterion,
) -> None:
    provider = in_memory_provider(
        seasonal_weather(
            date(2021, 1, 1),
            date(2022, 1, 1),
            mean_c=16.0,
            seasonal_amplitude_c=0.45,
            diurnal_amplitude_c=0.0,
        )
    )
    config = BuildingConfig(
        default=FuelModelConfig(
            allow_cooling=False,
            selection_criterion=criterion,
            balance_point=BalancePointConfig(mode=BalancePointMode.FIXED, heating=65.0),
        )
    )
    fitted = fit_building(_data(noise_scale=0.04), config, provider=provider).fuels[
        FuelType.ELECTRICITY
    ]
    diagnostic = fitted.identifiability
    assert fitted.segments == []
    assert diagnostic is not None
    assert diagnostic.min_detectable_weather_swing_pct is not None
    assert 5 < diagnostic.min_detectable_weather_swing_pct < 10
    assert diagnostic.delta_score is not None
    assert diagnostic.delta_score <= 10
    expected = (
        WeatherIdentifiabilityStatus.LOW_CONFIDENCE_FLAT
        if criterion in (SelectionCriterion.AICC, SelectionCriterion.BIC)
        else WeatherIdentifiabilityStatus.FLAT_IDENTIFIABLE
    )
    assert diagnostic.status == expected
