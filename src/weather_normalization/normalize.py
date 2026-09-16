"""High-level fitting and weather-normalization entry points.

:func:`fit_building` turns a :class:`BuildingEnergyData` plus a
:class:`BuildingConfig` into a fitted :class:`BuildingModel`, fitting each fuel
independently. :func:`normalize` goes one step further: it fits on the metered
data and then predicts energy under a different sequence of intervals (and hence
different weather), which is the core weather-normalization use case.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from weather_normalization.fitting.selection import fit_fuel
from weather_normalization.models.config import BuildingConfig
from weather_normalization.models.energy import BuildingEnergyData, DateInterval
from weather_normalization.models.fitted import BuildingModel, BuildingPrediction
from weather_normalization.weather.degree_days import (
    daily_energy,
    resolve_interval_temperatures,
)
from weather_normalization.weather.provider import MeteostatProvider, WeatherProvider

if TYPE_CHECKING:
    import pandas as pd


def fit_building(
    data: BuildingEnergyData,
    config: BuildingConfig | None = None,
    *,
    provider: WeatherProvider | None = None,
    verbose: bool = False,
) -> BuildingModel:
    """Fit a weather-normalization model for every fuel in a dataset.

    Args:
        data (BuildingEnergyData): Location plus per-fuel metered intervals.
        config (BuildingConfig | None): Fitting configuration; a fuel-aware
            default is used when ``None``.
        provider (WeatherProvider | None): Weather source; a
            :class:`MeteostatProvider` is created when ``None``.
        verbose (bool): When ``True``, print per-fuel progress to stdout.

    Returns:
        BuildingModel: The fitted model with one entry per fuel.
    """
    resolved_config = config if config is not None else BuildingConfig()
    weather_provider = provider if provider is not None else MeteostatProvider()

    fitted = {}
    fuel_items = list(data.fuels.items())
    for fuel_index, (fuel, series) in enumerate(fuel_items, start=1):
        fuel_config = resolved_config.for_fuel(fuel, data.fuels.keys())
        intervals = series.ordered()
        if verbose:
            date_span = f"{intervals[0].start} .. {intervals[-1].end}"
            print(
                f"    fuel {fuel_index}/{len(fuel_items)} {fuel.value}: "
                f"{len(intervals)} intervals ({date_span})",
                flush=True,
            )
            print("      fetching hourly weather (Meteostat)…", flush=True)
        interval_temps = resolve_interval_temperatures(
            intervals,
            temperature_unit=data.temperature_unit,
            provider=weather_provider,
            location=data.location,
        )
        target = daily_energy(intervals)
        if verbose:
            print("      selecting / fitting change-point model…", flush=True)
        fitted_fuel = fit_fuel(
            interval_temps,
            target,
            fuel_config,
            fuel=fuel,
            energy_unit=data.energy_unit,
            temperature_unit=data.temperature_unit,
        )
        fitted[fuel] = fitted_fuel
        if verbose:
            gof = fitted_fuel.gof
            print(
                f"      done: R²={gof.r2:.3f} CV(RMSE)={gof.cvrmse:.1f}% "
                f"n={gof.n_observations} params={gof.n_parameters}",
                flush=True,
            )

    return BuildingModel(
        location=data.location,
        fuels=fitted,
        energy_unit=data.energy_unit,
        temperature_unit=data.temperature_unit,
    )


def normalize(
    data: BuildingEnergyData,
    target_intervals: Sequence[DateInterval],
    *,
    config: BuildingConfig | None = None,
    provider: WeatherProvider | None = None,
    target_temperatures: pd.DataFrame | None = None,
    prediction_intervals: bool = False,
    coverage: float = 0.9,
) -> BuildingPrediction:
    """Fit on metered data, then predict energy for a target set of intervals.

    The target intervals typically align with months under reference (e.g.
    typical-year) weather. Pass ``target_temperatures`` to supply that weather
    directly, otherwise the same location is used to fetch it via ``provider``.

    Args:
        data (BuildingEnergyData): The metered data to learn the response from.
        target_intervals (Sequence[DateInterval]): Intervals to predict for.
        config (BuildingConfig | None): Fitting configuration.
        provider (WeatherProvider | None): Weather source for fitting and (when
            ``target_temperatures`` is not given) prediction.
        target_temperatures (pd.DataFrame | None): Explicit canonical weather
            frame for the target intervals.
        prediction_intervals (bool): Whether to attach noise-based bounds.
        coverage (float): Coverage of the prediction bounds in ``(0, 1)``.

    Returns:
        BuildingPrediction: Predicted energy for every fuel.
    """
    weather_provider = provider if provider is not None else MeteostatProvider()
    model = fit_building(data, config, provider=weather_provider)

    if target_temperatures is not None:
        return model.predict(
            target_intervals,
            temperatures=target_temperatures,
            prediction_intervals=prediction_intervals,
            coverage=coverage,
        )
    return model.predict(
        target_intervals,
        provider=weather_provider,
        prediction_intervals=prediction_intervals,
        coverage=coverage,
    )
