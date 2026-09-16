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

import numpy as np

from weather_normalization.fitting.selection import fit_fuel
from weather_normalization.models.config import BalancePointMode, BuildingConfig
from weather_normalization.models.energy import BuildingEnergyData, DateInterval
from weather_normalization.models.fitted import BuildingModel, BuildingPrediction, FittedFuelModel
from weather_normalization.models.quality import QualityReport
from weather_normalization.quality import apply_quality_policy, input_report
from weather_normalization.weather.degree_days import (
    FloatArray,
    IntervalTemperatures,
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
        report = input_report(intervals, interval_temps, resolved_config.data_quality)
        apply_quality_policy(report, resolved_config.data_quality)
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
        fitted_fuel.quality = report
        fitted_fuel.quality_config = resolved_config.data_quality
        input_issue_count = len(report.issues)
        _fit_diagnostics(fitted_fuel, interval_temps, target, report)
        advisory = QualityReport(issues=report.issues[input_issue_count:])
        apply_quality_policy(advisory, resolved_config.data_quality)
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


def _fit_diagnostics(
    fitted_fuel: FittedFuelModel,
    interval_temps: IntervalTemperatures,
    target: FloatArray,
    report: QualityReport,
) -> None:
    """Attach advisory fit diagnostics without altering predictions."""
    fitted_values = fitted_fuel.design_matrix(interval_temps) @ fitted_fuel._coefficients()
    residuals = target - fitted_values
    if len(residuals) > 3 and np.std(residuals) > 1e-10:
        if np.std(residuals[:-1]) > 0 and np.std(residuals[1:]) > 0:
            correlation = float(np.corrcoef(residuals[:-1], residuals[1:])[0, 1])
            if abs(correlation) > 0.5:
                report.add(
                    "residual_autocorrelation",
                    f"Lag-one residual correlation is {correlation:.2f}; inspect time patterns.",
                )
        trend = float(np.corrcoef(np.arange(len(residuals)), residuals)[0, 1])
        if abs(trend) > 0.5:
            report.add(
                "residual_time_pattern",
                f"Residual/time correlation is {trend:.2f}; operational changes are not inferred.",
            )
    if fitted_fuel.resolved_config is None:
        return
    bp = fitted_fuel.resolved_config.balance_point
    if bp.mode == BalancePointMode.FREE and any(
        np.isclose(value, bound)
        for value in [*fitted_fuel.heating_breakpoints, *fitted_fuel.cooling_breakpoints]
        for bound in [bp.lower, bp.upper]
        if bound is not None
    ):
        report.add("boundary_fit", "A fitted balance point lies at a search boundary.")
    if fitted_fuel.identifiability and fitted_fuel.identifiability.rejected_candidates:
        report.add(
            "candidate_support",
            "Some candidate fits were rejected for inadequate stress support; see identifiability diagnostics.",
        )
