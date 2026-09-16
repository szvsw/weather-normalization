"""Optional refitting bootstrap for expected and predictive consumption."""

import math
from collections import Counter
from collections.abc import Sequence
from datetime import date
from enum import StrEnum
from itertools import pairwise

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from weather_normalization.exceptions import ConfigurationError
from weather_normalization.fitting.selection import fit_fuel
from weather_normalization.models.config import BuildingConfig, FitWeighting, NoiseMode
from weather_normalization.models.energy import (
    BuildingEnergyData,
    DateInterval,
    EnergyUnit,
    FuelType,
)
from weather_normalization.models.fitted import FittedFuelModel
from weather_normalization.models.quality import QualityReport
from weather_normalization.normalize import fit_building
from weather_normalization.quality import apply_quality_policy
from weather_normalization.weather.degree_days import (
    FloatArray,
    IntervalTemperatures,
    classify_regimes,
    daily_energy,
    resolve_interval_temperatures,
)
from weather_normalization.weather.provider import MeteostatProvider, WeatherProvider


class BootstrapMethod(StrEnum):
    """Residual resampling assumptions."""

    MOVING_BLOCK = "moving_block"
    INDEPENDENT = "independent"


class BootstrapConfig(BaseModel):
    """Explicit cost, coverage, and serial-dependence assumptions."""

    model_config = ConfigDict(extra="forbid")
    replicates: int = Field(default=200, ge=20)
    coverage: float = Field(default=0.9, gt=0, lt=1)
    seed: int = 0
    method: BootstrapMethod = BootstrapMethod.MOVING_BLOCK
    block_length: int = Field(default=3, ge=1)


class Bounds(BaseModel):
    """Point estimate and bootstrap percentile bounds for an energy total."""

    estimate: float
    lower: float
    upper: float


class IntervalBounds(Bounds):
    """Bounds for one half-open reporting interval."""

    start: date
    end: date


class ConsumptionUncertainty(BaseModel):
    """Marginal interval bounds and jointly simulated aggregate bounds."""

    points: list[IntervalBounds]
    total: Bounds
    annual_totals: dict[int, Bounds]


class FuelUncertainty(BaseModel):
    """Separate parameter/model and future-observation uncertainty."""

    energy_unit: EnergyUnit
    expected_consumption: ConsumptionUncertainty
    predictive_consumption: ConsumptionUncertainty
    successful_replicates: int
    failed_replicates: int
    model_selection_frequencies: dict[str, float]
    quality: QualityReport


class UncertaintyResult(BaseModel):
    """Small serializable results; ensembles and source bills are not retained."""

    config: BootstrapConfig
    by_fuel: dict[FuelType, FuelUncertainty]
    assumptions: list[str] = Field(
        default_factory=lambda: [
            "Conditional on supplied weather and an unchanged building response.",
            "Percentile bootstrap bounds are empirical estimates, not guaranteed coverage.",
            "Annual totals group requested intervals by start year; incomplete years are not annualized.",
            "No cross-fuel covariance or aggregate uncertainty is estimated.",
        ]
    )


def _monthly(intervals: Sequence[DateInterval]) -> bool:
    return (
        bool(intervals)
        and all(25 <= x.days <= 35 for x in intervals)
        and all(a.end == b.start for a, b in pairwise(intervals))
    )


def _resample(
    values: FloatArray, count: int, config: BootstrapConfig, rng: np.random.Generator
) -> FloatArray:
    if config.method == BootstrapMethod.INDEPENDENT:
        return rng.choice(values, size=count, replace=True)
    size = config.block_length
    starts = rng.integers(0, len(values) - size + 1, size=math.ceil(count / size))
    return np.concatenate([values[start : start + size] for start in starts])[:count]


def _residual_scale(model: FittedFuelModel, temps: IntervalTemperatures) -> FloatArray:
    regimes = classify_regimes(
        temps, model.heating_breakpoints, model.cooling_breakpoints, method=model.degree_day_method
    )
    scales = np.array([model.noise.std_for(regime) for regime in regimes])
    if model.weighting == FitWeighting.DURATION:
        scales *= np.sqrt(model.mean_training_days / temps.days)
    return scales


def _summarize(
    samples: FloatArray,
    estimate: FloatArray,
    intervals: Sequence[DateInterval],
    coverage: float,
) -> ConsumptionUncertainty:
    probabilities = [(1 - coverage) / 2, (1 + coverage) / 2]

    def bounds(values: FloatArray, center: float) -> Bounds:
        lower, upper = np.quantile(values, probabilities)
        return Bounds(estimate=center, lower=float(lower), upper=float(upper))

    points = [
        IntervalBounds(
            start=interval.start,
            end=interval.end,
            **bounds(samples[:, i], float(estimate[i])).model_dump(),
        )
        for i, interval in enumerate(intervals)
    ]
    annual = {}
    for year in sorted({interval.start.year for interval in intervals}):
        indices = [i for i, interval in enumerate(intervals) if interval.start.year == year]
        annual[year] = bounds(samples[:, indices].sum(axis=1), float(estimate[indices].sum()))
    return ConsumptionUncertainty(
        points=points,
        total=bounds(samples.sum(axis=1), float(estimate.sum())),
        annual_totals=annual,
    )


def _bootstrap_fuel(
    fitted: FittedFuelModel,
    train: IntervalTemperatures,
    target: FloatArray,
    reference: IntervalTemperatures,
    config: BootstrapConfig,
    rng: np.random.Generator,
) -> FuelUncertainty:
    if fitted.resolved_config is None or fitted.noise.mode == NoiseMode.NONE:
        msg = "Bootstrap uncertainty requires resolved fit settings and an enabled residual noise model."
        raise ValueError(msg)
    if config.method == BootstrapMethod.MOVING_BLOCK and (
        not _monthly(train.intervals)
        or not _monthly(reference.intervals)
        or train.n < 2 * config.block_length
    ):
        msg = "Moving blocks require contiguous monthly training and target intervals, with at least two training blocks; choose independent resampling explicitly otherwise."
        raise ValueError(msg)
    design = fitted.design_matrix(train)
    predicted = design @ fitted._coefficients()
    scales = _residual_scale(fitted, train)
    standardized = np.divide(target - predicted, scales, out=np.zeros(train.n), where=scales > 0)
    standardized -= standardized.mean()
    rms = float(np.sqrt(np.mean(standardized**2)))
    if rms > 0:
        standardized /= rms
    report = fitted.prediction_quality(reference, fitted.design_matrix(reference))
    report.issues = [*fitted.quality.issues, *report.issues]
    report.baseline_days = fitted.quality.baseline_days
    report.missing_energy_days = fitted.quality.missing_energy_days
    report.estimated_days = fitted.quality.estimated_days
    report.missing_quarters = fitted.quality.missing_quarters.copy()
    if train.n < 24:
        report.add(
            "weak_bootstrap_support",
            "Fewer than 24 monthly observations provide weak support for bootstrap uncertainty.",
        )
    apply_quality_policy(report, fitted.quality_config)
    expected, predictive = [], []
    forms: Counter[str] = Counter()
    failures = 0
    for _ in range(config.replicates):
        response = predicted + scales * _resample(standardized, train.n, config, rng)
        try:
            replica = fit_fuel(
                train,
                response,
                fitted.resolved_config,
                fuel=fitted.fuel,
                energy_unit=fitted.energy_unit,
                temperature_unit=fitted.temperature_unit,
            )
            mean = replica.design_matrix(reference) @ replica._coefficients()
            future = mean + _residual_scale(replica, reference) * _resample(
                standardized, reference.n, config, rng
            )
            if not np.isfinite(mean).all() or not np.isfinite(future).all():
                failures += 1
                continue
        except (ValueError, ConfigurationError, np.linalg.LinAlgError):
            failures += 1
            continue
        expected.append(mean * reference.days)
        predictive.append(future * reference.days)
        forms[replica.identifiability.selected_form if replica.identifiability else "unknown"] += 1
    if len(expected) < math.ceil(0.9 * config.replicates):
        msg = f"Only {len(expected)}/{config.replicates} bootstrap fits succeeded; refusing uncertainty bounds."
        raise ValueError(msg)
    estimate = (fitted.design_matrix(reference) @ fitted._coefficients()) * reference.days
    return FuelUncertainty(
        energy_unit=fitted.energy_unit,
        expected_consumption=_summarize(
            np.asarray(expected), estimate, reference.intervals, config.coverage
        ),
        predictive_consumption=_summarize(
            np.asarray(predictive), estimate, reference.intervals, config.coverage
        ),
        successful_replicates=len(expected),
        failed_replicates=failures,
        model_selection_frequencies={
            form: count / len(expected) for form, count in sorted(forms.items())
        },
        quality=report,
    )


def estimate_uncertainty(
    data: BuildingEnergyData,
    target_intervals: Sequence[DateInterval],
    *,
    config: BuildingConfig | None = None,
    bootstrap: BootstrapConfig | None = None,
    provider: WeatherProvider | None = None,
    target_temperatures: pd.DataFrame | None = None,
) -> UncertaintyResult:
    """Refit residual-bootstrap models and simulate joint per-fuel energy paths.

    Independent resampling assumes exchangeable standardized residuals; moving
    blocks preserve short-run dependence but do not model long-term changes.
    Negative internal pseudo-responses and predictive draws are not clipped.
    """
    bootstrap = bootstrap or BootstrapConfig()
    weather = provider or MeteostatProvider()
    ordered = sorted(target_intervals, key=lambda interval: interval.start)
    if not ordered or any(b.start < a.end for a, b in pairwise(ordered)):
        msg = "Supply nonempty, nonoverlapping target intervals."
        raise ValueError(msg)
    model = fit_building(data, config, provider=weather)
    result = {}
    seeds = np.random.SeedSequence(bootstrap.seed).spawn(len(model.fuels))
    for (fuel, fitted), seed in zip(sorted(model.fuels.items()), seeds, strict=True):
        bills = data.fuels[fuel].ordered()
        train = resolve_interval_temperatures(
            bills,
            temperature_unit=model.temperature_unit,
            provider=weather,
            location=model.location,
        )
        reference = resolve_interval_temperatures(
            ordered,
            temperature_unit=model.temperature_unit,
            provider=weather,
            location=model.location,
            temperatures=target_temperatures,
        )
        result[fuel] = _bootstrap_fuel(
            fitted, train, daily_energy(bills), reference, bootstrap, np.random.default_rng(seed)
        )
    return UncertaintyResult(config=bootstrap, by_fuel=result)
