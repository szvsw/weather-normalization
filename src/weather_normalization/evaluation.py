"""Held-out evaluation and descriptive reporting-period comparisons."""

from datetime import date

import numpy as np
from pydantic import BaseModel, Field

from weather_normalization.fitting.validation import fold_indices
from weather_normalization.models.config import BuildingConfig, ValidationStrategy
from weather_normalization.models.energy import BuildingEnergyData, FuelSeries, FuelType
from weather_normalization.models.fitted import BuildingModel, FittedFuelModel
from weather_normalization.models.quality import QualityReport
from weather_normalization.normalize import fit_building
from weather_normalization.quality import apply_quality_policy, input_report
from weather_normalization.weather.degree_days import resolve_interval_temperatures
from weather_normalization.weather.provider import MeteostatProvider, WeatherProvider


class EvaluationPoint(BaseModel):
    """An observed and predicted interval total, with optional fold identity."""

    start: date
    end: date
    observed: float
    predicted: float
    difference: float
    fold: int | None = None


class EvaluationMetrics(BaseModel):
    """Held-out daily errors and aggregate errors, positive for overprediction."""

    daily_rmse: float
    daily_cvrmse: float | None
    daily_bias: float
    interval_total_rmse: float
    observed_total: float
    predicted_total: float
    total_error: float
    total_error_pct: float | None
    annual_errors: dict[int, float]


def evaluation_metrics(points: list[EvaluationPoint]) -> EvaluationMetrics:
    """Compute errors on observed records without a training degrees-of-freedom correction."""
    days = np.array([(point.end - point.start).days for point in points])
    observed = np.array([point.observed for point in points])
    predicted = np.array([point.predicted for point in points])
    daily_errors = (predicted - observed) / days
    mean = float((observed / days).mean())
    rmse = float(np.sqrt(np.mean(daily_errors**2)))
    annual = {}
    for year in sorted({point.start.year for point in points}):
        annual[year] = sum(point.difference for point in points if point.start.year == year)
    total_error = float((predicted - observed).sum())
    return EvaluationMetrics(
        daily_rmse=rmse,
        daily_cvrmse=100 * rmse / mean if mean > 0 else None,
        daily_bias=float(daily_errors.mean()),
        interval_total_rmse=float(np.sqrt(np.mean((predicted - observed) ** 2))),
        observed_total=float(observed.sum()),
        predicted_total=float(predicted.sum()),
        total_error=total_error,
        total_error_pct=100 * total_error / float(observed.sum()) if observed.sum() > 0 else None,
        annual_errors=annual,
    )


class FuelEvaluation(BaseModel):
    """Held-out predictions and the independently selected model for each fold."""

    points: list[EvaluationPoint]
    metrics: EvaluationMetrics
    fold_models: list[FittedFuelModel]
    prediction_quality: list[QualityReport]


class EvaluationResult(BaseModel):
    """Per-fuel evaluation without cross-fuel unit or uncertainty aggregation."""

    strategy: ValidationStrategy
    by_fuel: dict[FuelType, FuelEvaluation]


def evaluate(
    data: BuildingEnergyData,
    config: BuildingConfig | None = None,
    *,
    provider: WeatherProvider | None = None,
    strategy: ValidationStrategy = ValidationStrategy.INTERLEAVED,
    folds: int = 3,
) -> EvaluationResult:
    """Refit the entire selection pipeline inside each outer training fold.

    Year labels use interval start dates; annual errors describe only evaluated
    intervals, not an inferred complete calendar year.
    """
    if folds < 2:
        msg = "folds must be at least two."
        raise ValueError(msg)
    weather = provider or MeteostatProvider()
    config = config or BuildingConfig()
    result = {}
    for fuel, series in data.fuels.items():
        intervals = series.ordered()
        temps = resolve_interval_temperatures(
            intervals,
            temperature_unit=data.temperature_unit,
            provider=weather,
            location=data.location,
        )
        points, models, reports = [], [], []
        for fold, (train, test) in enumerate(fold_indices(temps, strategy, folds)):
            if len(train) < 8:
                msg = "Evaluation requires at least eight training intervals per fold."
                raise ValueError(msg)
            if strategy != ValidationStrategy.INTERLEAVED:
                quarters = {(intervals[i].start.month - 1) // 3 for i in train}
                if len(quarters) < 4:
                    msg = "Blocked and year evaluation require training observations in all four calendar quarters."
                    raise ValueError(msg)
            fuel_config = config.for_fuel(fuel, data.fuels.keys())
            training = data.model_copy(
                update={"fuels": {fuel: FuelSeries(intervals=[intervals[i] for i in train])}}
            )
            fold_config = BuildingConfig(default=fuel_config, data_quality=config.data_quality)
            fitted = fit_building(training, fold_config, provider=weather).fuels[fuel]
            models.append(fitted)
            prediction = fitted.predict(
                [intervals[i] for i in test], provider=weather, location=data.location
            )
            reports.append(prediction.quality)
            for i, point in zip(test, prediction.points, strict=True):
                points.append(
                    EvaluationPoint(
                        start=point.start,
                        end=point.end,
                        observed=intervals[i].value,
                        predicted=point.predicted,
                        difference=point.predicted - intervals[i].value,
                        fold=fold,
                    )
                )
        points.sort(key=lambda point: point.start)
        result[fuel] = FuelEvaluation(
            points=points,
            metrics=evaluation_metrics(points),
            fold_models=models,
            prediction_quality=reports,
        )
    return EvaluationResult(strategy=strategy, by_fuel=result)


class FuelComparison(BaseModel):
    """Baseline minus measured reporting use; not causal savings attribution."""

    points: list[EvaluationPoint]
    predicted_total: float
    observed_total: float
    difference: float
    quality: QualityReport


class ComparisonResult(BaseModel):
    """Descriptive reporting comparison with caller-supplied operational notes."""

    by_fuel: dict[FuelType, FuelComparison]
    notes: list[str] = Field(default_factory=list)


def compare_reporting_period(
    baseline: BuildingModel,
    reporting: BuildingEnergyData,
    *,
    provider: WeatherProvider | None = None,
    notes: list[str] | None = None,
) -> ComparisonResult:
    """Compare a saved baseline with matched reporting bills without refitting."""
    if baseline.energy_unit != reporting.energy_unit or baseline.location != reporting.location:
        msg = "Baseline and reporting data must use the same energy unit and location."
        raise ValueError(msg)
    weather = provider or MeteostatProvider()
    result = {}
    for fuel, series in reporting.fuels.items():
        if fuel not in baseline.fuels:
            msg = f"No baseline model for reporting fuel {fuel}."
            raise ValueError(msg)
        fitted = baseline.fuels[fuel]
        intervals = series.ordered()
        temps = resolve_interval_temperatures(
            intervals,
            temperature_unit=fitted.temperature_unit,
            provider=weather,
            location=baseline.location,
        )
        report = input_report(intervals, temps, fitted.quality_config, baseline=False)
        apply_quality_policy(report, fitted.quality_config)
        predicted = fitted.predict(intervals, provider=weather, location=baseline.location)
        report.issues.extend(predicted.quality.issues)
        report.outside_temperature_fraction = predicted.quality.outside_temperature_fraction
        report.outside_feature_intervals = predicted.quality.outside_feature_intervals
        points = [
            EvaluationPoint(
                start=bill.start,
                end=bill.end,
                observed=bill.value,
                predicted=point.predicted,
                difference=point.predicted - bill.value,
            )
            for bill, point in zip(intervals, predicted.points, strict=True)
        ]
        observed = sum(bill.value for bill in intervals)
        result[fuel] = FuelComparison(
            points=points,
            predicted_total=predicted.total,
            observed_total=observed,
            difference=predicted.total - observed,
            quality=report,
        )
    return ComparisonResult(by_fuel=result, notes=notes or [])
