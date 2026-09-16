"""Input screening and warning policy, independent of model selection."""

import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd

from weather_normalization.models.energy import BuildingEnergyData, FuelType, MeterInterval
from weather_normalization.models.quality import DataQualityConfig, QualityMode, QualityReport
from weather_normalization.weather.degree_days import (
    IntervalTemperatures,
    resolve_interval_temperatures,
)
from weather_normalization.weather.provider import MeteostatProvider, WeatherProvider


class DataQualityWarning(UserWarning):
    """Usable data or predictions need interpretation with care."""


def apply_quality_policy(report: QualityReport, config: DataQualityConfig) -> None:
    """Raise on strict completeness failures, otherwise issue one warning."""
    failures = [issue.message for issue in report.issues if issue.completeness]
    if failures and config.mode == QualityMode.STRICT:
        raise ValueError("Data quality checks failed: " + "; ".join(failures))
    if report.issues:
        warnings.warn(
            "; ".join(issue.message for issue in report.issues), DataQualityWarning, stacklevel=3
        )


def weather_report(temps: IntervalTemperatures, config: DataQualityConfig) -> QualityReport:
    """Report interval weather completeness without assuming an annual span."""
    report = temps.quality.model_copy(deep=True)
    for i, coverage in enumerate(report.weather_coverage):
        if coverage < config.min_weather_coverage:
            report.add(
                "incomplete_weather",
                f"Interval {i} has {coverage:.1%} usable hourly weather.",
                completeness=True,
            )
    return report


def input_report(
    intervals: Sequence[MeterInterval],
    temps: IntervalTemperatures,
    config: DataQualityConfig,
    *,
    baseline: bool = True,
) -> QualityReport:
    """Describe coverage, estimated bills, duration, and possible outliers."""
    report = weather_report(temps, config)
    ordered = sorted(intervals, key=lambda interval: interval.start)
    span = (ordered[-1].end - ordered[0].start).days
    report.baseline_days = span
    report.missing_energy_days = span - sum(interval.days for interval in ordered)
    report.estimated_days = sum(interval.days for interval in ordered if interval.estimated)
    quarters = set()
    for interval in ordered:
        quarters.update(
            (stamp.month - 1) // 3 + 1
            for stamp in pd.date_range(interval.start, interval.end, inclusive="left")
        )
    report.missing_quarters = sorted({1, 2, 3, 4} - quarters)
    if baseline and span < config.min_baseline_days:
        report.add(
            "short_baseline",
            f"Baseline spans {span} days; expected at least {config.min_baseline_days}.",
            completeness=True,
        )
    if report.missing_energy_days > config.max_missing_energy_days:
        report.add(
            "energy_gaps",
            f"Energy coverage has {report.missing_energy_days} missing days.",
            completeness=True,
        )
    elif report.missing_energy_days:
        report.add("energy_gaps", f"Energy coverage has {report.missing_energy_days} missing days.")
    if baseline and report.missing_quarters:
        report.add(
            "missing_quarters",
            f"No observations in calendar quarters {report.missing_quarters}.",
            completeness=True,
        )
    if report.estimated_days:
        report.add("estimated_readings", f"Estimated readings cover {report.estimated_days} days.")
    if any(not 25 <= interval.days <= 35 for interval in ordered):
        report.add("unusual_duration", "Some bills are outside the usual 25-35 day monthly range.")
    values = np.array([interval.daily_value for interval in ordered])
    q1, q3 = np.quantile(values, [0.25, 0.75])
    if np.any(values > np.median(values) + 3 * (q3 - q1)):
        report.add(
            "possible_outlier",
            "Some daily usage values exceed median + 3 IQR; review rather than remove automatically.",
        )
    return report


def validate_data(
    data: BuildingEnergyData,
    *,
    provider: WeatherProvider | None = None,
    config: DataQualityConfig | None = None,
) -> dict[FuelType, QualityReport]:
    """Inspect input completeness before fitting; apply the requested policy."""
    policy = config or DataQualityConfig()
    weather = provider or MeteostatProvider()
    reports = {}
    for fuel, series in data.fuels.items():
        intervals = series.ordered()
        temps = resolve_interval_temperatures(
            intervals,
            temperature_unit=data.temperature_unit,
            provider=weather,
            location=data.location,
        )
        report = input_report(intervals, temps, policy)
        apply_quality_policy(report, policy)
        reports[fuel] = report
    return reports
