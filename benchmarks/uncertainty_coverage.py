"""Repeated synthetic annual-coverage checks with known weather and noise."""

import argparse
import json
import time
import warnings
from datetime import date
from pathlib import Path

import numpy as np

from weather_normalization import (
    BalancePointConfig,
    BalancePointMode,
    BootstrapConfig,
    BootstrapMethod,
    BuildingConfig,
    BuildingEnergyData,
    DataQualityWarning,
    DegreeDayMethod,
    EnergyUnit,
    FitWeighting,
    FuelModelConfig,
    FuelSeries,
    FuelType,
    InMemoryWeatherProvider,
    NoiseMode,
    ResponseForm,
    TemperatureUnit,
    estimate_uncertainty,
    month_intervals,
)
from weather_normalization.synthetic import LOCATION, meter_intervals, seasonal_weather
from weather_normalization.weather.degree_days import degree_days, resolve_interval_temperatures


def run(output: Path, trials: int, replicates: int) -> None:
    """Check empirical coverage without imposing a pass/fail coverage threshold."""
    rng = np.random.default_rng(20260916)
    intervals = [interval for year in range(2020, 2024) for interval in month_intervals(year)]
    provider = InMemoryWeatherProvider(seasonal_weather(date(2020, 1, 1), date(2024, 1, 1)))
    temps = resolve_interval_temperatures(
        intervals, temperature_unit=TemperatureUnit.FAHRENHEIT, provider=provider, location=LOCATION
    )
    h = degree_days(temps, 58, heating=True, method=DegreeDayMethod.HOURLY)
    c = degree_days(temps, 70, heating=False, method=DegreeDayMethod.HOURLY)
    c2 = degree_days(temps, 70, heating=False, method=DegreeDayMethod.HOURLY, power=2)
    truth = 100 + 2 * h + 3 * c + 0.5 * c2
    reports = []
    warnings.simplefilter("ignore", DataQualityWarning)
    for scenario in ["independent", "heteroscedastic", "correlated"]:
        expected_hits = predictive_hits = interval_hits = 0
        widths, failures = [], []
        start = time.perf_counter()
        for trial in range(trials):
            weights = temps.days / temps.days[:36].mean()
            scale = np.full(len(truth), 5.0)
            if scenario == "heteroscedastic":
                # Match the supported active-regime variance family and
                # duration weighting, rather than assuming arbitrary variance.
                scale = np.where(
                    (h > 1e-9) & (c > 1e-9), 8.0, np.where(c > 1e-9, 6.0, 3.0)
                ) / np.sqrt(weights)
            z = rng.normal(size=len(truth))
            if scenario == "correlated":
                for i in range(1, len(z)):
                    z[i] = 0.6 * z[i - 1] + np.sqrt(1 - 0.6**2) * z[i]
            measured = truth + scale * z
            data = BuildingEnergyData(
                location=LOCATION,
                energy_unit=EnergyUnit.KWH,
                fuels={
                    FuelType.ELECTRICITY: FuelSeries(
                        intervals=meter_intervals(intervals[:36], measured[:36])
                    )
                },
            )
            config = BuildingConfig(
                default=FuelModelConfig(
                    balance_point=BalancePointConfig(
                        mode=BalancePointMode.FIXED, heating=58, cooling=70
                    ),
                    heating_response=ResponseForm.AUTO,
                    cooling_response=ResponseForm.AUTO,
                    weighting=FitWeighting.DURATION
                    if scenario == "heteroscedastic"
                    else FitWeighting.NONE,
                    noise=NoiseMode.HETEROSCEDASTIC
                    if scenario == "heteroscedastic"
                    else NoiseMode.HOMOSCEDASTIC,
                )
            )
            bootstrap = BootstrapConfig(
                replicates=replicates,
                seed=trial,
                method=BootstrapMethod.MOVING_BLOCK
                if scenario == "correlated"
                else BootstrapMethod.INDEPENDENT,
            )
            try:
                result = estimate_uncertainty(
                    data, intervals[36:], provider=provider, config=config, bootstrap=bootstrap
                ).by_fuel[FuelType.ELECTRICITY]
            except ValueError as error:
                failures.append(str(error))
                continue
            true_total = float(truth[36:] @ temps.days[36:])
            observed_total = float(measured[36:] @ temps.days[36:])
            expected, predictive = result.expected_consumption, result.predictive_consumption
            expected_hits += expected.total.lower <= true_total <= expected.total.upper
            predictive_hits += predictive.total.lower <= observed_total <= predictive.total.upper
            interval_hits += sum(
                point.lower <= value * days <= point.upper
                for point, value, days in zip(
                    predictive.points, measured[36:], temps.days[36:], strict=True
                )
            )
            widths.append(predictive.total.upper - predictive.total.lower)
        completed = trials - len(failures)
        report = {
            "scenario": scenario,
            "trials": trials,
            "completed": completed,
            "replicates": replicates,
            "nominal_coverage": 0.9,
            "annual_expected_coverage": expected_hits / completed,
            "annual_predictive_coverage": predictive_hits / completed,
            "interval_predictive_coverage": interval_hits / (12 * completed),
            "mean_annual_predictive_width": float(np.mean(widths)),
            "seconds": time.perf_counter() - start,
            "failures": failures,
        }
        reports.append(report)
        print(json.dumps(report), flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "seed": 20260916,
                "training_months": 36,
                "reference_months": 12,
                "balance_points": "fixed at known truth; forms reselected in each replicate",
                "correlation": "AR(1), rho=0.6, three-interval moving blocks",
                "results": reports,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=60)
    parser.add_argument("--replicates", type=int, default=200)
    parser.add_argument("--output", type=Path, default=Path("artifacts/benchmark/coverage.json"))
    args = parser.parse_args()
    run(args.output, args.trials, args.replicates)
