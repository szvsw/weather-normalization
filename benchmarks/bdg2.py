"""Opt-in, deterministic BDG2 monthly prediction benchmark (never run by pytest)."""

import argparse
import hashlib
import json
import time
import urllib.request
import warnings
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from weather_normalization import (
    BuildingConfig,
    BuildingEnergyData,
    DataQualityWarning,
    DegreeDayMethod,
    EnergyUnit,
    FitWeighting,
    FuelModelConfig,
    FuelSeries,
    FuelType,
    GeoLocation,
    InMemoryWeatherProvider,
    MeterInterval,
    ResponseForm,
    fit_building,
    month_intervals,
)
from weather_normalization.evaluation import EvaluationPoint, evaluation_metrics

SOURCE = "9b97ccbe90096aff42ed4fd6493bf7ae692d7118"
FILES = {
    "metadata.csv": "data/metadata/metadata.csv",
    "weather.csv": "data/weather/weather.csv",
    "electricity.csv": "data/meters/raw/electricity.csv",
}


def run(output: Path, limit: int, *, download: bool) -> None:  # noqa: C901 -- explicit benchmark stages
    """Select by completeness before any fitting, then run all eight comparisons."""
    cache = output / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    for name, remote in FILES.items():
        path = cache / name
        if not path.exists():
            if not download:
                msg = f"Missing {path}; pass --download to fetch the pinned public dataset."
                raise ValueError(msg)
            url = f"https://media.githubusercontent.com/media/buds-lab/building-data-genome-project-2/{SOURCE}/{remote}"
            urllib.request.urlretrieve(url, path)  # noqa: S310 -- fixed HTTPS host
    metadata = pd.read_csv(cache / "metadata.csv").set_index("building_id")
    weather = pd.read_csv(cache / "weather.csv", parse_dates=["timestamp"])
    electricity = pd.read_csv(cache / "electricity.csv", index_col="timestamp", parse_dates=True)
    expected_index = pd.date_range("2016-01-01", "2018-01-01", freq="h", inclusive="left")
    if electricity.index.has_duplicates:
        msg = "Duplicate source meter timestamps."
        raise ValueError(msg)
    electricity = electricity.reindex(expected_index)
    expected_hours = pd.Series(1, index=expected_index).resample("MS").sum()
    totals = electricity.resample("MS").sum(min_count=1)
    counts = electricity.resample("MS").count()
    exclusions, by_site, site_weather = [], {}, {}
    for site, rows in weather.groupby("site_id"):
        frame = rows.set_index("timestamp")[["airTemperature"]].rename(
            columns={"airTemperature": "temp_c"}
        )
        if frame.index.has_duplicates:
            exclusions.append({"site": site, "reason": "duplicate weather timestamps"})
            continue
        frame = frame.reindex(expected_index)
        frame["temp_c"] = frame.temp_c.where(np.isfinite(frame.temp_c))
        coverage = frame.temp_c.resample("MS").count() / expected_hours
        if (coverage < 0.9).any():
            exclusions.append({"site": site, "reason": "weather below 90% in at least one month"})
            continue
        frame.attrs = {
            "source": f"BDG2 {SOURCE}",
            "timezone": "source local naive",
            "fill": "no additional filling",
        }
        site_weather[site] = frame
    for building in sorted(electricity.columns):
        if building not in metadata.index:
            exclusions.append({"building": building, "reason": "missing metadata"})
            continue
        site = metadata.loc[building, "site_id"]
        reason = None
        if site not in site_weather:
            reason = "site weather failed completeness"
        elif (
            not np.isfinite(electricity[building]).all()
            or (counts[building] != expected_hours).any()
        ):
            reason = "energy not complete in every month (no imputation)"
        elif (electricity[building] < 0).any() or (totals[building] <= 0).any():
            reason = "negative energy or zero monthly total"
        if reason:
            exclusions.append({"building": building, "reason": reason})
        else:
            by_site.setdefault(site, []).append(building)
    # Round robin across sorted sites, then sorted building identifiers.
    chosen = []
    for position in range(max(map(len, by_site.values()), default=0)):
        for site in sorted(by_site):
            if position < len(by_site[site]) and len(chosen) < limit:
                chosen.append(by_site[site][position])
        if len(chosen) == limit:
            break
    hashes = {name: hashlib.sha256((cache / name).read_bytes()).hexdigest() for name in FILES}
    manifest = {
        "commit": SOURCE,
        "sha256": hashes,
        "selected": chosen,
        "eligible_by_site": {site: len(ids) for site, ids in by_site.items()},
        "exclusions": exclusions,
        "selection": "Complete nonnegative raw electricity, positive monthly totals, >=90% weather each month; sorted site/building round robin; no performance filtering.",
        "timestamps": "BDG2 supplied local naive time; no additional DST reconstruction or missing-hour imputation.",
        "zero_hour_policy": "Retain zero hours in otherwise complete positive-total months; their physical validity is unknown.",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    results = []
    warnings.simplefilter("ignore", DataQualityWarning)
    for number, building in enumerate(chosen, 1):
        meta = metadata.loc[building]
        provider = InMemoryWeatherProvider(site_weather[meta.site_id])
        intervals = month_intervals(2016)
        data = BuildingEnergyData(
            # Coordinates are anonymized/missing at some sites; this provider
            # serves the explicitly matched site's weather and never uses them.
            location=GeoLocation(latitude=0, longitude=0),
            energy_unit=EnergyUnit.KWH,
            fuels={
                FuelType.ELECTRICITY: FuelSeries(
                    intervals=[
                        MeterInterval(
                            start=interval.start,
                            end=interval.end,
                            value=float(totals.loc[str(interval.start), building]),
                        )
                        for interval in intervals
                    ]
                )
            },
        )
        for aggregation, weighting, response in product(
            DegreeDayMethod, FitWeighting, [ResponseForm.LINEAR, ResponseForm.AUTO]
        ):
            start = time.perf_counter()
            model = fit_building(
                data,
                BuildingConfig(
                    default=FuelModelConfig(
                        degree_day_method=aggregation,
                        weighting=weighting,
                        heating_response=response,
                        cooling_response=response,
                    )
                ),
                provider=provider,
            )
            prediction = model.predict(month_intervals(2017), provider=provider).by_fuel[
                FuelType.ELECTRICITY
            ]
            points = []
            for point in prediction.points:
                observed = float(totals.loc[str(point.start), building])
                points.append(
                    EvaluationPoint(
                        start=point.start,
                        end=point.end,
                        observed=observed,
                        predicted=point.predicted,
                        difference=point.predicted - observed,
                    )
                )
            fitted = model.fuels[FuelType.ELECTRICITY]
            results.append({
                "building": building,
                "site": meta.site_id,
                "aggregation": aggregation.value,
                "weighting": weighting.value,
                "response": response.value,
                "quadratic_selected": any(segment.quadratic for segment in fitted.segments),
                "form": fitted.identifiability.selected_form
                if fitted.identifiability
                else "unknown",
                "seconds": time.perf_counter() - start,
                "quality_codes": ",".join(issue.code for issue in fitted.quality.issues),
                **evaluation_metrics(points).model_dump(exclude={"annual_errors"}),
            })
        pd.DataFrame(results).to_csv(output / "results.csv", index=False)
        print(f"{number}/{len(chosen)} {building}", flush=True)
    frame = pd.DataFrame(results)
    summary = frame.groupby(["aggregation", "weighting", "response"]).agg(
        meters=("building", "count"),
        median_cvrmse=("daily_cvrmse", "median"),
        median_annual_bias_pct=("total_error_pct", "median"),
        median_absolute_annual_bias_pct=("total_error_pct", lambda x: x.abs().median()),
        quadratic_fraction=("quadratic_selected", "mean"),
        seconds=("seconds", "sum"),
    )
    summary.to_csv(output / "summary.csv")
    print(summary.to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/benchmark"))
    parser.add_argument("--meters", type=int, choices=range(1, 25), default=24)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    run(args.output, args.meters, download=args.download)
