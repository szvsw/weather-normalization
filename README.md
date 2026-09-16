# weather-normalization

Interpretable weather normalization for monthly metered building energy data.

`weather-normalization` fits compact, transparent change-point (degree-day)
models that relate a building's energy use to outdoor temperature, then uses
those models to transform energy metered under one set of weather conditions
into the energy you would expect under another. It is designed for the common
case where only **monthly** measured data is available.

## What it does

- Learns the thermal response of a building as **baseload + heating/cooling
  slopes** against heating and cooling degree days (HDD/CDD).
- Accepts gross building energy (`EnergyUnit.KBTU`) or energy already normalized
  by floor area (for example, `EnergyUnit.KBTU_PER_SQFT`).
- Supports **fixed** balance points (e.g. 65 F) or **free** balance points
  fitted by the model, with independent heating and cooling balance points.
- Generalises to **piecewise** responses (configurable breakpoints per fuel)
  while defaulting to the simplest robust form (at most one breakpoint per
  direction).
- Automatically discovers the model form (heating-only, cooling-only, both, or
  neither) via model selection, or lets you pin it.
- Handles **multiple fuels** (e.g. electricity and gas) as independent problems
  with fuel-aware defaults (gas is heating-only, district cooling is
  cooling-only, electricity is both).
- Returns a **noise model** (homoscedastic or heteroscedastic by active regime)
  so predictions can carry uncertainty bands.
- Returns an **identifiability diagnostic** so flat monthly profiles can be
  flagged when weather sensitivity may be hidden by noise or sparse data.
- Fetches hourly weather via the [meteostat](https://dev.meteostat.net) API and
  caches it to disk; everything is also usable fully offline through a pluggable
  weather provider.

### The model

Everything is computed in **energy-per-day** space: for an interval with `d`
days, energy is modelled per day (`value / d`) against the average daily degree
days over the interval. Energy may be supplied as gross building energy or
already normalized by floor area. A continuous piecewise-linear temperature
response is then a baseload plus a sum of degree-day (hinge) terms:

```text
energy_per_day = baseload
               + sum_k  heating_slope_k * HDD(heating_balance_point_k)
               + sum_m  cooling_slope_m * CDD(cooling_balance_point_m)
```

This single form subsumes the classic ASHRAE Guideline 14 / CalTRACK families
(baseload-only, 3PH, 3PC, 4P, 5P) and extends to more pieces when configured.

For gross energy, set `energy_unit=EnergyUnit.KBTU` on `BuildingEnergyData` and
supply each `MeterInterval.value` as the total building kBtu for that interval.
No floor area is needed: fitted baseload is in kBtu/day, slopes are in
kBtu/day per unit of average daily degree days, and interval predictions are in
kBtu. The library preserves the supplied energy basis; it does not convert
between units or divide by floor area automatically. Serialized models retain
the unit along with their fit diagnostics.

## Installation

This project uses [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

## Quickstart

```python
from datetime import date

from weather_normalization import (
    BuildingEnergyData,
    DateInterval,
    EnergyUnit,
    FuelSeries,
    FuelType,
    GeoLocation,
    MeterInterval,
    TemperatureUnit,
    fit_building,
    normalize,
)

data = BuildingEnergyData(
    location=GeoLocation(latitude=42.36, longitude=-71.06, elevation_m=5),
    energy_unit=EnergyUnit.KBTU_PER_SQFT,
    temperature_unit=TemperatureUnit.FAHRENHEIT,
    fuels={
        FuelType.NATURAL_GAS: FuelSeries(
            intervals=[
                MeterInterval(start=date(2023, 1, 1), end=date(2023, 2, 1), value=3.1),
                MeterInterval(start=date(2023, 2, 1), end=date(2023, 3, 1), value=2.8),
                # ... at least a year of monthly readings ...
            ]
        )
    },
)

# Fit (fetches hourly weather from meteostat for the data's date span).
model = fit_building(data)

fitted = model.fuels[FuelType.NATURAL_GAS]
print("baseload", fitted.baseload)
print("segments", fitted.segments)
print("R^2", fitted.gof.r2, "CV(RMSE)%", fitted.gof.cvrmse)

# Normalize: predict energy for a reference set of (typically monthly) intervals.
reference_year = [
    DateInterval(start=date(2020, m, 1), end=date(2020, m + 1, 1)) for m in range(1, 12)
]
prediction = normalize(data, reference_year)
print(prediction.totals())
```

### Offline usage / bring-your-own weather

The whole pipeline runs without the network by passing any object implementing
the `WeatherProvider` protocol. `InMemoryWeatherProvider` serves a canonical
hourly frame (a timezone-naive `DatetimeIndex` plus a `temp_c` column):

```python
from weather_normalization import InMemoryWeatherProvider, build_weather_frame, fit_building

frame = build_weather_frame(times=hourly_index, temp_c=hourly_celsius)
model = fit_building(data, provider=InMemoryWeatherProvider(frame))
```

## Configuration

Fitting is controlled per fuel by `FuelModelConfig`, grouped into a
`BuildingConfig`:

```python
from weather_normalization import (
    BalancePointConfig,
    BalancePointMode,
    BuildingConfig,
    DegreeDayMethod,
    ElectricityEndUsePrior,
    FuelModelConfig,
    NoiseMode,
    SelectionCriterion,
    fit_building,
)

config = BuildingConfig(
    default=FuelModelConfig(
        balance_point=BalancePointConfig(mode=BalancePointMode.FREE, lower=50.0, upper=75.0),
        max_heating_breakpoints=1,
        max_cooling_breakpoints=1,
        degree_day_method=DegreeDayMethod.HOURLY,
        noise=NoiseMode.HETEROSCEDASTIC,
        selection_criterion=SelectionCriterion.AICC,
    )
)
model = fit_building(data, config)
```

Useful knobs:

- `balance_point.mode`: `FREE` (fit balance points) or `FIXED` (use `heating` /
  `cooling` values verbatim).
- `balance_point.shared`: for one-heating, one-cooling models, force a shared
  changepoint, force separate, or let selection decide (`None`).
- `allow_heating` / `allow_cooling`: restrict a fuel to one direction.
- `min/max_heating_breakpoints`, `min/max_cooling_breakpoints`: pin or bound the
  model complexity per direction.
- `noise`: `NONE`, `HOMOSCEDASTIC`, or `HETEROSCEDASTIC` (per active regime).
- `selection_criterion`: `AICC`, `BIC`, `ADJUSTED_R2`, or `CV_RMSE`.
- `BuildingConfig.electricity_end_use_prior`: default `NONE` preserves
  fuel-in-isolation model selection; `REQUIRE_HEATING_IF_NO_HEATING_FUEL`
  requires an electric heating term when no heating-only fuel is observed;
  `KNOWN_ALL_ELECTRIC` requires electric heating and cooling terms. These are
  hard structural requirements, applied after per-fuel configuration, and do
  not require nonzero fitted slopes. If no eligible model can be scored (for
  example, too few observations for AICc), fitting raises `ConfigurationError`
  instead of silently dropping required terms.

For monthly all-electric or electricity-only buildings with flat usage, the
selected model can be statistically ambiguous. Inspect
`fitted.identifiability.status` before interpreting a baseload-only electric fit:

- `low_confidence_flat`: the heuristic screen flags possible hidden weather response.
- `flat_identifiable`: the screen did not flag ambiguity among the eligible forms;
  this is not proof of absent weather sensitivity.
- `weather_selected`: selection favored a form containing weather terms; this
  does not establish that its slopes are nonzero or statistically significant.
- `weather_required`: configuration required weather terms, so the selected form
  cannot be used as evidence against a baseload-only alternative.
- `insufficient_observations` / `insufficient_weather_range`: the flat-profile
  screen could not be evaluated with adequate observations or weather variation.

The diagnostic is a heuristic, not a calibrated confidence statement. Its
two-sigma detectable-slope calculation treats fitted breakpoints as fixed and
examines weather columns individually, ignoring covariance and breakpoint
uncertainty. It uses a minimum degree-day range equivalent to 1°F, flags a
detectable seasonal swing above 10% of mean usage, and requires at least eight
observations to assess flat profiles. For AICc and BIC only, a score gap of at
most 10 also flags ambiguity when the detectable swing exceeds 5%. Adjusted R²
and CV(RMSE) use the 10% swing rule without the score-gap rule. These thresholds
are screening choices, not confidence levels. Diagnostics do not alter predictions.

## Prediction and uncertainty

```python
prediction = model.predict(reference_year, prediction_intervals=True, coverage=0.9)
for point in prediction.by_fuel[FuelType.NATURAL_GAS].points:
    print(point.start, point.predicted, point.lower, point.upper, point.regime)
```

Fitted models are plain Pydantic models, so they serialise cleanly:

```python
payload = model.model_dump_json()
restored = type(model).model_validate_json(payload)
```

## Diagnostics

`weather_normalization.plotting` provides energy-versus-temperature scatter plots,
time-series views of metered vs modeled use (with optional uncertainty bands),
combined dashboards, degree-day diagnostic panels (average daily HDD/CDD per month,
aligned with the fitted linear model), and a rich summary table:

```python
from weather_normalization import plotting

plotting.plot_building(model, data, provider=provider)
plotting.plot_building_timeseries(model, data, provider=provider, coverage=0.9)
plotting.plot_building_combined(model, data, provider=provider, coverage=0.9)
plotting.plot_building_diagnostic_combined(model, data, provider=provider, coverage=0.9)
print(plotting.summary_table(model))  # render with rich
```

Offline demo scripts (synthetic weather via `weather_normalization.synthetic`,
writes PNGs to `artifacts/demo/` when run from the repo root):

```bash
uv run python scripts/demo_timeseries_plot.py
uv run python scripts/demo_combined_plot.py
```

The `weather_normalization.synthetic` submodule (not re-exported from the package
root) builds deterministic hourly weather and example datasets for tests, demos,
and local experimentation.

## Development

```bash
uv run ruff check .     # lint
uv run pyright          # type-check
uv run pytest           # offline tests
uv run pytest -m network  # also run the live meteostat smoke test
```

## Roadmap

- Temperature/humidity interaction terms for cooling (the feature pipeline
  already carries hourly humidity through `IntervalTemperatures`).
