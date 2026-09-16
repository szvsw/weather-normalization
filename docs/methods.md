# Monthly models, quality, evaluation, and uncertainty

The defaults remain hourly stress integration, linear weather responses,
unweighted daily-energy fitting, and warning-mode quality checks. `normalize()`
still fits metered data and predicts consumption under target weather. It does
not apply observed/predicted ratios or infer operational adjustments.

## Weather aggregation and the optional quadratic form

For each sample, let `h = max(T_H - T, 0)` and `c = max(T - T_C, 0)`.
For bill `i`, with `d_i` calendar days, the optional response is

```text
E_i / d_i = b + a_H mean(h)_i + q_H mean(h²)_i
              + a_C mean(c)_i + q_C mean(c²)_i
```

With `DegreeDayMethod.HOURLY`, moments are calculated at each observed hourly
instant, then averaged over the bill. With `DAILY_MEAN`, the temperature is first
averaged within each local day, moments are calculated from those daily means,
then averaged over the bill. On DST days, hourly averages use the actual 23 or 25
observations; daily aggregation weights each available local day equally.
Neither method squares the interval-average stress. Two bills with equal mean
stress can therefore have different quadratic consumption.

`FuelModelConfig.heating_response` and `.cooling_response` each accept `linear`,
`quadratic`, or `auto`. `auto` compares both forms independently, including mixed
forms. `quadratic` controls the form of a direction **if it is included**; use
`min_heating_breakpoints=1` or `min_cooling_breakpoints=1` to require that direction.
Fuel eligibility and building end-use priors still apply. Quadratic candidates
require nonnegative fitting, use one breakpoint per direction, and include both
linear and quadratic coefficients. Explicit quadratic/multiple-breakpoint
requirements are rejected. An `auto` search can compare a quadratic single
breakpoint with multiple *linear* breakpoints.

The convex response is an empirical approximation: a roughly linear thermal
load multiplied by an energy-input ratio increasing with stress produces linear
and quadratic terms. Actual equipment efficiency also depends on operating
temperatures and part load, as illustrated by the
[EnergyPlus chiller models](https://bigladdersoftware.com/epx/docs/25-2/engineering-reference/chillers.html).
The fitted curve is not an identified COP curve or an end-use disaggregation.

Each additional coefficient and fitted balance point is counted in AICc, BIC,
and adjusted-R² complexity penalties. CV selection uses held-out error and a
simpler-model tie break; it has no additional arbitrary numeric penalty.
Coefficient estimation scales columns internally and rejects rank-deficient
designs. Small score ties prefer fewer parameters. Rejected candidates and
boundary fits are reported. Linear slope-detectability heuristics are not applied
to a selected quadratic model; inspect selection scores, observed stress support,
and bootstrap selection frequencies instead.

Models store `resolved_config`, `weather_support`, `quality`, and
`weighted_diagnostics`. A segment's `slope` retains its linear meaning and
`quadratic_coefficient` defaults to zero when reading old JSON. With energy in
kWh and temperature in °F, their units are kWh/day/°F and kWh/day/°F². Converting
to °C multiplies the respective coefficients by 9/5 and (9/5)². The package
preserves the supplied energy basis; gross kWh, gross kBtu, and area-normalized
units require explicit conversion by the caller.

For precomputed prediction, first moments have shape `(intervals, segments)` in
the saved segment order. Quadratic models additionally require
`precomputed_squared_degree_days` with the same shape, containing independently
calculated **mean squared stress**, not squared first moments. This route cannot
check hourly coverage or temperature support and says so in its quality report.

## Input quality and timezone conventions

```python
from weather_normalization import (
    BuildingConfig, DataQualityConfig, QualityMode, validate_data, fit_building,
)

reports = validate_data(data, provider=provider)
strict = BuildingConfig(data_quality=DataQualityConfig(mode=QualityMode.STRICT))
model = fit_building(data, strict, provider=provider)
```

Invalid dates, duplicate/overlapping bills within a fuel, non-finite energy,
invalid/duplicate weather instants, and bills without usable weather are errors.
Energy must be nonnegative. Weather follows an hourly grid; missing hours are
permitted and reported. NaN/infinite temperatures are not usable observations.

The default completeness thresholds are 90% usable hourly weather per interval,
a baseline span of at least 365 days, and at most 37 unmetered days within the
span. Missing calendar quarters are reported separately. Strict mode rejects
completeness failures; warning mode averages available weather and reports the
limitation. Missing days are never silently imputed, and bills are never dropped.
The 37-day allowance is applied to the supplied baseline span, not prorated for
multi-year data. These checks are informed by
[CalTRACK billing requirements](https://docs.caltrack.org/en/latest/methods.html),
but this package is not a CalTRACK implementation.

`MeterInterval(estimated=True, ...)` marks an estimated bill. Its days are
reported without automatically merging it with adjacent bills. Unusual durations
(outside 25–35 days), possible daily-use outliers, residual autocorrelation,
and residual time trends are advisory. They do not prove a meter error or
operational change. Python warnings can be filtered using `DataQualityWarning`;
the structured reports remain available in model and prediction JSON.

Supply `GeoLocation(timezone="America/New_York", ...)` when known. Meteostat
otherwise resolves the nearest station's timezone, failing clearly if no timezone
is available. Fetching and interpolation use UTC; conversion to local time occurs
before local billing-date slicing. Cache version 2 separates timezone, coordinates,
station count, and requested parameters from older ambiguous caches. Provenance
records the available source, station IDs, timezone, and filling information.
Meteostat interpolation/filling does not expose per-value origins here, so usable
coverage must not be interpreted as the fraction of independently measured values.

Custom aware frames retain unique instants across repeated autumn hours. When a
location timezone is supplied, frames are converted to it. Otherwise the frame's
timezone defines its local billing days. Existing naive custom frames mean local
time supplied by the caller; the library cannot reconstruct missing DST metadata.

## Duration weights and held-out evaluation

`FitWeighting.DURATION` minimizes `sum(w_i * residual_daily_i²)`, with
`w_i = d_i / mean(training_days)`. This corresponds to daily-average error variance
inversely proportional to duration; it is an assumption, not a universal property
of billing data. Weights are used for coefficient/breakpoint fitting, candidate
scores, inner CV, and residual scale. Prediction uses the saved training mean
duration when scaling residual noise for new bills.

Existing `gof` values retain unweighted daily definitions. Weighted statistics are
separate, and `observed_total`, `fitted_total`, and `total_error` reveal aggregate
bias. The total error sign is predicted minus observed. Training CV(RMSE) uses
residual degrees of freedom; held-out metrics divide by the number of predictions.

```python
from weather_normalization import ValidationStrategy, evaluate

evaluation = evaluate(
    data, config, provider=provider,
    strategy=ValidationStrategy.LEAVE_ONE_YEAR_OUT,
)
electricity = evaluation.by_fuel[FuelType.ELECTRICITY]
print(electricity.metrics)
```

`evaluate()` refits balance points and repeats model selection using each outer
training fold only. It returns held-out points, per-fold models, and prediction
quality. Interleaved folds remain available; `BLOCKED` uses contiguous test blocks,
and `LEAVE_ONE_YEAR_OUT` holds out each start-date calendar year. At least eight
training bills are required per fold; blocked/year evaluation also requires
training observations in all four calendar quarters. The configured quality
policy still applies; strict mode can reject a gappy CV training subset.

Daily CV(RMSE), daily bias, interval-total RMSE, total error, and calendar-year
errors are distinct. Annual summaries group intervals by **start year** and do
not annualize incomplete years or split cross-year bills. For a forward-in-time
experiment, fit the earlier period directly and compare to a later period:
blocked/year cross-validation can train on dates after its held-out fold.

Predictions report the fraction of supplied usable hourly temperatures beyond
the training min/max and indices of bills whose fitted stress features exceed
training ranges. Extrapolation warns and leaves predictions unchanged. Polynomial
extrapolation can become steep; inspect this report before relying on such results.

## Two kinds of uncertainty

`model.predict(..., prediction_intervals=True, coverage=0.9)` preserves the fast
existing behavior: residual-noise bands, with metadata and plot labels identifying
the method. These bands exclude fitted-parameter/model-selection uncertainty and
retain the existing zero lower-bound truncation. Coverage must lie strictly
between zero and one.

```python
from weather_normalization import BootstrapConfig, estimate_uncertainty, month_intervals

uncertainty = estimate_uncertainty(
    data, month_intervals(2025), config=config, provider=provider,
    bootstrap=BootstrapConfig(replicates=200, coverage=0.9, seed=0),
)
fuel = uncertainty.by_fuel[FuelType.ELECTRICITY]
print(fuel.expected_consumption.total)
print(fuel.predictive_consumption.total)
```

The fixed-design residual bootstrap fits the original bills once, then centers
and standardizes residuals under the selected duration weights and pooled or
active-regime noise model. It generates pseudo-responses on the original daily
scale and refits coefficients, balance points, and candidate selection for every
replicate. Internal pseudo-responses may be negative and are not clipped or
passed through public meter-record validation.

- **Expected-consumption bounds** summarize variation in the fitted response
  under the supplied reference weather.
- **Predictive-consumption bounds** additionally simulate a separate residual
  path under the fitted noise assumptions. Draws are not clipped.

The default moving-block method uses three consecutive intervals and requires
contiguous monthly training and target bills (25–35 days), with at least two
training blocks. Explicit `BootstrapMethod.INDEPENDENT` is required for other
interval patterns; it assumes exchangeable standardized residuals. Training sets
with fewer than 24 observations are flagged as weak support. `NoiseMode.NONE`
cannot supply bootstrap uncertainty. Fewer than 90% successful requested refits
causes an error instead of reported bounds.

Annual/target totals sum each jointly generated path **before** taking quantiles.
Never add marginal monthly bounds. Results retain method, coverage, seed,
success/failure counts, model-selection frequencies, and quality separately from
ordinary model JSON. No raw training data or ensembles are saved there. There is
no cross-fuel aggregate uncertainty without a joint covariance model.

These are empirical percentile bounds conditional on supplied weather and an
unchanged building relationship. They omit climate, occupancy, and equipment-change
uncertainty. Short samples, model selection, variance estimation, and serial
dependence can produce undercoverage. See the measured synthetic coverage in the
[validation report](validation-results.md), rather than interpreting nominal 90%
as a guaranteed calibration claim.

## Reporting-period comparison

```python
from weather_normalization import compare_reporting_period

comparison = compare_reporting_period(
    model, reporting_data, provider=provider,
    notes=["Occupancy schedule changed in July; no adjustment applied."],
)
```

The helper predicts the saved baseline for the reporting bills, returns observed
and predicted totals and their difference (baseline minus observed), and preserves
quality/extrapolation diagnostics and caller notes. It requires matching location
and energy units. It does not refit, adjust operations, or establish causal retrofit
savings. Reference-weather normalization is unchanged.
