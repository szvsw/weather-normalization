# Validation results — 16 September 2026

## Reproduction

Default offline checks:

```bash
uv run pytest
uv run ruff check . --no-fix
uv run pyright
```

Opt-in checks and benchmarks:

```bash
uv run pytest -m network
uv run python benchmarks/bdg2.py --download
uv run python benchmarks/uncertainty_coverage.py --trials 60 --replicates 200
```

Downloads, per-meter results, exclusions, manifests, and generated figures go to
ignored `artifacts/benchmark/` and `artifacts/verification/` directories. They are
not part of default pytest and are not required to install the package. On the
verification host the uv console-script trampoline failed for pytest/pyright;
the same environment's `python -m pytest` and `python -m pyright` worked.

## Building Data Genome 2

Source: [BDG2](https://github.com/buds-lab/building-data-genome-project-2), revision
`9b97ccbe90096aff42ed4fd6493bf7ae692d7118`, raw electricity, metadata, and supplied
weather files. The benchmark fits 2016's twelve monthly totals and evaluates 2017.
It does not tune settings using 2017 prediction errors.

Selection requires complete finite nonnegative hourly energy, a positive total
every month, and at least 90% usable weather every month of both years. No energy
or weather is additionally imputed. Zero hours are retained within otherwise
complete positive-total months; completeness cannot establish their validity.
The source's local naive timestamps are retained, without reconstructing DST.
Some site coordinates are anonymized or missing; the in-memory provider supplies
the explicitly matched site's weather and does not use coordinates.

There were 325 eligible electricity meters across five sites. The deterministic
site/building round robin selected 24: Eagle 6, Fox 1, Hog 6, Lamb 6, Robin 5.
Excluded meters: 1,071 incomplete energy, 135 insufficient site weather, and 47
negative energy or zero monthly totals. Three sites failed weather completeness.
The complete identifier and exclusion lists and file hashes are in the generated
manifest. Selection is never based on model performance.

| Aggregation | Weighting | Median held-out daily CV(RMSE) | Median annual bias | Median absolute annual bias | Linear runtime / auto runtime |
|---|---|---:|---:|---:|---:|
| Hourly | None | 23.97% | +2.83% | 16.91% | 3.34 / 14.00 s |
| Hourly | Duration | 23.90% | +2.76% | 16.80% | 3.53 / 14.24 s |
| Daily mean | None | 23.96% | +2.93% | 16.87% | 2.76 / 11.14 s |
| Daily mean | Duration | 23.89% | +2.86% | 16.77% | 2.74 / 11.09 s |

Each row represents 24 meters. Every linear result matched the corresponding
`auto` result: **zero quadratic selections in 96 auto fits**. Across those fits,
52 selected baseload only, 32 cooling only, and 12 heating only. This is consistent
with a strong AICc complexity penalty for twelve training bills. It does not
establish that these buildings lack nonlinear behavior or that curvature is never
useful with longer baselines. Runtime totals are measured fitting-plus-prediction
time for all 24 meters, exclude download/preparation, and are host-specific.
All 192 fits/predictions took approximately 63 seconds in total.

The differences between aggregation/weighting choices are small in this sample.
Annual absolute errors remain material; completeness screening does not guarantee
stationary building operations. These results support keeping quadratic search
optional, not a claim of superior performance on this bounded sample.

Source SHA-256 hashes:

```text
metadata.csv     992d0b29f24f96ad4332bc4dbb534b7bdd7dd2689aad093f94e93068ecddca02
weather.csv      a8189f1c6acdf3b9933a9e6354b8e7c1278cd56a7075929623a17565d44f04bd
electricity.csv  039d909d8981e2d69eaeb366144e6ab7e84fa5e7e216aee42bddd95384a66418
```

## Synthetic bootstrap coverage

Sixty independently generated records per scenario; 36 training months and twelve
reference months; 200 refits per record; nominal 90% percentile bounds. Seed
`20260916` generates experiments and the trial number seeds each bootstrap.
Weather and the linear-heating/quadratic-cooling relationship are known. Balance
points are fixed at the known truth in this bounded experiment; linear/quadratic
forms are reselected in each replicate. Free-breakpoint behavior is separately
tested, but its additional uncertainty is not validated by this coverage table.

| Known error process | Resampling / noise assumption | Annual expected coverage | Annual predictive coverage | Monthly predictive coverage |
|---|---|---:|---:|---:|
| Independent Gaussian | Independent / pooled | 90.0% | 90.0% | 89.7% |
| Regime- and duration-dependent variance | Independent / regime variance, duration weights | 88.3% | 81.7% | 87.4% |
| AR(1), correlation 0.6 | Three-interval moving blocks / pooled | 73.3% | 78.3% | 86.1% |

All 180 experiments produced bounds; no replicate fits failed. The experiment
performed 36,000 bootstrap refits and took approximately 249 seconds. With only
60 records, one annual success changes estimated coverage by 1.67 percentage
points; at true coverage 90%, Monte Carlo standard error is about 3.9 percentage
points. Monthly outcomes within a record are dependent and should not be treated
as 720 independent trials.

**Undercoverage is a limitation, especially for correlated errors.** A fixed
three-month block cannot guarantee adequate representation of long dependence,
and finite-sample regime variance estimates add uncertainty. These are conditional
empirical bands, not guaranteed 90% intervals. Do not use this experiment to claim
calibrated coverage for all buildings, free-breakpoint searches, operational
changes, or future climate. The settings are exposed so assumptions can be
examined; no setting was tuned to make these reported trials pass.

## Functional and integration checks

The final offline run passed **77 tests** (55 existing plus 22 new), and the live
network smoke test passed separately. Ruff lint, formatting, Pyright, and whitespace
checks passed. The offline suite emits 18 intentional input/advisory quality
warnings on its synthetic edge cases, with no plot-layout warnings.

Regression checks cover unchanged default linear predictions and old JSON,
Fahrenheit/Celsius equivalence, quadratic recovery for heating/cooling/mixed forms,
nonnegative monotone responses, first versus second stress moments, required terms,
rank deficiency, model penalties, unequal-duration fitting, and aggregate errors.
Quality checks exercise sparse weather, duplicate/overlapping readings, estimates,
leap years, local dates, and both daylight-saving transitions. Evaluation checks
verify fold partitioning and training-only fitting. Bootstrap checks verify seed
reproducibility, failure refusal, joint totals, and distinct uncertainty labels.

The live Meteostat smoke test retrieved 71 local hourly observations over
12–14 March 2022 in America/New_York, including the spring transition. A fresh
provider reloaded an identical timezone-aware frame and provenance from Parquet.

Representative linear and quadratic time-series/response and degree-day diagnostic
figures were rendered and visually inspected. Layouts allocate room for each
segment; the former nested-grid `tight_layout` warnings are removed. Temperature
response plots distinguish the constant-temperature curve from actual modeled
bills, since nonlinear averaging makes their positions differ. Existing residual
bands are explicitly labeled residual-noise bands.
