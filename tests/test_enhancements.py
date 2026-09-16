"""Behavioral regression checks for optional models and production diagnostics."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from weather_normalization import (
    BalancePointConfig,
    BalancePointMode,
    BootstrapConfig,
    BootstrapMethod,
    BuildingConfig,
    BuildingEnergyData,
    BuildingModel,
    DataQualityConfig,
    DataQualityWarning,
    DegreeDayMethod,
    EnergyUnit,
    FitWeighting,
    FuelModelConfig,
    FuelSeries,
    FuelType,
    InMemoryWeatherProvider,
    MeterInterval,
    QualityMode,
    ResponseForm,
    TemperatureUnit,
    ValidationStrategy,
    compare_reporting_period,
    estimate_uncertainty,
    evaluate,
    fit_building,
    month_intervals,
    validate_data,
)
from weather_normalization.fitting.changepoint import solve_coefficients
from weather_normalization.fitting.validation import fold_indices
from weather_normalization.models.energy import DateInterval
from weather_normalization.synthetic import LOCATION, meter_intervals, seasonal_weather
from weather_normalization.weather.degree_days import degree_days, resolve_interval_temperatures
from weather_normalization.weather.provider import MeteostatProvider


def fixture_data(*, years=2, quadratic=True, noise=0.0, unit=TemperatureUnit.FAHRENHEIT):
    intervals = [
        interval for year in range(2020, 2020 + years) for interval in month_intervals(year)
    ]
    weather = seasonal_weather(date(2020, 1, 1), date(2020 + years + 1, 1, 1))
    provider = InMemoryWeatherProvider(weather)
    temps = resolve_interval_temperatures(
        intervals, temperature_unit=TemperatureUnit.FAHRENHEIT, provider=provider, location=LOCATION
    )
    h = degree_days(temps, 58, heating=True, method=DegreeDayMethod.HOURLY)
    c = degree_days(temps, 70, heating=False, method=DegreeDayMethod.HOURLY)
    c2 = degree_days(temps, 70, heating=False, method=DegreeDayMethod.HOURLY, power=2)
    daily = 10 + 2 * h + 3 * c + (0.9 * c2 if quadratic else 0)
    daily += np.random.default_rng(42).normal(0, noise, len(intervals))
    data = BuildingEnergyData(
        location=LOCATION,
        energy_unit=EnergyUnit.KWH,
        temperature_unit=unit,
        fuels={FuelType.ELECTRICITY: FuelSeries(intervals=meter_intervals(intervals, daily))},
    )
    return data, provider, temps


def fixed_config(**kwargs):
    return BuildingConfig(
        default=FuelModelConfig(
            balance_point=BalancePointConfig(mode=BalancePointMode.FIXED, heating=58, cooling=70),
            **kwargs,
        )
    )


def test_quadratic_selection_recovery_roundtrip_and_moments():
    data, provider, temps = fixture_data()
    model = fit_building(data, fixed_config(cooling_response=ResponseForm.AUTO), provider=provider)
    fitted = model.fuels[FuelType.ELECTRICITY]
    assert fitted.baseload == pytest.approx(10)
    assert fitted.cooling_slopes == pytest.approx([3])
    assert fitted.segments[-1].quadratic_coefficient == pytest.approx(0.9)
    assert fitted.n_parameters == 4
    assert fitted.identifiability is not None
    assert "quadratic" in fitted.identifiability.selected_form
    assert fitted.identifiability.min_detectable_cooling_slope is None
    restored = BuildingModel.model_validate_json(model.model_dump_json())
    assert restored.model_dump() == model.model_dump()
    first = np.column_stack([
        degree_days(
            temps, s.balance_point, heating=s.kind == "heating", method=fitted.degree_day_method
        )
        for s in fitted.segments
    ])
    second = np.column_stack([
        degree_days(
            temps,
            s.balance_point,
            heating=s.kind == "heating",
            method=fitted.degree_day_method,
            power=2,
        )
        for s in fitted.segments
    ])
    with pytest.raises(ValueError, match="mean squared stress"):
        fitted.predict(temps.intervals, precomputed_degree_days=first)
    with pytest.warns(DataQualityWarning, match="Precomputed"):
        prediction = fitted.predict(
            temps.intervals, precomputed_degree_days=first, precomputed_squared_degree_days=second
        )
    np.testing.assert_allclose(
        [p.predicted for p in prediction.points],
        [bill.value for bill in data.fuels[FuelType.ELECTRICITY].intervals],
    )


def test_linear_default_and_auto_penalty():
    data, provider, _ = fixture_data(quadratic=False)
    default = fit_building(data, fixed_config(), provider=provider).fuels[FuelType.ELECTRICITY]
    auto = fit_building(
        data,
        fixed_config(heating_response=ResponseForm.AUTO, cooling_response=ResponseForm.AUTO),
        provider=provider,
    ).fuels[FuelType.ELECTRICITY]
    assert not any(s.quadratic for s in default.segments)
    assert not any(s.quadratic for s in auto.segments)
    assert default.baseload == pytest.approx(auto.baseload)


def test_free_quadratic_is_invariant_to_temperature_units():
    data, provider, _ = fixture_data()
    config = BuildingConfig(default=FuelModelConfig(cooling_response=ResponseForm.AUTO))
    fahrenheit = fit_building(data, config, provider=provider)
    celsius = fit_building(
        data.model_copy(update={"temperature_unit": TemperatureUnit.CELSIUS}),
        config,
        provider=provider,
    )
    ff, fc = fahrenheit.fuels[FuelType.ELECTRICITY], celsius.fuels[FuelType.ELECTRICITY]
    assert fc.cooling_breakpoints[0] == pytest.approx(
        (ff.cooling_breakpoints[0] - 32) * 5 / 9, abs=0.03
    )
    assert fc.segments[-1].quadratic_coefficient == pytest.approx(
        ff.segments[-1].quadratic_coefficient * (9 / 5) ** 2, rel=0.01
    )
    assert fc.fitted_total == pytest.approx(ff.fitted_total, rel=1e-4)


def test_hourly_second_moments_preserve_extreme_weather():
    interval = [DateInterval(start=date(2020, 1, 1), end=date(2020, 1, 2))]
    times = pd.date_range("2020-01-01", periods=24, freq="h")
    varying = pd.DataFrame({"temp_c": [10] * 12 + [30] * 12}, index=times)
    uniform = pd.DataFrame({"temp_c": [20] * 24}, index=times)
    a = resolve_interval_temperatures(
        interval, temperature_unit=TemperatureUnit.CELSIUS, temperatures=varying
    )
    b = resolve_interval_temperatures(
        interval, temperature_unit=TemperatureUnit.CELSIUS, temperatures=uniform
    )
    assert degree_days(a, 10, heating=False, method=DegreeDayMethod.HOURLY)[0] == 10
    assert degree_days(b, 10, heating=False, method=DegreeDayMethod.HOURLY)[0] == 10
    assert degree_days(a, 10, heating=False, method=DegreeDayMethod.HOURLY, power=2)[0] == 200
    assert degree_days(b, 10, heating=False, method=DegreeDayMethod.HOURLY, power=2)[0] == 100
    assert degree_days(a, 20, heating=False, method=DegreeDayMethod.HOURLY)[0] == 5
    assert degree_days(a, 20, heating=False, method=DegreeDayMethod.DAILY_MEAN)[0] == 0


def test_duration_weighting_and_linear_algebra_reference():
    matrix = np.array([[1, 0], [1, 2], [1, 5], [1, 8]], dtype=float)
    y = np.array([1, 2, 4, 9], dtype=float)
    weights = np.array([10, 30, 60, 30], dtype=float)
    expected = np.linalg.solve(
        matrix.T @ np.diag(weights) @ matrix, matrix.T @ np.diag(weights) @ y
    )
    np.testing.assert_allclose(
        solve_coefficients(matrix, y, nonnegative=False, weights=weights), expected
    )
    data, provider, _ = fixture_data()
    bills = [
        MeterInterval(start=date(2020, 1, 1), end=date(2020, 1, 11), value=1000),
        MeterInterval(start=date(2020, 1, 11), end=date(2020, 3, 11), value=600),
        MeterInterval(start=date(2020, 3, 11), end=date(2020, 4, 10), value=300),
    ]
    data = data.model_copy(update={"fuels": {FuelType.ELECTRICITY: FuelSeries(intervals=bills)}})
    with pytest.warns(DataQualityWarning):
        fitted = fit_building(
            data,
            fixed_config(allow_heating=False, allow_cooling=False, weighting=FitWeighting.DURATION),
            provider=provider,
        ).fuels[FuelType.ELECTRICITY]
    assert fitted.baseload == pytest.approx(19)
    assert fitted.total_error == pytest.approx(0, abs=1e-10)


def test_invalid_config_and_rank_deficient_candidates():
    with pytest.raises(ValueError, match="nonnegative"):
        FuelModelConfig(nonnegative=False, cooling_response=ResponseForm.AUTO)
    with pytest.raises(ValueError, match="one breakpoint"):
        FuelModelConfig(max_heating_breakpoints=2, heating_response=ResponseForm.QUADRATIC)
    with pytest.raises(ValueError, match="rank-deficient"):
        solve_coefficients(np.ones((4, 2)), np.ones(4), nonnegative=True)


def test_quality_validation_strict_sparse_weather_overlap_and_estimates():
    data, _, _ = fixture_data(years=1)
    bills = data.fuels[FuelType.ELECTRICITY].intervals
    sparse = pd.DataFrame(
        {"temp_c": [10] * 12}, index=pd.DatetimeIndex([bill.start for bill in bills])
    )
    provider = InMemoryWeatherProvider(sparse)
    with pytest.warns(DataQualityWarning, match="usable hourly"):
        reports = validate_data(data, provider=provider)
    assert max(reports[FuelType.ELECTRICITY].weather_coverage) < 0.002
    with pytest.raises(ValueError, match="Data quality"):
        validate_data(data, provider=provider, config=DataQualityConfig(mode=QualityMode.STRICT))
    with pytest.raises(ValueError, match="overlap"):
        FuelSeries(intervals=[bills[0], bills[0]])
    with pytest.raises(ValueError):
        MeterInterval(start=bills[0].start, end=bills[0].end, value=float("inf"))
    data.fuels[FuelType.ELECTRICITY].intervals[0].estimated = True
    with pytest.warns(DataQualityWarning):
        report = validate_data(data, provider=provider)[FuelType.ELECTRICITY]
    assert report.estimated_days == 31
    with pytest.raises(ValueError, match="unique"):
        resolve_interval_temperatures(
            bills, temperature_unit=data.temperature_unit, temperatures=pd.concat([sparse, sparse])
        )


@pytest.mark.parametrize(
    ("start", "end", "hours"), [("2020-03-08", "2020-03-09", 23), ("2020-11-01", "2020-11-02", 25)]
)
def test_daylight_saving_coverage(start, end, hours):
    times = pd.date_range(start, end, inclusive="left", freq="h", tz="America/New_York")
    provider = InMemoryWeatherProvider(pd.DataFrame({"temp_c": [10] * len(times)}, index=times))
    intervals = [DateInterval(start=date.fromisoformat(start), end=date.fromisoformat(end))]
    temps = resolve_interval_temperatures(
        intervals, temperature_unit=TemperatureUnit.CELSIUS, provider=provider, location=LOCATION
    )
    assert len(temps.hourly[0]) == hours
    assert temps.quality.weather_coverage == [1.0]


def test_cache_identity_and_december():
    a = MeteostatProvider(station_limit=2)
    b = MeteostatProvider(station_limit=3)
    assert a._cache_path(LOCATION) != b._cache_path(LOCATION)
    assert a._cache_path(LOCATION) != a._cache_path(
        LOCATION.model_copy(update={"timezone": "America/New_York"})
    )
    assert len(month_intervals(2020)) == 12
    assert sum(interval.days for interval in month_intervals(2020)) == 366
    assert month_intervals(2020)[-1].end == date(2021, 1, 1)


def test_evaluation_refits_training_only_and_comparison():
    data, provider, _ = fixture_data(quadratic=False)
    result = evaluate(
        data, fixed_config(), provider=provider, strategy=ValidationStrategy.LEAVE_ONE_YEAR_OUT
    )
    evaluated = result.by_fuel[FuelType.ELECTRICITY]
    assert len(evaluated.points) == 24
    assert all(model.n_observations == 12 for model in evaluated.fold_models)
    assert evaluated.metrics.daily_cvrmse is not None
    assert evaluated.metrics.daily_cvrmse < 1e-6
    changed = data.model_copy(deep=True)
    for bill in changed.fuels[FuelType.ELECTRICITY].intervals[:12]:
        bill.value *= 2
    other = evaluate(
        changed, fixed_config(), provider=provider, strategy=ValidationStrategy.LEAVE_ONE_YEAR_OUT
    )
    assert (
        evaluated.fold_models[0].model_dump()
        == other.by_fuel[FuelType.ELECTRICITY].fold_models[0].model_dump()
    )
    baseline = fit_building(data, fixed_config(), provider=provider)
    comparison = compare_reporting_period(
        baseline, data, provider=provider, notes=["No known operating changes."]
    )
    assert abs(comparison.by_fuel[FuelType.ELECTRICITY].difference) < 1e-6
    assert comparison.notes == ["No known operating changes."]


def test_bootstrap_reproducibility_joint_totals_and_residual_labels():
    data, provider, _ = fixture_data(quadratic=False, noise=1)
    targets = month_intervals(2022)
    settings = BootstrapConfig(replicates=20)
    config = fixed_config()
    result = estimate_uncertainty(
        data, targets, provider=provider, config=config, bootstrap=settings
    )
    repeated = estimate_uncertainty(
        data, targets, provider=provider, config=config, bootstrap=settings
    )
    assert result.model_dump() == repeated.model_dump()
    fuel = result.by_fuel[FuelType.ELECTRICITY]
    assert fuel.successful_replicates == 20
    assert sum(fuel.model_selection_frequencies.values()) == pytest.approx(1)
    mean, predictive = fuel.expected_consumption, fuel.predictive_consumption
    assert predictive.total.upper - predictive.total.lower > mean.total.upper - mean.total.lower
    assert predictive.total.lower != pytest.approx(sum(point.lower for point in predictive.points))
    assert predictive.annual_totals[2022].model_dump() == pytest.approx(
        predictive.total.model_dump()
    )
    fitted = fit_building(data, config, provider=provider)
    assert (
        fitted
        .predict(targets, provider=provider, prediction_intervals=True)
        .by_fuel[FuelType.ELECTRICITY]
        .uncertainty_method
        == "residual_noise"
    )
    with pytest.raises(ValueError, match="coverage"):
        fitted.predict(targets, provider=provider, coverage=1)
    with pytest.raises(ValueError, match="contiguous"):
        estimate_uncertainty(
            data, targets[::2], provider=provider, config=config, bootstrap=settings
        )
    independent = settings.model_copy(update={"method": BootstrapMethod.INDEPENDENT})
    assert estimate_uncertainty(
        data, targets[::2], provider=provider, config=config, bootstrap=independent
    ).by_fuel


def test_bootstrap_failure_threshold(monkeypatch):
    import weather_normalization.uncertainty as uncertainty

    data, provider, _ = fixture_data()

    def fail(*args, **kwargs):
        msg = "failed replicate"
        raise ValueError(msg)

    monkeypatch.setattr(uncertainty, "fit_fuel", fail)
    with pytest.raises(ValueError, match="refusing"):
        estimate_uncertainty(
            data,
            month_intervals(2022),
            provider=provider,
            config=fixed_config(),
            bootstrap=BootstrapConfig(replicates=20),
        )


@pytest.mark.parametrize(("quadratic_h", "quadratic_c"), [(True, False), (True, True)])
def test_heating_and_mixed_curvature_recovery(quadratic_h, quadratic_c):
    data, provider, temps = fixture_data(quadratic=False)
    h2 = degree_days(temps, 58, heating=True, method=DegreeDayMethod.HOURLY, power=2)
    c2 = degree_days(temps, 70, heating=False, method=DegreeDayMethod.HOURLY, power=2)
    for i, bill in enumerate(data.fuels[FuelType.ELECTRICITY].intervals):
        bill.value += bill.days * (0.4 * h2[i] * quadratic_h + 0.8 * c2[i] * quadratic_c)
    fitted = fit_building(
        data,
        fixed_config(heating_response=ResponseForm.AUTO, cooling_response=ResponseForm.AUTO),
        provider=provider,
    ).fuels[FuelType.ELECTRICITY]
    assert fitted.segments[0].quadratic_coefficient == pytest.approx(0.4)
    assert fitted.segments[1].quadratic_coefficient == pytest.approx(0.8 if quadratic_c else 0)
    for segment in fitted.segments:
        stress = np.linspace(0, 100, 100)
        response = segment.slope * stress + segment.quadratic_coefficient * stress**2
        assert (np.diff(response) >= 0).all()


def test_prediction_extrapolation_and_strict_completeness():
    data, provider, _ = fixture_data()
    model = fit_building(data, fixed_config(cooling_response=ResponseForm.AUTO), provider=provider)
    targets = month_intervals(2022)
    hot = seasonal_weather(date(2022, 1, 1), date(2023, 1, 1))
    hot["temp_c"] = 65
    with pytest.warns(DataQualityWarning, match="beyond training"):
        result = model.predict(targets, temperatures=hot).by_fuel[FuelType.ELECTRICITY]
    assert result.quality.outside_temperature_fraction == 1
    assert result.quality.outside_feature_intervals == list(range(12))
    model.fuels[FuelType.ELECTRICITY].quality_config.mode = QualityMode.STRICT
    sparse = hot.iloc[::48]
    with pytest.raises(ValueError, match="usable hourly"):
        model.predict(targets, temperatures=sparse)


def test_local_slicing_of_utc_custom_weather_and_invalid_timezone():
    local = LOCATION.model_copy(update={"timezone": "America/New_York"})
    times = pd.date_range("2020-03-07", "2020-03-10", freq="h", tz="UTC")
    provider = InMemoryWeatherProvider(pd.DataFrame({"temp_c": np.arange(len(times))}, index=times))
    frame = provider.hourly_weather(local, date(2020, 3, 8), date(2020, 3, 9))
    assert len(frame) == 23
    assert frame.index[0] == pd.Timestamp("2020-03-08", tz="America/New_York")
    assert frame.iloc[0].temp_c == 29
    with pytest.raises(ValueError, match="Unknown IANA"):
        type(LOCATION)(latitude=0, longitude=0, timezone="invalid/zone")


def test_fold_partitions_and_required_weather_candidate():
    data, provider, temps = fixture_data()
    for strategy in ValidationStrategy:
        partitions = fold_indices(temps, strategy, 3)
        tests = []
        for train, test in partitions:
            assert not set(train) & set(test)
            assert sorted(train + test) == list(range(24))
            if strategy == ValidationStrategy.BLOCKED:
                assert test == list(range(test[0], test[-1] + 1))
            tests.extend(test)
        assert sorted(tests) == list(range(24))
    for bill in data.fuels[FuelType.ELECTRICITY].intervals:
        bill.value = bill.days * 10
    fitted = fit_building(
        data,
        fixed_config(min_heating_breakpoints=1, heating_response=ResponseForm.QUADRATIC),
        provider=provider,
    ).fuels[FuelType.ELECTRICITY]
    assert fitted.segments[0].quadratic
    assert fitted.segments[0].quadratic_coefficient == pytest.approx(0, abs=1e-10)
    assert len(fitted.heating_breakpoints) == 1


def test_old_model_json_defaults_preserve_linear_predictions():
    data, provider, _ = fixture_data(quadratic=False)
    model = fit_building(data, fixed_config(), provider=provider)
    encoded = model.model_dump(mode="json")
    encoded["location"].pop("timezone")
    old = encoded["fuels"]["electricity"]
    for name in [
        "quality",
        "quality_config",
        "weather_support",
        "resolved_config",
        "weighting",
        "weighted_diagnostics",
        "mean_training_days",
        "observed_total",
        "fitted_total",
        "total_error",
    ]:
        old.pop(name)
    for segment in old["segments"]:
        segment.pop("quadratic")
        segment.pop("quadratic_coefficient")
    restored = BuildingModel.model_validate(encoded)
    assert (
        restored.predict(month_intervals(2022), provider=provider).totals()
        == model.predict(month_intervals(2022), provider=provider).totals()
    )


def test_constant_days_agree_for_both_stress_moments():
    times = pd.date_range("2020-01-01", "2020-02-01", freq="h", inclusive="left")
    frame = pd.DataFrame({"temp_c": np.repeat(np.linspace(5, 30, 31), 24)}, index=times)
    temps = resolve_interval_temperatures(
        month_intervals(2020)[:1], temperature_unit=TemperatureUnit.CELSIUS, temperatures=frame
    )
    for heating in [False, True]:
        for power in [1, 2]:
            assert degree_days(
                temps, 20, heating=heating, method=DegreeDayMethod.HOURLY, power=power
            ) == pytest.approx(
                degree_days(
                    temps, 20, heating=heating, method=DegreeDayMethod.DAILY_MEAN, power=power
                )
            )


def test_bootstrap_negative_pseudo_responses_are_not_clipped(monkeypatch):
    import weather_normalization.uncertainty as uncertainty

    data, provider, _ = fixture_data(quadratic=False)
    for i, bill in enumerate(data.fuels[FuelType.ELECTRICITY].intervals):
        bill.value = bill.days * (1000 if i == 0 else 0)
    minimum = []
    original = uncertainty.fit_fuel

    def record(temps, response, *args, **kwargs):
        minimum.append(response.min())
        return original(temps, response, *args, **kwargs)

    monkeypatch.setattr(uncertainty, "fit_fuel", record)
    with pytest.warns(DataQualityWarning):
        result = estimate_uncertainty(
            data,
            month_intervals(2022),
            provider=provider,
            config=fixed_config(allow_heating=False, allow_cooling=False),
            bootstrap=BootstrapConfig(replicates=20, method=BootstrapMethod.INDEPENDENT),
        )
    assert min(minimum) < 0
    assert result.by_fuel[FuelType.ELECTRICITY].successful_replicates == 20


def test_bootstrap_refits_free_balance_points(monkeypatch):
    import weather_normalization.uncertainty as uncertainty

    data, provider, _ = fixture_data(quadratic=False, noise=2)
    breakpoints = []
    original = uncertainty.fit_fuel

    def record(*args, **kwargs):
        fitted = original(*args, **kwargs)
        breakpoints.append(fitted.heating_breakpoints)
        return fitted

    monkeypatch.setattr(uncertainty, "fit_fuel", record)
    result = estimate_uncertainty(
        data,
        month_intervals(2022),
        provider=provider,
        config=BuildingConfig(default=FuelModelConfig()),
        bootstrap=BootstrapConfig(replicates=20),
    )
    assert len(breakpoints) == 20
    assert len({round(points[0], 4) for points in breakpoints if points}) > 1
    assert result.by_fuel[FuelType.ELECTRICITY].successful_replicates == 20
