"""Model selection: choose the best change-point structure for a fuel.

Candidate structures are enumerated within the configured breakpoint ranges and
balance-point policy, fitted, and ranked by an information criterion (AICc/BIC),
adjusted R-squared, or cross-validated CV(RMSE). The conservative defaults mean
the search starts from the simplest forms and only adds complexity when the
criterion justifies it. The winning fit is assembled into a serializable
:class:`FittedFuelModel` together with its goodness-of-fit and noise model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product

import numpy as np

from weather_normalization.exceptions import ConfigurationError, InsufficientDataError
from weather_normalization.fitting.changepoint import (
    ChangePointFit,
    ModelSpec,
    fit_fixed,
    fit_free,
)
from weather_normalization.fitting.noise import estimate_noise
from weather_normalization.fitting.validation import fold_indices, precision_weights
from weather_normalization.models.config import (
    BalancePointMode,
    FitWeighting,
    FuelModelConfig,
    ResponseForm,
    SelectionCriterion,
)
from weather_normalization.models.energy import EnergyUnit, FuelType, TemperatureUnit
from weather_normalization.models.fitted import (
    FitCandidateDiagnostic,
    FittedFuelModel,
    GoodnessOfFit,
    Segment,
    SegmentKind,
    WeatherIdentifiabilityDiagnostic,
    WeatherIdentifiabilityStatus,
)
from weather_normalization.models.quality import WeatherSupport
from weather_normalization.weather.degree_days import (
    FloatArray,
    IntervalTemperatures,
    build_design_matrix,
    classify_regimes,
)

#: Smallest variance used inside the log-likelihood, to avoid ``log(0)``.
_MIN_VARIANCE = 1e-12
#: Minimum number of observations required to fit any model.
_MIN_OBSERVATIONS = 2
_MIN_DIAGNOSTIC_OBSERVATIONS = 8
#: Minimum range of average daily degree days, expressed in Fahrenheit.
_MIN_WEATHER_RANGE_F = 1.0
_DETECTABILITY_Z = 2.0
_LOW_CONFIDENCE_SCORE_GAP = 10.0
_LOW_CONFIDENCE_SWING_PCT = 10.0
_CLOSE_MODEL_SWING_PCT = 5.0


@dataclass(frozen=True)
class ScoredFit:
    """A fitted candidate together with its score and goodness of fit.

    Attributes:
        fit (ChangePointFit): The fitted change-point model.
        gof (GoodnessOfFit): Goodness-of-fit statistics.
        score (float): Selection score; lower is always better.
    """

    fit: ChangePointFit
    gof: GoodnessOfFit
    score: float
    identifiability: WeatherIdentifiabilityDiagnostic | None = None


def _direction_counts(
    breakpoint_range: tuple[int, int],
    *,
    fixed: bool,
    has_fixed_value: bool,
    direction: str,
) -> list[int]:
    """Return the candidate breakpoint counts for one direction.

    Args:
        breakpoint_range (tuple[int, int]): Inclusive ``(min, max)`` counts.
        fixed (bool): Whether the balance-point mode is fixed.
        has_fixed_value (bool): Whether a fixed value is available.
        direction (str): ``"heating"`` or ``"cooling"`` (for error messages).

    Returns:
        list[int]: Candidate counts to consider.

    Raises:
        ConfigurationError: If a fixed value is required but missing.
    """
    low, high = breakpoint_range
    if not fixed:
        return list(range(low, high + 1))
    if not has_fixed_value:
        if low > 0:
            msg = f"A fixed {direction} balance point is required but was not provided."
            raise ConfigurationError(msg)
        return [0]
    return list(range(low, min(high, 1) + 1))


def _enumerate_specs(config: FuelModelConfig) -> list[ModelSpec]:
    """Enumerate the candidate model structures permitted by a configuration.

    Args:
        config (FuelModelConfig): The fuel configuration.

    Returns:
        list[ModelSpec]: Candidate structures to fit and rank.
    """
    fixed = config.balance_point.mode == BalancePointMode.FIXED
    heating_counts = _direction_counts(
        config.heating_breakpoint_range(),
        fixed=fixed,
        has_fixed_value=config.balance_point.heating is not None,
        direction="heating",
    )
    cooling_counts = _direction_counts(
        config.cooling_breakpoint_range(),
        fixed=fixed,
        has_fixed_value=config.balance_point.cooling is not None,
        direction="cooling",
    )

    if config.balance_point.shared is None:
        shared_options = (False, True)
    else:
        shared_options = (config.balance_point.shared,)

    specs: list[ModelSpec] = []
    for n_heating in heating_counts:
        for n_cooling in cooling_counts:
            if not fixed and n_heating == 1 and n_cooling == 1:
                specs.extend(
                    ModelSpec(n_heating, n_cooling, shared=shared) for shared in shared_options
                )
            else:
                specs.append(ModelSpec(n_heating, n_cooling, shared=False))
    expanded = []
    for spec in specs:

        def choices(form: ResponseForm, count: int) -> tuple[bool, ...]:
            if count != 1 or form == ResponseForm.LINEAR:
                return (False,)
            return (False, True) if form == ResponseForm.AUTO else (True,)

        for qh, qc in product(
            choices(config.heating_response, spec.n_heating),
            choices(config.cooling_response, spec.n_cooling),
        ):
            expanded.append(ModelSpec(spec.n_heating, spec.n_cooling, spec.shared, qh, qc))
    return expanded


def _fit_spec(
    interval_temps: IntervalTemperatures,
    target: FloatArray,
    spec: ModelSpec,
    config: FuelModelConfig,
) -> ChangePointFit:
    """Fit a single candidate structure.

    Args:
        interval_temps (IntervalTemperatures): Pre-computed temperatures.
        target (FloatArray): Daily energy observations.
        spec (ModelSpec): The structure to fit.
        config (FuelModelConfig): The fuel configuration.

    Returns:
        ChangePointFit: The fitted candidate.
    """
    balance_point = config.balance_point
    method = config.degree_day_method
    nonnegative = config.nonnegative
    weights = precision_weights(interval_temps, config.weighting)

    if balance_point.mode == BalancePointMode.FIXED:
        heating = (
            [balance_point.heating]
            if spec.n_heating >= 1 and balance_point.heating is not None
            else []
        )
        cooling = (
            [balance_point.cooling]
            if spec.n_cooling >= 1 and balance_point.cooling is not None
            else []
        )
        return fit_fixed(
            interval_temps,
            target,
            heating,
            cooling,
            method=method,
            nonnegative=nonnegative,
            spec=spec,
            weights=weights,
        )

    if spec.n_free_breakpoints == 0:
        return fit_fixed(
            interval_temps,
            target,
            [],
            [],
            method=method,
            nonnegative=nonnegative,
            spec=spec,
            weights=weights,
        )

    return fit_free(
        interval_temps,
        target,
        spec,
        lower=float(balance_point.lower if balance_point.lower is not None else 50),
        upper=float(balance_point.upper if balance_point.upper is not None else 75),
        step=float(balance_point.step if balance_point.step is not None else 1),
        method=method,
        nonnegative=nonnegative,
        enforce_order=config.enforce_heating_le_cooling,
        weights=weights,
    )


def _goodness_of_fit(fit: ChangePointFit, target: FloatArray) -> GoodnessOfFit:
    """Compute goodness-of-fit statistics for a fitted candidate.

    Args:
        fit (ChangePointFit): The fitted candidate.
        target (FloatArray): Daily energy observations.

    Returns:
        GoodnessOfFit: The statistics (including ASHRAE CV(RMSE) and NMBE).
    """
    n = int(target.size)
    k = fit.n_free_parameters
    mean = float(target.mean())
    total_sum_squares = float(((target - mean) ** 2).sum())
    residual_dof = max(n - k, 1)

    r2 = 1.0 - fit.rss / total_sum_squares if total_sum_squares > 0 else 0.0
    adjusted_r2 = 1.0 - (1.0 - r2) * (n - 1) / (n - k) if n - k > 0 else r2
    rmse = math.sqrt(fit.rss / residual_dof)
    cvrmse = 100.0 * rmse / mean if mean > 0 else math.inf
    nmbe = 100.0 * float(fit.residuals.sum()) / (residual_dof * mean) if mean > 0 else math.inf

    return GoodnessOfFit(
        r2=r2,
        adjusted_r2=adjusted_r2,
        rmse=rmse,
        cvrmse=cvrmse,
        nmbe=nmbe,
        rss=fit.rss,
        n_observations=n,
        n_parameters=k,
    )


def _cv_rmse(
    interval_temps: IntervalTemperatures,
    target: FloatArray,
    spec: ModelSpec,
    config: FuelModelConfig,
) -> float:
    """Compute the cross-validated CV(RMSE) for a structure.

    Args:
        interval_temps (IntervalTemperatures): Pre-computed temperatures.
        target (FloatArray): Daily energy observations.
        spec (ModelSpec): The structure to cross-validate.
        config (FuelModelConfig): The fuel configuration.

    Returns:
        float: Out-of-sample CV(RMSE) in percent, or infinity if not estimable.
    """
    minimum_train = spec.n_coefficients + spec.n_free_breakpoints + 1
    errors: list[float] = []
    test_weights: list[float] = []
    for train_indices, test_indices in fold_indices(
        interval_temps, config.cv_strategy, config.cv_folds
    ):
        if len(train_indices) < minimum_train:
            return math.inf
        train = interval_temps.select(train_indices)
        try:
            fitted = _fit_spec(train, target[train_indices], spec, config)
        except ValueError:
            return math.inf
        test = interval_temps.select(test_indices)
        design = build_design_matrix(
            test,
            fitted.heating_breakpoints,
            fitted.cooling_breakpoints,
            method=config.degree_day_method,
            quadratic_heating=spec.quadratic_heating,
            quadratic_cooling=spec.quadratic_cooling,
        )
        errors.extend(((target[test_indices] - design @ fitted.coefficients()) ** 2).tolist())
        weights = (
            test.days / train.days.mean()
            if config.weighting == FitWeighting.DURATION
            else np.ones(test.n)
        )
        test_weights.extend(weights.tolist())
    mean = float(np.average(target, weights=precision_weights(interval_temps, config.weighting)))
    return (
        100 * math.sqrt(float(np.average(errors, weights=test_weights))) / mean
        if mean > 0
        else math.inf
    )


def _score(
    fit: ChangePointFit,
    gof: GoodnessOfFit,
    interval_temps: IntervalTemperatures,
    target: FloatArray,
    config: FuelModelConfig,
) -> float:
    """Score a fitted candidate so that lower is better.

    Args:
        fit (ChangePointFit): The fitted candidate.
        gof (GoodnessOfFit): Its goodness-of-fit statistics.
        interval_temps (IntervalTemperatures): Pre-computed temperatures.
        target (FloatArray): Daily energy observations.
        config (FuelModelConfig): The fuel configuration.

    Returns:
        float: The selection score (lower is better); ``inf`` if infeasible.
    """
    n = int(target.size)
    k = fit.n_free_parameters
    if k >= n:
        return math.inf

    variance = max(fit.weighted_rss / n, _MIN_VARIANCE)
    log_likelihood_term = n * math.log(variance)
    criterion = config.selection_criterion

    if criterion == SelectionCriterion.AICC:
        if n - k - 1 <= 0:
            return math.inf
        return log_likelihood_term + 2 * k + (2 * k * (k + 1)) / (n - k - 1)
    if criterion == SelectionCriterion.BIC:
        return log_likelihood_term + k * math.log(n)
    if criterion == SelectionCriterion.ADJUSTED_R2:
        weights = precision_weights(interval_temps, config.weighting)
        mean = float(np.average(target, weights=weights))
        tss = float(np.sum(weights * (target - mean) ** 2))
        return -(1 - fit.weighted_rss / tss * (n - 1) / (n - k)) if tss > 0 else 0.0
    return _cv_rmse(interval_temps, target, fit.spec, config)


def _form_label(fit: ChangePointFit) -> str:
    """Return a compact description of a candidate form."""
    n_heating = len(fit.heating_breakpoints)
    n_cooling = len(fit.cooling_breakpoints)
    if n_heating == 0 and n_cooling == 0:
        return "baseload-only"
    parts: list[str] = []
    if n_heating:
        parts.append(f"{n_heating} heating" + (" quadratic" if fit.spec.quadratic_heating else ""))
    if n_cooling:
        parts.append(f"{n_cooling} cooling" + (" quadratic" if fit.spec.quadratic_cooling else ""))
    label = ", ".join(parts)
    if fit.spec.is_shared_pair:
        label = f"{label} (shared)"
    return label


def _is_weather_fit(fit: ChangePointFit) -> bool:
    """Return whether a candidate includes any weather-response segment."""
    return bool(fit.heating_breakpoints or fit.cooling_breakpoints)


def _candidate_diagnostic(candidate: ScoredFit, *, selected: ScoredFit) -> FitCandidateDiagnostic:
    """Build a serializable diagnostic row for one candidate."""
    fit = candidate.fit
    return FitCandidateDiagnostic(
        form=_form_label(fit),
        n_heating=len(fit.heating_breakpoints),
        n_cooling=len(fit.cooling_breakpoints),
        shared=fit.spec.is_shared_pair,
        n_parameters=fit.n_free_parameters,
        score=candidate.score,
        rss=fit.rss,
        r2=candidate.gof.r2,
        cvrmse=candidate.gof.cvrmse,
        selected=candidate is selected,
    )


def _penalty_term(
    n: int,
    k: int,
    criterion: SelectionCriterion,
) -> float | None:
    """Return the non-likelihood penalty for IC-style selection criteria."""
    if criterion == SelectionCriterion.AICC:
        if n - k - 1 <= 0:
            return None
        return 2 * k + (2 * k * (k + 1)) / (n - k - 1)
    if criterion == SelectionCriterion.BIC:
        return k * math.log(n)
    return None


def _required_rss_reduction_pct(
    *,
    baseline: ScoredFit | None,
    weather: ScoredFit | None,
    n: int,
    criterion: SelectionCriterion,
) -> float | None:
    """Estimate RSS reduction needed for a weather form to beat baseload."""
    if baseline is None or weather is None or baseline.fit.weighted_rss <= 0.0:
        return None
    penalty = _penalty_term(n, weather.fit.n_free_parameters, criterion)
    if penalty is None:
        return None
    required_rss = n * math.exp((baseline.score - penalty) / n)
    reduction = 100.0 * (1.0 - required_rss / baseline.fit.weighted_rss)
    return max(0.0, min(100.0, reduction))


def _achieved_rss_reduction_pct(
    baseline: ScoredFit | None, weather: ScoredFit | None
) -> float | None:
    """Return RSS reduction of the best weather candidate versus baseload."""
    if baseline is None or weather is None or baseline.fit.weighted_rss <= 0.0:
        return None
    reduction = 100.0 * (1.0 - weather.fit.weighted_rss / baseline.fit.weighted_rss)
    return max(0.0, min(100.0, reduction))


def _detectable_slopes(
    *,
    interval_temps: IntervalTemperatures,
    target: FloatArray,
    baseline: ScoredFit | None,
    weather: ScoredFit | None,
    config: FuelModelConfig,
    temperature_unit: TemperatureUnit,
) -> tuple[float | None, float | None, float | None, bool]:
    """Approximate detectable slope and swing for a weather candidate.

    This is a deliberately simple two-sigma screening calculation. It treats the
    best weather candidate's degree-day columns as fixed and asks how large a
    slope would need to be to stand out against the baseload residual scale.
    Columns are considered individually; covariance and breakpoint uncertainty
    are not included, so this is not a calibrated confidence interval.
    """
    if weather is None or weather.fit.spec.quadratic_heating or weather.fit.spec.quadratic_cooling:
        return None, None, None, False

    noise_source = baseline if baseline is not None else weather
    weights = precision_weights(interval_temps, config.weighting)
    sigma = math.sqrt(
        noise_source.fit.weighted_rss / max(target.size - noise_source.fit.n_free_parameters, 1)
    )
    mean = float(np.average(target, weights=weights))
    design = build_design_matrix(
        interval_temps,
        weather.fit.heating_breakpoints,
        weather.fit.cooling_breakpoints,
        method=config.degree_day_method,
    )
    weather_matrix = design[:, 1:]
    if weather_matrix.size == 0:
        return None, None, None, False

    heating_count = len(weather.fit.heating_breakpoints)
    minimum_range = _MIN_WEATHER_RANGE_F * (
        5.0 / 9.0 if temperature_unit == TemperatureUnit.CELSIUS else 1.0
    )
    values: list[tuple[str, float, float]] = []
    for index in range(weather_matrix.shape[1]):
        column = weather_matrix[:, index]
        weather_range = float(column.max() - column.min())
        centered_norm = float(
            np.sqrt(np.sum(weights * (column - np.average(column, weights=weights)) ** 2))
        )
        if weather_range < minimum_range or centered_norm <= 0.0:
            continue
        detectable_slope = _DETECTABILITY_Z * sigma / centered_norm
        detectable_swing = (
            100.0 * detectable_slope * weather_range / mean if mean > 0.0 else math.inf
        )
        kind = "heating" if index < heating_count else "cooling"
        values.append((kind, detectable_slope, detectable_swing))

    if not values:
        return None, None, None, False

    heating_slopes = [slope for kind, slope, _ in values if kind == "heating"]
    cooling_slopes = [slope for kind, slope, _ in values if kind == "cooling"]
    swings = [swing for _, _, swing in values]
    return (
        min(heating_slopes) if heating_slopes else None,
        min(cooling_slopes) if cooling_slopes else None,
        max(swings),
        True,
    )


def _identifiability_status(
    *,
    selected: ScoredFit,
    weather: ScoredFit | None,
    n: int,
    has_weather_range: bool,
    min_detectable_weather_swing_pct: float | None,
    config: FuelModelConfig,
) -> WeatherIdentifiabilityStatus:
    """Classify the flat-vs-weather ambiguity for the selected fit."""
    if _is_weather_fit(selected.fit):
        if config.min_heating_breakpoints > 0 or config.min_cooling_breakpoints > 0:
            return WeatherIdentifiabilityStatus.WEATHER_REQUIRED
        return WeatherIdentifiabilityStatus.WEATHER_SELECTED
    if n < _MIN_DIAGNOSTIC_OBSERVATIONS:
        return WeatherIdentifiabilityStatus.INSUFFICIENT_OBSERVATIONS
    if weather is None or not has_weather_range or min_detectable_weather_swing_pct is None:
        return WeatherIdentifiabilityStatus.INSUFFICIENT_WEATHER_RANGE

    delta_score = weather.score - selected.score
    low_power = min_detectable_weather_swing_pct > _LOW_CONFIDENCE_SWING_PCT
    close_weather_model = (
        config.selection_criterion in (SelectionCriterion.AICC, SelectionCriterion.BIC)
        and delta_score <= _LOW_CONFIDENCE_SCORE_GAP
        and min_detectable_weather_swing_pct > _CLOSE_MODEL_SWING_PCT
    )
    if low_power or close_weather_model:
        return WeatherIdentifiabilityStatus.LOW_CONFIDENCE_FLAT
    return WeatherIdentifiabilityStatus.FLAT_IDENTIFIABLE


def _identifiability_diagnostic(
    *,
    candidates: list[ScoredFit],
    selected: ScoredFit,
    interval_temps: IntervalTemperatures,
    target: FloatArray,
    config: FuelModelConfig,
    temperature_unit: TemperatureUnit,
) -> WeatherIdentifiabilityDiagnostic:
    """Build selection diagnostics without changing the selected fit."""
    n = int(target.size)
    best_baseload = min(
        (candidate for candidate in candidates if not _is_weather_fit(candidate.fit)),
        key=lambda candidate: candidate.score,
        default=None,
    )
    best_weather = min(
        (candidate for candidate in candidates if _is_weather_fit(candidate.fit)),
        key=lambda candidate: candidate.score,
        default=None,
    )
    linear_weather = min(
        (
            candidate
            for candidate in candidates
            if _is_weather_fit(candidate.fit)
            and not candidate.fit.spec.quadratic_heating
            and not candidate.fit.spec.quadratic_cooling
        ),
        key=lambda candidate: candidate.score,
        default=None,
    )
    nonlinear_selected = selected.fit.spec.quadratic_heating or selected.fit.spec.quadratic_cooling
    heating_slope, cooling_slope, weather_swing_pct, has_weather_range = _detectable_slopes(
        interval_temps=interval_temps,
        target=target,
        baseline=best_baseload,
        weather=None if nonlinear_selected else linear_weather,
        config=config,
        temperature_unit=temperature_unit,
    )
    status = _identifiability_status(
        selected=selected,
        weather=best_weather,
        n=n,
        has_weather_range=has_weather_range,
        min_detectable_weather_swing_pct=weather_swing_pct,
        config=config,
    )
    sorted_candidates = sorted(candidates, key=lambda candidate: candidate.score)
    return WeatherIdentifiabilityDiagnostic(
        status=status,
        selected_form=_form_label(selected.fit),
        selected_score=selected.score,
        best_weather_form=_form_label(best_weather.fit) if best_weather is not None else None,
        best_weather_score=best_weather.score if best_weather is not None else None,
        delta_score=best_weather.score - selected.score if best_weather is not None else None,
        achieved_rss_reduction_pct=_achieved_rss_reduction_pct(best_baseload, best_weather),
        required_rss_reduction_pct=_required_rss_reduction_pct(
            baseline=best_baseload,
            weather=best_weather,
            n=n,
            criterion=config.selection_criterion,
        ),
        min_detectable_heating_slope=heating_slope,
        min_detectable_cooling_slope=cooling_slope,
        min_detectable_weather_swing_pct=weather_swing_pct,
        candidates=[
            _candidate_diagnostic(candidate, selected=selected) for candidate in sorted_candidates
        ],
    )


def _segments_from_fit(fit: ChangePointFit) -> list[Segment]:
    """Build the heating-then-cooling segment list from a fit.

    Args:
        fit (ChangePointFit): The fitted candidate.

    Returns:
        list[Segment]: Heating segments followed by cooling segments.
    """
    segments = [
        Segment(
            kind=SegmentKind.HEATING,
            balance_point=bp,
            slope=slope,
            quadratic_coefficient=fit.quadratic_heating,
            quadratic=fit.spec.quadratic_heating,
        )
        for bp, slope in zip(fit.heating_breakpoints, fit.heating_slopes, strict=True)
    ]
    segments.extend(
        Segment(
            kind=SegmentKind.COOLING,
            balance_point=bp,
            slope=slope,
            quadratic_coefficient=fit.quadratic_cooling,
            quadratic=fit.spec.quadratic_cooling,
        )
        for bp, slope in zip(fit.cooling_breakpoints, fit.cooling_slopes, strict=True)
    )
    return segments


def select_fit(
    interval_temps: IntervalTemperatures,
    target: FloatArray,
    config: FuelModelConfig,
    *,
    temperature_unit: TemperatureUnit = TemperatureUnit.FAHRENHEIT,
) -> ScoredFit:
    """Fit every candidate structure and return the best-scoring one.

    Args:
        interval_temps (IntervalTemperatures): Pre-computed temperatures.
        target (FloatArray): Daily energy observations.
        config (FuelModelConfig): The fuel configuration.
        temperature_unit (TemperatureUnit): Unit of the supplied temperatures
            and balance points; used to scale the diagnostic range threshold.

    Returns:
        ScoredFit: The selected fit with its score and goodness of fit.

    Raises:
        InsufficientDataError: If there are too few observations to fit.
        ConfigurationError: If no candidate satisfying required weather terms
            can be scored with the supplied observations and criterion.
    """
    config = config.model_copy(
        update={"balance_point": config.balance_point.resolved(temperature_unit)}
    )
    n = int(target.size)
    if n < _MIN_OBSERVATIONS:
        raise InsufficientDataError(n, _MIN_OBSERVATIONS)

    best: ScoredFit | None = None
    candidates: list[ScoredFit] = []
    rejected: list[str] = []
    for spec in _enumerate_specs(config):
        try:
            fit = _fit_spec(interval_temps, target, spec, config)
        except ValueError as error:
            rejected.append(str(error))
            continue
        gof = _goodness_of_fit(fit, target)
        score = _score(fit, gof, interval_temps, target, config)
        if math.isinf(score):
            continue
        candidate = ScoredFit(fit=fit, gof=gof, score=score)
        candidates.append(candidate)
        if (
            best is None
            or (
                score < best.score
                and not math.isclose(score, best.score, abs_tol=1e-8, rel_tol=1e-10)
            )
            or (
                math.isclose(score, best.score, abs_tol=1e-8, rel_tol=1e-10)
                and fit.n_free_parameters < best.fit.n_free_parameters
            )
        ):
            best = candidate

    if best is None:
        if config.min_heating_breakpoints > 0 or config.min_cooling_breakpoints > 0:
            msg = (
                "No model satisfying the required heating/cooling terms can be "
                f"scored with {n} observations using {config.selection_criterion.value}. "
                "Provide more observations or relax the model requirements."
            )
            raise ConfigurationError(msg)
        fallback = fit_fixed(
            interval_temps,
            target,
            [],
            [],
            method=config.degree_day_method,
            nonnegative=config.nonnegative,
            weights=precision_weights(interval_temps, config.weighting),
        )
        best = ScoredFit(
            fit=fallback,
            gof=_goodness_of_fit(fallback, target),
            score=0.0,
        )
        candidates = [best]

    diagnostic = _identifiability_diagnostic(
        candidates=candidates,
        selected=best,
        interval_temps=interval_temps,
        target=target,
        config=config,
        temperature_unit=temperature_unit,
    )
    diagnostic.rejected_candidates = sorted(set(rejected))
    return ScoredFit(
        fit=best.fit,
        gof=best.gof,
        score=best.score,
        identifiability=diagnostic,
    )


def fit_fuel(
    interval_temps: IntervalTemperatures,
    target: FloatArray,
    config: FuelModelConfig,
    *,
    fuel: FuelType,
    energy_unit: EnergyUnit,
    temperature_unit: TemperatureUnit,
) -> FittedFuelModel:
    """Select and assemble a fitted model for a single fuel.

    Args:
        interval_temps (IntervalTemperatures): Pre-computed temperatures.
        target (FloatArray): Daily energy observations.
        config (FuelModelConfig): The fuel configuration.
        fuel (FuelType): The fuel being fitted.
        energy_unit (EnergyUnit): Energy unit of the observations.
        temperature_unit (TemperatureUnit): Temperature unit of balance points.

    Returns:
        FittedFuelModel: The selected, serializable fitted model.
    """
    config = config.model_copy(
        update={"balance_point": config.balance_point.resolved(temperature_unit)}
    )
    selected = select_fit(interval_temps, target, config, temperature_unit=temperature_unit)
    fit = selected.fit

    regimes = classify_regimes(
        interval_temps,
        fit.heating_breakpoints,
        fit.cooling_breakpoints,
        method=config.degree_day_method,
    )
    noise = estimate_noise(
        fit.residuals * np.sqrt(precision_weights(interval_temps, config.weighting)),
        regimes,
        mode=config.noise,
        n_parameters=fit.n_free_parameters,
    )

    design = build_design_matrix(
        interval_temps,
        fit.heating_breakpoints,
        fit.cooling_breakpoints,
        method=config.degree_day_method,
        quadratic_heating=fit.spec.quadratic_heating,
        quadratic_cooling=fit.spec.quadratic_cooling,
    )
    weights = precision_weights(interval_temps, config.weighting)
    mean = float(np.average(target, weights=weights))
    weighted_rmse = math.sqrt(fit.weighted_rss / max(target.size - fit.n_free_parameters, 1))
    return FittedFuelModel(
        resolved_config=config,
        weighting=config.weighting,
        mean_training_days=float(interval_temps.days.mean()),
        weighted_diagnostics={
            "rss": fit.weighted_rss,
            "rmse": weighted_rmse,
            "cvrmse": 100 * weighted_rmse / mean if mean > 0 else None,
        },
        observed_total=float(target @ interval_temps.days),
        fitted_total=float(fit.fitted_values @ interval_temps.days),
        total_error=float((fit.fitted_values - target) @ interval_temps.days),
        weather_support=WeatherSupport(
            temperature_min=min(float(values.min()) for values in interval_temps.hourly),
            temperature_max=max(float(values.max()) for values in interval_temps.hourly),
            feature_min=design[:, 1:].min(axis=0).tolist(),
            feature_max=design[:, 1:].max(axis=0).tolist(),
        ),
        fuel=fuel,
        baseload=fit.baseload,
        segments=_segments_from_fit(fit),
        noise=noise,
        gof=selected.gof,
        temperature_unit=temperature_unit,
        energy_unit=energy_unit,
        degree_day_method=config.degree_day_method,
        balance_point_mode=config.balance_point.mode,
        n_observations=int(target.size),
        n_parameters=fit.n_free_parameters,
        identifiability=selected.identifiability,
    )
