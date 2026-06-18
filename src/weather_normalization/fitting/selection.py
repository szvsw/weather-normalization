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

import numpy as np

from weather_normalization.exceptions import ConfigurationError, InsufficientDataError
from weather_normalization.fitting.changepoint import (
    ChangePointFit,
    ModelSpec,
    fit_fixed,
    fit_free,
)
from weather_normalization.fitting.noise import estimate_noise
from weather_normalization.models.config import (
    BalancePointMode,
    FuelModelConfig,
    SelectionCriterion,
)
from weather_normalization.models.energy import EnergyUnit, FuelType, TemperatureUnit
from weather_normalization.models.fitted import (
    FittedFuelModel,
    GoodnessOfFit,
    Segment,
    SegmentKind,
)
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
    return specs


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
            spec=ModelSpec(len(heating), len(cooling), shared=False),
        )

    if spec.n_free_breakpoints == 0:
        return fit_fixed(
            interval_temps, target, [], [], method=method, nonnegative=nonnegative, spec=spec
        )

    return fit_free(
        interval_temps,
        target,
        spec,
        lower=balance_point.lower,
        upper=balance_point.upper,
        step=balance_point.step,
        method=method,
        nonnegative=nonnegative,
        enforce_order=config.enforce_heating_le_cooling,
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
    n = int(target.size)
    folds = min(max(config.cv_folds, 2), n)
    assignments = np.arange(n) % folds
    minimum_train = spec.n_coefficients + spec.n_free_breakpoints + 1

    squared_errors: list[float] = []
    for fold in range(folds):
        test_mask = assignments == fold
        train_indices = np.where(~test_mask)[0]
        test_indices = np.where(test_mask)[0]
        if train_indices.size < minimum_train or test_indices.size == 0:
            continue
        train_fit = _fit_spec(
            interval_temps.select(train_indices.tolist()),
            target[train_indices],
            spec,
            config,
        )
        coefficients = np.array(
            [train_fit.baseload, *train_fit.heating_slopes, *train_fit.cooling_slopes],
            dtype=np.float64,
        )
        design = build_design_matrix(
            interval_temps.select(test_indices.tolist()),
            train_fit.heating_breakpoints,
            train_fit.cooling_breakpoints,
            method=config.degree_day_method,
        )
        predictions = design @ coefficients
        squared_errors.extend(((target[test_indices] - predictions) ** 2).tolist())

    if not squared_errors:
        return math.inf
    rmse = math.sqrt(float(np.mean(squared_errors)))
    mean = float(target.mean())
    return 100.0 * rmse / mean if mean > 0 else math.inf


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

    variance = max(fit.rss / n, _MIN_VARIANCE)
    log_likelihood_term = n * math.log(variance)
    criterion = config.selection_criterion

    if criterion == SelectionCriterion.AICC:
        if n - k - 1 <= 0:
            return math.inf
        return log_likelihood_term + 2 * k + (2 * k * (k + 1)) / (n - k - 1)
    if criterion == SelectionCriterion.BIC:
        return log_likelihood_term + k * math.log(n)
    if criterion == SelectionCriterion.ADJUSTED_R2:
        return -gof.adjusted_r2
    return _cv_rmse(interval_temps, target, fit.spec, config)


def _segments_from_fit(fit: ChangePointFit) -> list[Segment]:
    """Build the heating-then-cooling segment list from a fit.

    Args:
        fit (ChangePointFit): The fitted candidate.

    Returns:
        list[Segment]: Heating segments followed by cooling segments.
    """
    segments = [
        Segment(kind=SegmentKind.HEATING, balance_point=bp, slope=slope)
        for bp, slope in zip(fit.heating_breakpoints, fit.heating_slopes, strict=True)
    ]
    segments.extend(
        Segment(kind=SegmentKind.COOLING, balance_point=bp, slope=slope)
        for bp, slope in zip(fit.cooling_breakpoints, fit.cooling_slopes, strict=True)
    )
    return segments


def select_fit(
    interval_temps: IntervalTemperatures,
    target: FloatArray,
    config: FuelModelConfig,
) -> ScoredFit:
    """Fit every candidate structure and return the best-scoring one.

    Args:
        interval_temps (IntervalTemperatures): Pre-computed temperatures.
        target (FloatArray): Daily energy observations.
        config (FuelModelConfig): The fuel configuration.

    Returns:
        ScoredFit: The selected fit with its score and goodness of fit.

    Raises:
        InsufficientDataError: If there are too few observations to fit.
    """
    n = int(target.size)
    if n < _MIN_OBSERVATIONS:
        raise InsufficientDataError(n, _MIN_OBSERVATIONS)

    best: ScoredFit | None = None
    for spec in _enumerate_specs(config):
        try:
            fit = _fit_spec(interval_temps, target, spec, config)
        except ValueError:
            continue
        gof = _goodness_of_fit(fit, target)
        score = _score(fit, gof, interval_temps, target, config)
        if math.isinf(score):
            continue
        if best is None or score < best.score:
            best = ScoredFit(fit=fit, gof=gof, score=score)

    if best is None:
        fallback = fit_fixed(
            interval_temps,
            target,
            [],
            [],
            method=config.degree_day_method,
            nonnegative=config.nonnegative,
        )
        best = ScoredFit(
            fit=fallback,
            gof=_goodness_of_fit(fallback, target),
            score=0.0,
        )
    return best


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
    selected = select_fit(interval_temps, target, config)
    fit = selected.fit

    regimes = classify_regimes(
        interval_temps,
        fit.heating_breakpoints,
        fit.cooling_breakpoints,
        method=config.degree_day_method,
    )
    noise = estimate_noise(
        fit.residuals,
        regimes,
        mode=config.noise,
        n_parameters=fit.n_free_parameters,
    )

    return FittedFuelModel(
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
    )
