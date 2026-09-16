"""Core change-point fitting.

A change-point model here is a baseload plus heating and cooling hinge terms.
For a fixed set of breakpoints the model is linear in its coefficients, so it is
solved in closed form -- with non-negative least squares when slopes and the
baseload are constrained to be non-negative. Free breakpoints are the only
non-linear parameters; they are found with a robust grid search over candidate
locations (each scored by the profiled residual sum of squares) followed by a
bounded local refinement, which avoids the non-convex traps that trip up joint
non-linear solvers on sparse monthly data.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize, nnls

from weather_normalization.models.config import DegreeDayMethod
from weather_normalization.weather.degree_days import (
    FloatArray,
    IntervalTemperatures,
    build_design_matrix,
)

#: Penalty returned by the search objective for infeasible breakpoint vectors.
_INFEASIBLE_PENALTY = 1e18


@dataclass(frozen=True)
class ModelSpec:
    """The structural form of a change-point model.

    Attributes:
        n_heating (int): Number of heating breakpoints (heating hinge terms).
        n_cooling (int): Number of cooling breakpoints (cooling hinge terms).
        shared (bool): When there is exactly one heating and one cooling
            breakpoint, whether they coincide (a single shared changepoint).
    """

    n_heating: int
    n_cooling: int
    shared: bool = False
    quadratic_heating: bool = False
    quadratic_cooling: bool = False

    @property
    def is_shared_pair(self) -> bool:
        """bool: Whether this is a single shared heating/cooling changepoint."""
        return self.shared and self.n_heating == 1 and self.n_cooling == 1

    @property
    def n_free_breakpoints(self) -> int:
        """int: Number of independent breakpoint locations to fit."""
        if self.is_shared_pair:
            return 1
        return self.n_heating + self.n_cooling

    @property
    def n_coefficients(self) -> int:
        """int: Number of linear coefficients (baseload plus one per slope)."""
        return 1 + self.n_heating + self.n_cooling + self.quadratic_heating + self.quadratic_cooling

    def map_theta(self, theta: Sequence[float]) -> tuple[list[float], list[float]]:
        """Map a breakpoint vector to heating and cooling breakpoint lists.

        Args:
            theta (Sequence[float]): Free breakpoint locations.

        Returns:
            tuple[list[float], list[float]]: Sorted heating and cooling
            breakpoints.
        """
        if self.is_shared_pair:
            tau = float(theta[0])
            return [tau], [tau]
        heating = sorted(float(value) for value in theta[: self.n_heating])
        cooling = sorted(
            float(value) for value in theta[self.n_heating : self.n_heating + self.n_cooling]
        )
        return heating, cooling

    def is_valid(self, theta: Sequence[float], *, enforce_order: bool) -> bool:
        """Return whether a breakpoint vector satisfies the ordering constraint.

        Args:
            theta (Sequence[float]): Free breakpoint locations.
            enforce_order (bool): Require ``max(heating) <= min(cooling)``.

        Returns:
            bool: ``True`` if the vector is admissible.
        """
        heating, cooling = self.map_theta(theta)
        if enforce_order and heating and cooling and not self.is_shared_pair:
            return max(heating) <= min(cooling)
        return True


@dataclass(frozen=True)
class ChangePointFit:
    """The result of fitting a change-point model with known structure.

    Attributes:
        spec (ModelSpec): The structural form that was fitted.
        heating_breakpoints (list[float]): Fitted heating balance points.
        cooling_breakpoints (list[float]): Fitted cooling balance points.
        baseload (float): Daily baseload energy.
        heating_slopes (list[float]): Daily energy per heating degree day.
        cooling_slopes (list[float]): Daily energy per cooling degree day.
        fitted_values (FloatArray): Model predictions on the training intervals.
        residuals (FloatArray): Observed minus fitted daily energy.
        rss (float): Residual sum of squares.
        n_free_parameters (int): Total free parameters (coefficients plus any
            free breakpoints), used by information criteria.
    """

    spec: ModelSpec
    heating_breakpoints: list[float]
    cooling_breakpoints: list[float]
    baseload: float
    heating_slopes: list[float]
    cooling_slopes: list[float]
    fitted_values: FloatArray
    residuals: FloatArray
    rss: float
    n_free_parameters: int
    quadratic_heating: float = 0.0
    quadratic_cooling: float = 0.0
    weighted_rss: float = 0.0

    def coefficients(self) -> FloatArray:
        """Return coefficients in shared design-matrix order."""
        values = [self.baseload, *self.heating_slopes, *self.cooling_slopes]
        if self.spec.quadratic_heating:
            values.append(self.quadratic_heating)
        if self.spec.quadratic_cooling:
            values.append(self.quadratic_cooling)
        return np.asarray(values, dtype=np.float64)


def solve_coefficients(
    design: FloatArray,
    target: FloatArray,
    *,
    nonnegative: bool,
    weights: FloatArray | None = None,
) -> FloatArray:
    """Solve the linear coefficients for a fixed design matrix.

    Args:
        design (FloatArray): The design matrix (intercept column first).
        target (FloatArray): Daily energy observations.
        nonnegative (bool): Constrain coefficients to be non-negative (NNLS).
        weights (FloatArray | None): Interval precision weights.

    Returns:
        FloatArray: The fitted coefficient vector.
    """
    root_weights = np.sqrt(weights) if weights is not None else np.ones(target.size)
    weighted_design = design * root_weights[:, None]
    scale = np.linalg.norm(weighted_design, axis=0)
    if np.any(scale == 0):
        msg = "Inadequate stress variation: zero design column."
        raise ValueError(msg)
    scaled = weighted_design / scale
    if np.linalg.matrix_rank(scaled) < design.shape[1]:
        msg = "Inadequate stress variation: rank-deficient design."
        raise ValueError(msg)
    response = target * root_weights
    if nonnegative:
        coefficients, _ = nnls(scaled, response)
    else:
        coefficients, _, _, _ = np.linalg.lstsq(scaled, response, rcond=None)
    return np.asarray(coefficients / scale, dtype=np.float64)


def fit_fixed(
    interval_temps: IntervalTemperatures,
    target: FloatArray,
    heating_breakpoints: Sequence[float],
    cooling_breakpoints: Sequence[float],
    *,
    method: DegreeDayMethod,
    nonnegative: bool,
    free_breakpoint_count: int = 0,
    spec: ModelSpec | None = None,
    weights: FloatArray | None = None,
) -> ChangePointFit:
    """Fit a model whose breakpoint locations are already known.

    Args:
        interval_temps (IntervalTemperatures): Pre-computed temperatures.
        target (FloatArray): Daily energy observations.
        heating_breakpoints (Sequence[float]): Heating balance points.
        cooling_breakpoints (Sequence[float]): Cooling balance points.
        method (DegreeDayMethod): Degree-day aggregation method.
        nonnegative (bool): Constrain baseload and slopes to be non-negative.
        weights (FloatArray | None): Interval precision weights.
        free_breakpoint_count (int): Number of breakpoints that were free
            parameters (0 when the breakpoints were fixed by the user).
        spec (ModelSpec | None): Structural form; inferred when ``None``.

    Returns:
        ChangePointFit: The fitted model.
    """
    heating = list(heating_breakpoints)
    cooling = list(cooling_breakpoints)
    spec = spec or ModelSpec(len(heating), len(cooling))
    design = build_design_matrix(
        interval_temps,
        heating,
        cooling,
        method=method,
        quadratic_heating=spec.quadratic_heating,
        quadratic_cooling=spec.quadratic_cooling,
    )
    coefficients = solve_coefficients(design, target, nonnegative=nonnegative, weights=weights)

    fitted_values = np.asarray(design @ coefficients, dtype=np.float64)
    residuals = np.asarray(target - fitted_values, dtype=np.float64)
    rss = float(residuals @ residuals)

    n_heating = len(heating)
    n_cooling = len(cooling)
    baseload = float(coefficients[0])
    heating_slopes = [float(value) for value in coefficients[1 : 1 + n_heating]]
    cooling_slopes = [
        float(value) for value in coefficients[1 + n_heating : 1 + n_heating + n_cooling]
    ]

    return ChangePointFit(
        spec=spec,
        heating_breakpoints=heating,
        cooling_breakpoints=cooling,
        baseload=baseload,
        heating_slopes=heating_slopes,
        cooling_slopes=cooling_slopes,
        fitted_values=fitted_values,
        residuals=residuals,
        rss=rss,
        n_free_parameters=spec.n_coefficients + free_breakpoint_count,
        quadratic_heating=float(coefficients[1 + n_heating + n_cooling])
        if spec.quadratic_heating
        else 0.0,
        quadratic_cooling=float(coefficients[-1]) if spec.quadratic_cooling else 0.0,
        weighted_rss=float((residuals**2 * (weights if weights is not None else 1)).sum()),
    )


def _candidate_thetas(
    spec: ModelSpec, grid: FloatArray, *, enforce_order: bool
) -> list[tuple[float, ...]]:
    """Enumerate admissible breakpoint vectors on a grid.

    Args:
        spec (ModelSpec): The structural form being searched.
        grid (FloatArray): Candidate breakpoint locations.
        enforce_order (bool): Apply the heating <= cooling ordering constraint.

    Returns:
        list[tuple[float, ...]]: Admissible candidate breakpoint vectors.
    """
    if spec.is_shared_pair:
        return [(float(value),) for value in grid]

    heating_combos = list(itertools.combinations(grid.tolist(), spec.n_heating))
    cooling_combos = list(itertools.combinations(grid.tolist(), spec.n_cooling))
    candidates: list[tuple[float, ...]] = []
    for heating in heating_combos:
        for cooling in cooling_combos:
            theta = tuple(float(value) for value in (*heating, *cooling))
            if spec.is_valid(theta, enforce_order=enforce_order):
                candidates.append(theta)
    return candidates


def fit_free(
    interval_temps: IntervalTemperatures,
    target: FloatArray,
    spec: ModelSpec,
    *,
    lower: float,
    upper: float,
    step: float,
    method: DegreeDayMethod,
    nonnegative: bool,
    enforce_order: bool,
    weights: FloatArray | None = None,
) -> ChangePointFit:
    """Fit a model by searching for its free breakpoint locations.

    Args:
        interval_temps (IntervalTemperatures): Pre-computed temperatures.
        target (FloatArray): Daily energy observations.
        spec (ModelSpec): The structural form to fit (must have free breakpoints).
        lower (float): Lower bound of the breakpoint search grid.
        upper (float): Upper bound of the breakpoint search grid.
        step (float): Resolution of the initial search grid.
        method (DegreeDayMethod): Degree-day aggregation method.
        nonnegative (bool): Constrain baseload and slopes to be non-negative.
        weights (FloatArray | None): Interval precision weights.
        enforce_order (bool): Apply the heating <= cooling ordering constraint.

    Returns:
        ChangePointFit: The best fit found.
    """
    grid = np.arange(lower, upper + step / 2.0, step, dtype=np.float64)

    def objective(theta: Sequence[float]) -> float:
        clipped = [
            float(value) for value in np.clip(np.asarray(theta, dtype=np.float64), lower, upper)
        ]
        if not spec.is_valid(clipped, enforce_order=enforce_order):
            return _INFEASIBLE_PENALTY
        heating, cooling = spec.map_theta(clipped)
        design = build_design_matrix(
            interval_temps,
            heating,
            cooling,
            method=method,
            quadratic_heating=spec.quadratic_heating,
            quadratic_cooling=spec.quadratic_cooling,
        )
        try:
            coefficients = solve_coefficients(
                design, target, nonnegative=nonnegative, weights=weights
            )
        except ValueError:
            return _INFEASIBLE_PENALTY
        residuals = target - design @ coefficients
        return float((residuals**2 * (weights if weights is not None else 1)).sum())

    candidates = _candidate_thetas(spec, grid, enforce_order=enforce_order)
    if not candidates:
        msg = "No admissible balance-point grid candidates."
        raise ValueError(msg)
    best_theta = min(candidates, key=objective)
    best_rss = objective(best_theta)
    if best_rss >= _INFEASIBLE_PENALTY:
        msg = "Inadequate stress variation for this candidate."
        raise ValueError(msg)

    if len(best_theta) > 0:
        result = minimize(
            objective,
            x0=np.asarray(best_theta, dtype=np.float64),
            method="Powell",
            bounds=[(lower, upper)] * len(best_theta),
        )
        if float(result.fun) < best_rss:
            best_theta = tuple(
                float(value)
                for value in np.clip(np.asarray(result.x, dtype=np.float64), lower, upper)
            )

    heating, cooling = spec.map_theta(best_theta)
    return fit_fixed(
        interval_temps,
        target,
        heating,
        cooling,
        method=method,
        nonnegative=nonnegative,
        free_breakpoint_count=spec.n_free_breakpoints,
        spec=spec,
        weights=weights,
    )
