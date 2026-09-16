"""Serializable fitted-model schemas and the inference (prediction) API.

These models are the durable output of fitting. They are plain Pydantic models
so they can be persisted, sent across an API boundary, and reloaded, after which
:meth:`FittedFuelModel.predict` and :meth:`BuildingModel.predict` reproduce
energy under any weather scenario.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from enum import StrEnum
from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field
from scipy.stats import norm

from weather_normalization.models.config import (
    BalancePointMode,
    DegreeDayMethod,
    FitWeighting,
    FuelModelConfig,
    NoiseMode,
)
from weather_normalization.models.energy import (
    DateInterval,
    EnergyUnit,
    FuelType,
    TemperatureUnit,
)
from weather_normalization.models.location import GeoLocation
from weather_normalization.models.quality import DataQualityConfig, QualityReport, WeatherSupport

if TYPE_CHECKING:
    import pandas as pd

    from weather_normalization.weather.degree_days import IntervalTemperatures
    from weather_normalization.weather.provider import WeatherProvider

_FloatArray = npt.NDArray[np.float64]
#: A degree-day matrix: ``(n_intervals, n_segments)`` in ``segments`` order.
DegreeDayMatrix = _FloatArray | Sequence[Sequence[float]]
_ACTIVITY_EPSILON = 1e-9


class GoodnessOfFit(BaseModel):
    """Goodness-of-fit statistics for a fitted model.

    Attributes:
        r2 (float): Coefficient of determination.
        adjusted_r2 (float): R-squared adjusted for the number of parameters.
        rmse (float): Root mean squared error of daily energy.
        cvrmse (float): Coefficient of variation of the RMSE, in percent
            (ASHRAE Guideline 14 metric).
        nmbe (float): Normalised mean bias error, in percent.
        rss (float): Residual sum of squares.
        n_observations (int): Number of intervals used to fit.
        n_parameters (int): Number of free parameters in the model.
    """

    model_config = ConfigDict(extra="forbid")

    r2: float = Field(..., description="Coefficient of determination.")
    adjusted_r2: float = Field(..., description="Adjusted coefficient of determination.")
    rmse: float = Field(..., description="Root mean squared error of daily energy.")
    cvrmse: float = Field(..., description="Coefficient of variation of RMSE (percent).")
    nmbe: float = Field(..., description="Normalised mean bias error (percent).")
    rss: float = Field(..., description="Residual sum of squares.")
    n_observations: int = Field(..., description="Number of intervals used to fit.")
    n_parameters: int = Field(..., description="Number of free parameters.")


class WeatherIdentifiabilityStatus(StrEnum):
    """Interpretation of how clearly weather response was identified."""

    WEATHER_SELECTED = "weather_selected"
    WEATHER_REQUIRED = "weather_required"
    FLAT_IDENTIFIABLE = "flat_identifiable"
    LOW_CONFIDENCE_FLAT = "low_confidence_flat"
    INSUFFICIENT_WEATHER_RANGE = "insufficient_weather_range"
    INSUFFICIENT_OBSERVATIONS = "insufficient_observations"


class FitCandidateDiagnostic(BaseModel):
    """Selection details for one fitted candidate model form.

    Attributes:
        form (str): Human-readable model form.
        n_heating (int): Number of heating segments.
        n_cooling (int): Number of cooling segments.
        shared (bool): Whether a one-heating/one-cooling form shares a breakpoint.
        n_parameters (int): Number of free parameters used for selection.
        score (float): Selection score; lower is better.
        rss (float): Residual sum of squares.
        r2 (float): Candidate coefficient of determination.
        cvrmse (float): Candidate CV(RMSE), in percent.
        selected (bool): Whether this candidate was selected.
    """

    model_config = ConfigDict(extra="forbid")

    form: str = Field(..., description="Human-readable model form.")
    n_heating: int = Field(..., description="Number of heating segments.")
    n_cooling: int = Field(..., description="Number of cooling segments.")
    shared: bool = Field(..., description="Whether heating/cooling share a breakpoint.")
    n_parameters: int = Field(..., description="Number of free parameters.")
    score: float = Field(..., description="Selection score; lower is better.")
    rss: float = Field(..., description="Residual sum of squares.")
    r2: float = Field(..., description="Coefficient of determination.")
    cvrmse: float = Field(..., description="CV(RMSE), in percent.")
    selected: bool = Field(default=False, description="Whether this candidate was selected.")


class WeatherIdentifiabilityDiagnostic(BaseModel):
    """Diagnostic metadata for ambiguous flat-vs-weather model selection.

    The diagnostic is descriptive. It does not change the selected model or the
    predictions. Its flat-vs-weather screen is heuristic, not a calibrated
    confidence statement. Detectable slopes treat fitted breakpoints as fixed
    and examine weather columns individually, ignoring their covariance.
    ``weather_selected`` describes selection of a model form, not significance
    of its slopes; ``weather_required`` marks forms required by configuration.
    """

    model_config = ConfigDict(extra="forbid")

    rejected_candidates: list[str] = Field(default_factory=list)
    status: WeatherIdentifiabilityStatus = Field(
        ..., description="Interpretation of the selected model's weather identifiability."
    )
    selected_form: str = Field(..., description="Human-readable selected model form.")
    selected_score: float = Field(..., description="Selection score of the winning candidate.")
    best_weather_form: str | None = Field(
        default=None, description="Best candidate containing heating or cooling segments."
    )
    best_weather_score: float | None = Field(
        default=None, description="Selection score of the best weather-driven candidate."
    )
    delta_score: float | None = Field(
        default=None, description="Best weather score minus selected score."
    )
    achieved_rss_reduction_pct: float | None = Field(
        default=None,
        description="RSS reduction of the best weather candidate versus baseload-only.",
    )
    required_rss_reduction_pct: float | None = Field(
        default=None,
        description="RSS reduction required for the best weather candidate to beat baseload.",
    )
    min_detectable_heating_slope: float | None = Field(
        default=None, description="Approximate two-sigma detectable heating slope."
    )
    min_detectable_cooling_slope: float | None = Field(
        default=None, description="Approximate two-sigma detectable cooling slope."
    )
    min_detectable_weather_swing_pct: float | None = Field(
        default=None,
        description="Approximate minimum detectable seasonal weather swing as percent of mean.",
    )
    candidates: list[FitCandidateDiagnostic] = Field(
        default_factory=list, description="Candidate model scores considered during selection."
    )


class NoiseModel(BaseModel):
    """The residual noise model attached to a fit.

    Attributes:
        mode (NoiseMode): Which noise model was estimated.
        sigma (float | None): Pooled residual standard deviation (daily energy).
        sigma_by_regime (dict[str, float] | None): Residual standard deviation
            per active regime when heteroscedastic.
    """

    model_config = ConfigDict(extra="forbid")

    mode: NoiseMode = Field(..., description="Which noise model was estimated.")
    sigma: float | None = Field(
        default=None,
        description="Pooled residual standard deviation of daily energy.",
    )
    sigma_by_regime: dict[str, float] | None = Field(
        default=None,
        description="Residual standard deviation per active regime.",
    )

    def std_for(self, regime: str) -> float:
        """Return the residual standard deviation for a regime.

        Args:
            regime (str): The active regime label.

        Returns:
            float: The standard deviation to use; ``0.0`` when noise is disabled.
        """
        if self.mode == NoiseMode.NONE:
            return 0.0
        if self.mode == NoiseMode.HETEROSCEDASTIC and self.sigma_by_regime:
            value = self.sigma_by_regime.get(regime)
            if value is not None:
                return value
        return self.sigma if self.sigma is not None else 0.0


class SegmentKind(StrEnum):
    """Whether a model segment responds to heating or cooling degree days."""

    HEATING = "heating"
    COOLING = "cooling"


class Segment(BaseModel):
    """A single heating or cooling term of a change-point model.

    Attributes:
        kind (SegmentKind): Heating or cooling.
        balance_point (float): Balance point in the model's temperature unit.
        slope (float): Daily energy per day-normalized degree day.
    """

    model_config = ConfigDict(extra="forbid")

    kind: SegmentKind = Field(..., description="Heating or cooling segment.")
    balance_point: float = Field(..., description="Balance point (changepoint).")
    slope: float = Field(..., description="Daily energy per degree day.")
    quadratic_coefficient: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    quadratic: bool = False


class PredictionPoint(BaseModel):
    """A predicted interval of energy use.

    Attributes:
        start (date): Inclusive interval start.
        end (date): Exclusive interval end.
        days (int): Number of days in the interval.
        predicted (float): Area-normalized energy for the whole interval.
        predicted_daily (float): Area-day-normalized energy.
        regime (str): The active regime used for the noise band.
        lower (float | None): Lower prediction bound for the interval total.
        upper (float | None): Upper prediction bound for the interval total.
    """

    model_config = ConfigDict(extra="forbid")

    start: date = Field(..., description="Inclusive interval start.")
    end: date = Field(..., description="Exclusive interval end.")
    days: int = Field(..., description="Number of days in the interval.")
    predicted: float = Field(..., description="Area-normalized energy for the interval.")
    predicted_daily: float = Field(..., description="Area-day-normalized energy.")
    regime: str = Field(..., description="Active regime used for the noise band.")
    lower: float | None = Field(default=None, description="Lower prediction bound.")
    upper: float | None = Field(default=None, description="Upper prediction bound.")


class FuelPrediction(BaseModel):
    """Predicted energy use for a single fuel over a sequence of intervals.

    Attributes:
        fuel (FuelType): The fuel these predictions are for.
        energy_unit (EnergyUnit): Unit of the predicted values.
        points (list[PredictionPoint]): One entry per requested interval.
        total (float): Sum of the interval totals.
        coverage (float | None): Coverage of the prediction bounds, if computed.
    """

    model_config = ConfigDict(extra="forbid")

    quality: QualityReport = Field(default_factory=QualityReport)
    uncertainty_method: str | None = None
    fuel: FuelType = Field(..., description="Fuel these predictions are for.")
    energy_unit: EnergyUnit = Field(..., description="Unit of predicted values.")
    points: list[PredictionPoint] = Field(..., description="Per-interval predictions.")
    total: float = Field(..., description="Sum of the interval totals.")
    coverage: float | None = Field(
        default=None,
        description="Coverage of the prediction bounds, if computed.",
    )


class FittedFuelModel(BaseModel):
    """A fitted change-point model for one fuel.

    Attributes:
        fuel (FuelType): The fuel this model describes.
        baseload (float): Daily baseload energy (weather-independent).
        segments (list[Segment]): Heating segments first, then cooling segments.
        noise (NoiseModel): The residual noise model.
        gof (GoodnessOfFit): Goodness-of-fit statistics.
        temperature_unit (TemperatureUnit): Unit for balance points/degree days.
        energy_unit (EnergyUnit): Unit of energy values.
        degree_day_method (DegreeDayMethod): Degree-day aggregation method.
        balance_point_mode (BalancePointMode): Whether balance points were fixed
            or fitted.
        n_observations (int): Number of intervals used to fit.
        n_parameters (int): Number of free parameters.
        identifiability (WeatherIdentifiabilityDiagnostic | None): Optional
            model-selection diagnostic describing flat-vs-weather ambiguity.
    """

    model_config = ConfigDict(extra="forbid")

    resolved_config: FuelModelConfig | None = None
    quality_config: DataQualityConfig = Field(default_factory=DataQualityConfig)
    quality: QualityReport = Field(default_factory=QualityReport)
    weather_support: WeatherSupport | None = None
    weighting: FitWeighting = FitWeighting.NONE
    mean_training_days: float = 30.0
    weighted_diagnostics: dict[str, float | None] = Field(default_factory=dict)
    observed_total: float | None = None
    fitted_total: float | None = None
    total_error: float | None = None
    fuel: FuelType = Field(..., description="Fuel this model describes.")
    baseload: float = Field(..., description="Daily baseload energy.")
    segments: list[Segment] = Field(
        default_factory=list,
        description="Heating segments first, then cooling segments.",
    )
    noise: NoiseModel = Field(..., description="Residual noise model.")
    gof: GoodnessOfFit = Field(..., description="Goodness-of-fit statistics.")
    temperature_unit: TemperatureUnit = Field(
        ..., description="Unit for balance points and degree days."
    )
    energy_unit: EnergyUnit = Field(..., description="Unit of energy values.")
    degree_day_method: DegreeDayMethod = Field(..., description="Degree-day aggregation method.")
    balance_point_mode: BalancePointMode = Field(
        ..., description="Whether balance points were fixed or fitted."
    )
    n_observations: int = Field(..., description="Number of intervals used to fit.")
    n_parameters: int = Field(..., description="Number of free parameters.")
    identifiability: WeatherIdentifiabilityDiagnostic | None = Field(
        default=None, description="Weather-response identifiability diagnostic."
    )

    @property
    def heating_breakpoints(self) -> list[float]:
        """list[float]: Balance points of the heating segments, in order."""
        return [s.balance_point for s in self.segments if s.kind == SegmentKind.HEATING]

    @property
    def cooling_breakpoints(self) -> list[float]:
        """list[float]: Balance points of the cooling segments, in order."""
        return [s.balance_point for s in self.segments if s.kind == SegmentKind.COOLING]

    @property
    def heating_slopes(self) -> list[float]:
        """list[float]: Slopes of the heating segments, in order."""
        return [s.slope for s in self.segments if s.kind == SegmentKind.HEATING]

    @property
    def cooling_slopes(self) -> list[float]:
        """list[float]: Slopes of the cooling segments, in order."""
        return [s.slope for s in self.segments if s.kind == SegmentKind.COOLING]

    def _coefficients(self) -> _FloatArray:
        """Return the coefficient vector ``[baseload, *heating, *cooling]``.

        Returns:
            _FloatArray: The linear coefficients in design-matrix order.
        """
        return np.array(
            [
                self.baseload,
                *self.heating_slopes,
                *self.cooling_slopes,
                *(
                    segment.quadratic_coefficient
                    for segment in self.segments
                    if segment.quadratic or segment.quadratic_coefficient != 0
                ),
            ],
            dtype=np.float64,
        )

    def _activity_from_matrix(
        self, degree_day_matrix: _FloatArray
    ) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
        """Derive heating/cooling activity flags from a degree-day matrix.

        Args:
            degree_day_matrix (_FloatArray): ``(n, n_segments)`` degree days in
                ``segments`` order.

        Returns:
            tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]: Heating-active
            and cooling-active flags per interval.
        """
        rows = degree_day_matrix.shape[0]
        heating_cols = [i for i, s in enumerate(self.segments) if s.kind == SegmentKind.HEATING]
        cooling_cols = [i for i, s in enumerate(self.segments) if s.kind == SegmentKind.COOLING]
        if heating_cols:
            heating_active = degree_day_matrix[:, heating_cols].max(axis=1) > _ACTIVITY_EPSILON
        else:
            heating_active = np.zeros(rows, dtype=bool)
        if cooling_cols:
            cooling_active = degree_day_matrix[:, cooling_cols].max(axis=1) > _ACTIVITY_EPSILON
        else:
            cooling_active = np.zeros(rows, dtype=bool)
        return heating_active, cooling_active

    def design_matrix(self, temperatures: IntervalTemperatures) -> _FloatArray:
        """Build saved linear and squared stress features in coefficient order."""
        from weather_normalization.weather.degree_days import build_design_matrix

        return build_design_matrix(
            temperatures,
            self.heating_breakpoints,
            self.cooling_breakpoints,
            method=self.degree_day_method,
            quadratic_heating=any(
                s.kind == SegmentKind.HEATING and (s.quadratic or s.quadratic_coefficient != 0)
                for s in self.segments
            ),
            quadratic_cooling=any(
                s.kind == SegmentKind.COOLING and (s.quadratic or s.quadratic_coefficient != 0)
                for s in self.segments
            ),
        )

    def prediction_quality(
        self, temperatures: IntervalTemperatures, design: _FloatArray
    ) -> QualityReport:
        """Compare reference weather with the stored training support."""
        from weather_normalization.quality import weather_report

        report = weather_report(temperatures, self.quality_config)
        support = self.weather_support
        if support is not None:
            values = np.concatenate(temperatures.hourly)
            outside = (values < support.temperature_min - 1e-8) | (
                values > support.temperature_max + 1e-8
            )
            report.outside_temperature_fraction = float(outside.mean())
            features = design[:, 1:]
            exceed = (features < np.array(support.feature_min) - 1e-8) | (
                features > np.array(support.feature_max) + 1e-8
            )
            report.outside_feature_intervals = np.flatnonzero(exceed.any(axis=1)).tolist()
            if outside.any() or report.outside_feature_intervals:
                report.add(
                    "extrapolation",
                    "Reference weather extends beyond training support; predictions are not clipped.",
                )
        return report

    def _daily_and_regimes(
        self,
        intervals: Sequence[DateInterval],
        provider: WeatherProvider | None,
        location: GeoLocation | None,
        temperatures: pd.DataFrame | None,
        precomputed_degree_days: DegreeDayMatrix | None,
        precomputed_squared_degree_days: DegreeDayMatrix | None,
    ) -> tuple[_FloatArray, list[str], QualityReport]:
        """Resolve weather or supplied moments and return predictions and diagnostics."""
        from weather_normalization.weather.degree_days import (
            regimes_from_activity,
            resolve_interval_temperatures,
        )

        if precomputed_degree_days is not None:
            matrix = np.asarray(precomputed_degree_days, dtype=np.float64)
            expected = (len(intervals), len(self.segments))
            if matrix.shape != expected or not np.isfinite(matrix).all() or (matrix < 0).any():
                msg = "Precomputed degree days must be finite, nonnegative, and shaped (intervals, segments)."
                raise ValueError(msg)
            quadratic_indices = [
                i
                for i, segment in enumerate(self.segments)
                if segment.quadratic or segment.quadratic_coefficient != 0
            ]
            columns = [np.ones(len(intervals)), *matrix.T]
            if quadratic_indices:
                squared = np.asarray(precomputed_squared_degree_days, dtype=np.float64)
                if (
                    squared.shape != expected
                    or not np.isfinite(squared).all()
                    or (squared < matrix**2 - 1e-8).any()
                ):
                    msg = "Quadratic prediction requires valid mean squared stress, not the square of mean stress."
                    raise ValueError(msg)
                columns.extend(squared[:, i] for i in quadratic_indices)
            design = np.column_stack(columns)
            report = QualityReport()
            report.add(
                "precomputed_weather",
                "Precomputed stress moments bypass hourly weather coverage checks.",
            )
            if self.weather_support is not None:
                features = design[:, 1:]
                outside = (features < np.array(self.weather_support.feature_min) - 1e-8) | (
                    features > np.array(self.weather_support.feature_max) + 1e-8
                )
                report.outside_feature_intervals = np.flatnonzero(outside.any(axis=1)).tolist()
                if report.outside_feature_intervals:
                    report.add(
                        "extrapolation",
                        "Precomputed stress features extend beyond training support; predictions are not clipped.",
                    )
        else:
            if precomputed_squared_degree_days is not None:
                msg = "Squared stress requires the accompanying first stress moments."
                raise ValueError(msg)
            temps = resolve_interval_temperatures(
                intervals,
                temperature_unit=self.temperature_unit,
                provider=provider,
                location=location,
                temperatures=temperatures,
            )
            design = self.design_matrix(temps)
            matrix = design[:, 1 : 1 + len(self.segments)]
            report = self.prediction_quality(temps, design)
        heating, cooling = self._activity_from_matrix(matrix)
        return (
            np.asarray(design @ self._coefficients(), dtype=np.float64),
            regimes_from_activity(heating, cooling),
            report,
        )

    def predict(
        self,
        intervals: Sequence[DateInterval],
        *,
        provider: WeatherProvider | None = None,
        location: GeoLocation | None = None,
        temperatures: pd.DataFrame | None = None,
        precomputed_degree_days: DegreeDayMatrix | None = None,
        precomputed_squared_degree_days: DegreeDayMatrix | None = None,
        prediction_intervals: bool = False,
        coverage: float = 0.9,
    ) -> FuelPrediction:
        """Predict energy use for a sequence of intervals under given weather.

        Degree days are computed at this model's own balance points, so callers
        only supply weather (via ``provider`` + ``location`` or ``temperatures``)
        or, for full control, a ``precomputed_degree_days`` matrix.

        Args:
            intervals (Sequence[DateInterval]): Intervals to predict.
            provider (WeatherProvider | None): Weather provider for fetching.
            location (GeoLocation | None): Location passed to ``provider``.
            temperatures (pd.DataFrame | None): Explicit canonical weather frame.
            precomputed_degree_days (DegreeDayMatrix | None): Day-normalized
                degree days in ``segments`` order; bypasses weather lookups.
            precomputed_squared_degree_days (DegreeDayMatrix | None): Mean squared stress in segment order.
            prediction_intervals (bool): Whether to attach noise-based bounds.
            coverage (float): Coverage of the prediction bounds in ``(0, 1)``.

        Returns:
            FuelPrediction: Per-interval predictions and their total.
        """
        from weather_normalization.quality import apply_quality_policy

        if not 0 < coverage < 1:
            msg = "coverage must be strictly between zero and one."
            raise ValueError(msg)
        if not intervals:
            msg = "At least one prediction interval is required."
            raise ValueError(msg)
        ordered = sorted(intervals, key=lambda interval: interval.start)
        if any(b.start < a.end for a, b in pairwise(ordered)):
            msg = "Prediction intervals must not overlap."
            raise ValueError(msg)
        days = np.array([float(interval.days) for interval in intervals])
        predicted_daily, regimes, report = self._daily_and_regimes(
            intervals,
            provider,
            location,
            temperatures,
            precomputed_degree_days,
            precomputed_squared_degree_days,
        )
        apply_quality_policy(report, self.quality_config)
        totals = predicted_daily * days

        z = float(norm.ppf((1.0 + coverage) / 2.0)) if prediction_intervals else 0.0
        points: list[PredictionPoint] = []
        for index, interval in enumerate(intervals):
            lower: float | None = None
            upper: float | None = None
            if prediction_intervals:
                margin = z * self.noise.std_for(regimes[index])
                if self.weighting == FitWeighting.DURATION:
                    margin *= float(np.sqrt(self.mean_training_days / days[index]))
                lower = max(0.0, float(predicted_daily[index]) - margin) * float(days[index])
                upper = (float(predicted_daily[index]) + margin) * float(days[index])
            points.append(
                PredictionPoint(
                    start=interval.start,
                    end=interval.end,
                    days=int(days[index]),
                    predicted=float(totals[index]),
                    predicted_daily=float(predicted_daily[index]),
                    regime=regimes[index],
                    lower=lower,
                    upper=upper,
                )
            )

        return FuelPrediction(
            quality=report,
            uncertainty_method="residual_noise" if prediction_intervals else None,
            fuel=self.fuel,
            energy_unit=self.energy_unit,
            points=points,
            total=float(totals.sum()),
            coverage=coverage if prediction_intervals else None,
        )


class BuildingPrediction(BaseModel):
    """Predicted energy use for every fuel of a building.

    Attributes:
        by_fuel (dict[FuelType, FuelPrediction]): Predictions keyed by fuel.
    """

    model_config = ConfigDict(extra="forbid")

    by_fuel: dict[FuelType, FuelPrediction] = Field(..., description="Predictions keyed by fuel.")

    def totals(self) -> dict[FuelType, float]:
        """Return the total predicted energy per fuel.

        Returns:
            dict[FuelType, float]: Total predicted energy keyed by fuel.
        """
        return {fuel: prediction.total for fuel, prediction in self.by_fuel.items()}


class BuildingModel(BaseModel):
    """A fitted weather-normalization model for a whole building.

    Attributes:
        location (GeoLocation): Where the building is; used to fetch weather.
        fuels (dict[FuelType, FittedFuelModel]): Fitted model per fuel.
        energy_unit (EnergyUnit): Shared energy unit.
        temperature_unit (TemperatureUnit): Shared temperature unit.
    """

    model_config = ConfigDict(extra="forbid")

    location: GeoLocation = Field(..., description="Building location.")
    fuels: dict[FuelType, FittedFuelModel] = Field(..., description="Fitted model per fuel.")
    energy_unit: EnergyUnit = Field(..., description="Shared energy unit.")
    temperature_unit: TemperatureUnit = Field(..., description="Shared temperature unit.")

    def predict(
        self,
        intervals: Sequence[DateInterval],
        *,
        provider: WeatherProvider | None = None,
        temperatures: pd.DataFrame | None = None,
        prediction_intervals: bool = False,
        coverage: float = 0.9,
    ) -> BuildingPrediction:
        """Predict energy for every fuel over the given intervals.

        Args:
            intervals (Sequence[DateInterval]): Intervals to predict.
            provider (WeatherProvider | None): Weather provider for fetching.
            temperatures (pd.DataFrame | None): Explicit canonical weather frame.
            prediction_intervals (bool): Whether to attach noise-based bounds.
            coverage (float): Coverage of the prediction bounds in ``(0, 1)``.

        Returns:
            BuildingPrediction: Predictions for every fuel.
        """
        by_fuel = {
            fuel: model.predict(
                intervals,
                provider=provider,
                location=self.location,
                temperatures=temperatures,
                prediction_intervals=prediction_intervals,
                coverage=coverage,
            )
            for fuel, model in self.fuels.items()
        }
        return BuildingPrediction(by_fuel=by_fuel)
