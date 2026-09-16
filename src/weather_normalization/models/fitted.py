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
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field
from scipy.stats import norm

from weather_normalization.models.config import (
    BalancePointMode,
    DegreeDayMethod,
    NoiseMode,
)
from weather_normalization.models.energy import (
    DateInterval,
    EnergyUnit,
    FuelType,
    TemperatureUnit,
)
from weather_normalization.models.location import GeoLocation

if TYPE_CHECKING:
    import pandas as pd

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
            [self.baseload, *self.heating_slopes, *self.cooling_slopes],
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

    def _daily_and_regimes(
        self,
        intervals: Sequence[DateInterval],
        provider: WeatherProvider | None,
        location: GeoLocation | None,
        temperatures: pd.DataFrame | None,
        precomputed_degree_days: DegreeDayMatrix | None,
    ) -> tuple[_FloatArray, list[str]]:
        """Compute daily predictions and regime labels for the intervals.

        Args:
            intervals (Sequence[DateInterval]): Intervals to predict.
            provider (WeatherProvider | None): Weather provider, if fetching.
            location (GeoLocation | None): Location for the provider.
            temperatures (pd.DataFrame | None): Explicit canonical weather frame.
            precomputed_degree_days (DegreeDayMatrix | None): Degree days in
                ``segments`` order; bypasses weather entirely when supplied.

        Returns:
            tuple[_FloatArray, list[str]]: Daily predicted energy and regimes.
        """
        from weather_normalization.weather.degree_days import (
            build_design_matrix,
            classify_regimes,
            regimes_from_activity,
            resolve_interval_temperatures,
        )

        coefficients = self._coefficients()
        if precomputed_degree_days is not None:
            matrix = np.asarray(precomputed_degree_days, dtype=np.float64)
            design = np.column_stack([np.ones(matrix.shape[0]), matrix])
            predicted_daily = np.asarray(design @ coefficients, dtype=np.float64)
            heating_active, cooling_active = self._activity_from_matrix(matrix)
            return predicted_daily, regimes_from_activity(heating_active, cooling_active)

        interval_temps = resolve_interval_temperatures(
            intervals,
            temperature_unit=self.temperature_unit,
            provider=provider,
            location=location,
            temperatures=temperatures,
        )
        design = build_design_matrix(
            interval_temps,
            self.heating_breakpoints,
            self.cooling_breakpoints,
            method=self.degree_day_method,
        )
        predicted_daily = np.asarray(design @ coefficients, dtype=np.float64)
        regimes = classify_regimes(
            interval_temps,
            self.heating_breakpoints,
            self.cooling_breakpoints,
            method=self.degree_day_method,
        )
        return predicted_daily, regimes

    def predict(
        self,
        intervals: Sequence[DateInterval],
        *,
        provider: WeatherProvider | None = None,
        location: GeoLocation | None = None,
        temperatures: pd.DataFrame | None = None,
        precomputed_degree_days: DegreeDayMatrix | None = None,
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
            prediction_intervals (bool): Whether to attach noise-based bounds.
            coverage (float): Coverage of the prediction bounds in ``(0, 1)``.

        Returns:
            FuelPrediction: Per-interval predictions and their total.
        """
        days = np.array([float(interval.days) for interval in intervals])
        predicted_daily, regimes = self._daily_and_regimes(
            intervals, provider, location, temperatures, precomputed_degree_days
        )
        totals = predicted_daily * days

        z = float(norm.ppf((1.0 + coverage) / 2.0)) if prediction_intervals else 0.0
        points: list[PredictionPoint] = []
        for index, interval in enumerate(intervals):
            lower: float | None = None
            upper: float | None = None
            if prediction_intervals:
                margin = z * self.noise.std_for(regimes[index])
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
