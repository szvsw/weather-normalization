"""Degree-day and design-matrix construction from hourly weather.

Everything here works in *energy-per-day* space, using either gross energy or
energy per unit floor area. For an interval with ``d`` days, energy is modelled
per day (``value / d``) and degree days are the average daily degree days over
the interval. With hourly integration this is

    HDD(base) = mean over the interval's hours of max(base - T, 0)
    CDD(base) = mean over the interval's hours of max(T - base, 0)

which equals "total degree days divided by the number of days" when hourly
coverage is complete, and degrades gracefully (using the available hours) when
it is not. A continuous piecewise-linear temperature response is then a baseload
plus a sum of these hinge terms, one column per breakpoint.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum

import numpy as np
import numpy.typing as npt
import pandas as pd

from weather_normalization.exceptions import IntervalCoverageError
from weather_normalization.models.config import DegreeDayMethod
from weather_normalization.models.energy import DateInterval, MeterInterval, TemperatureUnit
from weather_normalization.models.quality import QualityReport
from weather_normalization.weather.provider import RHUM, TEMP_C, WeatherProvider

#: A 1-D array of 64-bit floats.
FloatArray = npt.NDArray[np.float64]

#: Degree days below this magnitude are treated as inactive when labelling regimes.
_REGIME_EPSILON = 1e-9


class Regime(StrEnum):
    """The active heating/cooling regime of an interval.

    Regimes label intervals by which model components are active, which lets the
    noise model differ between, e.g., the flat baseload region and the heating
    or cooling ramps.
    """

    BASELOAD = "baseload"
    HEATING = "heating"
    COOLING = "cooling"
    MIXED = "mixed"


def convert_temperature(
    values: FloatArray, source: TemperatureUnit, target: TemperatureUnit
) -> FloatArray:
    """Convert an array of temperatures between units.

    Args:
        values (FloatArray): Temperatures to convert.
        source (TemperatureUnit): Unit of ``values``.
        target (TemperatureUnit): Desired output unit.

    Returns:
        FloatArray: The converted temperatures (a copy unless units match).
    """
    if source == target:
        return values
    if source == TemperatureUnit.CELSIUS:
        return values * 9.0 / 5.0 + 32.0
    return (values - 32.0) * 5.0 / 9.0


@dataclass(frozen=True)
class IntervalTemperatures:
    """Per-interval temperature samples aligned with a fuel's readings.

    Attributes:
        days (FloatArray): Number of days in each interval.
        hourly (list[FloatArray]): Hourly temperatures within each interval, in
            the dataset's temperature unit.
        daily (list[FloatArray]): Daily-mean temperatures within each interval.
        mean_temp (FloatArray): Mean temperature of each interval (for plotting).
        hourly_rhum (list[FloatArray] | None): Hourly relative humidity within
            each interval when available; reserved for the humidity extension.
    """

    days: FloatArray
    hourly: list[FloatArray]
    daily: list[FloatArray]
    mean_temp: FloatArray
    hourly_rhum: list[FloatArray] | None = None
    intervals: list[DateInterval] = field(default_factory=list)
    quality: QualityReport = field(default_factory=QualityReport)

    @property
    def n(self) -> int:
        """int: Number of intervals."""
        return int(self.days.shape[0])

    def select(self, indices: Sequence[int]) -> IntervalTemperatures:
        """Return a subset of the intervals (used for cross-validation).

        Args:
            indices (Sequence[int]): Positional indices to keep, in order.

        Returns:
            IntervalTemperatures: A view containing only the selected intervals.
        """
        chosen = list(indices)
        return IntervalTemperatures(
            days=self.days[chosen],
            hourly=[self.hourly[i] for i in chosen],
            daily=[self.daily[i] for i in chosen],
            mean_temp=self.mean_temp[chosen],
            hourly_rhum=(
                [self.hourly_rhum[i] for i in chosen] if self.hourly_rhum is not None else None
            ),
            intervals=[self.intervals[i] for i in chosen] if self.intervals else [],
            quality=QualityReport(
                weather_coverage=[self.quality.weather_coverage[i] for i in chosen]
                if self.quality.weather_coverage
                else [],
                weather_provenance=self.quality.weather_provenance,
            ),
        )

    def mean_relative_humidity(self) -> FloatArray | None:
        """Return the mean relative humidity per interval, if humidity is present.

        Returns:
            FloatArray | None: Mean relative humidity per interval, or ``None``
            when humidity was not requested or unavailable. Reserved for the
            planned temperature/humidity interaction model.
        """
        if self.hourly_rhum is None:
            return None
        return np.array([float(values.mean()) for values in self.hourly_rhum])


def interval_days(intervals: Sequence[DateInterval]) -> FloatArray:
    """Return the number of days in each interval.

    Args:
        intervals (Sequence[DateInterval]): The intervals to measure.

    Returns:
        FloatArray: Day counts, one per interval.
    """
    return np.array([float(interval.days) for interval in intervals])


def daily_energy(intervals: Sequence[MeterInterval]) -> FloatArray:
    """Return daily energy (``value / days``) in the supplied units for each reading.

    Args:
        intervals (Sequence[MeterInterval]): Metered readings.

    Returns:
        FloatArray: Daily energy, one value per interval.
    """
    return np.array([interval.daily_value for interval in intervals])


def _obtain_frame(
    provider: WeatherProvider | None,
    location: object,
    temperatures: pd.DataFrame | None,
    span_start: date,
    span_end: date,
) -> pd.DataFrame:
    """Obtain an hourly weather frame from a provider or explicit frame.

    Args:
        provider (WeatherProvider | None): Provider to fetch from, if given.
        location (object): Location passed to the provider.
        temperatures (pd.DataFrame | None): Explicit canonical frame, if given.
        span_start (date): Inclusive start of the needed range.
        span_end (date): Exclusive end of the needed range.

    Returns:
        pd.DataFrame: A canonical hourly weather frame.

    Raises:
        ValueError: If neither a frame nor a provider+location is supplied.
    """
    if temperatures is not None:
        return temperatures
    if provider is not None and location is not None:
        from weather_normalization.models.location import GeoLocation

        if isinstance(location, GeoLocation):
            return provider.hourly_weather(location, span_start, span_end)
    msg = "Provide either `temperatures` or both `provider` and `location`."
    raise ValueError(msg)


def _temperature_series(frame: pd.DataFrame, unit: TemperatureUnit) -> pd.Series:
    """Extract a temperature series in the target unit from a canonical frame.

    Args:
        frame (pd.DataFrame): A canonical hourly weather frame.
        unit (TemperatureUnit): Desired output temperature unit.

    Returns:
        pd.Series: Temperatures indexed by a naive ``DatetimeIndex``.

    Raises:
        ValueError: If the frame lacks the canonical temperature column.
    """
    if TEMP_C not in frame.columns:
        msg = f"Weather frame is missing the required {TEMP_C!r} column."
        raise ValueError(msg)
    celsius = np.asarray(frame[TEMP_C].to_numpy(), dtype=np.float64)
    values = convert_temperature(celsius, TemperatureUnit.CELSIUS, unit)
    return pd.Series(
        np.where(np.isfinite(values), values, np.nan), index=pd.DatetimeIndex(frame.index)
    )


def _humidity_series(frame: pd.DataFrame) -> pd.Series | None:
    """Extract a relative-humidity series from a canonical frame, if present.

    Args:
        frame (pd.DataFrame): A canonical hourly weather frame.

    Returns:
        pd.Series | None: Relative humidity indexed by time, or ``None``.
    """
    if RHUM not in frame.columns:
        return None
    values = np.asarray(frame[RHUM].to_numpy(), dtype=np.float64)
    return pd.Series(values, index=pd.DatetimeIndex(frame.index))


def resolve_interval_temperatures(
    intervals: Sequence[DateInterval],
    *,
    temperature_unit: TemperatureUnit,
    provider: WeatherProvider | None = None,
    location: object = None,
    temperatures: pd.DataFrame | None = None,
) -> IntervalTemperatures:
    """Align hourly weather with each interval and pre-compute temperature arrays.

    Args:
        intervals (Sequence[DateInterval]): Intervals to align weather with.
        temperature_unit (TemperatureUnit): Unit for the returned temperatures.
        provider (WeatherProvider | None): Provider used to fetch weather.
        location (object): Location passed to ``provider`` (a ``GeoLocation``).
        temperatures (pd.DataFrame | None): Explicit canonical frame; when given,
            ``provider`` and ``location`` are ignored.

    Returns:
        IntervalTemperatures: Per-interval temperature samples.

    Raises:
        ValueError: If no intervals are supplied, or no weather source is given.
        IntervalCoverageError: If an interval has no overlapping samples.
    """
    if len(intervals) == 0:
        msg = "At least one interval is required."
        raise ValueError(msg)

    span_start = min(interval.start for interval in intervals)
    span_end = max(interval.end for interval in intervals)
    frame = _obtain_frame(provider, location, temperatures, span_start, span_end)

    index = frame.index
    if not isinstance(index, pd.DatetimeIndex) or index.hasnans or index.has_duplicates:
        msg = "Weather requires unique, non-null datetime instants."
        raise ValueError(msg)
    offsets = (index - index.min()).total_seconds().to_numpy()
    if np.any(np.mod(offsets, 3600) != 0):
        msg = "Weather timestamps must follow an hourly grid (missing hours are allowed)."
        raise ValueError(msg)
    frame = frame.sort_index()
    zone = getattr(location, "timezone", None)
    if index.tz is not None and zone:
        frame = frame.tz_convert(zone)
    provenance = {str(k): str(v) for k, v in frame.attrs.items()}
    provenance.setdefault(
        "timezone", str(pd.DatetimeIndex(frame.index).tz or "naive local (caller supplied)")
    )
    quality = QualityReport(weather_provenance=provenance)

    temp_series = _temperature_series(frame, temperature_unit)
    daily_series = temp_series.resample("1D").mean()
    humidity_series = _humidity_series(frame)

    hourly: list[FloatArray] = []
    daily: list[FloatArray] = []
    means: list[float] = []
    days: list[float] = []
    rhum: list[FloatArray] | None = [] if humidity_series is not None else None

    temp_index = pd.DatetimeIndex(temp_series.index)
    daily_index = pd.DatetimeIndex(daily_series.index)
    for interval in intervals:
        start_ts = pd.Timestamp(interval.start, tz=temp_index.tz)
        end_ts = pd.Timestamp(interval.end, tz=temp_index.tz)

        hour_mask = (temp_index >= start_ts) & (temp_index < end_ts)
        hour_values = np.asarray(temp_series.to_numpy()[hour_mask], dtype=np.float64)
        hour_values = hour_values[np.isfinite(hour_values)]
        if hour_values.size == 0:
            raise IntervalCoverageError(interval.start, interval.end)

        day_mask = (daily_index >= start_ts) & (daily_index < end_ts)
        day_values = np.asarray(daily_series.to_numpy()[day_mask], dtype=np.float64)
        day_values = day_values[np.isfinite(day_values)]
        if day_values.size == 0:
            raise IntervalCoverageError(interval.start, interval.end)

        hourly.append(hour_values)
        expected = len(pd.date_range(start_ts, end_ts, freq="h", inclusive="left"))
        quality.weather_coverage.append(hour_values.size / expected)
        daily.append(day_values)
        means.append(float(hour_values.mean()))
        days.append(float(interval.days))

        if rhum is not None and humidity_series is not None:
            rhum_values = np.asarray(humidity_series.to_numpy()[hour_mask], dtype=np.float64)
            rhum.append(rhum_values[~np.isnan(rhum_values)])

    return IntervalTemperatures(
        days=np.array(days),
        hourly=hourly,
        daily=daily,
        mean_temp=np.array(means),
        hourly_rhum=rhum,
        intervals=list(intervals),
        quality=quality,
    )


def degree_days(
    interval_temps: IntervalTemperatures,
    base: float,
    *,
    heating: bool,
    method: DegreeDayMethod,
    power: int = 1,
) -> FloatArray:
    """Compute day-normalized degree days at a single balance point.

    Args:
        interval_temps (IntervalTemperatures): Pre-computed temperature samples.
        base (float): Balance point in the dataset temperature unit.
        heating (bool): ``True`` for heating degree days (``max(base - T, 0)``),
            ``False`` for cooling degree days (``max(T - base, 0)``).
        method (DegreeDayMethod): Whether to average over hours or daily means.
        power (int): Stress moment, one for ordinary degree days or two for squared stress.

    Returns:
        FloatArray: Day-normalized degree days, one value per interval.
    """
    samples = interval_temps.hourly if method is DegreeDayMethod.HOURLY else interval_temps.daily
    out = np.empty(interval_temps.n, dtype=np.float64)
    for index, values in enumerate(samples):
        diff = (base - values) if heating else (values - base)
        out[index] = float((np.maximum(diff, 0.0) ** power).mean())
    return out


def build_design_matrix(
    interval_temps: IntervalTemperatures,
    heating_breakpoints: Sequence[float],
    cooling_breakpoints: Sequence[float],
    *,
    method: DegreeDayMethod,
    quadratic_heating: bool = False,
    quadratic_cooling: bool = False,
) -> FloatArray:
    """Build the design matrix for a change-point model.

    The first column is the baseload intercept (all ones); subsequent columns
    are heating degree days at each heating breakpoint followed by cooling
    degree days at each cooling breakpoint.

    Args:
        interval_temps (IntervalTemperatures): Pre-computed temperature samples.
        heating_breakpoints (Sequence[float]): Heating balance points.
        cooling_breakpoints (Sequence[float]): Cooling balance points.
        method (DegreeDayMethod): Degree-day aggregation method.
        quadratic_heating (bool): Append squared heating stress.
        quadratic_cooling (bool): Append squared cooling stress.

    Returns:
        FloatArray: A ``(n_intervals, 1 + n_heating + n_cooling)`` matrix.
    """
    columns: list[FloatArray] = [np.ones(interval_temps.n, dtype=np.float64)]
    for base in heating_breakpoints:
        columns.append(degree_days(interval_temps, base, heating=True, method=method))
    for base in cooling_breakpoints:
        columns.append(degree_days(interval_temps, base, heating=False, method=method))
    if quadratic_heating:
        columns.append(
            degree_days(
                interval_temps, heating_breakpoints[0], heating=True, method=method, power=2
            )
        )
    if quadratic_cooling:
        columns.append(
            degree_days(
                interval_temps, cooling_breakpoints[0], heating=False, method=method, power=2
            )
        )
    return np.column_stack(columns)


def classify_regimes(
    interval_temps: IntervalTemperatures,
    heating_breakpoints: Sequence[float],
    cooling_breakpoints: Sequence[float],
    *,
    method: DegreeDayMethod,
) -> list[str]:
    """Label each interval by its active heating/cooling regime.

    Args:
        interval_temps (IntervalTemperatures): Pre-computed temperatures.
        heating_breakpoints (Sequence[float]): Heating balance points.
        cooling_breakpoints (Sequence[float]): Cooling balance points.
        method (DegreeDayMethod): Degree-day aggregation method.

    Returns:
        list[str]: One :class:`Regime` value (as a string) per interval.
    """
    count = interval_temps.n
    heating_active = np.zeros(count, dtype=bool)
    for base in heating_breakpoints:
        heating_active |= (
            degree_days(interval_temps, base, heating=True, method=method) > _REGIME_EPSILON
        )
    cooling_active = np.zeros(count, dtype=bool)
    for base in cooling_breakpoints:
        cooling_active |= (
            degree_days(interval_temps, base, heating=False, method=method) > _REGIME_EPSILON
        )
    return regimes_from_activity(heating_active, cooling_active)


def regimes_from_activity(
    heating_active: npt.NDArray[np.bool_], cooling_active: npt.NDArray[np.bool_]
) -> list[str]:
    """Label intervals from per-interval heating/cooling activity flags.

    Args:
        heating_active (npt.NDArray[np.bool_]): Whether heating is active per
            interval.
        cooling_active (npt.NDArray[np.bool_]): Whether cooling is active per
            interval.

    Returns:
        list[str]: One :class:`Regime` value (as a string) per interval.
    """
    labels: list[str] = []
    for is_heating, is_cooling in zip(
        heating_active.tolist(), cooling_active.tolist(), strict=True
    ):
        if is_heating and is_cooling:
            labels.append(Regime.MIXED.value)
        elif is_heating:
            labels.append(Regime.HEATING.value)
        elif is_cooling:
            labels.append(Regime.COOLING.value)
        else:
            labels.append(Regime.BASELOAD.value)
    return labels
