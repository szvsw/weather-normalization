"""Weather data providers.

A :class:`WeatherProvider` returns an hourly weather frame for a location and
date range. The canonical frame is indexed by a ``DatetimeIndex`` named ``time``.
Aware timestamps identify instants; naive custom timestamps denote local hours.
The frame has at least a ``temp_c`` column
(air temperature in degrees Celsius) and an optional ``rhum`` column (relative
humidity in percent).

Two implementations are provided:

* :class:`MeteostatProvider` fetches and spatially interpolates observations via
  the :mod:`meteostat` API, with a Parquet disk cache keyed by location.
* :class:`InMemoryWeatherProvider` serves a pre-built frame and performs no I/O,
  which makes the whole pipeline testable offline.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Mapping, Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import Protocol, cast, runtime_checkable

import pandas as pd

from weather_normalization.exceptions import NoWeatherStationsError, WeatherDataError
from weather_normalization.models.location import GeoLocation

#: Canonical column name for air temperature in degrees Celsius.
TEMP_C = "temp_c"
#: Canonical column name for relative humidity in percent.
RHUM = "rhum"
#: Canonical name of the hourly index.
TIME_INDEX = "time"


def build_weather_frame(
    times: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    temp_c: Sequence[float],
    rhum: Sequence[float] | None = None,
) -> pd.DataFrame:
    """Build a canonical hourly weather frame.

    Args:
        times (Sequence[pd.Timestamp] | pd.DatetimeIndex): Aware hourly instants
            or naive local hourly timestamps.
        temp_c (Sequence[float]): Air temperature in degrees Celsius, aligned
            with ``times``.
        rhum (Sequence[float] | None): Optional relative humidity in percent.

    Returns:
        pd.DataFrame: A frame indexed by ``time`` with a ``temp_c`` column and,
        when provided, an ``rhum`` column.
    """
    index = pd.DatetimeIndex(times, name=TIME_INDEX)
    data: dict[str, Sequence[float]] = {TEMP_C: temp_c}
    if rhum is not None:
        data[RHUM] = rhum
    return pd.DataFrame(data, index=index)


@runtime_checkable
class WeatherProvider(Protocol):
    """Protocol for objects that supply hourly weather for a location."""

    def hourly_weather(self, location: GeoLocation, start: date, end: date) -> pd.DataFrame:
        """Return hourly weather for ``location`` over ``[start, end)``.

        Args:
            location (GeoLocation): Where to fetch weather for.
            start (date): Inclusive start date.
            end (date): Exclusive end date.

        Returns:
            pd.DataFrame: A canonical hourly weather frame (see module docstring).
        """
        ...


def _slice(frame: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    """Return the rows of ``frame`` whose timestamp lies in ``[start, end)``.

    Args:
        frame (pd.DataFrame): A canonical hourly weather frame.
        start (date): Inclusive start date.
        end (date): Exclusive end date.

    Returns:
        pd.DataFrame: The sliced frame.
    """
    index = pd.DatetimeIndex(frame.index)
    mask = (index >= pd.Timestamp(start, tz=index.tz)) & (index < pd.Timestamp(end, tz=index.tz))
    return frame.loc[mask]


def _merge_weather_frames(existing: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Combine two canonical hourly frames, preferring newer values on overlap."""
    if existing.empty:
        return new
    if new.empty:
        return existing
    combined = pd.concat([existing, new])
    deduped = combined[~combined.index.duplicated(keep="last")]
    result = pd.DataFrame(deduped.sort_index())
    result.attrs = {**existing.attrs, **new.attrs}
    return result


def _covers(frame: pd.DataFrame, start: date, end: date) -> bool:
    """Return whether ``frame`` already spans ``[start, end)`` at hourly grain.

    Args:
        frame (pd.DataFrame): A canonical hourly weather frame.
        start (date): Inclusive start date requested.
        end (date): Exclusive end date requested.

    Returns:
        bool: ``True`` if the frame covers the requested range.
    """
    if frame.empty:
        return False
    zone = pd.DatetimeIndex(frame.index).tz
    last_needed = pd.Timestamp(end, tz=zone) - pd.Timedelta(hours=1)
    first = cast("pd.Timestamp", frame.index.min())
    last = cast("pd.Timestamp", frame.index.max())
    return bool(first <= pd.Timestamp(start, tz=zone) and last >= last_needed)


class MeteostatProvider:
    """Weather provider backed by the meteostat API with a Parquet disk cache.

    Hourly observations from stations near the location are spatially
    interpolated to the point, returned in local wall-clock time, and cached on
    disk keyed by location and requested parameters.

    Attributes:
        station_limit (int): Maximum number of nearby stations to interpolate.
        parameters (tuple[str, ...]): meteostat parameters to request; ``temp``
            is always present and ``rhum`` enables the (future) humidity model.
        cache_dir (Path): Directory holding cached Parquet frames.
        use_cache (bool): Whether to read from and write to the disk cache.
        min_fetch_interval (float): Minimum seconds between Meteostat API fetches
            (0 disables throttling). Applies only on network cache misses.
    """

    def __init__(
        self,
        *,
        station_limit: int = 5,
        parameters: Sequence[str] = ("temp",),
        cache_dir: Path | str | None = None,
        use_cache: bool = True,
        min_fetch_interval: float = 0.0,
    ) -> None:
        """Initialise the provider.

        Args:
            station_limit (int): Maximum number of nearby stations to use.
            parameters (Sequence[str]): meteostat parameter names to request.
            cache_dir (Path | str | None): Cache location; defaults to
                ``~/.cache/weather-normalization/weather``.
            use_cache (bool): Whether to use the on-disk Parquet cache.
            min_fetch_interval (float): Seconds to wait between API fetches.
        """
        self.station_limit = station_limit
        self.parameters = tuple(parameters)
        if cache_dir is None:
            cache_dir = Path.home() / ".cache" / "weather-normalization" / "weather"
        self.cache_dir = Path(cache_dir)
        self.use_cache = use_cache
        self.min_fetch_interval = max(0.0, float(min_fetch_interval))
        self._session_frames: dict[str, pd.DataFrame] = {}
        self._last_fetch_at: float = 0.0

    def _location_key(self, location: GeoLocation) -> str:
        return (
            f"{location.latitude:.5f},{location.longitude:.5f},"
            f"{location.elevation_m},{','.join(self.parameters)},v2,{location.timezone},{self.station_limit}"
        )

    def _session_frame(self, location: GeoLocation) -> pd.DataFrame | None:
        key = self._location_key(location)
        frame = self._session_frames.get(key)
        if frame is not None:
            return frame
        if not self.use_cache:
            return None
        disk = self._read_cache(location)
        if disk is not None:
            self._session_frames[key] = disk
        return disk

    def _store_session_frame(self, location: GeoLocation, frame: pd.DataFrame) -> pd.DataFrame:
        key = self._location_key(location)
        existing = self._session_frames.get(key)
        merged = _merge_weather_frames(existing, frame) if existing is not None else frame
        self._session_frames[key] = merged
        return merged

    def hourly_weather(self, location: GeoLocation, start: date, end: date) -> pd.DataFrame:
        """Return hourly weather, fetching and caching as needed.

        Args:
            location (GeoLocation): Where to fetch weather for.
            start (date): Inclusive start date.
            end (date): Exclusive end date.

        Returns:
            pd.DataFrame: A canonical hourly weather frame restricted to the range.
        """
        frame = self._session_frame(location)
        if frame is not None and _covers(frame, start, end):
            return _slice(frame, start, end)

        fetch_start, fetch_end = start, end
        if frame is not None and not frame.empty:
            cached_min = cast("pd.Timestamp", frame.index.min()).date()
            cached_max = cast("pd.Timestamp", frame.index.max()).date()
            fetch_start = min(start, cached_min)
            fetch_end = max(end, cached_max + timedelta(days=1))

        fresh = self._fetch(location, fetch_start, fetch_end)
        merged = self._store_session_frame(location, fresh)
        if self.use_cache:
            self._write_cache(location, merged)
        return _slice(merged, start, end)

    def _cache_path(self, location: GeoLocation) -> Path:
        """Return the cache file path for a location and the configured params.

        Args:
            location (GeoLocation): The location being cached.

        Returns:
            Path: The Parquet file path (not guaranteed to exist).
        """
        key = self._location_key(location)
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
        return self.cache_dir / f"{digest}.parquet"

    def _read_cache(self, location: GeoLocation) -> pd.DataFrame | None:
        """Read a cached frame for a location if present.

        Args:
            location (GeoLocation): The location to look up.

        Returns:
            pd.DataFrame | None: The cached frame, or ``None`` on a cache miss.
        """
        path = self._cache_path(location)
        if not path.exists():
            return None
        return pd.read_parquet(path)

    def _write_cache(self, location: GeoLocation, frame: pd.DataFrame) -> None:
        """Persist a frame for a location to the disk cache.

        Args:
            location (GeoLocation): The location being cached.
            frame (pd.DataFrame): The canonical frame to persist.
        """
        path = self._cache_path(location)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path)

    def _fetch(self, location: GeoLocation, start: date, end: date) -> pd.DataFrame:
        """Fetch and interpolate hourly weather from meteostat.

        Args:
            location (GeoLocation): Where to fetch weather for.
            start (date): Inclusive start date.
            end (date): Exclusive end date.

        Returns:
            pd.DataFrame: A canonical hourly weather frame in local time.

        Raises:
            NoWeatherStationsError: If meteostat returns no usable data.
        """
        if self.min_fetch_interval > 0:
            elapsed = time.monotonic() - self._last_fetch_at
            if elapsed < self.min_fetch_interval:
                time.sleep(self.min_fetch_interval - elapsed)

        import meteostat as ms

        point = ms.Point(location.latitude, location.longitude, location.elevation_m)
        stations = ms.stations.nearby(point, limit=self.station_limit)
        if stations is None or len(stations) == 0:
            raise NoWeatherStationsError(location.latitude, location.longitude)

        zone = location.timezone or self._station_timezone(stations)
        if zone is None:
            msg = "Cannot resolve local timezone; supply GeoLocation.timezone."
            raise WeatherDataError(msg)
        # Interpolate in UTC, then convert. Padding covers local date boundaries.
        parameters = [ms.Parameter(name) for name in self.parameters]
        series = ms.hourly(
            stations, start - timedelta(days=1), end + timedelta(days=1), parameters=parameters
        )
        frame = ms.interpolate(series, point).fetch(fill=True)
        self._last_fetch_at = time.monotonic()
        if frame is None or frame.empty:
            raise NoWeatherStationsError(location.latitude, location.longitude)

        result = self._to_canonical(frame)
        result.index = pd.DatetimeIndex(result.index).tz_convert(zone)
        result.attrs = {
            "source": "Meteostat spatial interpolation",
            "timezone": zone,
            "stations": ",".join(str(value) for value in stations.index),
            "fill": "fetch(fill=True); per-value origin unavailable",
        }
        return _slice(result, start, end)

    @staticmethod
    def _station_timezone(stations: pd.DataFrame) -> str | None:
        """Extract the nearest station's IANA timezone, if any.

        Args:
            stations (pd.DataFrame): The nearby-stations frame from meteostat.

        Returns:
            str | None: The timezone name, or ``None`` if unavailable.
        """
        if "timezone" not in stations.columns:
            return None
        value = stations.iloc[0]["timezone"]
        return str(value) if isinstance(value, str) and value else None

    @staticmethod
    def _to_canonical(frame: pd.DataFrame) -> pd.DataFrame:
        """Convert a meteostat frame to the canonical schema in UTC.

        Args:
            frame (pd.DataFrame): The frame returned by ``interpolate(...).fetch``.

        Returns:
            pd.DataFrame: A frame indexed by timezone-aware UTC ``time`` with ``temp_c``
            and optional ``rhum`` columns.
        """
        index = pd.DatetimeIndex(frame.index)
        index = index.tz_localize("UTC") if index.tz is None else index.tz_convert("UTC")
        out = pd.DataFrame(index=index)
        out.index.name = TIME_INDEX
        out[TEMP_C] = frame["temp"].to_numpy()
        if "rhum" in frame.columns:
            out[RHUM] = frame["rhum"].to_numpy()
        return out


class InMemoryWeatherProvider:
    """Weather provider that serves a pre-built frame without any I/O.

    Attributes:
        default (pd.DataFrame | None): Frame used for any location not present in
            ``by_location``.
        by_location (Mapping[GeoLocation, pd.DataFrame]): Per-location frames.
    """

    def __init__(
        self,
        weather: pd.DataFrame | Mapping[GeoLocation, pd.DataFrame],
    ) -> None:
        """Initialise the provider.

        Args:
            weather (pd.DataFrame | Mapping[GeoLocation, pd.DataFrame]): Either a
                single canonical frame used for every location, or a mapping of
                location to canonical frame.
        """
        if isinstance(weather, pd.DataFrame):
            self.default: pd.DataFrame | None = weather
            self.by_location: Mapping[GeoLocation, pd.DataFrame] = {}
        else:
            self.default = None
            self.by_location = weather

    def hourly_weather(self, location: GeoLocation, start: date, end: date) -> pd.DataFrame:
        """Return the stored hourly weather for ``location`` over ``[start, end)``.

        Args:
            location (GeoLocation): The location to serve weather for.
            start (date): Inclusive start date.
            end (date): Exclusive end date.

        Returns:
            pd.DataFrame: The sliced canonical frame.

        Raises:
            NoWeatherStationsError: If no frame is registered for the location.
        """
        frame = self.by_location.get(location, self.default)
        if frame is None:
            raise NoWeatherStationsError(location.latitude, location.longitude)
        if isinstance(frame.index, pd.DatetimeIndex) and frame.index.tz and location.timezone:
            frame = frame.tz_convert(location.timezone)
        return _slice(frame, start, end)
