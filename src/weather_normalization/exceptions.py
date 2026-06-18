"""Custom exception hierarchy for the :mod:`weather_normalization` package.

All errors raised by this package derive from :class:`WeatherNormalizationError`
so callers can catch the whole family with a single ``except`` clause. Concrete
exceptions build their own messages inside ``__init__`` so call sites stay terse.
"""

from __future__ import annotations


class WeatherNormalizationError(Exception):
    """Base class for every error raised by this package."""


class ConfigurationError(WeatherNormalizationError):
    """Raised when a configuration object is internally inconsistent."""

    def __init__(self, detail: str) -> None:
        """Initialise the error.

        Args:
            detail (str): Human readable description of the misconfiguration.
        """
        super().__init__(detail)
        self.detail = detail


class InsufficientDataError(WeatherNormalizationError):
    """Raised when there are too few observations to identify a model."""

    def __init__(self, n_observations: int, n_parameters: int) -> None:
        """Initialise the error.

        Args:
            n_observations (int): Number of usable observations supplied.
            n_parameters (int): Number of free parameters the model would need.
        """
        self.n_observations = n_observations
        self.n_parameters = n_parameters
        message = (
            f"Need at least two more observations than free parameters; "
            f"got {n_observations} observations for {n_parameters} parameters."
        )
        super().__init__(message)


class WeatherDataError(WeatherNormalizationError):
    """Base class for failures while retrieving or aligning weather data."""


class NoWeatherStationsError(WeatherDataError):
    """Raised when no weather data is available near a location."""

    def __init__(self, latitude: float, longitude: float) -> None:
        """Initialise the error.

        Args:
            latitude (float): Latitude that was queried, in decimal degrees.
            longitude (float): Longitude that was queried, in decimal degrees.
        """
        self.latitude = latitude
        self.longitude = longitude
        message = f"No weather data could be retrieved for ({latitude}, {longitude})."
        super().__init__(message)


class IntervalCoverageError(WeatherDataError):
    """Raised when an interval has no overlapping hourly weather samples."""

    def __init__(self, start: object, end: object) -> None:
        """Initialise the error.

        Args:
            start (object): Inclusive start of the interval lacking coverage.
            end (object): Exclusive end of the interval lacking coverage.
        """
        self.start = start
        self.end = end
        message = f"No weather samples cover the interval [{start}, {end})."
        super().__init__(message)
