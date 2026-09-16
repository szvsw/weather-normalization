"""Geographic location model used to fetch weather data."""

from __future__ import annotations

from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator


class GeoLocation(BaseModel):
    """A geographic point describing where a building is located.

    The location is used to retrieve hourly weather observations (via
    :mod:`meteostat`) which in turn drive the degree-day computation. The model
    is frozen so it can be used as a dictionary key and as part of a cache key.

    Attributes:
        latitude (float): Site latitude in decimal degrees, within ``[-90, 90]``.
        longitude (float): Site longitude in decimal degrees, within ``[-180, 180]``.
        elevation_m (int | None): Optional elevation in metres above sea level.
            Supplying it improves meteostat's spatial interpolation and lapse-rate
            correction.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    latitude: float = Field(
        ...,
        ge=-90.0,
        le=90.0,
        description="Site latitude in decimal degrees.",
    )
    longitude: float = Field(
        ...,
        ge=-180.0,
        le=180.0,
        description="Site longitude in decimal degrees.",
    )
    elevation_m: int | None = Field(
        default=None,
        description="Elevation in metres above sea level; improves interpolation.",
    )
    timezone: str | None = None

    @field_validator("timezone")
    @classmethod
    def _check_timezone(cls, value: str | None) -> str | None:
        """Validate an explicitly supplied IANA timezone."""
        if value is not None:
            try:
                ZoneInfo(value)
            except ZoneInfoNotFoundError as error:
                msg = f"Unknown IANA timezone: {value}."
                raise ValueError(msg) from error
        return value
