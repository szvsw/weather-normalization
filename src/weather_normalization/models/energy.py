"""Energy data input models: fuels, units, metered intervals, and datasets."""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from itertools import pairwise
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from weather_normalization.models.location import GeoLocation


class FuelType(StrEnum):
    """Energy carriers that can be metered for a building.

    The set is intentionally small but covers the common cases. ``OTHER`` is a
    catch-all for carriers that do not need their own identity.
    """

    ELECTRICITY = "electricity"
    NATURAL_GAS = "natural_gas"
    FUEL_OIL = "fuel_oil"
    PROPANE = "propane"
    DISTRICT_HEATING = "district_heating"
    DISTRICT_COOLING = "district_cooling"
    STEAM = "steam"
    OTHER = "other"


class EnergyUnit(StrEnum):
    """Energy units accepted by the response model.

    Values may be gross building energy or energy normalized by floor area. The
    fitting equations only divide interval energy by interval duration, so both
    representations share the same model implementation.
    """

    KBTU = "kBtu"
    KWH = "kWh"
    KBTU_PER_SQFT = "kBtu/sqft"
    KWH_PER_M2 = "kWh/m2"
    WH_PER_M2 = "Wh/m2"
    MJ_PER_M2 = "MJ/m2"


class TemperatureUnit(StrEnum):
    """Temperature units used for balance points and degree-day computation."""

    FAHRENHEIT = "fahrenheit"
    CELSIUS = "celsius"


class DateInterval(BaseModel):
    """A half-open date interval ``[start, end)``.

    Attributes:
        start (date): Inclusive start date of the interval.
        end (date): Exclusive end date of the interval.
    """

    model_config = ConfigDict(extra="forbid")

    start: date = Field(..., description="Inclusive start date of the interval.")
    end: date = Field(..., description="Exclusive end date of the interval.")

    @model_validator(mode="after")
    def _check_order(self) -> DateInterval:
        """Ensure ``end`` is strictly after ``start``.

        Returns:
            DateInterval: The validated interval.

        Raises:
            ValueError: If ``end`` is not strictly after ``start``.
        """
        if self.end <= self.start:
            msg = f"end ({self.end}) must be strictly after start ({self.start})."
            raise ValueError(msg)
        return self

    @property
    def days(self) -> int:
        """int: Number of days spanned by the interval (``end - start``)."""
        return (self.end - self.start).days


class MeterInterval(DateInterval):
    """A metered energy reading over a date interval.

    Attributes:
        start (date): Inclusive start date of the reading.
        end (date): Exclusive end date of the reading.
        value (float): Energy consumed during the interval, expressed in the
            dataset's :class:`EnergyUnit` (e.g. ``kBtu`` or ``kBtu/sqft``).
    """

    value: float = Field(
        ...,
        ge=0.0,
        allow_inf_nan=False,
        description="Energy for the interval (e.g. kBtu or kBtu/sqft).",
    )
    estimated: bool = False

    @property
    def daily_value(self) -> float:
        """float: Daily energy in the supplied units (``value`` divided by ``days``)."""
        return self.value / self.days


class FuelSeries(BaseModel):
    """An ordered collection of metered intervals for a single fuel.

    A bare ``list`` of intervals is accepted and automatically wrapped, so both
    ``FuelSeries(intervals=[...])`` and ``[...]`` work as dictionary values in
    :class:`BuildingEnergyData`.

    Attributes:
        intervals (list[MeterInterval]): The metered readings; at least one.
    """

    model_config = ConfigDict(extra="forbid")

    intervals: list[MeterInterval] = Field(
        ...,
        min_length=1,
        description="Metered readings for this fuel; at least one interval.",
    )

    @model_validator(mode="before")
    @classmethod
    def _wrap_list(cls, data: Any) -> Any:
        """Allow a bare list of intervals to stand in for the full model.

        Args:
            data (Any): Raw input; either a mapping or a list of intervals.

        Returns:
            Any: A mapping suitable for normal model validation.
        """
        if isinstance(data, list):
            return {"intervals": data}
        return data

    @property
    def span(self) -> tuple[date, date]:
        """tuple[date, date]: Earliest start and latest end across intervals."""
        return (
            min(interval.start for interval in self.intervals),
            max(interval.end for interval in self.intervals),
        )

    def ordered(self) -> list[MeterInterval]:
        """Return the intervals sorted by start date.

        Returns:
            list[MeterInterval]: Intervals in chronological order.
        """
        return sorted(self.intervals, key=lambda interval: interval.start)

    @model_validator(mode="after")
    def _check_overlap(self) -> FuelSeries:
        """Reject duplicate or overlapping bills for a single fuel."""
        ordered = self.ordered()
        if any(b.start < a.end for a, b in pairwise(ordered)):
            msg = "Meter intervals for a fuel must not overlap or duplicate one another."
            raise ValueError(msg)
        return self


class BuildingEnergyData(BaseModel):
    """The primary input: a location plus per-fuel metered intervals.

    Attributes:
        location (GeoLocation): Where the building is, used to fetch weather.
        fuels (dict[FuelType, FuelSeries]): Metered readings keyed by fuel. At
            least one fuel must be present.
        energy_unit (EnergyUnit): Energy unit shared by every reading.
        temperature_unit (TemperatureUnit): Unit for balance points and degree
            days. Defaults to Fahrenheit to match common US conventions.
    """

    model_config = ConfigDict(extra="forbid")

    location: GeoLocation = Field(..., description="Building location.")
    fuels: dict[FuelType, FuelSeries] = Field(
        ...,
        min_length=1,
        description="Per-fuel metered intervals; at least one fuel.",
    )
    energy_unit: EnergyUnit = Field(
        ...,
        description="Energy unit shared by all readings.",
    )
    temperature_unit: TemperatureUnit = Field(
        default=TemperatureUnit.FAHRENHEIT,
        description="Unit for balance points and degree-day values.",
    )

    @property
    def date_span(self) -> tuple[date, date]:
        """tuple[date, date]: Overall ``(min start, max end)`` across all fuels."""
        spans = [series.span for series in self.fuels.values()]
        return (
            min(start for start, _ in spans),
            max(end for _, end in spans),
        )
