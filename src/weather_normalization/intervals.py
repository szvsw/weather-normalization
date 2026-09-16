"""Calendar interval helpers for measured and reference energy."""

from datetime import date
from itertools import pairwise

from weather_normalization.models.energy import DateInterval


def month_intervals(year: int) -> list[DateInterval]:
    """Return all twelve half-open calendar months, including December."""
    starts = [date(year, month, 1) for month in range(1, 13)] + [date(year + 1, 1, 1)]
    return [DateInterval(start=a, end=b) for a, b in pairwise(starts)]
