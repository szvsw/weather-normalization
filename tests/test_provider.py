"""Tests for the in-memory weather provider and frame helpers."""

from __future__ import annotations

from datetime import date

import pytest

from weather_normalization import InMemoryWeatherProvider, NoWeatherStationsError
from weather_normalization.synthetic import LOCATION, constant_weather
from weather_normalization.weather.provider import TEMP_C


def test_inmemory_provider_slices_requested_range() -> None:
    provider = InMemoryWeatherProvider(constant_weather(date(2021, 1, 1), date(2021, 1, 5), 10.0))
    frame = provider.hourly_weather(LOCATION, date(2021, 1, 2), date(2021, 1, 3))
    assert len(frame) == 24
    assert TEMP_C in frame.columns


def test_inmemory_provider_missing_location_raises() -> None:
    provider = InMemoryWeatherProvider({})
    with pytest.raises(NoWeatherStationsError):
        provider.hourly_weather(LOCATION, date(2021, 1, 1), date(2021, 1, 2))
