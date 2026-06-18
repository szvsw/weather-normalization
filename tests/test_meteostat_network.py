"""Live meteostat smoke test.

Marked ``network`` and deselected by default (see ``addopts`` in pyproject).
Run explicitly with ``uv run pytest -m network``.
"""

from __future__ import annotations

from datetime import date

import pytest

from weather_normalization import MeteostatProvider
from weather_normalization.synthetic import LOCATION
from weather_normalization.weather.provider import TEMP_C

pytestmark = pytest.mark.network


def test_meteostat_provider_fetches_hourly_temperature() -> None:
    provider = MeteostatProvider(use_cache=False)
    frame = provider.hourly_weather(LOCATION, date(2022, 1, 1), date(2022, 1, 8))
    assert TEMP_C in frame.columns
    assert len(frame) > 0
