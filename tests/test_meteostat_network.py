"""Live meteostat smoke test.

Marked ``network`` and deselected by default (see ``addopts`` in pyproject).
Run explicitly with ``uv run pytest -m network``.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from weather_normalization import MeteostatProvider
from weather_normalization.synthetic import LOCATION
from weather_normalization.weather.provider import TEMP_C

pytestmark = pytest.mark.network


def test_meteostat_provider_fetches_hourly_temperature(tmp_path: Path) -> None:
    provider = MeteostatProvider(cache_dir=tmp_path)
    frame = provider.hourly_weather(LOCATION, date(2022, 3, 12), date(2022, 3, 15))
    assert TEMP_C in frame.columns
    assert isinstance(frame.index, pd.DatetimeIndex)
    assert str(frame.index.tz) == "America/New_York"
    assert len(frame) == 71  # Includes the spring DST transition.
    assert frame.index.is_unique
    assert frame.index[0] == pd.Timestamp("2022-03-12", tz="America/New_York")
    assert frame.attrs["timezone"] == "America/New_York"
    cached = MeteostatProvider(cache_dir=tmp_path).hourly_weather(
        LOCATION, date(2022, 3, 12), date(2022, 3, 15)
    )
    pd.testing.assert_frame_equal(frame, cached)
    assert frame.attrs == cached.attrs
