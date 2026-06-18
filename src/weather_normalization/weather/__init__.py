"""Weather acquisition and degree-day feature engineering."""

from weather_normalization.weather.degree_days import (
    FloatArray,
    IntervalTemperatures,
    Regime,
    build_design_matrix,
    classify_regimes,
    convert_temperature,
    daily_energy,
    degree_days,
    interval_days,
    resolve_interval_temperatures,
)
from weather_normalization.weather.provider import (
    RHUM,
    TEMP_C,
    TIME_INDEX,
    InMemoryWeatherProvider,
    MeteostatProvider,
    WeatherProvider,
    build_weather_frame,
)

__all__ = [
    "RHUM",
    "TEMP_C",
    "TIME_INDEX",
    "FloatArray",
    "InMemoryWeatherProvider",
    "IntervalTemperatures",
    "MeteostatProvider",
    "Regime",
    "WeatherProvider",
    "build_design_matrix",
    "build_weather_frame",
    "classify_regimes",
    "convert_temperature",
    "daily_energy",
    "degree_days",
    "interval_days",
    "resolve_interval_temperatures",
]
