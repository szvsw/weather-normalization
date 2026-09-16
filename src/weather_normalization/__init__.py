"""Weather normalization for monthly metered building energy data.

This package fits interpretable change-point (degree-day) models that relate
daily energy (gross or per unit floor area) to heating and cooling degree days,
then uses them to predict ("normalize") energy under different weather. See :func:`fit_building`
and :func:`normalize` for the high-level entry points.
"""

from importlib.metadata import PackageNotFoundError, version

from weather_normalization.exceptions import (
    ConfigurationError,
    InsufficientDataError,
    IntervalCoverageError,
    NoWeatherStationsError,
    WeatherDataError,
    WeatherNormalizationError,
)
from weather_normalization.models import (
    BalancePointConfig,
    BalancePointMode,
    BuildingConfig,
    BuildingEnergyData,
    BuildingModel,
    BuildingPrediction,
    DateInterval,
    DegreeDayMethod,
    ElectricityEndUsePrior,
    EnergyUnit,
    FitCandidateDiagnostic,
    FittedFuelModel,
    FuelModelConfig,
    FuelPrediction,
    FuelSeries,
    FuelType,
    GeoLocation,
    GoodnessOfFit,
    MeterInterval,
    NoiseMode,
    NoiseModel,
    PredictionPoint,
    Segment,
    SegmentKind,
    SelectionCriterion,
    TemperatureUnit,
    WeatherIdentifiabilityDiagnostic,
    WeatherIdentifiabilityStatus,
    default_config_for_fuel,
)
from weather_normalization.normalize import fit_building, normalize
from weather_normalization.weather import (
    InMemoryWeatherProvider,
    MeteostatProvider,
    WeatherProvider,
    build_weather_frame,
)

try:
    __version__ = version("weather-normalization")
except PackageNotFoundError:  # pragma: no cover - package is not installed
    __version__ = "0.0.0"


def hello() -> str:
    """Return a friendly greeting. Placeholder for the package's first export.

    Returns:
        str: A fixed greeting string.
    """
    return "Hello from weather-normalization!"


__all__ = [
    "BalancePointConfig",
    "BalancePointMode",
    "BuildingConfig",
    "BuildingEnergyData",
    "BuildingModel",
    "BuildingPrediction",
    "ConfigurationError",
    "DateInterval",
    "DegreeDayMethod",
    "ElectricityEndUsePrior",
    "EnergyUnit",
    "FitCandidateDiagnostic",
    "FittedFuelModel",
    "FuelModelConfig",
    "FuelPrediction",
    "FuelSeries",
    "FuelType",
    "GeoLocation",
    "GoodnessOfFit",
    "InMemoryWeatherProvider",
    "InsufficientDataError",
    "IntervalCoverageError",
    "MeteostatProvider",
    "MeterInterval",
    "NoWeatherStationsError",
    "NoiseMode",
    "NoiseModel",
    "PredictionPoint",
    "Segment",
    "SegmentKind",
    "SelectionCriterion",
    "TemperatureUnit",
    "WeatherDataError",
    "WeatherIdentifiabilityDiagnostic",
    "WeatherIdentifiabilityStatus",
    "WeatherNormalizationError",
    "WeatherProvider",
    "__version__",
    "build_weather_frame",
    "default_config_for_fuel",
    "fit_building",
    "hello",
    "normalize",
]
