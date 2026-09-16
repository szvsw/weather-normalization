"""Weather normalization for monthly metered building energy data.

This package fits interpretable change-point (degree-day) models that relate
daily energy (gross or per unit floor area) to heating and cooling degree days,
then uses them to predict ("normalize") energy under different weather. See :func:`fit_building`
and :func:`normalize` for the high-level entry points.
"""

from importlib.metadata import PackageNotFoundError, version

from weather_normalization.evaluation import (
    ComparisonResult,
    EvaluationResult,
    compare_reporting_period,
    evaluate,
)
from weather_normalization.exceptions import (
    ConfigurationError,
    InsufficientDataError,
    IntervalCoverageError,
    NoWeatherStationsError,
    WeatherDataError,
    WeatherNormalizationError,
)
from weather_normalization.intervals import month_intervals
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
    FitWeighting,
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
    ResponseForm,
    Segment,
    SegmentKind,
    SelectionCriterion,
    TemperatureUnit,
    ValidationStrategy,
    WeatherIdentifiabilityDiagnostic,
    WeatherIdentifiabilityStatus,
    default_config_for_fuel,
)
from weather_normalization.models.quality import (
    DataQualityConfig,
    QualityMode,
    QualityReport,
    WeatherSupport,
)
from weather_normalization.normalize import fit_building, normalize
from weather_normalization.quality import DataQualityWarning, validate_data
from weather_normalization.uncertainty import (
    BootstrapConfig,
    BootstrapMethod,
    UncertaintyResult,
    estimate_uncertainty,
)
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
    "BootstrapConfig",
    "BootstrapMethod",
    "BuildingConfig",
    "BuildingEnergyData",
    "BuildingModel",
    "BuildingPrediction",
    "ComparisonResult",
    "ConfigurationError",
    "DataQualityConfig",
    "DataQualityWarning",
    "DateInterval",
    "DegreeDayMethod",
    "ElectricityEndUsePrior",
    "EnergyUnit",
    "EvaluationResult",
    "FitCandidateDiagnostic",
    "FitWeighting",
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
    "QualityMode",
    "QualityReport",
    "ResponseForm",
    "Segment",
    "SegmentKind",
    "SelectionCriterion",
    "TemperatureUnit",
    "UncertaintyResult",
    "ValidationStrategy",
    "WeatherDataError",
    "WeatherIdentifiabilityDiagnostic",
    "WeatherIdentifiabilityStatus",
    "WeatherNormalizationError",
    "WeatherProvider",
    "WeatherSupport",
    "__version__",
    "build_weather_frame",
    "compare_reporting_period",
    "default_config_for_fuel",
    "estimate_uncertainty",
    "evaluate",
    "fit_building",
    "hello",
    "month_intervals",
    "normalize",
    "validate_data",
]
