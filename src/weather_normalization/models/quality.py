"""Serializable input-quality and weather-support diagnostics."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class QualityMode(StrEnum):
    """Whether failed completeness checks warn or raise."""

    WARN = "warn"
    STRICT = "strict"


class DataQualityConfig(BaseModel):
    """Completeness screening, not a claim of protocol compliance."""

    model_config = ConfigDict(extra="forbid")
    mode: QualityMode = QualityMode.WARN
    min_weather_coverage: float = Field(default=0.9, gt=0, le=1)
    min_baseline_days: int = Field(default=365, ge=0)
    max_missing_energy_days: int = Field(default=37, ge=0)


class QualityIssue(BaseModel):
    """One machine-readable diagnostic with a human-readable explanation."""

    code: str
    message: str
    completeness: bool = False


class QualityReport(BaseModel):
    """Input coverage and advisory findings for one fuel or prediction."""

    issues: list[QualityIssue] = Field(default_factory=list)
    weather_coverage: list[float] = Field(default_factory=list)
    baseline_days: int | None = None
    missing_energy_days: int = 0
    estimated_days: int = 0
    missing_quarters: list[int] = Field(default_factory=list)
    weather_provenance: dict[str, str] = Field(default_factory=dict)
    outside_temperature_fraction: float | None = None
    outside_feature_intervals: list[int] = Field(default_factory=list)

    def add(self, code: str, message: str, *, completeness: bool = False) -> None:
        """Append a diagnostic without applying a warning policy."""
        self.issues.append(QualityIssue(code=code, message=message, completeness=completeness))


class WeatherSupport(BaseModel):
    """Training temperature and design-feature ranges in model units."""

    temperature_min: float
    temperature_max: float
    feature_min: list[float]
    feature_max: list[float]
