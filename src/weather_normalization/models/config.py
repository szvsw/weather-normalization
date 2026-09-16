"""Configuration models controlling how change-point models are fitted.

The configuration is split into two layers:

* :class:`FuelModelConfig` controls fitting for a single fuel (balance-point
  policy, allowed complexity, degree-day method, noise model, and the model
  selection criterion).
* :class:`BuildingConfig` maps each fuel to a :class:`FuelModelConfig`, with a
  fuel-aware fallback so that, e.g., natural gas defaults to heating-only.

Defaults are deliberately conservative: at most one breakpoint per direction is
explored, which keeps models robust on sparse monthly data.
"""

from __future__ import annotations

from collections.abc import Collection
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from weather_normalization.models.energy import FuelType, TemperatureUnit
from weather_normalization.models.quality import DataQualityConfig


class ResponseForm(StrEnum):
    """Weather-response candidates allowed in one direction."""

    LINEAR = "linear"
    QUADRATIC = "quadratic"
    AUTO = "auto"


class FitWeighting(StrEnum):
    """Precision weighting of interval daily energy."""

    NONE = "none"
    DURATION = "duration"


class ValidationStrategy(StrEnum):
    """How chronological observations are partitioned for validation."""

    INTERLEAVED = "interleaved"
    BLOCKED = "blocked"
    LEAVE_ONE_YEAR_OUT = "leave_one_year_out"


class DegreeDayMethod(StrEnum):
    """How degree days are computed from the hourly temperature series."""

    HOURLY = "hourly"
    DAILY_MEAN = "daily_mean"


class BalancePointMode(StrEnum):
    """Whether balance points are fixed by the user or fitted by the model."""

    FIXED = "fixed"
    FREE = "free"


class NoiseMode(StrEnum):
    """Which residual noise model to estimate and attach to the fit."""

    NONE = "none"
    HOMOSCEDASTIC = "homoscedastic"
    HETEROSCEDASTIC = "heteroscedastic"


class SelectionCriterion(StrEnum):
    """Criterion used to choose between candidate model complexities."""

    AICC = "aicc"
    BIC = "bic"
    CV_RMSE = "cv_rmse"
    ADJUSTED_R2 = "adjusted_r2"


class ElectricityEndUsePrior(StrEnum):
    """Optional building-level prior for electricity heating/cooling end uses."""

    NONE = "none"
    REQUIRE_HEATING_IF_NO_HEATING_FUEL = "require_heating_if_no_heating_fuel"
    KNOWN_ALL_ELECTRIC = "known_all_electric"


class BalancePointConfig(BaseModel):
    """Policy for the heating and cooling balance points (changepoints).

    Numeric values are interpreted in the dataset's temperature unit. The
    omitted bounds resolve to 50-75°F and a 1°F grid, or their Celsius equivalents.

    Attributes:
        mode (BalancePointMode): ``FIXED`` to use the provided ``heating`` and
            ``cooling`` values, or ``FREE`` to fit them within ``[lower, upper]``.
        heating (float | None): Fixed heating balance point (used when fixed).
        cooling (float | None): Fixed cooling balance point (used when fixed).
        lower (float): Inclusive lower bound of the free-search grid.
        upper (float): Inclusive upper bound of the free-search grid.
        step (float): Grid resolution for the initial breakpoint search.
        shared (bool | None): For a single-heating, single-cooling model, whether
            the heating and cooling breakpoints coincide. ``None`` lets model
            selection try both shared and separate breakpoints.
    """

    model_config = ConfigDict(extra="forbid")

    mode: BalancePointMode = Field(
        default=BalancePointMode.FREE,
        description="Whether balance points are fixed or fitted.",
    )
    heating: float | None = Field(
        default=None,
        description="Fixed heating balance point in the dataset temperature unit.",
    )
    cooling: float | None = Field(
        default=None,
        description="Fixed cooling balance point in the dataset temperature unit.",
    )
    lower: float | None = Field(
        default=None,
        description="Lower bound of the free balance-point search grid.",
    )
    upper: float | None = Field(
        default=None,
        description="Upper bound of the free balance-point search grid.",
    )
    step: float | None = Field(
        default=None,
        gt=0.0,
        description="Resolution of the initial balance-point search grid.",
    )
    shared: bool | None = Field(
        default=None,
        description="Share one breakpoint between heating and cooling; None = auto.",
    )

    @model_validator(mode="after")
    def _check_bounds(self) -> BalancePointConfig:
        """Validate that the search grid is well ordered.

        Returns:
            BalancePointConfig: The validated configuration.

        Raises:
            ValueError: If ``lower`` is not strictly below ``upper``.
        """
        if self.lower is not None and self.upper is not None and self.lower >= self.upper:
            msg = f"lower ({self.lower}) must be below upper ({self.upper})."
            raise ValueError(msg)
        return self

    def resolved(self, unit: TemperatureUnit) -> BalancePointConfig:
        """Resolve omitted values to the physical 50-75°F, 1°F grid."""
        celsius = unit == TemperatureUnit.CELSIUS
        defaults = (10.0, 215.0 / 9.0, 5.0 / 9.0) if celsius else (50.0, 75.0, 1.0)
        values = self.model_dump()
        for name, default in zip(("lower", "upper", "step"), defaults, strict=True):
            if values[name] is None:
                values[name] = default
        return BalancePointConfig.model_validate(values)


class FuelModelConfig(BaseModel):
    """Fitting configuration for a single fuel.

    Attributes:
        balance_point (BalancePointConfig): Balance-point policy.
        allow_heating (bool): Whether a heating component may be included.
        allow_cooling (bool): Whether a cooling component may be included.
        min_heating_breakpoints (int): Minimum heating breakpoints to consider.
        max_heating_breakpoints (int): Maximum heating breakpoints to consider.
        min_cooling_breakpoints (int): Minimum cooling breakpoints to consider.
        max_cooling_breakpoints (int): Maximum cooling breakpoints to consider.
        degree_day_method (DegreeDayMethod): Hourly-integrated or daily-mean DDs.
        noise (NoiseMode): Residual noise model to estimate.
        selection_criterion (SelectionCriterion): How to rank candidate models.
        nonnegative (bool): Constrain baseload and slopes to be non-negative.
        enforce_heating_le_cooling (bool): Require the heating breakpoint to sit
            at or below the cooling breakpoint when both are present.
        cv_folds (int): Number of folds used when the criterion is ``CV_RMSE``.
    """

    model_config = ConfigDict(extra="forbid")
    heating_response: ResponseForm = ResponseForm.LINEAR
    cooling_response: ResponseForm = ResponseForm.LINEAR
    weighting: FitWeighting = FitWeighting.NONE
    cv_strategy: ValidationStrategy = ValidationStrategy.INTERLEAVED

    balance_point: BalancePointConfig = Field(
        default_factory=BalancePointConfig,
        description="Balance-point (changepoint) policy.",
    )
    allow_heating: bool = Field(
        default=True,
        description="Whether a heating component is permitted for this fuel.",
    )
    allow_cooling: bool = Field(
        default=True,
        description="Whether a cooling component is permitted for this fuel.",
    )
    min_heating_breakpoints: int = Field(
        default=0,
        ge=0,
        description="Minimum number of heating breakpoints to consider.",
    )
    max_heating_breakpoints: int = Field(
        default=1,
        ge=0,
        description="Maximum number of heating breakpoints to consider.",
    )
    min_cooling_breakpoints: int = Field(
        default=0,
        ge=0,
        description="Minimum number of cooling breakpoints to consider.",
    )
    max_cooling_breakpoints: int = Field(
        default=1,
        ge=0,
        description="Maximum number of cooling breakpoints to consider.",
    )
    degree_day_method: DegreeDayMethod = Field(
        default=DegreeDayMethod.HOURLY,
        description="How degree days are aggregated from the hourly series.",
    )
    noise: NoiseMode = Field(
        default=NoiseMode.HOMOSCEDASTIC,
        description="Residual noise model to estimate and return.",
    )
    selection_criterion: SelectionCriterion = Field(
        default=SelectionCriterion.AICC,
        description="Criterion used to choose the model complexity.",
    )
    nonnegative: bool = Field(
        default=True,
        description="Constrain baseload and slopes to be non-negative.",
    )
    enforce_heating_le_cooling: bool = Field(
        default=True,
        description="Require heating breakpoint <= cooling breakpoint when both exist.",
    )
    cv_folds: int = Field(
        default=3,
        ge=2,
        description="Number of cross-validation folds for the CV-RMSE criterion.",
    )

    @model_validator(mode="after")
    def _check_ranges(self) -> FuelModelConfig:
        """Validate breakpoint ranges against each other and the allow flags.

        Returns:
            FuelModelConfig: The validated configuration.

        Raises:
            ValueError: If a minimum exceeds its maximum, or a positive minimum
                is requested for a disallowed direction.
        """
        for form, low, high in (
            (self.heating_response, self.min_heating_breakpoints, self.max_heating_breakpoints),
            (self.cooling_response, self.min_cooling_breakpoints, self.max_cooling_breakpoints),
        ):
            if form != ResponseForm.LINEAR and not self.nonnegative:
                msg = "Quadratic candidates require nonnegative fitting."
                raise ValueError(msg)
            if (form == ResponseForm.QUADRATIC and high > 1) or (
                form == ResponseForm.AUTO and low > 1
            ):
                msg = "Quadratic responses require at most one breakpoint per direction."
                raise ValueError(msg)
        if self.min_heating_breakpoints > self.max_heating_breakpoints:
            msg = "min_heating_breakpoints cannot exceed max_heating_breakpoints."
            raise ValueError(msg)
        if self.min_cooling_breakpoints > self.max_cooling_breakpoints:
            msg = "min_cooling_breakpoints cannot exceed max_cooling_breakpoints."
            raise ValueError(msg)
        if not self.allow_heating and self.min_heating_breakpoints > 0:
            msg = "min_heating_breakpoints must be 0 when heating is not allowed."
            raise ValueError(msg)
        if not self.allow_cooling and self.min_cooling_breakpoints > 0:
            msg = "min_cooling_breakpoints must be 0 when cooling is not allowed."
            raise ValueError(msg)
        return self

    def heating_breakpoint_range(self) -> tuple[int, int]:
        """Return the inclusive ``(min, max)`` heating breakpoint counts to try.

        Returns:
            tuple[int, int]: ``(0, 0)`` when heating is disallowed, otherwise the
            configured range.
        """
        if not self.allow_heating:
            return (0, 0)
        return (self.min_heating_breakpoints, self.max_heating_breakpoints)

    def cooling_breakpoint_range(self) -> tuple[int, int]:
        """Return the inclusive ``(min, max)`` cooling breakpoint counts to try.

        Returns:
            tuple[int, int]: ``(0, 0)`` when cooling is disallowed, otherwise the
            configured range.
        """
        if not self.allow_cooling:
            return (0, 0)
        return (self.min_cooling_breakpoints, self.max_cooling_breakpoints)


_HEATING_ONLY_FUELS = frozenset({
    FuelType.NATURAL_GAS,
    FuelType.FUEL_OIL,
    FuelType.PROPANE,
    FuelType.DISTRICT_HEATING,
    FuelType.STEAM,
})
_COOLING_ONLY_FUELS = frozenset({FuelType.DISTRICT_COOLING})


def default_config_for_fuel(fuel: FuelType) -> FuelModelConfig:
    """Return a sensible default configuration for a fuel.

    Fuels that physically serve only heating (gas, oil, propane, district heat,
    steam) default to heating-only, district cooling defaults to cooling-only,
    and everything else (electricity, other) is allowed to use both.

    Args:
        fuel (FuelType): The fuel to build a default configuration for.

    Returns:
        FuelModelConfig: A configuration with appropriate heating/cooling
        eligibility for the fuel.
    """
    if fuel in _HEATING_ONLY_FUELS:
        return FuelModelConfig(allow_cooling=False)
    if fuel in _COOLING_ONLY_FUELS:
        return FuelModelConfig(allow_heating=False)
    return FuelModelConfig()


class BuildingConfig(BaseModel):
    """Per-building configuration mapping each fuel to a fitting configuration.

    Attributes:
        default (FuelModelConfig | None): Fallback configuration applied to any
            fuel without an explicit entry. When ``None``, a fuel-aware default
            from :func:`default_config_for_fuel` is used instead.
        per_fuel (dict[FuelType, FuelModelConfig]): Explicit per-fuel overrides.
        electricity_end_use_prior (ElectricityEndUsePrior): Optional
            building-level prior for electricity end uses. ``NONE`` preserves the
            fuel-in-isolation defaults. ``REQUIRE_HEATING_IF_NO_HEATING_FUEL``
            requires a heating term when no heating-only fuel is observed.
            ``KNOWN_ALL_ELECTRIC`` requires heating and cooling terms. These are
            structural constraints, not evidence of nonzero fitted slopes.
    """

    model_config = ConfigDict(extra="forbid")
    data_quality: DataQualityConfig = Field(default_factory=DataQualityConfig)

    default: FuelModelConfig | None = Field(
        default=None,
        description="Fallback config; None uses a fuel-aware default per fuel.",
    )
    per_fuel: dict[FuelType, FuelModelConfig] = Field(
        default_factory=dict,
        description="Explicit per-fuel configuration overrides.",
    )
    electricity_end_use_prior: ElectricityEndUsePrior = Field(
        default=ElectricityEndUsePrior.NONE,
        description="Optional building-level electricity end-use prior.",
    )

    def for_fuel(
        self, fuel: FuelType, present_fuels: Collection[FuelType] | None = None
    ) -> FuelModelConfig:
        """Resolve the configuration to use for a given fuel.

        Resolution order is: an explicit ``per_fuel`` entry, then ``default`` if
        set, then the fuel-aware default from :func:`default_config_for_fuel`.
        An enabled electricity prior then imposes its structural requirements,
        including on explicit per-fuel overrides.

        Args:
            fuel (FuelType): The fuel whose configuration is requested.
            present_fuels (Collection[FuelType] | None): Fuels observed for this
                building. Used only by opt-in electricity end-use priors.

        Returns:
            FuelModelConfig: The configuration to use for the fuel.
        """
        if fuel in self.per_fuel:
            config = self.per_fuel[fuel]
        elif self.default is not None:
            config = self.default
        else:
            config = default_config_for_fuel(fuel)
        return self._with_electricity_prior(fuel, config, present_fuels)

    def _with_electricity_prior(
        self,
        fuel: FuelType,
        config: FuelModelConfig,
        present_fuels: Collection[FuelType] | None,
    ) -> FuelModelConfig:
        """Apply the optional building-level electricity prior."""
        if (
            fuel != FuelType.ELECTRICITY
            or self.electricity_end_use_prior == ElectricityEndUsePrior.NONE
        ):
            return config

        updates: dict[str, object] = {}
        if self.electricity_end_use_prior == ElectricityEndUsePrior.KNOWN_ALL_ELECTRIC:
            updates = {
                "allow_heating": True,
                "allow_cooling": True,
                "min_heating_breakpoints": max(1, config.min_heating_breakpoints),
                "max_heating_breakpoints": max(1, config.max_heating_breakpoints),
                "min_cooling_breakpoints": max(1, config.min_cooling_breakpoints),
                "max_cooling_breakpoints": max(1, config.max_cooling_breakpoints),
            }
        elif present_fuels is not None and not (_HEATING_ONLY_FUELS & set(present_fuels)):
            updates = {
                "allow_heating": True,
                "min_heating_breakpoints": max(1, config.min_heating_breakpoints),
                "max_heating_breakpoints": max(1, config.max_heating_breakpoints),
            }

        return config.model_copy(update=updates) if updates else config
