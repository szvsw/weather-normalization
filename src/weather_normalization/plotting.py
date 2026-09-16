"""Diagnostic plots and textual summaries for fitted models.

These helpers are intentionally lightweight: ``matplotlib`` is imported lazily
inside the plotting functions so that importing this module (for the curve and
summary helpers) does not pull in a plotting backend.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, timedelta
from typing import TYPE_CHECKING

import numpy as np
from rich.table import Table

from weather_normalization.models.energy import (
    BuildingEnergyData,
    DateInterval,
    MeterInterval,
    TemperatureUnit,
)
from weather_normalization.models.fitted import (
    BuildingModel,
    FittedFuelModel,
    FuelPrediction,
    PredictionPoint,
    SegmentKind,
)
from weather_normalization.weather.degree_days import (
    FloatArray,
    IntervalTemperatures,
    daily_energy,
    resolve_interval_temperatures,
)
from weather_normalization.weather.provider import MeteostatProvider, WeatherProvider

if TYPE_CHECKING:
    import pandas as pd
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

# Visual design tokens (used after lazy matplotlib import).
_OBSERVED_COLOR = "#2563eb"
_MODEL_COLOR = "#dc2626"
_UNCERTAINTY_COLOR = "#dc2626"
_FIT_BOX_STYLE = {
    "boxstyle": "round,pad=0.45",
    "facecolor": "white",
    "edgecolor": "#cbd5e1",
    "alpha": 0.95,
    "linewidth": 0.8,
}


def _configure_style() -> None:
    """Apply a consistent seaborn/matplotlib theme for diagnostic figures."""
    import matplotlib as mpl
    import seaborn as sns

    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
    mpl.rcParams.update({
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.alpha": 0.35,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "figure.facecolor": "white",
        "axes.facecolor": "#fafafa",
    })


def _interval_midpoints(intervals: Sequence[DateInterval]) -> list[date]:
    """Return the calendar midpoint of each half-open interval."""
    return [interval.start + timedelta(days=interval.days // 2) for interval in intervals]


def _daily_bounds(point: PredictionPoint) -> tuple[float | None, float | None]:
    """Convert interval-level prediction bounds to daily energy."""
    if point.lower is None or point.upper is None:
        return None, None
    days = float(point.days)
    return point.lower / days, point.upper / days


def _fit_annotation(fitted: FittedFuelModel, *, coverage: float | None) -> str:
    """Build a compact goodness-of-fit annotation for plot margins."""
    gof = fitted.gof
    lines = [
        f"$R^2$ = {gof.r2:.3f}",
        f"CV(RMSE) = {gof.cvrmse:.1f}%",
        f"NMBE = {gof.nmbe:.1f}%",
    ]
    if coverage is not None:
        lines.append(f"{coverage * 100:.0f}% residual-noise band")
    return "\n".join(lines)


def _finish_energy_ylim(
    ax: Axes,
    *series: FloatArray | Sequence[float] | None,
    y_floor: float | None = 0.0,
    margin_fraction: float = 0.08,
) -> None:
    """Set y-axis limits for energy plots, anchoring the bottom at ``y_floor``.

    Args:
        ax (Axes): Target axes.
        series: One or more arrays of energy values already drawn on ``ax``.
        y_floor (float | None): Lower y-axis limit; ``None`` leaves autoscaling.
        margin_fraction (float): Padding above the largest value as a fraction
            of the span from ``y_floor`` to the maximum.
    """
    if y_floor is None:
        return
    values: list[float] = []
    for item in series:
        if item is None:
            continue
        array = np.asarray(item, dtype=np.float64)
        finite = array[np.isfinite(array)]
        if finite.size:
            values.extend(finite.tolist())
    if not values:
        ax.set_ylim(bottom=y_floor)
        return
    ymax = float(max(values))
    if ymax <= y_floor:
        ax.set_ylim(bottom=y_floor, top=y_floor + 1.0)
        return
    span = ymax - y_floor
    ax.set_ylim(bottom=y_floor, top=ymax + margin_fraction * span)


def _annotate_fit(ax: Axes, fitted: FittedFuelModel, *, coverage: float | None) -> None:
    """Place goodness-of-fit statistics in the upper-left of an axes."""
    ax.text(
        0.02,
        0.98,
        _fit_annotation(fitted, coverage=coverage),
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        family="monospace",
        bbox=_FIT_BOX_STYLE,
    )


def _predict_fuel_on_data(
    fitted: FittedFuelModel,
    intervals: Sequence[MeterInterval],
    data: BuildingEnergyData,
    *,
    provider: WeatherProvider | None,
    temperatures: pd.DataFrame | None,
    prediction_intervals: bool,
    coverage: float,
) -> FuelPrediction:
    """Predict on the metered intervals used for fitting or diagnostics."""
    return fitted.predict(
        intervals,
        provider=provider,
        location=data.location,
        temperatures=temperatures,
        prediction_intervals=prediction_intervals,
        coverage=coverage,
    )


def model_curve(fitted: FittedFuelModel, temperatures: FloatArray) -> FloatArray:
    """Evaluate the fitted response as a function of a scalar temperature.

    This is the "if every hour were at temperature ``T``" curve, useful for
    overlaying the model on an energy-versus-temperature scatter plot.

    Args:
        fitted (FittedFuelModel): The fitted model.
        temperatures (FloatArray): Temperatures to evaluate at, in the model's
            temperature unit.

    Returns:
        FloatArray: Daily energy predicted at each temperature.
    """
    result = np.full(temperatures.shape, float(fitted.baseload), dtype=np.float64)
    for segment in fitted.segments:
        if segment.kind == SegmentKind.HEATING:
            stress = np.maximum(segment.balance_point - temperatures, 0.0)
            result += segment.slope * stress + segment.quadratic_coefficient * stress**2
        else:
            stress = np.maximum(temperatures - segment.balance_point, 0.0)
            result += segment.slope * stress + segment.quadratic_coefficient * stress**2
    return result


def describe_form(fitted: FittedFuelModel) -> str:
    """Return a short human-readable description of the model form.

    Args:
        fitted (FittedFuelModel): The fitted model.

    Returns:
        str: A description such as ``"baseload-only"`` or ``"1 heating, 1 cooling"``.
    """
    n_heating = len(fitted.heating_breakpoints)
    n_cooling = len(fitted.cooling_breakpoints)
    if n_heating == 0 and n_cooling == 0:
        return "baseload-only"
    parts: list[str] = []
    if n_heating:
        parts.append(
            f"{n_heating} heating"
            + (
                " quadratic"
                if any(s.quadratic for s in fitted.segments if s.kind == SegmentKind.HEATING)
                else ""
            )
        )
    if n_cooling:
        parts.append(
            f"{n_cooling} cooling"
            + (
                " quadratic"
                if any(s.quadratic for s in fitted.segments if s.kind == SegmentKind.COOLING)
                else ""
            )
        )
    return ", ".join(parts)


def summary_table(model: BuildingModel) -> Table:
    """Build a rich table summarising every fuel's fitted model.

    Args:
        model (BuildingModel): The fitted building model.

    Returns:
        Table: A rich table ready to print to a console.
    """
    table = Table(title="Weather normalization model")
    for column in (
        "Fuel",
        "Form",
        "Baseload",
        "Heating bp",
        "Cooling bp",
        "R^2",
        "CV(RMSE) %",
        "sigma",
    ):
        table.add_column(column)

    for fuel, fitted in model.fuels.items():
        heating_bp = ", ".join(f"{value:.1f}" for value in fitted.heating_breakpoints) or "-"
        cooling_bp = ", ".join(f"{value:.1f}" for value in fitted.cooling_breakpoints) or "-"
        sigma = f"{fitted.noise.sigma:.3g}" if fitted.noise.sigma is not None else "-"
        table.add_row(
            fuel.value,
            describe_form(fitted),
            f"{fitted.baseload:.3g}",
            heating_bp,
            cooling_bp,
            f"{fitted.gof.r2:.3f}",
            f"{fitted.gof.cvrmse:.1f}",
            sigma,
        )
    return table


def plot_fuel_fit(
    fitted: FittedFuelModel,
    mean_temperatures: FloatArray,
    daily_energy_values: FloatArray,
    *,
    ax: Axes | None = None,
    y_floor: float | None = 0.0,
    predicted_daily: FloatArray | None = None,
) -> Axes:
    """Scatter observed daily energy against temperature and overlay the model.

    Args:
        fitted (FittedFuelModel): The fitted model to draw.
        mean_temperatures (FloatArray): Mean temperature per interval.
        daily_energy_values (FloatArray): Observed daily energy per interval.
        ax (Axes | None): Axes to draw on; a new figure is created when ``None``.
        y_floor (float | None): Lower bound for the y-axis; ``None`` autoscales.
        predicted_daily (FloatArray | None): Actual interval predictions, whose
            moments generally differ from a constant-temperature response.

    Returns:
        Axes: The axes the plot was drawn on.
    """
    import matplotlib.pyplot as plt

    _configure_style()

    if ax is None:
        _, ax = plt.subplots()

    ax.scatter(
        mean_temperatures,
        daily_energy_values,
        s=42,
        alpha=0.85,
        color=_OBSERVED_COLOR,
        edgecolors="white",
        linewidths=0.6,
        label="Metered",
        zorder=3,
    )
    low = float(np.min(mean_temperatures))
    high = float(np.max(mean_temperatures))
    grid = np.linspace(low, high, 200)
    curve = model_curve(fitted, grid)
    ax.plot(
        grid,
        curve,
        color=_MODEL_COLOR,
        linewidth=2.0,
        label="Constant-temperature response",
        zorder=2,
    )
    if predicted_daily is not None:
        ax.scatter(
            mean_temperatures,
            predicted_daily,
            marker="x",
            color=_MODEL_COLOR,
            label="Modeled bills",
            zorder=4,
        )
    ax.set_xlabel(
        f"Temperature ({_temperature_degree_symbol(fitted.temperature_unit)}; points: bill means)"
    )
    ax.set_ylabel(f"Daily energy ({fitted.energy_unit.value}/day)")
    ax.set_title(f"{fitted.fuel.value}: {describe_form(fitted)}")
    _finish_energy_ylim(ax, daily_energy_values, curve, y_floor=y_floor)
    ax.legend(fontsize=9)
    return ax


def _temperature_degree_symbol(unit: TemperatureUnit) -> str:
    """Return a short degree symbol for axis labels."""
    return "°F" if unit == TemperatureUnit.FAHRENHEIT else "°C"


def _segment_degree_day_labels(fitted: FittedFuelModel) -> list[str]:
    """Return axis labels for each segment's degree-day column."""
    symbol = _temperature_degree_symbol(fitted.temperature_unit)
    labels: list[str] = []
    for segment in fitted.segments:
        kind = "HDD" if segment.kind == SegmentKind.HEATING else "CDD"
        labels.append(f"{kind} ({segment.balance_point:.0f}{symbol})")
    return labels


def _design_matrix_and_predictions(
    fitted: FittedFuelModel,
    interval_temps: IntervalTemperatures,
    intervals: Sequence[MeterInterval],
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Build the design matrix and in-sample daily predictions."""
    design = fitted.design_matrix(interval_temps)
    predicted = np.asarray(design @ fitted._coefficients(), dtype=np.float64)
    observed = daily_energy(intervals)
    return design, observed, predicted


def _plot_baseload_only_panel(
    ax: Axes,
    fitted: FittedFuelModel,
    observed: FloatArray,
    *,
    y_floor: float | None,
    show_fit_stats: bool,
    coverage: float | None,
) -> None:
    """Draw the baseload-only degree-day diagnostic panel."""
    unit = fitted.energy_unit.value
    ax.scatter(
        np.zeros_like(observed),
        observed,
        s=42,
        alpha=0.85,
        color=_OBSERVED_COLOR,
        edgecolors="white",
        linewidths=0.6,
        label="Metered",
        zorder=3,
    )
    ax.axhline(
        fitted.baseload,
        color=_MODEL_COLOR,
        linewidth=2.0,
        label="Modeled baseload",
        zorder=2,
    )
    ax.set_xlabel("No weather drivers")
    ax.set_ylabel(f"Daily energy ({unit}/day)")
    ax.set_title(f"{fitted.fuel.value}: baseload-only")
    _finish_energy_ylim(ax, observed, [fitted.baseload], y_floor=y_floor)
    ax.legend(loc="upper right")
    if show_fit_stats:
        _annotate_fit(ax, fitted, coverage=coverage)


def _plot_segment_degree_day_panel(
    ax: Axes,
    fitted: FittedFuelModel,
    segment_index: int,
    segment,
    degree_days_col: FloatArray,
    observed: FloatArray,
    predicted: FloatArray,
    segment_label: str,
    *,
    draw_structural_curve: bool,
    y_floor: float | None,
    show_fit_stats: bool,
    coverage: float | None,
) -> None:
    """Draw one segment's degree-day scatter and optional structural curve."""
    unit = fitted.energy_unit.value
    ax.scatter(
        degree_days_col,
        observed,
        s=42,
        alpha=0.85,
        color=_OBSERVED_COLOR,
        edgecolors="white",
        linewidths=0.6,
        label="Metered",
        zorder=3,
    )
    ax.scatter(
        degree_days_col,
        predicted,
        s=36,
        alpha=0.9,
        color=_MODEL_COLOR,
        marker="D",
        edgecolors="white",
        linewidths=0.5,
        label="Modeled",
        zorder=4,
    )
    curve_values: FloatArray | None = None
    if draw_structural_curve and not segment.quadratic:
        grid = np.linspace(0.0, float(np.max(degree_days_col)), 200)
        curve = np.asarray(fitted.baseload + segment.slope * grid, dtype=np.float64)
        ax.plot(grid, curve, color=_MODEL_COLOR, linewidth=2.0, zorder=2)
        curve_values = curve
    ax.set_xlabel(f"Average daily {segment_label}")
    ax.set_ylabel(f"Daily energy ({unit}/day)")
    ax.set_title(segment_label)
    _finish_energy_ylim(ax, observed, predicted, curve_values, y_floor=y_floor)
    ax.legend(loc="upper right")
    if show_fit_stats:
        _annotate_fit(ax, fitted, coverage=coverage)


def _resolve_degree_day_panel_axes(
    fitted: FittedFuelModel,
    *,
    ax: Axes | None,
    axes: Sequence[Axes] | None,
) -> list[Axes]:
    """Return the axes list for degree-day panels."""
    import matplotlib.pyplot as plt

    if len(fitted.segments) == 1:
        if ax is not None:
            return [ax]
        if axes:
            return [axes[0]]
        _, created = plt.subplots(figsize=(5, 4.5))
        return [created]
    if axes is None or len(axes) != len(fitted.segments):
        msg = (
            f"Expected {len(fitted.segments)} axes for degree-day panels, "
            f"got {len(axes) if axes else 0}."
        )
        raise ValueError(msg)
    return list(axes)


def plot_fuel_fit_degree_days(
    fitted: FittedFuelModel,
    interval_temps: IntervalTemperatures,
    intervals: Sequence[MeterInterval],
    prediction: FuelPrediction,
    *,
    ax: Axes | None = None,
    axes: Sequence[Axes] | None = None,
    y_floor: float | None = 0.0,
    show_fit_stats: bool = True,
) -> Axes | list[Axes]:
    """Scatter daily energy against average degree days per segment.

    Each weather-sensitive segment gets its own panel when there is more than
    one. Blue points are observed daily energy; red points are the model
    predictions (the same values shown in the time-series plot). When there is
    only one segment, a red line shows ``baseload + slope * degree days``.

    Args:
        fitted (FittedFuelModel): The fitted model.
        interval_temps (IntervalTemperatures): Weather aligned with intervals.
        intervals (Sequence[MeterInterval]): Observed metered intervals.
        prediction (FuelPrediction): Predictions on the same intervals.
        ax (Axes | None): Single axes when there is at most one weather segment.
        axes (Sequence[Axes] | None): One axes per segment when multiple exist.
        y_floor (float | None): Lower bound for energy y-axes; ``None`` autoscales.
        show_fit_stats (bool): Whether to annotate with goodness-of-fit.

    Returns:
        Axes | list[Axes]: The axes that were drawn on.
    """
    _configure_style()

    if len(intervals) != len(prediction.points):
        msg = (
            f"interval count ({len(intervals)}) does not match "
            f"prediction count ({len(prediction.points)})"
        )
        raise ValueError(msg)

    design, observed, predicted = _design_matrix_and_predictions(fitted, interval_temps, intervals)
    segment_labels = _segment_degree_day_labels(fitted)
    coverage = prediction.coverage

    if len(fitted.segments) == 0:
        import matplotlib.pyplot as plt

        target = ax if ax is not None else (axes[0] if axes else None)
        if target is None:
            _, target = plt.subplots(figsize=(5, 4.5))
        _plot_baseload_only_panel(
            target,
            fitted,
            observed,
            y_floor=y_floor,
            show_fit_stats=show_fit_stats,
            coverage=coverage,
        )
        return target

    panel_axes = _resolve_degree_day_panel_axes(fitted, ax=ax, axes=axes)
    single_segment = len(fitted.segments) == 1
    for index, (panel_ax, segment) in enumerate(zip(panel_axes, fitted.segments, strict=True)):
        _plot_segment_degree_day_panel(
            panel_ax,
            fitted,
            index,
            segment,
            design[:, index + 1],
            observed,
            predicted,
            segment_labels[index],
            draw_structural_curve=single_segment,
            y_floor=y_floor,
            show_fit_stats=show_fit_stats and index == 0,
            coverage=coverage,
        )

    return panel_axes[0] if len(panel_axes) == 1 else panel_axes


def plot_building(
    model: BuildingModel,
    data: BuildingEnergyData,
    *,
    provider: WeatherProvider | None = None,
    temperatures: pd.DataFrame | None = None,
    y_floor: float | None = 0.0,
) -> Figure:
    """Plot the observed data and fitted curve for every fuel.

    Args:
        model (BuildingModel): The fitted building model.
        data (BuildingEnergyData): The metered data that was fitted.
        provider (WeatherProvider | None): Weather source used to recompute the
            interval temperatures for plotting.
        temperatures (pd.DataFrame | None): Explicit canonical weather frame;
            when given, ``provider`` is not used.
        y_floor (float | None): Lower bound for energy y-axes; ``None`` autoscales.

    Returns:
        Figure: A figure with one subplot per fuel.
    """
    import matplotlib.pyplot as plt

    if temperatures is not None or provider is not None:
        weather_provider = provider
    else:
        weather_provider = MeteostatProvider()

    fuels = list(model.fuels.items())
    figure, axes = plt.subplots(1, len(fuels), figsize=(6 * len(fuels), 4), squeeze=False)
    for ax, (fuel, fitted) in zip(axes[0], fuels, strict=True):
        intervals = data.fuels[fuel].ordered()
        interval_temps = resolve_interval_temperatures(
            intervals,
            temperature_unit=data.temperature_unit,
            provider=weather_provider,
            location=data.location,
            temperatures=temperatures,
        )
        plot_fuel_fit(
            fitted,
            interval_temps.mean_temp,
            daily_energy(intervals),
            ax=ax,
            y_floor=y_floor,
        )
    figure.tight_layout()
    return figure


def plot_fuel_timeseries(
    fitted: FittedFuelModel,
    intervals: Sequence[MeterInterval],
    prediction: FuelPrediction,
    *,
    ax: Axes | None = None,
    show_fit_stats: bool = True,
    y_floor: float | None = 0.0,
) -> Axes:
    """Plot metered daily energy over time with model predictions and uncertainty.

    Args:
        fitted (FittedFuelModel): The fitted model (for labels and fit statistics).
        intervals (Sequence[MeterInterval]): Observed metered intervals.
        prediction (FuelPrediction): Predictions on the same intervals (ideally with
            ``prediction_intervals=True`` so bounds are available).
        ax (Axes | None): Axes to draw on; a new figure is created when ``None``.
        show_fit_stats (bool): Whether to annotate the axes with goodness-of-fit.
        y_floor (float | None): Lower bound for the y-axis; ``None`` autoscales.

    Returns:
        Axes: The axes the plot was drawn on.
    """
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    _configure_style()

    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4.5))

    if len(intervals) != len(prediction.points):
        msg = (
            f"interval count ({len(intervals)}) does not match "
            f"prediction count ({len(prediction.points)})"
        )
        raise ValueError(msg)

    x = mdates.date2num(_interval_midpoints(intervals))
    observed = daily_energy(intervals)
    modeled = np.array([point.predicted_daily for point in prediction.points])
    bounds = [_daily_bounds(point) for point in prediction.points]
    has_bounds = all(lo is not None and hi is not None for lo, hi in bounds)
    lower = np.array([lo for lo, _ in bounds], dtype=np.float64) if has_bounds else None
    upper = np.array([hi for _, hi in bounds], dtype=np.float64) if has_bounds else None

    ax.plot(
        x,
        observed,
        color=_OBSERVED_COLOR,
        marker="o",
        markersize=7,
        linewidth=1.5,
        label="Metered",
        zorder=3,
    )
    ax.plot(
        x,
        modeled,
        color=_MODEL_COLOR,
        linewidth=2.0,
        label="Modeled",
        zorder=2,
    )

    if has_bounds and lower is not None and upper is not None:
        ax.fill_between(
            x,
            lower,
            upper,
            color=_UNCERTAINTY_COLOR,
            alpha=0.18,
            label=f"{prediction.coverage * 100:.0f}% residual-noise band"
            if prediction.coverage is not None
            else "Uncertainty",
            zorder=1,
        )

    unit = fitted.energy_unit.value
    ax.set_xlabel("Interval (midpoint)")
    ax.set_ylabel(f"Daily energy ({unit}/day)")
    ax.set_title(f"{fitted.fuel.value}: metered vs modeled — {describe_form(fitted)}")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    figure = ax.figure
    figure.autofmt_xdate(rotation=30, ha="right")
    ax.legend(loc="upper right")
    _finish_energy_ylim(ax, observed, modeled, lower, upper, y_floor=y_floor)
    if show_fit_stats:
        _annotate_fit(ax, fitted, coverage=prediction.coverage)
    return ax


def plot_building_timeseries(
    model: BuildingModel,
    data: BuildingEnergyData,
    *,
    provider: WeatherProvider | None = None,
    temperatures: pd.DataFrame | None = None,
    prediction_intervals: bool = True,
    coverage: float = 0.9,
    y_floor: float | None = 0.0,
) -> Figure:
    """Plot time-series diagnostics for every fuel in a building model.

    Args:
        model (BuildingModel): The fitted building model.
        data (BuildingEnergyData): The metered data that was fitted.
        provider (WeatherProvider | None): Weather source for predictions.
        temperatures (pd.DataFrame | None): Explicit canonical weather frame.
        prediction_intervals (bool): Whether to draw noise-based uncertainty bands.
        coverage (float): Coverage of the prediction bounds in ``(0, 1)``.
        y_floor (float | None): Lower bound for energy y-axes; ``None`` autoscales.

    Returns:
        Figure: A figure with one time-series subplot per fuel.
    """
    import matplotlib.pyplot as plt

    _configure_style()

    fuels = list(model.fuels.items())
    figure, axes = plt.subplots(
        len(fuels),
        1,
        figsize=(10, 4.2 * len(fuels)),
        squeeze=False,
        sharex=True,
    )
    for ax, (fuel, fitted) in zip(axes[:, 0], fuels, strict=True):
        intervals = data.fuels[fuel].ordered()
        prediction = _predict_fuel_on_data(
            fitted,
            intervals,
            data,
            provider=provider,
            temperatures=temperatures,
            prediction_intervals=prediction_intervals,
            coverage=coverage,
        )
        plot_fuel_timeseries(fitted, intervals, prediction, ax=ax, y_floor=y_floor)
    figure.suptitle("Metered vs modeled energy over time", y=1.01, fontsize=13)
    figure.tight_layout()
    return figure


def plot_fuel_combined(
    fitted: FittedFuelModel,
    intervals: Sequence[MeterInterval],
    prediction: FuelPrediction,
    mean_temperatures: FloatArray,
    *,
    figure: Figure | None = None,
    y_floor: float | None = 0.0,
) -> Figure:
    """Plot time-series and temperature-response views side by side for one fuel.

    Args:
        fitted (FittedFuelModel): The fitted model.
        intervals (Sequence[MeterInterval]): Observed metered intervals.
        prediction (FuelPrediction): Predictions aligned with ``intervals``.
        mean_temperatures (FloatArray): Mean temperature per interval.
        figure (Figure | None): Figure to draw on; created when ``None``.
        y_floor (float | None): Lower bound for energy y-axes; ``None`` autoscales.

    Returns:
        Figure: The figure containing both panels.
    """
    import matplotlib.pyplot as plt

    _configure_style()

    if figure is None:
        figure, axes = plt.subplots(
            1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.35, 1]}
        )
    else:
        axes = figure.subplots(1, 2)

    plot_fuel_timeseries(fitted, intervals, prediction, ax=axes[0], y_floor=y_floor)
    plot_fuel_fit(
        fitted,
        mean_temperatures,
        daily_energy(intervals),
        ax=axes[1],
        y_floor=y_floor,
        predicted_daily=np.array([point.predicted_daily for point in prediction.points]),
    )
    axes[1].set_title(f"Temperature response — {describe_form(fitted)}")
    _annotate_fit(axes[1], fitted, coverage=prediction.coverage)
    figure.suptitle(f"{fitted.fuel.value}: time series and weather response", y=1.02, fontsize=13)
    figure.tight_layout()
    return figure


def plot_building_combined(
    model: BuildingModel,
    data: BuildingEnergyData,
    *,
    provider: WeatherProvider | None = None,
    temperatures: pd.DataFrame | None = None,
    prediction_intervals: bool = True,
    coverage: float = 0.9,
    y_floor: float | None = 0.0,
) -> Figure:
    """Plot combined time-series and temperature views for every fuel.

    Args:
        model (BuildingModel): The fitted building model.
        data (BuildingEnergyData): The metered data that was fitted.
        provider (WeatherProvider | None): Weather source for predictions and temps.
        temperatures (pd.DataFrame | None): Explicit canonical weather frame.
        prediction_intervals (bool): Whether to draw uncertainty bands.
        coverage (float): Coverage of the prediction bounds in ``(0, 1)``.
        y_floor (float | None): Lower bound for energy y-axes; ``None`` autoscales.

    Returns:
        Figure: A figure with two columns per fuel row (time series, temperature).
    """
    import matplotlib.pyplot as plt

    _configure_style()

    if temperatures is not None or provider is not None:
        weather_provider = provider
    else:
        weather_provider = MeteostatProvider()

    fuels = list(model.fuels.items())
    n_fuels = len(fuels)
    figure, axes = plt.subplots(
        n_fuels,
        2,
        figsize=(13, 4.8 * n_fuels),
        squeeze=False,
        gridspec_kw={"width_ratios": [1.35, 1]},
    )

    for row, (fuel, fitted) in enumerate(fuels):
        intervals = data.fuels[fuel].ordered()
        prediction = _predict_fuel_on_data(
            fitted,
            intervals,
            data,
            provider=provider,
            temperatures=temperatures,
            prediction_intervals=prediction_intervals,
            coverage=coverage,
        )
        interval_temps = resolve_interval_temperatures(
            intervals,
            temperature_unit=data.temperature_unit,
            provider=weather_provider,
            location=data.location,
            temperatures=temperatures,
        )
        plot_fuel_timeseries(fitted, intervals, prediction, ax=axes[row, 0], y_floor=y_floor)
        plot_fuel_fit(
            fitted,
            interval_temps.mean_temp,
            daily_energy(intervals),
            ax=axes[row, 1],
            y_floor=y_floor,
            predicted_daily=np.array([point.predicted_daily for point in prediction.points]),
        )
        axes[row, 1].set_title(f"Temperature response — {describe_form(fitted)}")
        _annotate_fit(axes[row, 1], fitted, coverage=prediction.coverage)

    figure.suptitle("Metered vs modeled: time series and weather response", y=1.01, fontsize=13)
    figure.tight_layout()
    return figure


def plot_fuel_diagnostic_combined(
    fitted: FittedFuelModel,
    intervals: Sequence[MeterInterval],
    prediction: FuelPrediction,
    interval_temps: IntervalTemperatures,
    *,
    figure: Figure | None = None,
    y_floor: float | None = 0.0,
    show_fit_stats: bool = True,
) -> Figure:
    """Plot time-series and degree-day diagnostics side by side for one fuel.

    The right-hand panels use average daily degree days per month (one panel per
    model segment). This matches the linear model used for fitting and prediction.

    Args:
        fitted (FittedFuelModel): The fitted model.
        intervals (Sequence[MeterInterval]): Observed metered intervals.
        prediction (FuelPrediction): Predictions aligned with ``intervals``.
        interval_temps (IntervalTemperatures): Weather aligned with intervals.
        figure (Figure | None): Figure to draw on; created when ``None``.
        y_floor (float | None): Lower bound for energy y-axes; ``None`` autoscales.
        show_fit_stats (bool): Whether to annotate goodness-of-fit.

    Returns:
        Figure: The figure containing both views.
    """
    import matplotlib.pyplot as plt

    _configure_style()

    n_segments = len(fitted.segments)
    if figure is None:
        if n_segments <= 1:
            figure, axes = plt.subplots(
                1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.35, 1]}
            )
            plot_fuel_timeseries(
                fitted,
                intervals,
                prediction,
                ax=axes[0],
                y_floor=y_floor,
                show_fit_stats=show_fit_stats,
            )
            plot_fuel_fit_degree_days(
                fitted,
                interval_temps,
                intervals,
                prediction,
                ax=axes[1],
                y_floor=y_floor,
                show_fit_stats=False,
            )
            if show_fit_stats:
                _annotate_fit(axes[1], fitted, coverage=prediction.coverage)
        else:
            figure = plt.figure(figsize=(8 + 4 * n_segments, 5), layout="constrained")
            grid = figure.add_gridspec(1, 1 + n_segments, width_ratios=[1.6, *([1] * n_segments)])
            ax_ts = figure.add_subplot(grid[0])
            dd_axes = [figure.add_subplot(grid[1 + col]) for col in range(n_segments)]
            plot_fuel_timeseries(
                fitted,
                intervals,
                prediction,
                ax=ax_ts,
                y_floor=y_floor,
                show_fit_stats=show_fit_stats,
            )
            plot_fuel_fit_degree_days(
                fitted,
                interval_temps,
                intervals,
                prediction,
                axes=dd_axes,
                y_floor=y_floor,
                show_fit_stats=False,
            )
    figure.suptitle(
        f"{fitted.fuel.value}: time series and degree-day fit — {describe_form(fitted)}",
        fontsize=13,
    )
    if not figure.get_constrained_layout():
        figure.tight_layout()
    return figure


def plot_building_diagnostic_combined(
    model: BuildingModel,
    data: BuildingEnergyData,
    *,
    provider: WeatherProvider | None = None,
    temperatures: pd.DataFrame | None = None,
    prediction_intervals: bool = True,
    coverage: float = 0.9,
    y_floor: float | None = 0.0,
) -> Figure:
    """Plot time-series and degree-day diagnostics for every fuel.

    Each fuel row has a time-series panel on the left and one or more degree-day
    panels on the right (one per heating or cooling segment).

    Args:
        model (BuildingModel): The fitted building model.
        data (BuildingEnergyData): The metered data that was fitted.
        provider (WeatherProvider | None): Weather source for predictions.
        temperatures (pd.DataFrame | None): Explicit canonical weather frame.
        prediction_intervals (bool): Whether to draw uncertainty bands.
        coverage (float): Coverage of the prediction bounds in ``(0, 1)``.
        y_floor (float | None): Lower bound for energy y-axes; ``None`` autoscales.

    Returns:
        Figure: A figure with time-series and degree-day panels per fuel.
    """
    import matplotlib.pyplot as plt

    _configure_style()

    if temperatures is not None or provider is not None:
        weather_provider = provider
    else:
        weather_provider = MeteostatProvider()

    fuels = list(model.fuels.items())
    max_segments = max(max(1, len(fitted.segments)) for _, fitted in fuels)
    figure = plt.figure(figsize=(8 + 4 * max_segments, 5 * len(fuels)), layout="constrained")
    outer = figure.add_gridspec(len(fuels), 1)

    for row, (fuel, fitted) in enumerate(fuels):
        intervals = data.fuels[fuel].ordered()
        prediction = _predict_fuel_on_data(
            fitted,
            intervals,
            data,
            provider=provider,
            temperatures=temperatures,
            prediction_intervals=prediction_intervals,
            coverage=coverage,
        )
        interval_temps = resolve_interval_temperatures(
            intervals,
            temperature_unit=data.temperature_unit,
            provider=weather_provider,
            location=data.location,
            temperatures=temperatures,
        )
        n_segments = len(fitted.segments)
        panels = max(1, n_segments)
        row_grid = outer[row, 0].subgridspec(1, 1 + panels, width_ratios=[1.6, *([1] * panels)])
        ax_ts = figure.add_subplot(row_grid[0])
        plot_fuel_timeseries(
            fitted,
            intervals,
            prediction,
            ax=ax_ts,
            y_floor=y_floor,
            show_fit_stats=True,
        )
        if n_segments <= 1:
            ax_dd = figure.add_subplot(row_grid[1])
            plot_fuel_fit_degree_days(
                fitted,
                interval_temps,
                intervals,
                prediction,
                ax=ax_dd,
                y_floor=y_floor,
                show_fit_stats=False,
            )
        else:
            dd_axes = [figure.add_subplot(row_grid[1 + col]) for col in range(n_segments)]
            plot_fuel_fit_degree_days(
                fitted,
                interval_temps,
                intervals,
                prediction,
                axes=dd_axes,
                y_floor=y_floor,
                show_fit_stats=False,
            )

    figure.suptitle("Metered vs modeled: time series and degree-day fit", fontsize=13)
    return figure
