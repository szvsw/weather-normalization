#!/usr/bin/env python3
"""Demonstrate time-series plots of metered vs modeled building energy.

Run from the repository root::

    uv run python scripts/demo_timeseries_plot.py

Figures are written to ``artifacts/demo/``.
"""

from __future__ import annotations

from pathlib import Path

from weather_normalization import fit_building, plotting
from weather_normalization.synthetic.datasets import build_dual_fuel_demo, build_heating_demo

OUTPUT_DIR = Path("artifacts/demo")


def main() -> None:
    """Fit synthetic models and save time-series diagnostic figures."""
    import matplotlib.pyplot as plt

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data, provider = build_heating_demo()
    model = fit_building(data, provider=provider)
    fig = plotting.plot_building_timeseries(model, data, provider=provider, coverage=0.9)
    out = OUTPUT_DIR / "timeseries_heating_gas.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")

    data, provider = build_dual_fuel_demo()
    model = fit_building(data, provider=provider)
    fig = plotting.plot_building_timeseries(model, data, provider=provider, coverage=0.9)
    out = OUTPUT_DIR / "timeseries_dual_fuel.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
