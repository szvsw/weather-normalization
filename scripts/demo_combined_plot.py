#!/usr/bin/env python3
"""Demonstrate combined time-series and temperature-response diagnostic plots.

Run from the repository root::

    uv run python scripts/demo_combined_plot.py

Figures are written to ``artifacts/demo/``.
"""

from __future__ import annotations

from pathlib import Path

from weather_normalization import fit_building, plotting
from weather_normalization.synthetic.datasets import build_dual_fuel_demo, build_heating_demo

OUTPUT_DIR = Path("artifacts/demo")


def main() -> None:
    """Fit synthetic models and save combined diagnostic figures."""
    import matplotlib.pyplot as plt

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data, provider = build_heating_demo()
    model = fit_building(data, provider=provider)
    fig = plotting.plot_building_combined(model, data, provider=provider, coverage=0.9)
    out = OUTPUT_DIR / "combined_heating_gas.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")

    data, provider = build_dual_fuel_demo()
    model = fit_building(data, provider=provider)
    fig = plotting.plot_building_combined(model, data, provider=provider, coverage=0.9)
    out = OUTPUT_DIR / "combined_dual_fuel.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
