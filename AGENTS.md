# AGENTS.md

## Cursor Cloud specific instructions

### Product

Single Python library (`weather-normalization`): interpretable weather normalization for monthly building energy data. There is **no dev server**—work is via `uv run`, scripts, notebooks, or tests.

### Toolchain

- **Package manager:** [uv](https://docs.astral.sh/uv/) (`pyproject.toml`, `uv.lock`)
- **Python:** 3.13 (see `.python-version`). `uv sync` creates `.venv` and installs the package plus dev tools.
- Ensure `uv` is on `PATH` (e.g. `export PATH="$HOME/.local/bin:$PATH"` if installed via the official installer).

### Commands (from repo root)

See `README.md` § Development. Typical loop:

| Task | Command |
|------|---------|
| Install / refresh deps | `uv sync` |
| Lint | `uv run ruff check .` |
| Type-check | `uv run pyright` |
| Tests (offline, default) | `uv run pytest` |
| Live Meteostat smoke test | `uv run pytest -m network` |

Default pytest excludes `@pytest.mark.network` tests; the suite uses `InMemoryWeatherProvider` and does not need network access.

### Running / demonstrating the library

- **Offline E2E:** pass `InMemoryWeatherProvider` (or any `WeatherProvider`) to `fit_building` and `normalize`. Weather must cover **both** the metered intervals used for fitting and any reference intervals used for normalization (see `weather_normalization.synthetic` for synthetic weather patterns).
- **Network E2E:** `fit_building(data)` without a provider uses Meteostat (outbound HTTP). Optional Parquet cache under `~/.cache/weather-normalization/weather/`.

### Gotchas

- System Python may be older than 3.13; rely on `uv sync` to provision 3.13 in `.venv`, not `/usr/bin/python3`.
- `prediction.totals()` returns `dict[FuelType, float]`, not a single scalar aggregate.
