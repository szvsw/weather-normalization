"""Smoke tests for the weather_normalization package."""

import weather_normalization


def test_hello_returns_greeting() -> None:
    """The package's ``hello`` helper returns the expected greeting string."""
    assert weather_normalization.hello() == "Hello from weather-normalization!"


def test_version_is_set() -> None:
    """The package exposes a non-empty ``__version__`` string."""
    assert isinstance(weather_normalization.__version__, str)
    assert weather_normalization.__version__
