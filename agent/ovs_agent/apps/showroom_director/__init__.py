"""Showroom Director voice application package."""
from __future__ import annotations

__all__ = ["App", "ShowroomDirectorApp"]


def __getattr__(name: str):  # noqa: ANN001
    if name in ("App", "ShowroomDirectorApp"):
        from .app import App, ShowroomDirectorApp

        return App if name == "App" else ShowroomDirectorApp
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
