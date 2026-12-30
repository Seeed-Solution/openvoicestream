"""Shared Playwright / Chromium launch helpers for browser smoke tests."""
from __future__ import annotations

import os
import shutil
from typing import Any

import pytest

if os.environ.get("REQUIRE_CHROMIUM") == "1":
    import playwright.async_api  # noqa: F401
    import playwright.sync_api  # noqa: F401


def find_chromium_executable() -> str | None:
    """Locate a system Chromium/Chrome binary if installed."""
    return (
        shutil.which("chromium")
        or shutil.which("chromium-browser")
        or shutil.which("google-chrome")
    )


def chromium_launch_kwargs(**overrides: Any) -> dict[str, Any]:
    """Build standard headless Chromium launch options."""
    kwargs: dict[str, Any] = {"headless": True}
    executable = find_chromium_executable()
    if executable:
        kwargs["executable_path"] = executable
    kwargs.update(overrides)
    return kwargs


async def async_launch_chromium(playwright_obj, **overrides: Any):  # noqa: ANN001
    """Launch headless Chromium asynchronously or skip cleanly if unavailable."""
    try:
        return await playwright_obj.chromium.launch(**chromium_launch_kwargs(**overrides))
    except Exception as exc:
        if os.environ.get("REQUIRE_CHROMIUM") == "1":
            raise
        pytest.skip(f"Chromium not installed or failed to launch: {exc}")


def sync_launch_chromium(playwright_obj, **overrides: Any):  # noqa: ANN001
    """Launch headless Chromium synchronously or skip cleanly if unavailable."""
    try:
        return playwright_obj.chromium.launch(**chromium_launch_kwargs(**overrides))
    except Exception as exc:
        if os.environ.get("REQUIRE_CHROMIUM") == "1":
            raise
        pytest.skip(f"Chromium not installed or failed to launch: {exc}")


__all__ = [
    "async_launch_chromium",
    "chromium_launch_kwargs",
    "find_chromium_executable",
    "sync_launch_chromium",
]
