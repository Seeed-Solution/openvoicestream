"""Central API router registration for OpenVoiceStream."""

from __future__ import annotations

from fastapi import FastAPI


def register_all(app: FastAPI) -> None:
    """Register optional/modular API routers in deterministic order."""
    from server.api.openai_compat import register as register_openai_compat
    from server.api.translate import register as register_translate

    register_openai_compat(app)
    register_translate(app)
