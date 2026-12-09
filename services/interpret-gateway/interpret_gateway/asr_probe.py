"""Shared HTTP probes for the ASR server ``/readyz`` and ``/health`` endpoints."""
from __future__ import annotations

from urllib.parse import urlsplit

import httpx


def asr_http_base(ws_url: str) -> str:
    parts = urlsplit(ws_url)
    scheme = "https" if parts.scheme == "wss" else "http"
    return f"{scheme}://{parts.netloc}"


def is_sessions_full_response(resp: httpx.Response) -> bool:
    try:
        reasons = resp.json().get("reasons") or []
    except (ValueError, AttributeError):
        return False
    return "sessions_full" in reasons


async def probe_asr_readyz_state(asr_ws_url: str, timeout_s: float = 2.0) -> str:
    """Probe ASR ``/readyz`` and classify as ``ok``, ``sessions_full``, ``not_supported``, or ``down``."""
    base = asr_http_base(asr_ws_url)
    try:
        async with httpx.AsyncClient(base_url=base, timeout=timeout_s) as client:
            resp = await client.get("/readyz")
            if resp.status_code == 200:
                return "ok"
            if resp.status_code == 503 and is_sessions_full_response(resp):
                return "sessions_full"
            if resp.status_code in (404, 405, 426):
                return "not_supported"
    except httpx.HTTPError:
        pass
    return "down"


async def probe_asr_health_with_readyz(
    asr_ws_url: str,
    timeout_s: float = 2.0,
) -> tuple[str, bool]:
    """Return ``(asr_health_status, readyz_ok)`` where status is ``ok|busy|down``."""
    base = asr_http_base(asr_ws_url)
    try:
        async with httpx.AsyncClient(base_url=base, timeout=timeout_s) as client:
            resp = await client.get("/readyz")
            if resp.status_code == 200:
                return "ok", True
            if resp.status_code == 503 and is_sessions_full_response(resp):
                return "busy", False
            if resp.status_code == 404:
                resp = await client.get("/health")
                if resp.status_code == 200:
                    return "ok", False
    except httpx.HTTPError:
        pass
    return "down", False
