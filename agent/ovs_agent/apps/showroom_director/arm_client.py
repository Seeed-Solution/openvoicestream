"""Async HTTP client for the arm trigger/stop/state API (contract §2, §4–§6)."""
from __future__ import annotations

import asyncio
import json
import logging
import math
from dataclasses import dataclass
from typing import Any

import aiohttp

from .config import ArmConfig

logger = logging.getLogger(__name__)

CATALOG_MAX_BYTES = 256 * 1024
CATALOG_MAX_ACTIONS = 100


@dataclass(frozen=True)
class ArmTriggerResponse:
    http_status: int | None
    data: dict[str, Any] | None = None
    code: str | None = None
    message: str | None = None
    run_id: str | None = None
    status: str | None = None
    expected_duration_s: float | None = None
    deduplicated: bool | None = None
    # error_kind values:
    #   None              — HTTP 202 with valid JSON dict
    #   "connect_refused" — ClientConnectorError (failed to establish connection; not sent)
    #   "connect_timeout" — ConnectionTimeoutError (connect phase timed out; not sent)
    #   "timeout"         — read/total timeout (request may have been received by arm)
    #   "disconnected"    — ServerDisconnectedError / reset / EOF after connect (uncertain)
    #   "invalid_json"    — HTTP response body was not a valid JSON object (uncertain)
    #   "http_error"      — non-202 HTTP status with JSON body (or 401/403 non-JSON)
    error_kind: str | None = None
    error_detail: str | None = None
    has_json_code: bool = False

    @property
    def is_running_accepted(self) -> bool:
        """True ONLY when HTTP 202 AND status == 'running' (contract §8.2)."""
        return (
            self.error_kind is None
            and self.http_status == 202
            and self.status == "running"
            and bool(self.run_id)
        )

    @property
    def request_definitely_not_accepted(self) -> bool:
        """True ONLY when we know with certainty the arm did NOT start an action:

        1. Connection establishment failed before sending HTTP payload
           (`connect_refused` / `connect_timeout`), OR
        2. Explicit 4xx HTTP rejection carrying a structured JSON `code`.

        Everything else (202, 5xx, 4xx without JSON `code`, `invalid_json`,
        `timeout`, `disconnected`) is uncertain and MUST trigger a compensating
        stop if a stop raced with this in-flight trigger.
        """
        if self.error_kind in ("connect_refused", "connect_timeout"):
            return True
        if (
            self.error_kind == "http_error"
            and self.http_status is not None
            and 400 <= self.http_status < 500
            and self.has_json_code
        ):
            return True
        return False


@dataclass(frozen=True)
class ArmStopResponse:
    ok: bool
    http_status: int | None = None
    data: dict[str, Any] | None = None
    error_kind: str | None = None
    error_detail: str | None = None


@dataclass(frozen=True)
class ArmCatalogResponse:
    ok: bool
    not_modified: bool = False
    http_status: int | None = None
    data: Any = None
    error_kind: str | None = None
    error_detail: str | None = None


class ArmClient:
    """Thin aiohttp client for `rebot-teleop-interact` trigger endpoints.

    Security invariants:
    - Never logs, formats, or embeds the Bearer token in URLs or error messages.
    - Uses explicit connect and total timeouts.
    """

    def __init__(
        self,
        config: ArmConfig,
        *,
        session: aiohttp.ClientSession | None = None,
    ) -> None:
        self._config = config
        self._external_session = session is not None
        self._session: aiohttp.ClientSession | None = session

    @property
    def base_url(self) -> str:
        return self._config.base_url

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._config.token}",
            "Accept": "application/json",
        }

    def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
            self._external_session = False
        return self._session

    async def close(self) -> None:
        if self._session is not None and not self._external_session and not self._session.closed:
            await self._session.close()
        self._session = None

    async def trigger(self, action: str, request_id: str) -> ArmTriggerResponse:
        """POST /api/trigger with {action, request_id}."""
        url = f"{self._config.base_url}/api/trigger"
        timeout = aiohttp.ClientTimeout(
            total=self._config.request_timeout_s,
            sock_connect=self._config.connect_timeout_s,
        )
        payload = {"action": action, "request_id": request_id}
        session = self._ensure_session()
        try:
            async with session.post(
                url,
                json=payload,
                headers=self._headers(),
                timeout=timeout,
            ) as resp:
                status = resp.status
                raw_text = await resp.text()
        except aiohttp.ConnectionTimeoutError as exc:
            logger.warning(
                "arm trigger connect timeout: action=%s request_id=%s (%s)",
                action,
                request_id,
                type(exc).__name__,
            )
            return ArmTriggerResponse(
                http_status=None,
                error_kind="connect_timeout",
                error_detail=type(exc).__name__,
            )
        except aiohttp.ClientConnectorError as exc:
            logger.warning(
                "arm trigger connect refused/failed: action=%s request_id=%s (%s)",
                action,
                request_id,
                type(exc).__name__,
            )
            return ArmTriggerResponse(
                http_status=None,
                error_kind="connect_refused",
                error_detail=type(exc).__name__,
            )
        except (asyncio.TimeoutError, aiohttp.ServerTimeoutError) as exc:
            logger.warning(
                "arm trigger read/total timeout: action=%s request_id=%s (%s)",
                action,
                request_id,
                type(exc).__name__,
            )
            return ArmTriggerResponse(
                http_status=None,
                error_kind="timeout",
                error_detail=type(exc).__name__,
            )
        except (aiohttp.ServerDisconnectedError, aiohttp.ClientError, OSError) as exc:
            logger.warning(
                "arm trigger connection interrupted/reset: action=%s request_id=%s (%s)",
                action,
                request_id,
                type(exc).__name__,
            )
            return ArmTriggerResponse(
                http_status=None,
                error_kind="disconnected",
                error_detail=type(exc).__name__,
            )

        data: dict[str, Any] | None = None
        if raw_text.strip():
            try:
                import json

                parsed = json.loads(raw_text)
                if isinstance(parsed, dict):
                    data = parsed
            except Exception:
                data = None

        if data is None:
            logger.warning(
                "arm trigger non-JSON response: status=%s action=%s request_id=%s",
                status,
                action,
                request_id,
            )
            if status in (401, 403):
                return ArmTriggerResponse(
                    http_status=status,
                    code="UNAUTHORIZED" if status == 401 else "FORBIDDEN",
                    error_kind="http_error",
                    error_detail=f"HTTP {status} non-JSON",
                    has_json_code=False,
                )
            return ArmTriggerResponse(
                http_status=status,
                error_kind="invalid_json",
                error_detail=f"HTTP {status} non-JSON body",
                has_json_code=False,
            )

        if status == 202:
            run_id = data.get("run_id")
            run_status = data.get("status")
            dur_raw = data.get("expected_duration_s")
            try:
                expected_duration_s = float(dur_raw) if dur_raw is not None else None
            except (TypeError, ValueError):
                expected_duration_s = None
            dedup = data.get("deduplicated")
            return ArmTriggerResponse(
                http_status=202,
                data=data,
                run_id=str(run_id) if isinstance(run_id, str) and run_id else None,
                status=str(run_status) if isinstance(run_status, str) else None,
                expected_duration_s=expected_duration_s,
                deduplicated=bool(dedup) if isinstance(dedup, bool) else None,
                error_kind=None,
                has_json_code=False,
            )

        raw_code = data.get("code")
        code = str(raw_code).strip() if isinstance(raw_code, str) and raw_code.strip() else None
        message = data.get("message")
        return ArmTriggerResponse(
            http_status=status,
            data=data,
            code=code,
            message=str(message) if isinstance(message, str) else None,
            error_kind="http_error",
            error_detail=f"HTTP {status} code={code!r}",
            has_json_code=bool(code),
        )

    async def stop(self, *, timeout_s: float | None = None) -> ArmStopResponse:
        """POST /api/actions/stop (idempotent, timeout strictly <= 2.0s)."""
        eff_timeout = min(
            float(timeout_s if timeout_s is not None else self._config.stop_timeout_s),
            2.0,
        )
        eff_connect = min(self._config.connect_timeout_s, eff_timeout)
        url = f"{self._config.base_url}/api/actions/stop"
        timeout = aiohttp.ClientTimeout(total=eff_timeout, sock_connect=eff_connect)
        session = self._ensure_session()
        try:
            async with session.post(
                url,
                headers=self._headers(),
                timeout=timeout,
            ) as resp:
                status = resp.status
                raw_text = await resp.text()
        except (asyncio.TimeoutError, aiohttp.ServerTimeoutError) as exc:
            logger.error("arm stop timeout after %.2fs (%s)", eff_timeout, type(exc).__name__)
            return ArmStopResponse(
                ok=False,
                http_status=None,
                error_kind="timeout",
                error_detail=type(exc).__name__,
            )
        except (aiohttp.ClientError, OSError) as exc:
            logger.error("arm stop connection error (%s)", type(exc).__name__)
            return ArmStopResponse(
                ok=False,
                http_status=None,
                error_kind="connect",
                error_detail=type(exc).__name__,
            )

        data: dict[str, Any] | None = None
        if raw_text.strip():
            try:
                import json

                parsed = json.loads(raw_text)
                if isinstance(parsed, dict):
                    data = parsed
            except Exception:
                data = None

        if 200 <= status < 300:
            return ArmStopResponse(ok=True, http_status=status, data=data)

        logger.error("arm stop rejected: HTTP %s", status)
        return ArmStopResponse(
            ok=False,
            http_status=status,
            data=data,
            error_kind="http_error",
            error_detail=f"HTTP {status}",
        )

    async def get_state(self, *, timeout_s: float | None = None) -> dict[str, Any] | None:
        """GET /api/state."""
        eff_timeout = float(timeout_s if timeout_s is not None else self._config.request_timeout_s)
        url = f"{self._config.base_url}/api/state"
        timeout = aiohttp.ClientTimeout(
            total=eff_timeout,
            sock_connect=min(self._config.connect_timeout_s, eff_timeout),
        )
        session = self._ensure_session()
        try:
            async with session.get(url, headers=self._headers(), timeout=timeout) as resp:
                if resp.status != 200:
                    return None
                parsed = await resp.json(content_type=None)
                return parsed if isinstance(parsed, dict) else None
        except Exception:
            logger.debug("arm get_state failed", exc_info=True)
            return None

    async def get_run(self, run_id: str, *, timeout_s: float | None = None) -> dict[str, Any] | None:
        """GET /api/runs/{run_id}."""
        eff_timeout = float(timeout_s if timeout_s is not None else self._config.request_timeout_s)
        url = f"{self._config.base_url}/api/runs/{run_id}"
        timeout = aiohttp.ClientTimeout(
            total=eff_timeout,
            sock_connect=min(self._config.connect_timeout_s, eff_timeout),
        )
        session = self._ensure_session()
        try:
            async with session.get(url, headers=self._headers(), timeout=timeout) as resp:
                if resp.status != 200:
                    return None
                parsed = await resp.json(content_type=None)
                return parsed if isinstance(parsed, dict) else None
        except Exception:
            logger.debug("arm get_run failed for run_id=%s", run_id, exc_info=True)
            return None

    async def get_catalog(
        self,
        *,
        etag: str | None = None,
        timeout_s: float | None = None,
    ) -> ArmCatalogResponse:
        """GET /api/catalog (contract §10.2) with strict size/timeout bounds.

        Never logs or embeds the Bearer token; oversized bodies are rejected
        without buffering the whole response.
        """
        eff_timeout = float(timeout_s if timeout_s is not None else self._config.request_timeout_s)
        if not math.isfinite(eff_timeout) or eff_timeout <= 0:
            eff_timeout = self._config.request_timeout_s
        url = f"{self._config.base_url}/api/catalog"
        timeout = aiohttp.ClientTimeout(
            total=eff_timeout,
            sock_connect=min(self._config.connect_timeout_s, eff_timeout),
        )
        headers = self._headers()
        if etag:
            headers["If-None-Match"] = etag if etag.startswith('"') else f'"{etag}"'
        session = self._ensure_session()
        try:
            async with session.get(url, headers=headers, timeout=timeout) as resp:
                status = resp.status
                if status == 304:
                    return ArmCatalogResponse(
                        ok=True, not_modified=True, http_status=304
                    )
                if status != 200:
                    resp.close()
                    return ArmCatalogResponse(
                        ok=False,
                        http_status=status,
                        error_kind="http_error",
                        error_detail=f"HTTP {status}",
                    )
                content_length = resp.content_length
                if content_length is not None and content_length > CATALOG_MAX_BYTES:
                    resp.close()
                    return ArmCatalogResponse(
                        ok=False,
                        http_status=status,
                        error_kind="too_large",
                        error_detail=f"Content-Length {content_length} exceeds {CATALOG_MAX_BYTES}",
                    )
                buf = bytearray()
                async for chunk in resp.content.iter_chunked(16384):
                    if len(buf) + len(chunk) > CATALOG_MAX_BYTES:
                        resp.close()
                        return ArmCatalogResponse(
                            ok=False,
                            http_status=status,
                            error_kind="too_large",
                            error_detail=f"body exceeds {CATALOG_MAX_BYTES} bytes",
                        )
                    buf.extend(chunk)
        except aiohttp.ConnectionTimeoutError as exc:
            return ArmCatalogResponse(
                ok=False, error_kind="connect_timeout", error_detail=type(exc).__name__
            )
        except aiohttp.ClientConnectorError as exc:
            return ArmCatalogResponse(
                ok=False, error_kind="connect_refused", error_detail=type(exc).__name__
            )
        except (asyncio.TimeoutError, aiohttp.ServerTimeoutError) as exc:
            return ArmCatalogResponse(
                ok=False, error_kind="timeout", error_detail=type(exc).__name__
            )
        except (
            aiohttp.ServerDisconnectedError,
            aiohttp.ClientError,
            OSError,
        ) as exc:
            return ArmCatalogResponse(
                ok=False, error_kind="disconnected", error_detail=type(exc).__name__
            )

        if not buf:
            return ArmCatalogResponse(
                ok=False,
                http_status=status,
                error_kind="invalid_json",
                error_detail="empty body",
            )
        try:
            parsed = json.loads(buf.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, RecursionError):
            return ArmCatalogResponse(
                ok=False,
                http_status=status,
                error_kind="invalid_json",
                error_detail="body is not valid JSON",
            )
        return ArmCatalogResponse(ok=True, http_status=status, data=parsed)


__all__ = [
    "ArmCatalogResponse",
    "ArmClient",
    "ArmStopResponse",
    "ArmTriggerResponse",
    "CATALOG_MAX_ACTIONS",
    "CATALOG_MAX_BYTES",
]
