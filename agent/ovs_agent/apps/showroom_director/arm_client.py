"""Async HTTP client for the arm trigger/stop/state API (contract §2, §4–§6)."""
from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aiohttp

from .config import ArmConfig, _is_placeholder_secret, _validate_http_url

logger = logging.getLogger(__name__)

CATALOG_MAX_BYTES = 256 * 1024
CATALOG_MAX_ACTIONS = 100
ARM_AUTH_REQUIRED_HINT = "机械臂已开启鉴权，请在配对面板填入外部接入码"


def _atomic_write_json_0600(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON to *path* with fsync and strict 0600 permissions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}.{secrets.token_hex(6)}"
    fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        try:
            os.fchmod(fd, 0o600)
        except OSError:
            pass
        view = memoryview(data)
        written = 0
        while written < len(view):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError("short write")
            written += n
        os.fsync(fd)
    except Exception:
        os.close(fd)
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise
    os.close(fd)
    os.replace(str(tmp_path), str(path))
    try:
        dir_fd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        pass


@dataclass(frozen=True)
class PersistedArmTarget:
    unpaired: bool
    base_url: str | None = None
    token: str | None = None


class ArmTargetStore:
    """Persistent runtime arm pairing state (default: /var/lib/ovs-agent/arm_target.json)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load(self) -> PersistedArmTarget | None:
        """Load persisted pairing state if file exists; return None if absent or invalid."""
        if not self.path.is_file():
            return None
        try:
            if self.path.stat().st_size > 64 * 1024:
                logger.warning("ignoring oversized arm target state file: %s", self.path)
                return None
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            logger.warning("ignoring unreadable arm target state file: %s", self.path, exc_info=True)
            return None
        if not isinstance(raw, dict):
            logger.warning("ignoring non-object arm target state file: %s", self.path)
            return None
        if raw.get("unpaired") is True:
            return PersistedArmTarget(unpaired=True, base_url=None, token=None)
        raw_url = raw.get("base_url")
        if raw_url is None or (isinstance(raw_url, str) and not raw_url.strip()):
            return PersistedArmTarget(unpaired=True, base_url=None, token=None)
        try:
            base_url = _validate_http_url(raw_url, "arm_target.base_url")
        except ValueError:
            logger.warning("ignoring invalid base_url in arm target state file: %s", self.path)
            return None
        raw_token = raw.get("token")
        token: str | None = None
        if isinstance(raw_token, str) and raw_token.strip():
            cand = raw_token.strip()
            if _is_placeholder_secret(cand):
                logger.warning("ignoring placeholder token in arm target state file: %s", self.path)
                token = None
            else:
                token = cand
        return PersistedArmTarget(unpaired=False, base_url=base_url, token=token)

    def save_paired(self, base_url: str, token: str | None) -> None:
        payload: dict[str, Any] = {
            "unpaired": False,
            "base_url": base_url,
            "token": token or "",
        }
        _atomic_write_json_0600(self.path, payload)

    def save_unpaired(self) -> None:
        _atomic_write_json_0600(self.path, {"unpaired": True})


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
        if self.error_kind in ("connect_refused", "connect_timeout", "unpaired"):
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
        # A dashboard observation lease blocks every trigger (including retries)
        # without changing the paired target or disabling emergency stops.
        self.observers: set[object] = set()
        self._config = config
        self._target: tuple[str | None, str | None] = (
            config.base_url.strip().rstrip("/") if config.base_url else None,
            config.token.strip() if config.token else None,
        )
        self._external_session = session is not None
        self._session: aiohttp.ClientSession | None = session

    @property
    def base_url(self) -> str | None:
        return self._target[0]

    @property
    def is_paired(self) -> bool:
        return bool(self._target[0])

    @property
    def has_token(self) -> bool:
        return bool(self._target[1])

    def current_token(self) -> str | None:
        """Internal accessor for preserving token across same-URL updates. Never log."""
        return self._target[1]

    def reconfigure(self, base_url: str | None, token: str | None = None) -> None:
        """Atomically switch target arm base_url and optional token (or unpair if base_url is None)."""
        clean_url = base_url.strip().rstrip("/") if isinstance(base_url, str) and base_url.strip() else None
        clean_tok = token.strip() if isinstance(token, str) and token.strip() else None
        if clean_url is None:
            self._target = (None, None)
        else:
            self._target = (clean_url, clean_tok)

    def unpair(self) -> None:
        """Atomically clear the active arm target."""
        self._target = (None, None)

    def _headers(self, token: str | None = None) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers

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
        base_url, token = self._target
        if not base_url:
            return ArmTriggerResponse(
                http_status=None,
                code="ARM_UNPAIRED",
                error_kind="unpaired",
                error_detail="arm is not paired",
            )
        if self.observers:
            return ArmTriggerResponse(http_status=409, code="OBSERVE_ONLY",
                                      error_kind="http_error", has_json_code=True)
        url = f"{base_url}/api/trigger"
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
                headers=self._headers(token),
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
        base_url, token = self._target
        if not base_url:
            return ArmStopResponse(
                ok=True,
                http_status=None,
                data={"unpaired": True},
                error_kind="unpaired",
                error_detail="arm is not paired",
            )
        eff_timeout = min(
            float(timeout_s if timeout_s is not None else self._config.stop_timeout_s),
            2.0,
        )
        eff_connect = min(self._config.connect_timeout_s, eff_timeout)
        url = f"{base_url}/api/actions/stop"
        timeout = aiohttp.ClientTimeout(total=eff_timeout, sock_connect=eff_connect)
        session = self._ensure_session()
        try:
            async with session.post(
                url,
                headers=self._headers(token),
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
        base_url, token = self._target
        if not base_url:
            return None
        eff_timeout = float(timeout_s if timeout_s is not None else self._config.request_timeout_s)
        url = f"{base_url}/api/state"
        timeout = aiohttp.ClientTimeout(
            total=eff_timeout,
            sock_connect=min(self._config.connect_timeout_s, eff_timeout),
        )
        session = self._ensure_session()
        try:
            async with session.get(url, headers=self._headers(token), timeout=timeout) as resp:
                if resp.status != 200:
                    return None
                parsed = await resp.json(content_type=None)
                return parsed if isinstance(parsed, dict) else None
        except Exception:
            logger.debug("arm get_state failed", exc_info=True)
            return None

    async def get_run(self, run_id: str, *, timeout_s: float | None = None) -> dict[str, Any] | None:
        """GET /api/runs/{run_id}."""
        base_url, token = self._target
        if not base_url:
            return None
        eff_timeout = float(timeout_s if timeout_s is not None else self._config.request_timeout_s)
        url = f"{base_url}/api/runs/{run_id}"
        timeout = aiohttp.ClientTimeout(
            total=eff_timeout,
            sock_connect=min(self._config.connect_timeout_s, eff_timeout),
        )
        session = self._ensure_session()
        try:
            async with session.get(url, headers=self._headers(token), timeout=timeout) as resp:
                if resp.status != 200:
                    return None
                parsed = await resp.json(content_type=None)
                return parsed if isinstance(parsed, dict) else None
        except Exception:
            logger.debug("arm get_run failed for run_id=%s", run_id, exc_info=True)
            return None

    async def _fetch_catalog_from(
        self,
        base_url: str,
        token: str | None,
        *,
        etag: str | None = None,
        timeout_s: float | None = None,
    ) -> ArmCatalogResponse:
        eff_timeout = float(timeout_s if timeout_s is not None else self._config.request_timeout_s)
        if not math.isfinite(eff_timeout) or eff_timeout <= 0:
            eff_timeout = self._config.request_timeout_s
        url = f"{base_url}/api/catalog"
        timeout = aiohttp.ClientTimeout(
            total=eff_timeout,
            sock_connect=min(self._config.connect_timeout_s, eff_timeout),
        )
        headers = self._headers(token)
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
            text = buf.decode("utf-8")
            # Bound nesting independently of CPython's decoder recursion
            # limit. Object hooks run only after the children are decoded.
            if text.count("[") + text.count("{") > 128:
                depth = 0
                quoted = escaped = False
                for char in text:
                    if escaped:
                        escaped = False
                    elif quoted:
                        escaped = char == '\\'
                        quoted = char != '"'
                    elif char == '"':
                        quoted = True
                    elif char in "[{":
                        depth += 1
                        if depth > 128:
                            raise ValueError("catalog JSON exceeds nesting limit")
                    elif char in "]}":
                        depth -= 1
            parsed = json.loads(text)
        except (UnicodeDecodeError, ValueError, RecursionError):
            return ArmCatalogResponse(
                ok=False,
                http_status=status,
                error_kind="invalid_json",
                error_detail="body is not valid JSON",
            )
        return ArmCatalogResponse(ok=True, http_status=status, data=parsed)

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
        base_url, token = self._target
        if not base_url:
            return ArmCatalogResponse(
                ok=False,
                error_kind="unpaired",
                error_detail="arm is not paired",
            )
        return await self._fetch_catalog_from(
            base_url, token, etag=etag, timeout_s=timeout_s
        )

    async def probe_catalog(
        self,
        base_url: str,
        token: str | None = None,
        *,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """Read-only GET <base_url>/api/catalog probe without mutating active target."""
        clean_url = _validate_http_url(base_url, "base_url")
        clean_tok = token.strip() if isinstance(token, str) and token.strip() else None
        resp = await self._fetch_catalog_from(
            clean_url,
            clean_tok,
            etag=None,
            timeout_s=timeout_s or max(self._config.request_timeout_s, 3.0),
        )
        if resp.ok and isinstance(resp.data, dict):
            raw_actions = resp.data.get("actions")
            if isinstance(raw_actions, list):
                actions_summary: list[dict[str, Any]] = []
                for item in raw_actions[:CATALOG_MAX_ACTIONS]:
                    if isinstance(item, dict) and isinstance(item.get("key"), str):
                        inv = item.get("invocation") if isinstance(item.get("invocation"), dict) else {}
                        phrases = inv.get("phrases") if isinstance(inv.get("phrases"), list) else []
                        actions_summary.append(
                            {
                                "key": item["key"],
                                "phrases": [str(p) for p in phrases if isinstance(p, str)],
                            }
                        )
                return {
                    "ok": True,
                    "reachable": True,
                    "auth_required": False,
                    "http_status": resp.http_status,
                    "action_count": len(actions_summary),
                    "actions": actions_summary,
                    "error": None,
                }
            return {
                "ok": False,
                "reachable": True,
                "auth_required": False,
                "http_status": resp.http_status,
                "action_count": 0,
                "actions": [],
                "error": "invalid catalog response: missing actions list",
            }
        if resp.http_status in (401, 403):
            return {
                "ok": False,
                "reachable": True,
                "auth_required": True,
                "http_status": resp.http_status,
                "action_count": 0,
                "actions": [],
                "error": ARM_AUTH_REQUIRED_HINT,
            }
        reachable = resp.http_status is not None
        return {
            "ok": False,
            "reachable": reachable,
            "auth_required": False,
            "http_status": resp.http_status,
            "action_count": 0,
            "actions": [],
            "error": resp.error_detail or resp.error_kind or "connection failed",
        }


__all__ = [
    "ARM_AUTH_REQUIRED_HINT",
    "ArmCatalogResponse",
    "ArmClient",
    "ArmStopResponse",
    "ArmTargetStore",
    "ArmTriggerResponse",
    "CATALOG_MAX_ACTIONS",
    "CATALOG_MAX_BYTES",
    "PersistedArmTarget",
]
