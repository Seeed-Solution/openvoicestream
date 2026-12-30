"""Hot-configurable AI dialogue settings API backed by a 0600 JSON state file."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx

from ..llm.openai_compat import normalize_api_key, normalize_base_url

logger = logging.getLogger(__name__)

_DEFAULT_STATE_PATH = Path("/var/lib/ovs-agent/dialogue_config.json")
_MAX_STATE_BYTES, _MAX_URL_LEN, _MAX_MODEL_LEN, _MAX_KEY_LEN, _MAX_PROMPT_LEN = 65536, 512, 256, 512, 8192
_PROBE_TIMEOUT_S = 5.0


def _state_path(cfg: Any) -> Path:
    meta = getattr(cfg, "metadata", None) or {}
    raw = (meta.get("dialogue_config_state_path") if isinstance(meta, dict) else None) or os.environ.get("OVS_DIALOGUE_CONFIG_STATE_PATH")
    return Path(str(raw).strip()) if raw and str(raw).strip() and "${" not in str(raw) else _DEFAULT_STATE_PATH


def _validate_http_url(raw: Any) -> str:
    if not isinstance(raw, str):
        raise ValueError("base_url must be a string")
    url = raw.strip()
    if not url:
        return ""
    if len(url) > _MAX_URL_LEN or any(c.isspace() or ord(c) < 32 for c in url):
        raise ValueError("base_url contains invalid characters or exceeds length limit")
    return normalize_base_url(url)


def _write_state_0600(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            os.fchmod(fh.fileno(), 0o600)
            json.dump(payload, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        os.replace(tmp, path)
    except Exception:
        try: os.unlink(tmp)
        except OSError: pass
        raise


def _read_state(path: Path) -> dict[str, Any]:
    try:
        if not path.is_file():
            return {}
        if path.stat().st_size > _MAX_STATE_BYTES:
            logger.warning("ignoring oversized dialogue config state: %s", path)
            return {}
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError, RecursionError):
        logger.warning("ignoring unreadable dialogue state")
        return {}


def _current_state(app: Any) -> dict[str, Any]:
    cfg, sr_cfg = getattr(app, "config", None), getattr(app, "showroom_config", None)
    backend = str(getattr(cfg, "llm_backend", "") or "").strip().lower()
    enabled = bool(sr_cfg.dialogue_enabled) if sr_cfg else backend not in ("", "none", "noop")
    base_url = getattr(cfg, "llm_base_url", "") or ""
    try:
        base_url = _validate_http_url(base_url)
    except ValueError:
        base_url = ""
    api_key = normalize_api_key(getattr(cfg, "llm_api_key", ""))
    if api_key and api_key in base_url:
        base_url = ""
    return {
        "enabled": enabled,
        "base_url": base_url,
        "model": str(getattr(cfg, "llm_model", "") or "").strip(),
        "api_key": api_key,
        "system_prompt": str(getattr(cfg, "system_prompt", "") or ""),
    }


def _public_view(app: Any, st: dict[str, Any]) -> dict[str, Any]:
    cfg = getattr(app, "config", None)
    return {
        **dialogue_capabilities(app, st),
        "system_prompt": _redact(st["system_prompt"], st["api_key"]),
        "has_api_key": bool(st["api_key"]),
        "backend": _redact(str(getattr(cfg, "llm_backend", "noop") or "noop"), st["api_key"]),
        "supported": callable(getattr(app, "apply_dialogue_runtime_config", None)),
    }


def _redact(value: str, key: str) -> str:
    return value.replace(key, "***") if key else value


def dialogue_capabilities(app: Any, st: dict[str, Any] | None = None) -> dict[str, Any]:
    if st is None:
        st = _current_state(app)
    return {
        "enabled": bool(st["enabled"]),
        "configured": bool(st["base_url"]),
        "model": _redact(st["model"], st["api_key"]),
        "base_url": st["base_url"],
    }


def restore_dialogue_config(app: Any) -> bool:
    apply_fn = getattr(app, "apply_dialogue_runtime_config", None)
    saved = _read_state(_state_path(getattr(app, "config", None))) if callable(apply_fn) else {}
    if not saved:
        return False
    current = _current_state(app)
    if not current.keys() <= saved.keys() or not isinstance(saved["api_key"], str):
        return False
    try:
        state = _parse_patch({key: saved[key] for key in current}, {**current, "api_key": ""})
        if state == current and (not state["enabled"] or current["base_url"] == getattr(app.config, "llm_base_url", "")):
            return True
        apply_fn(**state)
        return True
    except Exception as exc:
        logger.warning("failed restoring dialogue config (%s)", type(exc).__name__)
        return False


def _parse_patch(body: dict[str, Any], prev: dict[str, Any]) -> dict[str, Any]:
    nxt = dict(prev)
    if "clear_api_key" in body and not isinstance(body["clear_api_key"], bool):
        raise ValueError("clear_api_key must be a boolean")
    if "enabled" in body:
        if not isinstance(body["enabled"], bool):
            raise ValueError("enabled must be a boolean")
        nxt["enabled"] = body["enabled"]
    if "base_url" in body:
        nxt["base_url"] = _validate_http_url(body["base_url"])
    for key, limit in (("model", _MAX_MODEL_LEN), ("system_prompt", _MAX_PROMPT_LEN)):
        if key in body:
            if not isinstance(body[key], str) or len(body[key]) > limit:
                raise ValueError(f"invalid {key}")
            nxt[key] = body[key].strip() if key == "model" else body[key]
    raw_key = body.get("api_key")
    if raw_key is not None and (not isinstance(raw_key, str) or len(raw_key) > _MAX_KEY_LEN):
        raise ValueError("invalid api_key")
    # A blank form retains the key only at the same endpoint.
    if body.get("clear_api_key") is True:
        nxt["api_key"] = ""
    elif raw_key and raw_key.strip():
        nxt["api_key"] = normalize_api_key(raw_key)
    elif nxt["base_url"] != prev["base_url"]:
        nxt["api_key"] = ""
    if any(not 33 <= ord(c) <= 126 for c in nxt["api_key"]):
        raise ValueError("invalid api_key")
    for field in ("model", "system_prompt"):
        if any(0xD800 <= ord(c) <= 0xDFFF for c in nxt[field]):
            raise ValueError("invalid text")
    for secret in (prev["api_key"], nxt["api_key"]):
        if secret and any(secret in nxt[k] for k in ("base_url", "model", "system_prompt")):
            raise ValueError("credential in public field")
    if nxt["enabled"] and not nxt["base_url"]:
        raise ValueError("base_url is required when dialogue is enabled")
    return nxt


def register_dialogue_config_routes(web_app: Any, dashboard: Any) -> None:
    from aiohttp import web

    async def handle_get(_request: Any) -> Any:
        return web.json_response({"ok": True, **_public_view(dashboard.app, _current_state(dashboard.app))})

    async def handle_patch(request: Any) -> Any:
        app = dashboard.app
        apply_fn = getattr(app, "apply_dialogue_runtime_config", None)
        if not callable(apply_fn):
            return web.json_response({"ok": False, "error": "runtime dialogue hot-config unsupported"}, status=501)
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"ok": False, "error": "invalid JSON body"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"ok": False, "error": "body must be an object"}, status=400)
        prev = _current_state(app)
        try:
            nxt = _parse_patch(body, prev)
        except ValueError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        try:
            apply_fn(**nxt)
        except Exception:
            # The app constructs the replacement before publishing any changes.
            return web.json_response({"ok": False, "error": "dialogue configuration failed"}, status=400)
        persisted, persist_error = False, None
        try:
            _write_state_0600(_state_path(getattr(app, "config", None)), nxt)
            persisted = True
        except Exception as exc:
            persist_error = type(exc).__name__
            logger.warning("failed persisting dialogue config: %s", persist_error)
        pub = _public_view(app, nxt)
        broadcast = getattr(dashboard, "_broadcast", None)
        if callable(broadcast):
            try:
                await broadcast("on_dialogue_config_change", pub)
            except Exception:
                logger.debug("dialogue change broadcast failed")
        resp: dict[str, Any] = {"ok": True, **pub, "persisted": persisted}
        if persist_error:
            resp["persist_error"] = persist_error
        return web.json_response(resp)

    async def handle_test(request: Any) -> Any:
        try:
            body = await request.json() if request.can_read_body else {}
        except Exception:
            return web.json_response({"ok": False, "error": "invalid JSON body"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"ok": False, "error": "body must be an object"}, status=400)
        saved = _current_state(dashboard.app)
        try:
            target = _parse_patch({**body, "enabled": False}, saved)
            base_url = target["base_url"]
        except ValueError as exc:
            return web.json_response({"ok": False, "http_status": None, "latency_ms": 0, "error": str(exc)}, status=400)
        if not base_url:
            return web.json_response({"ok": False, "http_status": None, "latency_ms": 0, "error": "base_url is required"}, status=400)
        api_key = target["api_key"]
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        t0 = time.monotonic()
        try:
            async with httpx.AsyncClient(timeout=_PROBE_TIMEOUT_S, follow_redirects=False) as client:
                async def probe() -> int:
                    async with client.stream("GET", f"{base_url}/models", headers=headers) as res:
                        return res.status_code

                status = await asyncio.wait_for(probe(), timeout=_PROBE_TIMEOUT_S)
            latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
            ok = 200 <= status < 300
            return web.json_response({"ok": ok, "http_status": status, "latency_ms": latency_ms, "error": None if ok else f"HTTP {status}"})
        except Exception as exc:
            error = "timeout" if isinstance(exc, (asyncio.TimeoutError, httpx.TimeoutException)) else "probe failed"
            return web.json_response({
                "ok": False, "http_status": None,
                "latency_ms": round((time.monotonic() - t0) * 1000.0, 1), "error": error,
            })

    web_app.router.add_get("/api/dialogue/config", handle_get)
    web_app.router.add_patch("/api/dialogue/config", handle_patch)
    web_app.router.add_post("/api/dialogue/test", handle_test)


__all__ = ["dialogue_capabilities", "register_dialogue_config_routes", "restore_dialogue_config"]
