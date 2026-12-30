"""Hot-configurable AI dialogue settings API backed by a 0600 JSON state file."""
from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

logger = logging.getLogger(__name__)

_DEFAULT_STATE_PATH = Path("/var/lib/ovs-agent/dialogue_config.json")
_MAX_STATE_BYTES, _MAX_URL_LEN, _MAX_MODEL_LEN, _MAX_KEY_LEN, _MAX_PROMPT_LEN = 65536, 512, 256, 512, 8192
_PROBE_TIMEOUT_S = 5.0


def _state_path(cfg: Any) -> Path:
    meta = getattr(cfg, "metadata", None) or {}
    raw = (meta.get("dialogue_config_state_path") if isinstance(meta, dict) else None) or os.environ.get("OVS_DIALOGUE_CONFIG_STATE_PATH")
    return Path(str(raw).strip()) if raw and str(raw).strip() else _DEFAULT_STATE_PATH


def _validate_http_url(raw: Any) -> str:
    if not isinstance(raw, str):
        raise ValueError("base_url must be a string")
    url = raw.strip()
    if not url:
        return ""
    if len(url) > _MAX_URL_LEN or any(c.isspace() or ord(c) < 32 for c in url):
        raise ValueError("base_url contains invalid characters or exceeds length limit")
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise ValueError("base_url must start with http:// or https://")
    return url.rstrip("/")


def _write_state_0600(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        os.replace(tmp, path)
    except Exception:
        try: os.unlink(tmp)
        except OSError: pass
        raise


def _read_state(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        if path.stat().st_size > _MAX_STATE_BYTES:
            logger.warning("ignoring oversized dialogue config state: %s", path)
            return {}
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception as exc:
        logger.warning("ignoring invalid dialogue config state %s: %s", path, exc)
        return {}


def _current_state(app: Any) -> dict[str, Any]:
    cfg, sr_cfg = getattr(app, "config", None), getattr(app, "showroom_config", None)
    saved = _read_state(_state_path(cfg))
    if sr_cfg is not None:
        enabled = bool(sr_cfg.dialogue_enabled)
    elif "enabled" in saved:
        enabled = bool(saved["enabled"])
    else:
        enabled = str(getattr(cfg, "llm_backend", "") or "").strip().lower() not in ("", "none", "noop")
    return {
        "enabled": enabled,
        "base_url": str(saved.get("base_url") if "base_url" in saved else (getattr(cfg, "llm_base_url", "") or "")).strip(),
        "model": str(saved.get("model") if "model" in saved else (getattr(cfg, "llm_model", "") or "")).strip(),
        "api_key": str(saved.get("api_key") if "api_key" in saved else (getattr(cfg, "llm_api_key", "") or "")),
        "system_prompt": str(saved.get("system_prompt") if "system_prompt" in saved else (getattr(cfg, "system_prompt", "") or "")),
    }


def _public_view(app: Any, st: dict[str, Any]) -> dict[str, Any]:
    cfg = getattr(app, "config", None)
    return {
        "enabled": bool(st["enabled"]), "base_url": str(st["base_url"]), "model": str(st["model"]),
        "system_prompt": str(st["system_prompt"]), "has_api_key": bool(st["api_key"]),
        "backend": str(getattr(cfg, "llm_backend", "noop") or "noop"),
        "supported": callable(getattr(app, "apply_dialogue_runtime_config", None)),
    }


def dialogue_capabilities(app: Any) -> dict[str, Any]:
    st = _current_state(app)
    return {"enabled": bool(st["enabled"]), "configured": bool(st["base_url"]), "model": str(st["model"]), "base_url": str(st["base_url"])}


def restore_dialogue_config(app: Any) -> bool:
    apply_fn = getattr(app, "apply_dialogue_runtime_config", None)
    saved = _read_state(_state_path(getattr(app, "config", None))) if callable(apply_fn) else {}
    if not saved:
        return False
    try:
        apply_fn(enabled=bool(saved.get("enabled", False)), base_url=_validate_http_url(saved.get("base_url") or ""), model=str(saved.get("model") or "").strip(), api_key=str(saved.get("api_key") or ""), system_prompt=str(saved.get("system_prompt") or ""))
        return True
    except Exception as exc:
        logger.warning("failed restoring dialogue config: %s", exc)
        return False


def _sanitize_error(exc: BaseException, secret: str) -> str:
    msg = str(exc) or type(exc).__name__
    return msg.replace(secret, "***") if secret else msg


def _parse_patch(body: dict[str, Any], prev: dict[str, Any]) -> dict[str, Any]:
    nxt = dict(prev)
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
    if body.get("clear_api_key") is True:
        nxt["api_key"] = ""
    elif "api_key" in body and body["api_key"] is not None:
        if not isinstance(body["api_key"], str) or len(body["api_key"]) > _MAX_KEY_LEN:
            raise ValueError("invalid api_key")
        if body["api_key"].strip():
            nxt["api_key"] = body["api_key"].strip()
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
        except Exception as exc:
            try: apply_fn(**prev)
            except Exception: logger.warning("dialogue config rollback failed", exc_info=True)
            return web.json_response({"ok": False, "error": _sanitize_error(exc, nxt["api_key"])}, status=400)
        persisted, persist_error = False, None
        try:
            _write_state_0600(_state_path(getattr(app, "config", None)), nxt)
            persisted = True
        except Exception as exc:
            persist_error = str(exc)
            logger.warning("failed persisting dialogue config: %s", exc)
        pub = _public_view(app, nxt)
        broadcast = getattr(dashboard, "_broadcast", None)
        if callable(broadcast):
            try: await broadcast("on_dialogue_config_change", pub)
            except Exception: logger.debug("on_dialogue_config_change broadcast failed", exc_info=True)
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
            base_url = _validate_http_url(body.get("base_url", saved["base_url"]))
        except ValueError as exc:
            return web.json_response({"ok": False, "http_status": None, "latency_ms": 0, "error": str(exc)}, status=400)
        if not base_url:
            return web.json_response({"ok": False, "http_status": None, "latency_ms": 0, "error": "base_url is required"}, status=400)
        raw_key = body.get("api_key")
        api_key = raw_key.strip() if isinstance(raw_key, str) and raw_key.strip() else ("" if body.get("clear_api_key") is True else saved["api_key"])
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        t0 = time.monotonic()
        try:
            async with httpx.AsyncClient(timeout=_PROBE_TIMEOUT_S) as client:
                res = await client.get(f"{base_url}/models", headers=headers)
            latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
            ok = 200 <= res.status_code < 300
            return web.json_response({"ok": ok, "http_status": res.status_code, "latency_ms": latency_ms, "error": None if ok else f"HTTP {res.status_code}"})
        except Exception as exc:
            return web.json_response({"ok": False, "http_status": None, "latency_ms": round((time.monotonic() - t0) * 1000.0, 1), "error": _sanitize_error(exc, api_key)})

    web_app.router.add_get("/api/dialogue/config", handle_get)
    web_app.router.add_patch("/api/dialogue/config", handle_patch)
    web_app.router.add_post("/api/dialogue/test", handle_test)


__all__ = ["dialogue_capabilities", "register_dialogue_config_routes", "restore_dialogue_config"]
