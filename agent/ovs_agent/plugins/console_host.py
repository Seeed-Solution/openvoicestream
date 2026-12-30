"""Lightweight console view & 3-slot UI extension host for DebugDashboardPlugin."""
from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from .acoustic_profile import get_acoustic_profile_snapshot
from .audio_api import AudioOutputApi, _empty_audio_status
from .dialogue_config_api import dialogue_capabilities

ExtensionSlot = Literal["header_badge", "side_panel", "settings_tab"]

_EXT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_ALLOWED_SLOTS: frozenset[str] = frozenset({"header_badge", "side_panel", "settings_tab"})
_ALLOWED_VIEWS: frozenset[str] = frozenset({"debug", "console"})
_FORBIDDEN_CONFIG_KEY_RE = re.compile(
    r"(?i)(?:api[_-]?key|secret|password|admin[_-]?token|auth[_-]?token|access[_-]?token|private[_-]?key|bearer)"
)


def _validate_asset_filename(name: str, static_dir: Path, field_name: str) -> str:
    if not isinstance(name, str) or not name or name.strip() != name:
        raise ValueError(f"{field_name} must be a non-empty relative filename")
    if "/" in name or "\\" in name or ".." in name:
        raise ValueError(f"{field_name} must not contain path separators or '..': {name!r}")
    candidate = static_dir / name
    if candidate.is_symlink():
        raise ValueError(f"{field_name} must not be a symlink: {name!r}")
    try:
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"{field_name} does not exist: {name!r}") from exc
    if resolved.parent != static_dir or not resolved.is_file():
        raise ValueError(f"{field_name} must be a regular file inside static_dir: {name!r}")
    return name


def _check_no_secret_keys(obj: Any, path: str = "client_config") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if _FORBIDDEN_CONFIG_KEY_RE.search(str(k)):
                raise ValueError(f"{path}.{k} must not contain secrets or tokens")
            _check_no_secret_keys(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            _check_no_secret_keys(item, f"{path}[{i}]")


@dataclass(frozen=True)
class ConsoleExtensionSpec:
    """Validated metadata for a generic console UI extension."""

    id: str
    title: str
    entry_js: str
    slots: tuple[ExtensionSlot, ...]
    static_dir: Path
    style_css: str | None = None
    client_config: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not _EXT_ID_RE.fullmatch(self.id):
            raise ValueError(f"invalid extension id {self.id!r}: must match {_EXT_ID_RE.pattern}")
        if not isinstance(self.title, str) or not self.title.strip():
            raise ValueError("extension title must be a non-empty string")
        try:
            resolved_dir = Path(self.static_dir).resolve(strict=True)
        except OSError as exc:
            raise ValueError(f"extension static_dir not found: {self.static_dir!r}") from exc
        if not resolved_dir.is_dir():
            raise ValueError(f"extension static_dir is not a directory: {self.static_dir!r}")
        object.__setattr__(self, "static_dir", resolved_dir)

        _validate_asset_filename(self.entry_js, resolved_dir, "entry_js")
        if self.style_css is not None:
            _validate_asset_filename(self.style_css, resolved_dir, "style_css")

        if not isinstance(self.slots, (tuple, list)):
            raise ValueError("slots must be a tuple or list of valid slot names")
        deduped: list[str] = []
        for slot in self.slots:
            if not isinstance(slot, str) or slot not in _ALLOWED_SLOTS:
                raise ValueError(f"invalid extension slot {slot!r}; allowed: {sorted(_ALLOWED_SLOTS)}")
            if slot not in deduped:
                deduped.append(slot)
        object.__setattr__(self, "slots", tuple(deduped))

        if not isinstance(self.client_config, dict):
            raise ValueError("client_config must be a dict")
        _check_no_secret_keys(self.client_config)
        try:
            json.dumps(self.client_config)
        except (TypeError, ValueError) as exc:
            raise ValueError("client_config must be JSON-serializable") from exc
        object.__setattr__(self, "client_config", dict(self.client_config))

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "slots": list(self.slots),
            "script_url": f"/static/extensions/{self.id}/{self.entry_js}",
            "style_url": f"/static/extensions/{self.id}/{self.style_css}" if self.style_css else None,
            "config": dict(self.client_config),
        }


class ConsoleHost:
    """Hosts `/console`, `/debug`, `/api/console/capabilities`, and UI extensions."""

    def __init__(self, dashboard) -> None:  # noqa: ANN001
        self._dashboard = dashboard
        self._extensions: dict[str, ConsoleExtensionSpec] = {}
        self._mounted = False
        self.audio_api = AudioOutputApi(dashboard)
        self._console_static_dir = Path(__file__).with_name("static") / "console"
        self._console_html = self._console_static_dir / "console.html"

    def default_view(self) -> str:
        app = getattr(self._dashboard, "app", None)
        raw = getattr(app, "dashboard_default_view", None)
        if not raw:
            meta = getattr(getattr(app, "config", None), "metadata", None) or {}
            raw = meta.get("dashboard_default_view", "debug") if isinstance(meta, dict) else "debug"
        return raw if isinstance(raw, str) and raw in _ALLOWED_VIEWS else "debug"

    def register_extension(self, spec: ConsoleExtensionSpec) -> None:
        if self._mounted:
            raise RuntimeError("cannot register console extension after web app is mounted")
        if not isinstance(spec, ConsoleExtensionSpec):
            raise TypeError("spec must be a ConsoleExtensionSpec")
        if spec.id in self._extensions:
            raise ValueError(f"duplicate console extension id: {spec.id!r}")
        self._extensions[spec.id] = spec

    def reset_mount_state(self) -> None:
        self._mounted = False

    def mount(self, web_app) -> None:  # noqa: ANN001
        web_app.router.add_get("/console", self.handle_console)
        web_app.router.add_get("/debug", self._dashboard._handle_index)
        web_app.router.add_get("/api/console/capabilities", self.handle_capabilities)
        self.audio_api.mount(web_app)
        if self._console_static_dir.is_dir():
            web_app.router.add_static("/static/console/", str(self._console_static_dir.resolve()), show_index=False, follow_symlinks=False)
        for spec in self._extensions.values():
            web_app.router.add_static(f"/static/extensions/{spec.id}/", str(spec.static_dir), show_index=False, follow_symlinks=False)
        self._mounted = True

    async def handle_index(self, request):  # noqa: ANN001
        return await (self.handle_console(request) if self.default_view() == "console" else self._dashboard._handle_index(request))

    async def handle_console(self, request):  # noqa: ANN001
        from aiohttp import web

        try:
            text = self._console_html.read_text(encoding="utf-8")
        except FileNotFoundError:
            return web.Response(status=500, text="console.html not found")
        token = html.escape(str(getattr(self._dashboard, "_mcp_admin_token", "") or ""), quote=True)
        if token:
            meta_tag = f'<meta name="ovs-admin-token" content="{token}">'
            if "<head>" in text:
                text = text.replace("<head>", f"<head>\n  {meta_tag}", 1)
            elif "</head>" in text:
                text = text.replace("</head>", f"  {meta_tag}\n</head>", 1)
        return web.Response(text=text, content_type="text/html", headers={"Cache-Control": "no-store, no-cache, must-revalidate, private"})

    def _build_capabilities(self) -> dict[str, Any]:
        app = getattr(self._dashboard, "app", None)
        cfg = getattr(app, "config", None)
        pipeline_mode = str(getattr(cfg, "pipeline_mode", "always_on") or "always_on")
        app_name = str(getattr(app, "name", "") or type(app).__name__ if app is not None else "")

        dialogue = dialogue_capabilities(app)
        has_llm_attr = getattr(app, "has_llm", None)
        if isinstance(has_llm_attr, bool):
            has_llm = has_llm_attr
        else:
            backend = getattr(cfg, "llm_backend", None)
            has_llm = (
                str(backend).strip().lower() not in ("", "none", "noop")
                if backend is not None
                else bool(getattr(cfg, "llm_base_url", None) or getattr(cfg, "system_prompt", None) or getattr(app, "modes", None) is not None)
            )

        has_modes = getattr(app, "has_modes", None)
        if not isinstance(has_modes, bool):
            modes_mgr = getattr(app, "modes", None)
            try:
                has_modes = bool(modes_mgr is not None and callable(getattr(modes_mgr, "list_all", None)) and len(modes_mgr.list_all()) > 0)
            except Exception:
                has_modes = False

        kws = self._dashboard._runtime_kws()
        has_kws = kws is not None
        wakeword: dict[str, Any] = {
            "enabled": has_kws, "available": False, "running": False, "phrases": [],
            "model_name": "", "tokens_type": "", "language_profile": "zh_only",
        }
        if kws is not None:
            try:
                wakeword.update(dict(kws.status()))
                wakeword["enabled"] = True
            except Exception:
                pass

        dev_fn = getattr(getattr(app, "audio", None), "device_status", None)
        try:
            audio = dev_fn() if callable(dev_fn) else None
        except Exception:
            audio = None
        audio = _empty_audio_status(cfg) if audio is None else audio

        has_tts_attr, cfg_tts, slv = getattr(app, "has_tts", None), getattr(cfg, "tts_enabled", None), getattr(app, "slv", None)
        has_tts = has_tts_attr if isinstance(has_tts_attr, bool) else cfg_tts if isinstance(cfg_tts, bool) else bool(getattr(slv, "ws_url", None) or getattr(cfg, "slv_http_base", None) or getattr(cfg, "slv_url", None))
        tr_backend = str(getattr(cfg, "translator_backend", "") or "").strip().lower()
        asr_lang = str((getattr(cfg, "slv_config", None) or {}).get("asr_language") or "auto")
        doa = next((p for p in (getattr(app, "plugins", ()) or ()) if getattr(p, "is_doa_lock", False)), None)
        fn = getattr(cfg, "server_loop_enabled", None)
        server_loop = bool(fn()) if callable(fn) else bool(getattr(cfg, "server_loop", False))
        return {
            "default_view": self.default_view(), "app_name": app_name, "pipeline_mode": pipeline_mode,
            "server_loop": server_loop,
            "effective_asr_language": wakeword.get("effective_asr_language", asr_lang),
            "asr_language_conflict": bool(wakeword.get("asr_language_conflict")), "asr_language": asr_lang,
            "doa_lock": doa.status() if doa is not None else None,
            "acoustic_profile": get_acoustic_profile_snapshot(app),
            "energy_gate_open_rms": getattr(cfg, "energy_gate_open_rms", None),
            "dialogue": dialogue,
            "runtime_dialogue": callable(getattr(type(app), "apply_dialogue_runtime_config", None)),
            "has_llm": has_llm, "has_modes": has_modes, "has_kws": has_kws, "has_tts": has_tts,
            "has_translator": bool(tr_backend and tr_backend not in ("none", "noop")),
            "has_mcp": getattr(self._dashboard, "_mcp_manager", None) is not None,
            "audio": audio, "wakeword": wakeword,
            "extensions": [spec.to_public_dict() for spec in self._extensions.values()],
        }

    async def handle_capabilities(self, request):  # noqa: ANN001
        from aiohttp import web

        return web.json_response(self._build_capabilities())


__all__ = ["ConsoleExtensionSpec", "ConsoleHost", "ExtensionSlot"]
