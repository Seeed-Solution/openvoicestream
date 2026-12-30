"""Read/write REST API helper for audio output volume, mute, and device hot-switch."""
from __future__ import annotations

import json
import logging
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_DEFAULT_STATE_PATH = Path("/var/lib/ovs-agent/audio_output.json")
_MAX_DEVICE_LEN = 256
_ENV_PLACEHOLDER_RE = re.compile(r"\$\{[^}]*\}")


def _state_file_path(cfg) -> Path:  # noqa: ANN001
    meta = getattr(cfg, "metadata", None) or {}
    raw = meta.get("audio_output_state_path") if isinstance(meta, dict) else None
    if not raw:
        raw = os.environ.get("OVS_AUDIO_STATE_PATH")
    return Path(str(raw)) if raw else _DEFAULT_STATE_PATH


def _empty_output_status(cfg) -> dict[str, Any]:  # noqa: ANN001
    return {
        "configured": str(getattr(cfg, "audio_output_device", None) or "auto"),
        "resolved_name": str(getattr(cfg, "audio_output_device", None) or "auto"),
        "resolution_source": "fallback",
        "sample_rate": int(getattr(cfg, "audio_output_sample_rate", 24000) or 24000),
        "active": False,
        "volume": 100,
        "muted": False,
    }


def _empty_audio_status(cfg) -> dict[str, Any]:  # noqa: ANN001
    return {
        "input": {
            "configured": str(getattr(cfg, "audio_input_device", None) or "auto"),
            "resolved_name": str(getattr(cfg, "audio_input_device", None) or "auto"),
            "resolution_source": "fallback",
            "sample_rate": int(getattr(cfg, "audio_input_sample_rate", 16000) or 16000),
            "active": False,
        },
        "output": _empty_output_status(cfg),
    }


def _write_state_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False)
            fh.write("\n")
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


class AudioOutputApi:
    """Hosts `/api/audio/devices` and `/api/audio/output` without bloating DebugDashboardPlugin."""

    def __init__(self, dashboard) -> None:  # noqa: ANN001
        self._dashboard = dashboard

    def _audio(self):
        return getattr(getattr(self._dashboard, "app", None), "audio", None)

    def _cfg(self):
        return getattr(getattr(self._dashboard, "app", None), "config", None)

    def restore_persisted_state(self) -> None:
        """Restore persisted output volume, mute, and device into AudioIO if present."""
        audio = self._audio()
        cfg = self._cfg()
        if audio is None:
            return
        state: dict[str, Any] = {}
        # 1. Optional YAML defaults for volume/mute only. Do NOT read
        # audio_output_device from raw YAML here — Config.from_yaml() has
        # already expanded ${VAR:-default} templates into AudioIO.output_device.
        src = getattr(cfg, "_source_path", None)
        if src and Path(src).is_file():
            try:
                import yaml

                raw_yaml = yaml.safe_load(Path(src).read_text(encoding="utf-8")) or {}
                if isinstance(raw_yaml, dict):
                    yv = raw_yaml.get("output_volume")
                    if not isinstance(yv, bool) and isinstance(yv, (int, float)) and math.isfinite(float(yv)):
                        state["volume"] = yv
                    ym = raw_yaml.get("output_muted")
                    if isinstance(ym, bool):
                        state["muted"] = ym
            except Exception as exc:
                logger.debug("failed reading YAML audio output defaults from %s: %s", src, exc)
        # 2. Config fields / metadata.
        meta = getattr(cfg, "metadata", None) or {}
        if isinstance(meta, dict):
            for src_key, dst_key in (
                ("audio_output_volume", "volume"),
                ("audio_output_muted", "muted"),
                ("output_volume", "volume"),
                ("output_muted", "muted"),
            ):
                if src_key in meta:
                    state[dst_key] = meta[src_key]
        for attr, dst_key in (("output_volume", "volume"), ("output_muted", "muted")):
            val = getattr(cfg, attr, None)
            if val is not None:
                state[dst_key] = val
        # 3. Writable JSON state file (sole persisted source for `device` override).
        state_path = _state_file_path(cfg)
        if state_path.is_file():
            try:
                loaded = json.loads(state_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    for key in ("volume", "muted", "device"):
                        if key in loaded:
                            state[key] = loaded[key]
            except Exception as exc:
                logger.warning("failed reading audio output state %s: %s", state_path, exc)

        vol_fn = getattr(audio, "set_output_volume", None)
        if callable(vol_fn) and ("volume" in state or "muted" in state):
            raw_vol = state.get("volume", int(round(getattr(audio, "output_volume", 1.0) * 100)))
            raw_muted = state.get("muted")
            try:
                muted_arg = raw_muted if isinstance(raw_muted, bool) else None
                if not isinstance(raw_vol, bool) and isinstance(raw_vol, (int, float)) and math.isfinite(float(raw_vol)):
                    vol_fn(raw_vol, muted_arg)
                elif muted_arg is not None:
                    vol_fn(int(round(getattr(audio, "output_volume", 1.0) * 100)), muted_arg)
            except Exception as exc:
                logger.warning("failed restoring audio output volume: %s", exc)

        if "device" in state and isinstance(state["device"], str):
            raw_dev = state["device"].strip()
            if raw_dev and _ENV_PLACEHOLDER_RE.search(raw_dev):
                logger.warning("ignoring unexpanded audio output device placeholder: %r", raw_dev)
                return
            dev = raw_dev or "auto"
            is_auto = dev.lower() in ("auto", "none", "")
            try:
                audio._output_device_auto = is_auto
                audio.output_device = "auto" if is_auto else dev
                if hasattr(audio, "_active_output_name"):
                    audio._active_output_name = None
                if hasattr(audio, "_resolved_output_device"):
                    audio._resolved_output_device = None
            except Exception as exc:
                logger.warning("failed restoring audio output device: %s", exc)

    def _persist_updates(self, updates: dict[str, Any]) -> tuple[bool, str | None]:
        cfg = self._cfg()
        yaml_updates: dict[str, Any] = {}
        if "device" in updates:
            dev_val = updates["device"] or "auto"
            yaml_updates["audio_output_device"] = dev_val
            if cfg is not None:
                try:
                    cfg.audio_output_device = dev_val
                except Exception:
                    pass
        if "volume" in updates:
            yaml_updates["output_volume"] = int(updates["volume"])
        if "muted" in updates:
            yaml_updates["output_muted"] = bool(updates["muted"])
        if cfg is not None and isinstance(getattr(cfg, "metadata", None), dict):
            if "volume" in updates:
                cfg.metadata["audio_output_volume"] = int(updates["volume"])
            if "muted" in updates:
                cfg.metadata["audio_output_muted"] = bool(updates["muted"])

        src = getattr(cfg, "_source_path", None)
        if src and yaml_updates:
            src_path = Path(src)
            if src_path.parent.exists() and os.access(src_path.parent, os.W_OK):
                try:
                    self._dashboard._persist_agent_settings_to_yaml(src_path, yaml_updates)
                    return (True, None)
                except Exception as exc:
                    logger.info("YAML persist unavailable for audio output (%s); falling back to state file", exc)
            else:
                logger.info("YAML config dir %s is not writable; persisting audio output to state file", src_path.parent)

        state_path = _state_file_path(cfg)
        existing: dict[str, Any] = {}
        if state_path.is_file():
            try:
                loaded = json.loads(state_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    existing = loaded
            except Exception:
                existing = {}
        existing.update({k: updates[k] for k in ("volume", "muted", "device") if k in updates})
        try:
            _write_state_json(state_path, existing)
            return (True, None)
        except Exception as exc:
            logger.warning("audio output state not persisted (%s): %s", state_path, exc)
            return (False, str(exc))

    def mount(self, web_app) -> None:  # noqa: ANN001
        self.restore_persisted_state()
        web_app.router.add_get("/api/audio/devices", self.handle_devices_get)
        web_app.router.add_get("/api/audio/output", self.handle_output_get)
        web_app.router.add_patch("/api/audio/output", self.handle_output_patch)

    async def handle_devices_get(self, request):  # noqa: ANN001
        from aiohttp import web

        audio = self._audio()
        cfg = self._cfg()
        list_fn = getattr(audio, "list_audio_devices", None)
        dev_fn = getattr(audio, "device_status", None)
        try:
            listed = list_fn() if callable(list_fn) else {"inputs": [], "outputs": []}
        except Exception:
            listed = {"inputs": [], "outputs": []}
        try:
            status = dev_fn() if callable(dev_fn) else _empty_audio_status(cfg)
        except Exception:
            status = _empty_audio_status(cfg)
        return web.json_response({"ok": True, **listed, "status": status})

    async def handle_output_get(self, request):  # noqa: ANN001
        from aiohttp import web

        audio = self._audio()
        cfg = self._cfg()
        dev_fn = getattr(audio, "device_status", None)
        try:
            out = dict((dev_fn() if callable(dev_fn) else _empty_audio_status(cfg))["output"])
        except Exception:
            out = _empty_output_status(cfg)
        return web.json_response({"ok": True, **out})

    async def handle_output_patch(self, request):  # noqa: ANN001
        from aiohttp import web

        audio = self._audio()
        if audio is None:
            return web.json_response({"ok": False, "error": "audio backend unavailable"}, status=503)
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"ok": False, "error": "bad json"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"ok": False, "error": "body must be an object"}, status=400)

        updates: dict[str, Any] = {}
        if "volume" in body:
            raw_vol = body["volume"]
            if isinstance(raw_vol, bool) or not isinstance(raw_vol, (int, float)):
                return web.json_response({"ok": False, "error": "volume must be a number in 0..100"}, status=400)
            vol_f = float(raw_vol)
            if not math.isfinite(vol_f) or not (0.0 <= vol_f <= 100.0):
                return web.json_response({"ok": False, "error": "volume must be between 0 and 100"}, status=400)
            updates["volume"] = int(round(vol_f))

        if "muted" in body:
            if not isinstance(body["muted"], bool):
                return web.json_response({"ok": False, "error": "muted must be a boolean"}, status=400)
            updates["muted"] = body["muted"]

        if "device" in body:
            raw_dev = body["device"]
            if not isinstance(raw_dev, str) or len(raw_dev) > _MAX_DEVICE_LEN:
                return web.json_response(
                    {"ok": False, "error": f"device must be a string <= {_MAX_DEVICE_LEN} chars"},
                    status=400,
                )
            updates["device"] = raw_dev.strip()

        if "device" in updates:
            dev_set = getattr(audio, "set_output_device", None)
            if not callable(dev_set):
                return web.json_response({"ok": False, "error": "output device switching unsupported"}, status=501)
            try:
                await dev_set(updates["device"])
            except Exception:
                logger.exception("audio output switch failed")
                return web.json_response({"ok": False, "error": "could not open output device"}, status=503)

        if "volume" in updates or "muted" in updates:
            vol_fn = getattr(audio, "set_output_volume", None)
            if not callable(vol_fn):
                return web.json_response({"ok": False, "error": "output volume unsupported"}, status=501)
            cur_vol = int(round(getattr(audio, "output_volume", 1.0) * 100))
            vol_fn(updates.get("volume", cur_vol), updates.get("muted"))

        persisted, persist_error = self._persist_updates(updates) if updates else (False, None)
        dev_fn = getattr(audio, "device_status", None)
        out = dict(dev_fn()["output"]) if callable(dev_fn) else _empty_output_status(self._cfg())

        broadcast = getattr(self._dashboard, "_broadcast", None)
        if callable(broadcast) and updates:
            try:
                await broadcast("on_audio_output_change", out)
            except Exception:
                logger.debug("on_audio_output_change broadcast failed", exc_info=True)

        resp: dict[str, Any] = {"ok": True, **out, "persisted": persisted}
        if persist_error:
            resp["persist_error"] = persist_error
        return web.json_response(resp)


__all__ = ["AudioOutputApi"]
