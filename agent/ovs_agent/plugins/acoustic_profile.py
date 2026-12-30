"""Generic 3-tier acoustic pickup preset switcher with hot-apply and 0600 JSON persistence."""
from __future__ import annotations

import json, logging, math, os, tempfile
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)
_DEFAULT_STATE_PATH = Path("/var/lib/ovs-agent/acoustic_profile.json")

ACOUSTIC_PROFILES: dict[str, dict[str, float]] = {
    "quiet": {"min_rms": 0.020, "energy_gate_open_rms": 0.020, "agc_max_gain": 20.0, "doa_tolerance_deg": 40.0, "sleep_timeout_s": 30.0},
    "normal": {"min_rms": 0.038, "energy_gate_open_rms": 0.038, "agc_max_gain": 12.0, "doa_tolerance_deg": 25.0, "sleep_timeout_s": 20.0},
    "noisy": {"min_rms": 0.065, "energy_gate_open_rms": 0.065, "agc_max_gain": 6.0, "doa_tolerance_deg": 18.0, "sleep_timeout_s": 15.0},
}


def _state_file_path(cfg: Any) -> Path:
    meta = getattr(cfg, "metadata", None) or {}
    raw = (meta.get("acoustic_profile_state_path") if isinstance(meta, dict) else None) or os.environ.get("OVS_ACOUSTIC_PROFILE_STATE_PATH")
    return Path(str(raw).strip()) if raw and str(raw).strip() and "${" not in str(raw) else _DEFAULT_STATE_PATH

def _write_state_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            os.fchmod(fh.fileno(), 0o600)
            json.dump(payload, fh, ensure_ascii=False); fh.write("\n")
        os.replace(tmp_name, path)
    except Exception:
        try: os.unlink(tmp_name)
        except OSError: pass
        raise

def _find_plugin(app: Any, attr: str) -> Any:
    return next((p for p in (getattr(app, "plugins", ()) or ()) if getattr(p, attr, False) is True), None)

def _safe_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None: return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None

def _read_active_values(app: Any) -> dict[str, float | None]:
    cfg = getattr(app, "config", None)
    meta = getattr(cfg, "metadata", None) or {}
    wake_meta = meta.get("wakeword") if isinstance(meta, dict) and isinstance(meta.get("wakeword"), dict) else {}
    asr_wake, doa = _find_plugin(app, "asr_sleep_wake"), _find_plugin(app, "is_doa_lock")
    gate_rms = _safe_float(getattr(cfg, "energy_gate_open_rms", None))
    min_rms = _safe_float(getattr(asr_wake, "min_rms", None)) if asr_wake is not None else None
    min_rms = _safe_float(wake_meta.get("min_rms")) if min_rms is None else min_rms
    return {
        "min_rms": gate_rms if min_rms is None else min_rms,
        "energy_gate_open_rms": gate_rms,
        "agc_max_gain": _safe_float(getattr(doa, "agc_max_gain", None)) if doa is not None else None,
        "doa_tolerance_deg": _safe_float(getattr(doa, "tolerance_deg", None)) if doa is not None else None,
        "sleep_timeout_s": _safe_float(getattr(cfg, "sleep_timeout_s", None)),
    }

def infer_acoustic_profile(app: Any) -> str:
    """Infer closest preset from active numeric fields, defaulting to 'normal'."""
    present = {k: v for k, v in _read_active_values(app).items() if v is not None}
    if not present: return "normal"
    return min(ACOUSTIC_PROFILES, key=lambda n: sum(abs(v - ACOUSTIC_PROFILES[n][k]) / max(ACOUSTIC_PROFILES[n][k], 1e-6) for k, v in present.items()))

def get_acoustic_profile_snapshot(app: Any) -> dict[str, Any]:
    """Return active preset name, preset table, and live numeric parameters."""
    meta = getattr(getattr(app, "config", None), "metadata", None) or {}
    saved = meta.get("acoustic_profile") if isinstance(meta, dict) else None
    profile = saved if isinstance(saved, str) and saved in ACOUSTIC_PROFILES else infer_acoustic_profile(app)
    return {"profile": profile, "presets": {k: dict(v) for k, v in ACOUSTIC_PROFILES.items()}, "active": _read_active_values(app)}

def apply_acoustic_profile(app: Any, profile_name: str) -> dict[str, Any]:
    """Hot-apply an acoustic preset without restarting the agent."""
    if not isinstance(profile_name, str) or profile_name not in ACOUSTIC_PROFILES:
        raise ValueError(f"invalid acoustic profile: {profile_name!r}")
    preset, cfg = ACOUSTIC_PROFILES[profile_name], getattr(app, "config", None)
    if cfg is not None:
        for attr in ("energy_gate_open_rms", "sleep_timeout_s"):
            try: setattr(cfg, attr, preset[attr])
            except Exception: pass
        meta = getattr(cfg, "metadata", None)
        if isinstance(meta, dict):
            meta["acoustic_profile"] = profile_name
            ww = meta.setdefault("wakeword", {}) if isinstance(meta.get("wakeword"), dict) else {}
            ww["min_rms"] = preset["min_rms"]; meta["wakeword"] = ww
    asr_wake = _find_plugin(app, "asr_sleep_wake")
    if asr_wake is not None:
        try: asr_wake.min_rms = preset["min_rms"]
        except Exception:
            if hasattr(asr_wake, "_min_rms"): asr_wake._min_rms = preset["min_rms"]
    doa = _find_plugin(app, "is_doa_lock")
    if doa is not None and callable(getattr(doa, "apply_runtime_settings", None)):
        if callable(getattr(doa, "cover_sleep_timeout", None)):
            doa.cover_sleep_timeout(preset["sleep_timeout_s"])
        try: doa.apply_runtime_settings(agc_max_gain=preset["agc_max_gain"], tolerance_deg=preset["doa_tolerance_deg"])
        except Exception as exc: logger.warning("acoustic_profile: doa apply degraded (%s)", exc)
    return get_acoustic_profile_snapshot(app)

def restore_acoustic_profile(app: Any) -> str:
    """Restore persisted preset JSON or ACOUSTIC_PROFILE env; else infer closest."""
    state_path, chosen = _state_file_path(getattr(app, "config", None)), None
    try:
        if state_path.is_file() and state_path.stat().st_size <= 4096:
            raw = json.loads(state_path.read_text(encoding="utf-8"))
            cand = raw.get("profile") if isinstance(raw, dict) else None
            chosen = cand if isinstance(cand, str) and cand in ACOUSTIC_PROFILES else None
    except (OSError, ValueError, RecursionError):
        logger.warning("ignoring invalid acoustic profile state")
    if chosen is None:
        env_cand = os.environ.get("ACOUSTIC_PROFILE", "").strip().lower()
        chosen = env_cand if env_cand in ACOUSTIC_PROFILES else None
    if chosen is not None:
        apply_acoustic_profile(app, chosen)
        return chosen
    return infer_acoustic_profile(app)

def register_acoustic_profile_routes(web_app, dashboard) -> None:  # noqa: ANN001
    """Mount GET/PATCH /api/audio/acoustic-profile on the dashboard aiohttp app."""
    from aiohttp import web

    async def handle_get(request):  # noqa: ANN001, ARG001
        return web.json_response({"ok": True, **get_acoustic_profile_snapshot(dashboard.app)})

    async def handle_patch(request):  # noqa: ANN001
        try: body = await request.json()
        except Exception: return web.json_response({"ok": False, "error": "bad json"}, status=400)
        if not isinstance(body, dict) or not isinstance(body.get("profile"), str) or body["profile"] not in ACOUSTIC_PROFILES:
            return web.json_response({"ok": False, "error": f"profile must be one of {list(ACOUSTIC_PROFILES)}"}, status=400)
        profile = body["profile"]
        snap = apply_acoustic_profile(dashboard.app, profile)
        state_path, persisted, persist_error = _state_file_path(getattr(dashboard.app, "config", None)), False, None
        try: _write_state_json(state_path, {"profile": profile}); persisted = True
        except Exception as exc:
            persist_error = type(exc).__name__
            logger.warning("acoustic profile not persisted (%s)", persist_error)
        broadcast = getattr(dashboard, "_broadcast", None)
        if callable(broadcast):
            try: await broadcast("on_acoustic_profile_change", snap)
            except Exception: logger.debug("on_acoustic_profile_change broadcast failed", exc_info=True)
        resp: dict[str, Any] = {"ok": True, **snap, "persisted": persisted}
        if persist_error: resp["persist_error"] = persist_error
        return web.json_response(resp)

    web_app.router.add_get("/api/audio/acoustic-profile", handle_get)
    web_app.router.add_patch("/api/audio/acoustic-profile", handle_patch)

__all__ = [
    "ACOUSTIC_PROFILES", "apply_acoustic_profile", "get_acoustic_profile_snapshot",
    "infer_acoustic_profile", "register_acoustic_profile_routes", "restore_acoustic_profile",
]
