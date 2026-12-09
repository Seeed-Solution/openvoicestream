"""FastAPI simultaneous interpretation gateway (``/v1/interpret``, device-mic, ``/v1/captions``)."""
from __future__ import annotations

import asyncio
import contextlib
import hmac
import logging
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from fastapi import Body, Depends, FastAPI, HTTPException, Request, WebSocket
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from interpret_gateway.asr_probe import (
    asr_http_base as _asr_http_base,
    is_sessions_full_response as _is_sessions_full,
    probe_asr_health_with_readyz as _probe_asr_health_with_readyz,
    probe_asr_readyz_state as _probe_asr_readyz_state,
)
from interpret_gateway.audio_capture import compile_device_regex, match_audio_device
from interpret_gateway.device_session import (
    DEFAULT_ASR_RECONNECT_MAX_S,
    DEFAULT_ASR_RECONNECT_MIN_S,
    DEFAULT_ASR_SLOT_POLL_INTERVAL_S,
    DEFAULT_ASR_SLOT_STUCK_TIMEOUT_S,
    DEFAULT_DEVICE_POLL_INTERVAL_S,
    DEFAULT_LEVEL_INTERVAL_S,
    DEFAULT_SUBSCRIBER_QUEUE_SIZE,
    AudioSourceFactory,
    DeviceLister,
    DeviceSessionManager,
    SessionConflictError,
    serve_caption_subscriber,
)
from interpret_gateway.lang import VALID_SRC, VALID_TGT
from interpret_gateway.session import InterpretSession, SessionConfig
from interpret_gateway.translator import HttpTranslatorClient

logger = logging.getLogger(__name__)

DEFAULT_AUTO_DEVICE_MATCH = "4-Mic Array|XVF3800"
DEFAULT_AUTOSTART_BACKOFF_MIN_S = 2.0
DEFAULT_AUTOSTART_BACKOFF_MAX_S = 10.0


def _parse_bool_env(raw: str | None, default: bool = False) -> bool:
    if raw is None:
        return default
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off", ""):
        return False
    return default


class StartDeviceSessionRequest(BaseModel):
    device: str | None = None
    src: str = "auto"
    channel: int | None = None
    gain: float | None = None
    vad_silence_ms: int | None = None


VAD_SILENCE_MIN_MS = 200
VAD_SILENCE_MAX_MS = 5000


def _clamp_vad_silence_ms(value: int | None) -> int | None:
    if value is None:
        return None
    return max(VAD_SILENCE_MIN_MS, min(VAD_SILENCE_MAX_MS, int(value)))


@dataclass
class GatewayConfig:
    asr_ws_url: str = "ws://127.0.0.1:8621/asr/stream"
    translator_url: str = "http://127.0.0.1:9001"
    translate_timeout_s: float = 3.0
    tail_debounce_ms: float = 250.0
    port: int = 8630
    asr_vad_silence_ms: int | None = 900
    control_token: str = ""
    auto_start: bool = False
    auto_device_match: str = DEFAULT_AUTO_DEVICE_MATCH
    auto_src: str = "auto"
    autostart_backoff_min_s: float = DEFAULT_AUTOSTART_BACKOFF_MIN_S
    autostart_backoff_max_s: float = DEFAULT_AUTOSTART_BACKOFF_MAX_S
    device_poll_interval_s: float = DEFAULT_DEVICE_POLL_INTERVAL_S
    asr_reconnect_min_s: float = DEFAULT_ASR_RECONNECT_MIN_S
    asr_reconnect_max_s: float = DEFAULT_ASR_RECONNECT_MAX_S
    asr_slot_poll_interval_s: float = DEFAULT_ASR_SLOT_POLL_INTERVAL_S
    asr_slot_stuck_timeout_s: float = DEFAULT_ASR_SLOT_STUCK_TIMEOUT_S
    subscriber_queue_size: int = DEFAULT_SUBSCRIBER_QUEUE_SIZE
    level_interval_s: float = DEFAULT_LEVEL_INTERVAL_S
    audio_source_factory: AudioSourceFactory | None = None
    device_lister: DeviceLister | None = None

    @classmethod
    def from_env(cls) -> "GatewayConfig":
        vad_raw = os.getenv("ASR_VAD_SILENCE_MS", "1200").strip()
        vad_silence_ms = int(vad_raw) if vad_raw else None
        auto_src = os.getenv("AUTO_SRC", "auto").strip() or "auto"
        if auto_src not in VALID_SRC:
            logger.warning("Invalid AUTO_SRC=%r; falling back to 'auto'", auto_src)
            auto_src = "auto"
        return cls(
            asr_ws_url=os.getenv("ASR_WS_URL", "ws://127.0.0.1:8621/asr/stream").strip(),
            translator_url=os.getenv("TRANSLATOR_URL", "http://127.0.0.1:9001").strip(),
            translate_timeout_s=float(os.getenv("TRANSLATE_TIMEOUT_S", "3")),
            tail_debounce_ms=float(os.getenv("TAIL_DEBOUNCE_MS", "250")),
            port=int(os.getenv("PORT", "8630")),
            asr_vad_silence_ms=vad_silence_ms,
            control_token=os.getenv("CONTROL_TOKEN", "").strip(),
            auto_start=_parse_bool_env(os.getenv("AUTO_START"), default=False),
            auto_device_match=os.getenv("AUTO_DEVICE_MATCH", DEFAULT_AUTO_DEVICE_MATCH).strip()
            or DEFAULT_AUTO_DEVICE_MATCH,
            auto_src=auto_src,
        )


async def _probe_asr_health(asr_ws_url: str, timeout_s: float = 2.0) -> str:
    status, _ = await _probe_asr_health_with_readyz(asr_ws_url, timeout_s=timeout_s)
    return status


async def _probe_asr_readyz(asr_ws_url: str, timeout_s: float = 2.0) -> str:
    """Strict ``/readyz`` readiness probe for ``AUTO_START`` (no ``/health`` fallback)."""
    state = await _probe_asr_readyz_state(asr_ws_url, timeout_s=timeout_s)
    return "ok" if state == "ok" else "down"


async def _check_autostart_dependencies(
    app: FastAPI,
    cfg: GatewayConfig,
    get_translator,
) -> tuple[bool, tuple[str, str]]:
    asr_status = await _probe_asr_readyz(cfg.asr_ws_url)
    if asr_status == "ok":
        app.state.device_session.note_asr_readyz_ok()
    translator: HttpTranslatorClient | None = get_translator(app)
    if translator is None:
        translator_status = "none"
        translator_ok = True
    else:
        ok, _ = await translator.check_health()
        translator_status = "ok" if ok else "down"
        translator_ok = ok
    return (asr_status == "ok" and translator_ok), (asr_status, translator_status)


async def _autostart_loop(
    app: FastAPI,
    cfg: GatewayConfig,
    get_translator,
) -> None:
    """Wait for ASR /readyz + translator /health, then wait for matching ALSA device and start."""
    manager: DeviceSessionManager = app.state.device_session
    min_backoff_s = max(0.02, cfg.autostart_backoff_min_s)
    max_backoff_s = max(min_backoff_s, cfg.autostart_backoff_max_s)
    poll_s = max(0.02, cfg.device_poll_interval_s)

    compiled_pattern = compile_device_regex(cfg.auto_device_match)
    if compiled_pattern is None:
        logger.error("AUTO_START: aborting due to invalid AUTO_DEVICE_MATCH=%r", cfg.auto_device_match)
        return

    last_dep_state: tuple[str, str] | None = None
    last_dev_wait_state: str | None = None

    try:
        while True:
            # Phase 1: wait until ASR /readyz and translator /health are OK (backoff 2s -> 10s, forever).
            backoff_s = min_backoff_s
            while True:
                if manager.state != "idle":
                    logger.info("AUTO_START: device session already active (%s); exiting autostart", manager.state)
                    return

                deps_ok, dep_state = await _check_autostart_dependencies(app, cfg, get_translator)
                if dep_state != last_dep_state:
                    logger.info(
                        "AUTO_START: dependencies asr=%s translator=%s",
                        dep_state[0],
                        dep_state[1],
                    )
                    last_dep_state = dep_state

                if deps_ok:
                    break

                await asyncio.sleep(backoff_s)
                backoff_s = min(backoff_s * 2.0, max_backoff_s)

            # Phase 2: poll for ALSA capture card matching AUTO_DEVICE_MATCH every 2s.
            while True:
                if manager.state != "idle":
                    logger.info("AUTO_START: device session already active (%s); exiting autostart", manager.state)
                    return

                try:
                    devices = await manager._list_devices_fast()
                except Exception as exc:
                    err_state = f"enum_error:{exc}"
                    if last_dev_wait_state != err_state:
                        logger.warning("AUTO_START: device enumeration failed: %s", exc)
                        last_dev_wait_state = err_state
                    await asyncio.sleep(poll_s)
                    continue

                matched = match_audio_device(devices, name_regex=compiled_pattern)
                if matched is None:
                    if last_dev_wait_state != "waiting_device":
                        logger.info(
                            "AUTO_START: waiting for capture device matching /%s/",
                            cfg.auto_device_match,
                        )
                        last_dev_wait_state = "waiting_device"
                    await asyncio.sleep(poll_s)
                    continue

                # Re-verify both dependencies right before starting capture in case either
                # went down while we were waiting for the microphone.
                deps_ok, dep_state = await _check_autostart_dependencies(app, cfg, get_translator)
                if not deps_ok:
                    if dep_state != last_dep_state:
                        logger.info(
                            "AUTO_START: dependencies became unready asr=%s translator=%s; waiting",
                            dep_state[0],
                            dep_state[1],
                        )
                        last_dep_state = dep_state
                    break

                dev_id = str(matched["id"])
                dev_name = str(matched["name"])
                logger.info(
                    "AUTO_START: starting device session on %s (%r), src=%s",
                    dev_id,
                    dev_name,
                    cfg.auto_src,
                )
                try:
                    await manager.start(
                        device=dev_id,
                        src=cfg.auto_src,
                        device_name=dev_name,
                        match_regex=cfg.auto_device_match,
                    )
                except SessionConflictError:
                    logger.info("AUTO_START: session started externally; exiting autostart")
                except Exception as exc:
                    logger.warning("AUTO_START: start failed (%s); retrying in %.1fs", exc, poll_s)
                    await asyncio.sleep(poll_s)
                    continue
                return
    except asyncio.CancelledError:
        raise


def create_app(config: GatewayConfig | None = None) -> FastAPI:
    cfg = config or GatewayConfig.from_env()

    def _get_or_init_translator(app_inst: FastAPI) -> HttpTranslatorClient | None:
        translator: HttpTranslatorClient | None = app_inst.state.translator
        if translator is None and cfg.translator_url:
            translator = HttpTranslatorClient(
                base_url=cfg.translator_url,
                timeout_s=cfg.translate_timeout_s,
            )
            app_inst.state.translator = translator
        return translator

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        translator = _get_or_init_translator(app)
        app.state.config = cfg
        app.state.translator = translator
        autostart_task: asyncio.Task[None] | None = None
        if cfg.auto_start:
            autostart_task = asyncio.create_task(
                _autostart_loop(app, cfg, _get_or_init_translator),
                name="gateway-autostart",
            )
            app.state.autostart_task = autostart_task
        try:
            yield
        finally:
            if autostart_task is not None and not autostart_task.done():
                autostart_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await autostart_task
            await app.state.device_session.aclose()
            if app.state.translator is not None:
                await app.state.translator.aclose()
                app.state.translator = None

    app = FastAPI(
        title="Seeed Local Voice Interpret Gateway",
        version="0.4.1",
        lifespan=lifespan,
    )
    app.state.config = cfg
    app.state.translator = None
    app.state.autostart_task = None
    app.state.active_interpret_pipelines = set()
    app.state.device_session = DeviceSessionManager(
        asr_ws_url=cfg.asr_ws_url,
        translator_getter=lambda: _get_or_init_translator(app),
        translator_label=os.getenv("TRANSLATOR_LABEL", "mt-cpu"),
        tail_debounce_ms=cfg.tail_debounce_ms,
        asr_vad_silence_ms=cfg.asr_vad_silence_ms,
        subscriber_queue_size=cfg.subscriber_queue_size,
        level_interval_s=cfg.level_interval_s,
        device_poll_interval_s=cfg.device_poll_interval_s,
        asr_reconnect_min_s=cfg.asr_reconnect_min_s,
        asr_reconnect_max_s=cfg.asr_reconnect_max_s,
        asr_slot_poll_interval_s=cfg.asr_slot_poll_interval_s,
        asr_slot_stuck_timeout_s=cfg.asr_slot_stuck_timeout_s,
        auto_device_match=cfg.auto_device_match,
        audio_source_factory=cfg.audio_source_factory,
        device_lister=cfg.device_lister,
        external_asr_holder=lambda: any(
            p.has_open_asr_ws for p in list(app.state.active_interpret_pipelines)
        ),
    )

    def _verify_control_token(request: Request) -> None:
        if not cfg.control_token:
            return
        # Starlette decodes raw HTTP header bytes using latin-1; encode back to
        # recover exact wire bytes so UTF-8 non-ASCII tokens match without TypeError.
        provided = request.headers.get("X-Control-Token") or ""
        try:
            provided_bytes = provided.encode("latin-1")
        except UnicodeEncodeError:
            provided_bytes = provided.encode("utf-8")
        if not hmac.compare_digest(
            provided_bytes,
            cfg.control_token.encode("utf-8"),
        ):
            raise HTTPException(status_code=401, detail="Unauthorized")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        asr_status, readyz_ok = await _probe_asr_health_with_readyz(cfg.asr_ws_url)
        if readyz_ok:
            app.state.device_session.note_asr_readyz_ok()
        translator = _get_or_init_translator(app)
        if translator is None:
            translator_status = "none"
        else:
            ok, _ = await translator.check_health()
            translator_status = "ok" if ok else "down"
        return {
            "status": "ok",
            "asr": asr_status,
            "translator": translator_status,
            "device_session": app.state.device_session.state,
            "auto_start": cfg.auto_start,
            "asr_slot_stuck": app.state.device_session.asr_slot_stuck,
        }

    @app.get("/v1/interpret/config")
    async def interpret_config() -> dict[str, list[str]]:
        return {
            "languages": ["zh", "en"],
            "src_options": ["auto", "zh", "en"],
            "tgt_options": ["zh", "en"],
        }

    @app.get("/v1/audio/devices")
    async def audio_devices() -> dict[str, list[dict[str, Any]]]:
        devices = await app.state.device_session.list_devices()
        return {"devices": devices}

    @app.get("/v1/device-session")
    async def get_device_session() -> dict[str, Any]:
        return app.state.device_session.status()

    @app.post("/v1/device-session/start", dependencies=[Depends(_verify_control_token)])
    async def start_device_session(
        body: StartDeviceSessionRequest | None = Body(default=None),
    ) -> Any:
        req = body or StartDeviceSessionRequest()
        try:
            return await app.state.device_session.start(
                device=req.device,
                src=req.src,
                channel=req.channel,
                gain=req.gain,
                vad_silence_ms=_clamp_vad_silence_ms(req.vad_silence_ms),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except SessionConflictError as exc:
            return JSONResponse(status_code=409, content=exc.status)

    @app.post("/v1/device-session/pause", dependencies=[Depends(_verify_control_token)])
    async def pause_device_session() -> Any:
        try:
            return await app.state.device_session.pause()
        except SessionConflictError as exc:
            return JSONResponse(status_code=409, content=exc.status)

    @app.post("/v1/device-session/resume", dependencies=[Depends(_verify_control_token)])
    async def resume_device_session() -> Any:
        try:
            return await app.state.device_session.resume()
        except SessionConflictError as exc:
            return JSONResponse(status_code=409, content=exc.status)

    @app.post("/v1/device-session/stop", dependencies=[Depends(_verify_control_token)])
    async def stop_device_session() -> dict[str, Any]:
        return await app.state.device_session.stop()

    @app.websocket("/v1/captions")
    async def captions_ws(ws: WebSocket) -> None:
        await ws.accept()
        await serve_caption_subscriber(ws, app.state.device_session)

    @app.websocket("/v1/interpret")
    async def interpret_ws(
        ws: WebSocket,
        src: str = "auto",
        tgt: str = "en",
        vad_silence_ms: int | None = None,
    ) -> None:
        await ws.accept()
        if src not in VALID_SRC or tgt not in VALID_TGT:
            await ws.send_json(
                {
                    "type": "error",
                    "code": "bad_request",
                    "message": (
                        f"Invalid src={src!r} or tgt={tgt!r}; "
                        f"expected src in {VALID_SRC}, tgt in {VALID_TGT}"
                    ),
                }
            )
            await ws.close(code=1008)
            return

        translator = _get_or_init_translator(app)
        translator_label = "none" if translator is None else os.getenv("TRANSLATOR_LABEL", "mt-cpu")
        session = InterpretSession(
            client_ws=ws,
            config=SessionConfig(
                asr_ws_url=cfg.asr_ws_url,
                src=src,
                tgt=tgt,
                translator=translator,
                translator_label=translator_label,
                tail_debounce_ms=cfg.tail_debounce_ms,
                asr_vad_silence_ms=(
                    _clamp_vad_silence_ms(vad_silence_ms)
                    if vad_silence_ms is not None
                    else cfg.asr_vad_silence_ms
                ),
            ),
        )
        app.state.active_interpret_pipelines.add(session._pipeline)
        try:
            await session.run()
        finally:
            app.state.active_interpret_pipelines.discard(session._pipeline)

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    # Application loggers (autostart, device session, ASR recovery) were silent:
    # uvicorn only configures its own loggers. Without this, device selection
    # and recovery decisions are invisible in `docker logs`.
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = GatewayConfig.from_env()
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=cfg.port,
        log_level="info",
    )
