"""ShowroomDirectorApp: deterministic showroom voice + button director.

Follows ConversationApp template (MultiModeApp + TappedAudioIO + optional
AsrWakeSource) with strict showroom invariants:
  - Client-loop ONLY (refuses startup if server_loop or OVS_AGENT_SERVER_LOOP=1)
  - tools_enabled MUST be False; dedicated empty ToolRegistry (arm is NEVER an LLM tool)
  - Strict metadata.showroom YAML & env token validation at startup
  - Optional OVS_CONTROL_API_KEY protection on /api/control/* and /api/showroom/* (open by default when unset)
  - Shared ShowroomService for voice Mode, BaseApp stop-intent bridge, and
    :18000 button endpoints (POST /api/showroom/action, POST /api/showroom/stop)
  - Optional ReachyPlugin registered ONLY when reachy.enabled is True
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
from collections.abc import Iterator
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

from ovs_agent.app_base import _join_asr_segment_text
from ovs_agent.app_mode import ModeManager
from ovs_agent.apps.multi_mode.app import MultiModeApp
from ovs_agent.audio.tapped_audio_io import TappedAudioIO
from ovs_agent.llm.noop import NoopLLM
from ovs_agent.llm.openai_compat import OpenAICompatBackend, normalize_api_key, normalize_base_url
from ovs_agent.plugin import Plugin
from ovs_agent.plugins.acoustic_profile import restore_acoustic_profile
from ovs_agent.plugins.dialogue_config_api import restore_dialogue_config
from ovs_agent.plugins.console_host import ConsoleExtensionSpec
from ovs_agent.plugins.debug_dashboard import (
    load_agent_settings_overrides,
    resolve_agent_settings_state_path,
)
from ovs_agent.plugins.doa_lock import DoaLockPlugin
from ovs_agent.tools import ToolRegistry
from ovs_agent.wake_sources.asr_wake import AsrWakeSource, normalise_wake_phrases

from .arm_client import ARM_AUTH_REQUIRED_HINT, ArmClient, ArmTargetStore
from .catalog import CatalogSync
from .config import (
    ShowroomConfig,
    _is_placeholder_secret,
    _validate_http_url,
    locked_reply_language,
    parse_showroom_config,
    validate_dashboard_bind_security,
    validate_runtime_guards,
)
from .mode import ShowroomMode
from .reachy_plugin import ReachyPlugin
from .router import RouteKind, ShowroomRouter
from .service import ShowroomService

logger = logging.getLogger(__name__)


def _read_persisted_phrases_info(wake: dict) -> tuple[list[str] | None, Path]:
    """Read optional runtime wake-word override without mutating the file."""
    path = Path(str(wake.get("state_path") or "/var/lib/ovs-agent/wakeword.json"))
    try:
        if not path.is_file() or path.stat().st_size > 64 * 1024:
            return None, path
        raw = json.loads(path.read_text(encoding="utf-8"))
        phrases = raw.get("phrases") if isinstance(raw, dict) else None
        if isinstance(phrases, list):
            clean = [str(value).strip() for value in phrases if str(value).strip()]
            if clean:
                return clean, path
    except Exception:
        logger.warning("ignoring invalid persisted wake-word state: %s", path, exc_info=True)
    return None, path


def _load_persisted_phrases(wake: dict, fallback: list[str]) -> list[str]:
    """Load optional runtime wake-word override without mutating shipped YAML."""
    persisted, _ = _read_persisted_phrases_info(wake)
    return persisted if persisted is not None else fallback


class ShowroomStopBridgePlugin(Plugin):
    """Bridges BaseApp's `on_user_utterance` (stop-only fast path), `on_user_stop_intent`,
    and wake/sleep lifecycle.

    IMPORTANT (contract v1.5 §8):
    - Physical actions are NEVER triggered from plugin `on_user_utterance` hooks.
    - Stop is the sole safe exception: because `BaseApp._dispatch_one` awaits
      `slv.abort()` BEFORE broadcasting `on_user_stop_intent`, a hung SLV/TTS
      connection would block native stop words ("停"/"停下"). Dispatching the
      idempotent arm stop as a deduplicated background task on `on_user_utterance`
      ensures the arm receives stop immediately without waiting for `slv.abort()`.
    """

    name = "showroom_stop_bridge"

    def __init__(
        self,
        app: Any,
        service: ShowroomService,
        *,
        router: ShowroomRouter | None = None,
        mode: ShowroomMode | None = None,
        snapshot_provider: Any = None,
    ) -> None:
        super().__init__(app)
        self._service = service
        self._router = router
        self._snapshot_provider = snapshot_provider
        self._mode = mode
        self._tasks: set[asyncio.Task[Any]] = set()

    def _current_router(self) -> ShowroomRouter | None:
        provider = self._snapshot_provider
        if provider is not None:
            current = getattr(provider, "current", None)
            if callable(current):
                return current().router
        return self._router

    async def on_user_utterance(self, data: str) -> None:
        if not isinstance(data, str) or not data.strip():
            return
        self._service.record_asr(data, language=None)
        # STOP-ONLY fast path: never trigger arm actions here, never await, never raise!
        # Also inspect accumulated pending segments (e.g. "你不要" + "跳舞") so split
        # negations trigger stop immediately before client VAD EOS arrives (M1 #3).
        try:
            router = self._current_router()
            if router is None:
                return
            candidate: str | None = None
            if router.route(data).kind == RouteKind.STOP:
                candidate = data
            else:
                pending = getattr(self.app, "_pending_asr_utterance_text", "")
                if isinstance(pending, str) and pending.strip() and router.route(pending).kind == RouteKind.STOP:
                    candidate = pending
            if candidate is not None:
                logger.info("showroom_stop_bridge fast-path stop on utterance: %r", candidate)
                task = self._service.dispatch_early_stop(candidate, source="utterance_stop")
                self._tasks.add(task)
                task.add_done_callback(self._tasks.discard)
        except Exception:
            logger.warning("showroom_stop_bridge on_user_utterance failed", exc_info=True)

    async def stop(self) -> None:
        pending = list(self._tasks)
        for task in pending:
            if not task.done():
                task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        self._tasks.clear()
        await super().stop()

    async def on_user_stop_intent(self, data: str) -> None:
        logger.info("showroom_stop_bridge caught BaseApp stop intent: %r", data)
        self._service.record_route("STOP", None, data)
        # BaseApp already cancelled _llm_turn_task and aborted TTS before broadcasting
        # on_user_stop_intent. Re-uses succeeded same-utterance early stop, retries if
        # early stop failed, and suppresses stale echoes from before a newer trigger.
        await self._service.finalize_utterance_stop(
            data,
            source="base_stop_intent",
            cancel_dialogue=False,
        )

    async def on_assistant_sentence_start(self, data: str) -> None:
        if isinstance(data, str) and data.strip():
            self._service.record_spoken_text(data)

    async def on_assistant_done(self, data: Any = None) -> None:  # noqa: ARG002
        self._service.mark_stop_failed_alert_done()

    async def on_wake(self, data: dict) -> None:  # noqa: ARG002
        if self._mode is not None:
            self._mode.reset_wake_hint()

    async def on_sleep(self, data: Any) -> None:  # noqa: ARG002
        if self._mode is not None:
            self._mode.reset_wake_hint()


class ShowroomDirectorApp(MultiModeApp):
    """Universal showroom voice & button director."""

    AUDIO_IO_CLASS = TappedAudioIO
    defer_dashboard_restore = True
    dashboard_default_view: str = "console"
    has_modes: bool = False
    dashboard_settings_skip_keys: tuple[str, ...] = ("exit_words",)
    dashboard_control_auth_prefixes: tuple[str, ...] = ("/api/showroom/",)

    def __init__(self, config: Any) -> None:
        # 1. Fail fast BEFORE initializing pipeline / plugins.
        validate_runtime_guards(config)
        # Apply persisted agent settings overrides (used when config dir is read-only).
        # Skip exit_words because showroom P0 #2 always pins exit_words = [].
        applied_overrides = load_agent_settings_overrides(
            config,
            skip_keys=("exit_words",),
        )
        if applied_overrides:
            logger.info(
                "loaded agent settings overrides from %s: %s",
                resolve_agent_settings_state_path(),
                ", ".join(applied_overrides),
            )
        meta = dict(getattr(config, "metadata", None) or {})

        # 2. Wake-word phrase setup before showroom self-trigger validation
        #    so wake_phrases are active in the router check.
        wake = dict(meta.get("wakeword", {}) or {})
        raw_backend = str(wake.get("backend", "asr") or "").strip().lower()
        wake_disabled = raw_backend in ("", "disabled", "none")
        asr_wake_enabled = (
            getattr(config, "pipeline_mode", "always_on") == "wake_word"
            and bool(wake)
            and not wake_disabled
        )
        if asr_wake_enabled and raw_backend != "asr":
            logger.warning(
                "legacy wakeword backend %r is deprecated for showroom_director; "
                "falling back to 'asr' (AsrWakeSource)",
                raw_backend,
            )
        base_phrases = wake.get("phrases") or []
        if isinstance(base_phrases, str):
            base_phrases = [base_phrases]
        base_phrases = [str(p).strip() for p in base_phrases if str(p).strip()]
        phrases = base_phrases
        if asr_wake_enabled:
            persisted, state_path = _read_persisted_phrases_info(wake)
            resolved_phrases: tuple[str, ...] | None = None
            if persisted is not None:
                try:
                    resolved_phrases = normalise_wake_phrases(persisted)
                except ValueError as exc:
                    logger.warning(
                        "persisted wake-word state %s failed validation (%s); "
                        "falling back to configured phrases %r without modifying file",
                        state_path,
                        exc,
                        base_phrases,
                    )
            if resolved_phrases is None:
                resolved_phrases = normalise_wake_phrases(base_phrases)
            phrases = list(resolved_phrases)
            existing = [
                str(p).strip()
                for p in (getattr(config, "wake_phrases", []) or [])
                if str(p).strip()
            ]
            config.wake_phrases = list(dict.fromkeys([*phrases, *existing]))

        self.showroom_config: ShowroomConfig = parse_showroom_config(
            meta.get("showroom"),
            wake_phrases=list(getattr(config, "wake_phrases", []) or []),
        )

        # P0 #1: Do NOT send slv.abort(keep_asr=True) on VAD/partial onset — the
        # J4012 speech image predates keep_asr and drops in-flight ASR on abort.
        # Stop words during playback are handled immediately in _on_raw_asr_partial
        # and _is_stop_intent without cancelling ASR before recognition.
        config.barge_in_enabled = False

        # P0 #2: Never allow default exit_words ("结束"/"退出"/"退下"/"再见") to
        # put the showroom assistant to sleep (which would disable voice stops).
        config.exit_words = []

        # Pin default_mode to showroom so ModeManager starts directly on ShowroomMode.
        config.default_mode = "showroom"

        # Coerce sleep_timeout_s if expanded from a YAML env placeholder (e.g. "${SLEEP_TIMEOUT_S:-90}").
        raw_sleep_timeout = getattr(config, "sleep_timeout_s", None)
        if raw_sleep_timeout is not None and not isinstance(raw_sleep_timeout, float):
            try:
                parsed_sleep = float(raw_sleep_timeout)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"sleep_timeout_s must be a positive number; got {raw_sleep_timeout!r}"
                ) from exc
            if not math.isfinite(parsed_sleep) or parsed_sleep <= 0:
                raise ValueError(
                    f"sleep_timeout_s must be a positive finite number; got {raw_sleep_timeout!r}"
                )
            config.sleep_timeout_s = parsed_sleep

        # Contract v1.3: in action-only mode (dialogue_enabled=False, default) or
        # when no external LLM is configured, force NoopLLM and disable LLM
        # availability probing BEFORE super().__init__ so zero LLM clients, zero
        # warmup requests, and zero probe requests are ever created or sent.
        raw_llm_backend = str(getattr(config, "llm_backend", "") or "").strip().lower()
        raw_llm_url = str(getattr(config, "llm_base_url", "") or "").strip()
        config.llm_api_key = normalize_api_key(config.llm_api_key)
        if raw_llm_url.startswith("${"):
            raw_llm_url = ""
        try:
            config.llm_base_url = normalize_base_url(raw_llm_url) if raw_llm_url else ""
        except ValueError:
            config.llm_base_url = raw_llm_url = ""
            logger.warning("invalid dialogue endpoint, starting without an LLM")
        if raw_llm_backend.startswith("${") or not raw_llm_backend:
            raw_llm_backend = "noop"
        if not self.showroom_config.dialogue_enabled or raw_llm_backend == "noop" or not raw_llm_url:
            config.llm_backend = "noop"
            config.llm_availability_enabled = False

        self._llm_users: dict[Any, set[asyncio.Event]] = {}
        self._llm_closers: set[asyncio.Task[None]] = set()
        # MultiModeApp registers the dashboard before the mode and pickup
        # plugins exist. Restore once all the runtime consumers are registered.
        super().__init__(config)

        # 3. Guarantee an isolated, empty ToolRegistry (arm is NEVER an LLM tool).
        self.tool_registry = ToolRegistry()

        # 4. Build arm target store (persisted state overrides YAML/env fallback),
        #    arm client, optional Reachy plugin, unified service, router, and mode.
        self.arm_target_store = ArmTargetStore(self.showroom_config.arm.state_path)
        self.arm_client = ArmClient(self.showroom_config.arm)
        persisted_arm = self.arm_target_store.load()
        if persisted_arm is not None:
            if persisted_arm.unpaired:
                self.arm_client.unpair()
                logger.info(
                    "arm target loaded from %s: unpaired", self.arm_target_store.path
                )
            else:
                self.arm_client.reconfigure(persisted_arm.base_url, persisted_arm.token)
                logger.info(
                    "arm target loaded from %s: base_url=%s has_token=%s",
                    self.arm_target_store.path,
                    persisted_arm.base_url,
                    bool(persisted_arm.token),
                )
        elif not self.arm_client.is_paired:
            logger.info("showroom_director starting in unpaired arm mode (configure via :18000)")
        self.reachy_plugin: ReachyPlugin | None = None
        if self.showroom_config.reachy.enabled:
            self.reachy_plugin = ReachyPlugin(
                self,
                self.showroom_config.reachy,
                arm_azimuth_deg=self.showroom_config.arm.azimuth_deg,
            )
            self.register(self.reachy_plugin)

        wake_phrases = list(getattr(config, "wake_phrases", []) or [])
        self.catalog_sync = CatalogSync(
            self.showroom_config,
            self.arm_client,
            wake_phrases=wake_phrases,
        )
        self.showroom_service = ShowroomService(
            self.showroom_config,
            self.arm_client,
            app=self,
            reachy=self.reachy_plugin,
            snapshot_provider=self.catalog_sync,
        )
        self.showroom_mode = ShowroomMode(
            self.catalog_sync.current().router,
            self.showroom_service,
            self.showroom_config,
            on_silent_turn=self._restore_idle_after_silent_turn,
            snapshot_provider=self.catalog_sync,
        )
        self.register(
            ShowroomStopBridgePlugin(
                self,
                self.showroom_service,
                router=self.catalog_sync.current().router,
                mode=self.showroom_mode,
                snapshot_provider=self.catalog_sync,
            )
        )

        self.modes = ModeManager(self._make_mode_ctx)
        self.modes.register(self.showroom_mode)

        if asr_wake_enabled:
            self.register(
                AsrWakeSource(
                    self,
                    phrases=phrases,
                    model_name=str(wake.get("model_name") or "Qwen3-ASR-0.6B"),
                    min_rms=float(wake.get("min_rms", 0.035)),
                    silence_ms=int(float(wake.get("silence_ms", 450))),
                    max_speech_ms=int(float(wake.get("max_speech_ms", 3000))),
                    awaiting_final_timeout_s=float(wake.get("awaiting_final_timeout_s", 12.0)),
                    cooldown_s=float(wake.get("cooldown_s", 2.0)),
                )
            )

        doa_cfg = meta.get("doa_lock") if isinstance(meta.get("doa_lock"), dict) else {}
        self.register(
            DoaLockPlugin(
                self,
                enabled=doa_cfg.get("enabled", True),
                tolerance_deg=doa_cfg.get("tolerance_deg", 25.0),
                strict_until_sleep=config.pipeline_mode == "wake_word",
                lock_duration_s=doa_cfg.get("lock_duration_s", 22.0),
                agc_max_gain=doa_cfg.get("agc_max_gain", 12.0),
            )
        )

        self._doa_lock().cover_sleep_timeout(config.sleep_timeout_s)
        restore_acoustic_profile(self)
        restore_dialogue_config(self)

        # Start catalog polling only after every construction step succeeded
        # (avoids leaking a task when construction fails partway).
        # When constructed inside a running event loop (embedding/tests), start
        # polling right away; the CLI constructs the app before asyncio.run(),
        # so run() still starts it later.
        if self.showroom_config.arm.catalog_sync:
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                pass
            else:
                self.catalog_sync.start()

    def asr_command_phrases(self) -> Iterator[str]:
        """Bias the current validated catalog and stop phrases on each connection."""
        yield from self.showroom_config.stop_phrases
        for action in self.catalog_sync.current().actions.values():
            yield from action.phrases

    @property
    def showroom_router(self) -> Any:
        sync = self.__dict__.get("catalog_sync")
        if sync is not None:
            return sync.current().router
        return self.__dict__.get("_initial_showroom_router")

    def _is_stop_intent(self, text: str) -> bool:
        """Delegate stop-intent detection to ShowroomRouter so punctuated variants
        ("停…", "停、", "停~", "结束", "别跳了") bypass BaseApp's low-signal filter (P0 #1/#2).
        """
        router = self.showroom_router
        if router is not None:
            return router.route(text).kind == RouteKind.STOP
        return super()._is_stop_intent(text)

    def _should_use_inflight_prefix_candidate(self, full_text: str, candidate: str) -> bool:
        """Preserve STOP and BLOCKED negations split across the echo-tail window
        without ever promoting an echo-window fragment into an ACTION.
        """
        router = self.showroom_router
        if router is not None:
            return router.route(candidate).kind in (RouteKind.STOP, RouteKind.BLOCKED)
        return super()._should_use_inflight_prefix_candidate(full_text, candidate)

    async def _on_raw_asr_partial(
        self, text: str, detected_language: str | None = None
    ) -> bool:
        """P0 #1: Catch explicit stop cues on ANY partial (including 1-char "停" and
        first 500 ms of playback) before BaseApp's barge-in length/delay gate, stop the
        arm immediately, and interrupt local playback without relying on server keep_asr.
        """
        router = self.showroom_router
        service = getattr(self, "showroom_service", None)
        if router is None or service is None:
            return False
        stop_text: str | None = None
        if router.route(text).kind == RouteKind.STOP:
            stop_text = text
        else:
            prefix_parts: list[str] = []
            if self._is_echo_tail_active():
                tp = getattr(self, "_echo_tail_prefix", "")
                if isinstance(tp, str) and tp:
                    prefix_parts.append(tp)
            inflight_stop = getattr(self, "_in_flight_stop_prefix", "")
            if isinstance(inflight_stop, str) and inflight_stop:
                prefix_parts.append(inflight_stop)
            pending = getattr(self, "_pending_asr_utterance_text", "")
            if isinstance(pending, str) and pending:
                prefix_parts.append(pending)
            if prefix_parts:
                combined = ""
                for part in (*prefix_parts, text or ""):
                    combined = _join_asr_segment_text(combined, part)
                if router.route(combined).kind == RouteKind.STOP:
                    stop_text = combined
        if stop_text is None:
            return False
        logger.info("showroom_director partial stop fast-path: %r (raw=%r)", stop_text, text)
        task = service.dispatch_early_stop(stop_text, source="partial_stop")
        bridge = next(
            (p for p in self.plugins if isinstance(p, ShowroomStopBridgePlugin)),
            None,
        )
        if bridge is not None:
            bridge._tasks.add(task)
            task.add_done_callback(bridge._tasks.discard)
        if (
            not service.is_stop_failed_alert_playing()
            and (
                getattr(self.audio, "is_playing", False)
                or (self._llm_turn_task is not None and not self._llm_turn_task.done())
            )
        ):
            service.cancel_dialogue_best_effort()
        return True

    def _should_accumulate_speaking_asr_segment(self) -> bool:
        """M1 #3: Accumulate mid-utterance segments during SPEAKING until client VAD EOS."""
        return True

    def _should_cancel_stale_drain_on_final(self) -> bool:
        """M3 #8: Cancel stale _playback_drain_task when a new valid final opens a new turn."""
        return True

    def _is_protected_alert_playing(self) -> bool:
        """M2 #6 / M3 #8: Protect active stop-failed emergency alert from cutoff."""
        service = getattr(self, "showroom_service", None)
        if service is None:
            return False
        return service.is_stop_failed_alert_playing()

    async def sleep(self, *, already_aborted: bool = False) -> None:
        await super().sleep(already_aborted=already_aborted)
        self.session.reset()

    def _turn_based_audio(self) -> bool:
        return True

    def _speaking_echo_tail_window_s(self) -> float:
        """Bounded tail window (1.0 s) after a head-500ms echo segment ends so
        late-arriving ASRFinals from that echo segment are joined with its
        prefix (stopping on split negations, never falsely triggering actions).
        """
        return 1.0

    async def _should_defer_auto_sleep(self) -> bool:
        """P0 #2: Do not auto-sleep while an arm run is still active (bounded cap)."""
        service = getattr(self, "showroom_service", None)
        if service is None:
            return False
        return await service.is_arm_run_active()

    async def on_user_utterance(
        self, text: str, detected_language: str | None = None
    ) -> None:
        service = getattr(self, "showroom_service", None)
        if service is not None:
            service.record_asr(text, language=detected_language)
        await super().on_user_utterance(text, detected_language)

    def register_dashboard_routes(self, web_app: Any, dashboard: Any) -> None:
        """Mount showroom button, pairing, observability, and health endpoints onto :18000."""
        # Re-verify bind security right before binding the socket.
        validate_dashboard_bind_security()
        web_app.router.add_get("/health", self._api_showroom_health)
        web_app.router.add_get("/healthz", self._api_showroom_health)
        # Showroom control, observability, and runtime arm pairing endpoints
        web_app.router.add_post("/api/showroom/action", self._api_showroom_action)
        web_app.router.add_post("/api/showroom/stop", self._api_showroom_stop)
        web_app.router.add_post("/api/showroom/wake", self._api_showroom_wake)
        web_app.router.add_get("/api/showroom/actions", self._api_showroom_actions)
        web_app.router.add_get("/api/showroom/status", self._api_showroom_status)
        web_app.router.add_post("/api/showroom/arm/test", self._api_showroom_arm_test)
        web_app.router.add_put("/api/showroom/arm", self._api_showroom_arm_put)
        web_app.router.add_delete("/api/showroom/arm", self._api_showroom_arm_delete)

        # Register the generic Action Bridge console UI extension on the 3-slot host.
        console = getattr(dashboard, "console", None)
        register_ext = getattr(console, "register_extension", None)
        if callable(register_ext):
            existing = getattr(console, "_extensions", {})
            if not isinstance(existing, dict) or "action_bridge" not in existing:
                ext_dir = (
                    Path(__file__).resolve().parents[2]
                    / "plugins"
                    / "static"
                    / "extensions"
                    / "action_bridge"
                )
                register_ext(
                    ConsoleExtensionSpec(
                        id="action_bridge",
                        title="Action Bridge",
                        entry_js="index.js",
                        style_css="style.css",
                        slots=("header_badge", "side_panel", "settings_tab"),
                        static_dir=ext_dir,
                        client_config={
                            "api_base": "/api/showroom",
                            "wake_endpoint": "/api/showroom/wake",
                        },
                    )
                )

    async def _api_showroom_health(self, request: Any) -> Any:  # noqa: ARG002
        from aiohttp import web

        return web.json_response({"ok": True, "app": "showroom_director"})

    # ── /api/showroom/* ─────────────────────────────────────────────

    def apply_dialogue_runtime_config(
        self,
        *,
        enabled: bool,
        base_url: str = "",
        model: str = "",
        api_key: str = "",
        system_prompt: str = "",
    ) -> dict[str, Any]:
        """Hot-switch between action-only (NoopLLM) and OpenAI-compatible chat without restart."""
        clean_url = normalize_base_url(base_url) if base_url.strip() else ""
        clean_model = model.strip()
        clean_key = normalize_api_key(api_key)
        if enabled and not clean_url:
            raise ValueError("base_url is required when dialogue is enabled")

        # No await between construction and publication. A failed constructor
        # leaves both the active client and the configuration intact.
        old_llm = self.llm
        new_llm = OpenAICompatBackend(
            base_url=clean_url, api_key=clean_key, model=clean_model or "default",
        ) if enabled else NoopLLM()
        next_sr_cfg = replace(self.showroom_config, dialogue_enabled=enabled)
        self.config.llm_backend = "openai" if enabled else "noop"
        self.config.llm_base_url = clean_url
        self.config.llm_model = clean_model
        self.config.llm_api_key = clean_key
        self.config.system_prompt = system_prompt
        self.config.llm_availability_enabled = False
        self.showroom_config = next_sr_cfg
        self.showroom_mode.config = next_sr_cfg
        self.showroom_service.config = next_sr_cfg
        self.llm = new_llm
        self._retire_llm(old_llm)
        return {
            "enabled": bool(next_sr_cfg.dialogue_enabled),
            "backend": self.config.llm_backend,
            "base_url": self.config.llm_base_url,
            "model": self.config.llm_model,
            "has_api_key": bool(self.config.llm_api_key),
        }

    @asynccontextmanager
    async def dialogue_client(self, client: Any):
        """A turn holds its original backend through stream cleanup, including cancellation."""
        released = asyncio.Event()
        users = self._llm_users.setdefault(client, set())
        users.add(released)
        try:
            yield
        finally:
            released.set()
            users.remove(released)
            if not users:
                self._llm_users.pop(client, None)

    async def _maybe_run_llm_warmup(self) -> None:
        async with self.dialogue_client(self.llm):
            await super()._maybe_run_llm_warmup()

    def _retire_llm(self, llm: Any) -> None:
        async def retire() -> None:
            try:
                for released in tuple(self._llm_users.get(llm, ())):
                    await released.wait()
                close = getattr(llm, "aclose", None)
                if callable(close):
                    await close()
                elif callable(getattr(llm, "close", None)):
                    llm.close()
            except Exception as exc:
                logger.warning("retired LLM close failed (%s)", type(exc).__name__)

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # Dashboard setup may restore a snapshot before the loop starts.
            asyncio.run(retire())
        else:
            task = loop.create_task(retire())
            self._llm_closers.add(task)
            task.add_done_callback(self._llm_closers.discard)

    def _build_showroom_status_payload(self) -> dict[str, Any]:
        state_obj = getattr(self, "_state", None)
        conv_state = getattr(state_obj, "value", str(state_obj)) if state_obj is not None else "idle"
        catalog_status = self.catalog_sync.status()
        auth_required = bool(
            catalog_status.get("auth_required") or self.showroom_service.arm_auth_required
        )
        return {
            "ok": True,
            "conv_state": conv_state,
            "doa": self._doa_lock().status(),
            "barge_in_enabled": self._barge_in_enabled(),
            "history_messages": len(self.session.history),
            "action_only_hint": self.showroom_config.reply_text(
                "action_only_hint", utterance="", locked_language=locked_reply_language(self.config)
            ),
            "dialogue_enabled": bool(self.showroom_config.dialogue_enabled),
            "paired": self.arm_client.is_paired,
            "base_url": self.arm_client.base_url,
            "has_token": self.arm_client.has_token,
            "auth_required": auth_required,
            "auth_hint": ARM_AUTH_REQUIRED_HINT if auth_required else None,
            "catalog": catalog_status,
            "last_asr": self.showroom_service.last_asr,
            "last_route": self.showroom_service.last_route,
            "last_route_kind": self.showroom_service.last_route_kind,
            "last_arm_result": self.showroom_service.last_arm_result,
            "last_stop_result": self.showroom_service.last_stop_result,
        }

    async def _api_showroom_status(self, request: Any) -> Any:  # noqa: ARG002
        from aiohttp import web

        execution = await self.showroom_service.execution_snapshot()
        return web.json_response({**self._build_showroom_status_payload(), "execution": execution})

    async def _api_showroom_arm_test(self, request: Any) -> Any:
        from aiohttp import web

        try:
            body = await request.json()
        except Exception:
            return web.json_response(
                {"ok": False, "code": "INVALID_JSON", "message": "invalid JSON body"},
                status=400,
            )
        if not isinstance(body, dict):
            return web.json_response(
                {"ok": False, "code": "INVALID_BODY", "message": "request body must be an object"},
                status=422,
            )
        extra = set(body.keys()) - {"base_url", "token"}
        if extra:
            return web.json_response(
                {
                    "ok": False,
                    "code": "UNKNOWN_FIELDS",
                    "message": f"unexpected field(s): {', '.join(sorted(extra))}",
                },
                status=422,
            )
        try:
            base_url = _validate_http_url(body.get("base_url"), "base_url")
        except ValueError as exc:
            return web.json_response(
                {"ok": False, "code": "INVALID_URL", "message": str(exc)},
                status=422,
            )

        raw_token = body.get("token")
        if raw_token is None:
            # If caller omitted token and is testing the currently paired URL, reuse stored token.
            eff_token = (
                self.arm_client.current_token()
                if base_url == self.arm_client.base_url
                else None
            )
        elif not isinstance(raw_token, str):
            return web.json_response(
                {"ok": False, "code": "INVALID_TOKEN", "message": "token must be a string"},
                status=422,
            )
        else:
            stripped = raw_token.strip()
            if stripped and _is_placeholder_secret(stripped):
                return web.json_response(
                    {
                        "ok": False,
                        "code": "PLACEHOLDER_TOKEN",
                        "message": "token must not use a placeholder value ('replace-with-*' or 'REPLACE_ME_*')",
                    },
                    status=422,
                )
            eff_token = stripped or None

        result = await self.arm_client.probe_catalog(base_url, eff_token)
        return web.json_response(result, status=200)

    async def _api_showroom_arm_put(self, request: Any) -> Any:
        from aiohttp import web

        try:
            body = await request.json()
        except Exception:
            return web.json_response(
                {"ok": False, "code": "INVALID_JSON", "message": "invalid JSON body"},
                status=400,
            )
        if not isinstance(body, dict):
            return web.json_response(
                {"ok": False, "code": "INVALID_BODY", "message": "request body must be an object"},
                status=422,
            )
        extra = set(body.keys()) - {"base_url", "token"}
        if extra:
            return web.json_response(
                {
                    "ok": False,
                    "code": "UNKNOWN_FIELDS",
                    "message": f"unexpected field(s): {', '.join(sorted(extra))}",
                },
                status=422,
            )
        try:
            base_url = _validate_http_url(body.get("base_url"), "base_url")
        except ValueError as exc:
            return web.json_response(
                {"ok": False, "code": "INVALID_URL", "message": str(exc)},
                status=422,
            )

        token_present = "token" in body and body.get("token") is not None
        if not token_present:
            # Preserve existing stored token ONLY when keeping the same base_url.
            eff_token = (
                self.arm_client.current_token()
                if base_url == self.arm_client.base_url
                else None
            )
        else:
            raw_token = body.get("token")
            if not isinstance(raw_token, str):
                return web.json_response(
                    {"ok": False, "code": "INVALID_TOKEN", "message": "token must be a string"},
                    status=422,
                )
            stripped = raw_token.strip()
            if stripped and _is_placeholder_secret(stripped):
                return web.json_response(
                    {
                        "ok": False,
                        "code": "PLACEHOLDER_TOKEN",
                        "message": "token must not use a placeholder value ('replace-with-*' or 'REPLACE_ME_*')",
                    },
                    status=422,
                )
            eff_token = stripped or None

        self.arm_target_store.save_paired(base_url, eff_token)
        self.arm_client.reconfigure(base_url, eff_token)
        self.showroom_service.clear_arm_auth_required()
        self.showroom_service._clear_active_run()
        await self.catalog_sync.on_arm_reconfigured(paired=True)
        return web.json_response(self._build_showroom_status_payload(), status=200)

    async def _api_showroom_arm_delete(self, request: Any) -> Any:  # noqa: ARG002
        from aiohttp import web

        self.arm_target_store.save_unpaired()
        self.arm_client.unpair()
        self.showroom_service.clear_arm_auth_required()
        self.showroom_service._clear_active_run()
        await self.catalog_sync.on_arm_reconfigured(paired=False)
        return web.json_response(self._build_showroom_status_payload(), status=200)

    async def _api_showroom_actions(self, request: Any) -> Any:  # noqa: ARG002
        from aiohttp import web

        return web.json_response(self.catalog_sync.status())

    async def _api_showroom_action(self, request: Any) -> Any:
        from aiohttp import web

        try:
            body = await request.json()
        except Exception:
            return web.json_response(
                {"ok": False, "code": "INVALID_JSON", "message": "invalid JSON body"},
                status=400,
            )
        if not isinstance(body, dict):
            return web.json_response(
                {"ok": False, "code": "INVALID_BODY", "message": "request body must be an object"},
                status=422,
            )
        extra = set(body.keys()) - {"action"}
        if extra:
            return web.json_response(
                {
                    "ok": False,
                    "code": "UNKNOWN_FIELDS",
                    "message": f"unexpected field(s): {', '.join(sorted(extra))}",
                },
                status=422,
            )
        action = body.get("action")
        if not isinstance(action, str) or not action.strip():
            return web.json_response(
                {"ok": False, "code": "MISSING_ACTION", "message": "missing action"},
                status=422,
            )
        action = action.strip()
        snapshot = self.catalog_sync.current()
        if self.arm_client.is_paired and action not in snapshot.actions:
            return web.json_response(
                {
                    "ok": False,
                    "code": "UNKNOWN_ACTION",
                    "message": f"unknown action: {action}",
                },
                status=404,
            )

        # L2: If assistant is SLEEPING, wake first so the start line is audible
        # (playback discard latch cleared) and visitors can immediately shout
        # "停" during the arm motion without saying the wake word first.
        # (Button STOP below intentionally NEVER wakes — B14.)
        from ovs_agent.state import ConvState

        if getattr(self, "_state", None) == ConvState.SLEEPING:
            wake_fn = getattr(self, "wake", None)
            if callable(wake_fn):
                try:
                    await wake_fn(source="button")
                except TypeError:
                    await wake_fn()
                except Exception:
                    logger.warning("button action wake() failed; proceeding with trigger", exc_info=True)
            arm_fn = getattr(getattr(self, "audio", None), "arm_for_next_turn", None)
            if callable(arm_fn):
                try:
                    arm_fn()
                except Exception:
                    pass

        self.showroom_service.record_route("ACTION", action, "")
        res = await self.showroom_service.trigger(
            action, source="button", speak=True, snapshot=snapshot
        )
        http_status = 202 if res.started else (res.http_status or 503)
        if http_status in (401, 403):
            # Do not leak upstream auth internals to button callers either; return 502.
            http_status = 502
        return web.json_response(
            {
                "ok": res.started,
                "started": res.started,
                "action": res.action,
                "request_id": res.request_id,
                "run_id": res.run_id,
                "status": res.status,
                "code": res.code,
                "spoken_text": res.spoken_text,
            },
            status=http_status,
        )

    async def _api_showroom_stop(self, request: Any) -> Any:  # noqa: ARG002
        """Button stop endpoint: works in ANY ConvState (including SLEEPING, LLM turn, SPEAKING)."""
        from aiohttp import web

        self.showroom_service.record_route("STOP", None, "")
        res = await self.showroom_service.stop(source="button", cancel_dialogue=True)
        return web.json_response(
            {
                "ok": res.ok,
                "source": res.source,
                "http_status": res.http_status,
                "spoken_text": res.spoken_text,
                "error_kind": res.error_kind,
            },
            status=200 if res.ok else 503,
        )

    async def _api_showroom_wake(self, request: Any) -> Any:  # noqa: ARG002
        """Manual wake endpoint for field debugging (auth-protected via /api/showroom/*)."""
        from aiohttp import web

        wake_fn = getattr(self, "wake", None)
        if not callable(wake_fn):
            return web.json_response(
                {"ok": False, "code": "WAKE_UNAVAILABLE", "message": "wake() is unavailable"},
                status=503,
            )
        try:
            try:
                await wake_fn(source="button")
            except TypeError:
                await wake_fn()
            arm_fn = getattr(getattr(self, "audio", None), "arm_for_next_turn", None)
            if callable(arm_fn):
                try:
                    arm_fn()
                except Exception:
                    pass
        except Exception as exc:
            logger.warning("showroom manual wake failed", exc_info=True)
            return web.json_response(
                {"ok": False, "code": "WAKE_FAILED", "message": str(exc)},
                status=500,
            )
        state_obj = getattr(self, "_state", None)
        conv_state = getattr(state_obj, "value", str(state_obj)) if state_obj is not None else "idle"
        return web.json_response(
            {"ok": True, "source": "button", "conv_state": conv_state},
            status=200,
        )

    async def run(self) -> None:
        validate_runtime_guards(self.config)
        self.catalog_sync.start()
        try:
            await super().run()
        finally:
            await self.catalog_sync.stop()

    async def shutdown(self) -> None:
        try:
            await self.catalog_sync.stop()
        finally:
            try:
                await super().shutdown()
            finally:
                if self._llm_closers:
                    await asyncio.gather(*self._llm_closers)
                await self.showroom_service.close()


App = ShowroomDirectorApp

__all__ = [
    "App",
    "ShowroomDirectorApp",
    "ShowroomStopBridgePlugin",
]
