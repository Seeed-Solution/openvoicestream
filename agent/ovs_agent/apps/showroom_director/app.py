"""ShowroomDirectorApp: deterministic showroom voice + button director.

Follows ConversationApp template (MultiModeApp + TappedAudioIO + optional
RuntimeKwsSource) with strict showroom invariants:
  - Client-loop ONLY (refuses startup if server_loop or OVS_AGENT_SERVER_LOOP=1)
  - tools_enabled MUST be False; dedicated empty ToolRegistry (arm is NEVER an LLM tool)
  - Strict metadata.showroom YAML & env token validation at startup
  - Non-loopback dashboard bind without OVS_CONTROL_API_KEY refused at startup
  - Shared ShowroomService for voice Mode, BaseApp stop-intent bridge, and
    :18000 button endpoints (POST /api/showroom/action, POST /api/showroom/stop)
  - Optional ReachyPlugin registered ONLY when reachy.enabled is True
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import math
import shutil
from pathlib import Path
from typing import Any

from ovs_agent.app_base import _join_asr_segment_text
from ovs_agent.app_mode import ModeManager
from ovs_agent.apps.multi_mode.app import MultiModeApp
from ovs_agent.audio.tapped_audio_io import TappedAudioIO
from ovs_agent.kws import PhraseCompiler
from ovs_agent.plugin import Plugin
from ovs_agent.plugins.debug_dashboard import (
    load_agent_settings_overrides,
    resolve_agent_settings_state_path,
)
from ovs_agent.tools import ToolRegistry
from ovs_agent.wake_sources.runtime_kws import RuntimeKwsSource

from .arm_client import ARM_AUTH_REQUIRED_HINT, ArmClient, ArmTargetStore
from .auth import ShowroomAuthManager, validate_password_strength
from .catalog import CatalogSync
from .config import (
    ShowroomConfig,
    _is_placeholder_secret,
    _validate_http_url,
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


def _validate_showroom_kws_assets(
    model_config: dict[str, Any],
    compiler_config: dict[str, Any],
) -> None:
    """Fail fast with a distinct RuntimeError when KWS model files or deps are missing."""
    if importlib.util.find_spec("sherpa_onnx") is None:
        raise RuntimeError(
            "runtime KWS dependency missing: python package 'sherpa_onnx' is not installed"
        )
    cli = str(compiler_config.get("cli") or "sherpa-onnx-cli")
    cli_has_sep = "/" in cli or "\\" in cli
    if cli_has_sep:
        if not Path(cli).is_file():
            raise RuntimeError(f"runtime KWS dependency missing: CLI {cli!r} not found")
    elif shutil.which(cli) is None:
        raise RuntimeError(f"runtime KWS dependency missing: CLI {cli!r} not found on PATH")

    tokens_type = str(compiler_config.get("tokens_type") or "phone+ppinyin").strip().lower()
    uses_bpe = "bpe" in tokens_type
    asset_checks: list[tuple[str, str]] = [
        ("tokens", str(compiler_config.get("tokens") or model_config.get("tokens") or "")),
    ]
    if uses_bpe:
        asset_checks.append(("bpe_model", str(compiler_config.get("bpe_model") or "")))
    if (not uses_bpe) or ("phone" in tokens_type) or ("lexicon" in tokens_type):
        asset_checks.append(("lexicon", str(compiler_config.get("lexicon") or "")))
    asset_checks.extend(
        (
            ("encoder", str(model_config.get("encoder") or "")),
            ("decoder", str(model_config.get("decoder") or "")),
            ("joiner", str(model_config.get("joiner") or "")),
        )
    )
    missing: list[str] = []
    for name, raw_path in asset_checks:
        if not raw_path or not Path(raw_path).is_file():
            missing.append(f"{name}={raw_path!r}")
    if missing:
        raise RuntimeError(
            "runtime KWS model asset missing: " + ", ".join(missing)
        )


def _resolve_showroom_kws_phrases(
    wake: dict[str, Any],
    base_phrases: list[str],
    *,
    model_config: dict[str, Any],
    compiler_config: dict[str, Any],
    required: bool,
    compiler: Any | None = None,
) -> tuple[list[str], Any | None, Any]:
    """Validate KWS assets and compile effective wake phrases for showroom_director.

    - Missing model files / CLI / sherpa_onnx raise RuntimeError (when required).
    - Invalid persisted phrases in state_path log a WARNING, leave the file
      untouched, and fall back to base_phrases (.env/YAML).
    - Invalid base_phrases raise ValueError naming the offending phrase (when required).
    """
    kws_compiler = compiler or PhraseCompiler(
        tokens=str(compiler_config.get("tokens") or model_config.get("tokens") or ""),
        lexicon=str(compiler_config.get("lexicon") or ""),
        bpe_model=str(compiler_config.get("bpe_model") or ""),
        cli=str(compiler_config.get("cli", "sherpa-onnx-cli")),
        tokens_type=str(compiler_config.get("tokens_type") or "phone+ppinyin"),
        timeout_s=float(compiler_config.get("timeout_s", 10.0)),
    )
    persisted, state_path = _read_persisted_phrases_info(wake)
    if compiler is None:
        try:
            _validate_showroom_kws_assets(model_config, compiler_config)
        except RuntimeError:
            if required:
                raise
            logger.warning("runtime KWS assets unavailable; keeping configured phrases", exc_info=True)
            return (persisted or base_phrases), None, kws_compiler

    if persisted is not None:
        try:
            compiled = kws_compiler.compile(persisted)
            return list(compiled.phrases), compiled, kws_compiler
        except (FileNotFoundError, OSError) as exc:
            if required:
                raise RuntimeError(f"runtime KWS dependency missing: {exc}") from exc
            logger.warning("runtime KWS compiler failed for persisted state %s: %s", state_path, exc)
            return base_phrases, None, kws_compiler
        except (ValueError, TimeoutError) as exc:
            logger.warning(
                "persisted wake-word state %s failed to compile (%s); "
                "falling back to configured phrases %r without modifying file",
                state_path,
                exc,
                base_phrases,
            )

    try:
        compiled = kws_compiler.compile(base_phrases)
        return list(compiled.phrases), compiled, kws_compiler
    except (FileNotFoundError, OSError) as exc:
        if required:
            raise RuntimeError(f"runtime KWS dependency missing: {exc}") from exc
        logger.warning("runtime KWS compiler unavailable: %s", exc)
        return base_phrases, None, kws_compiler
    except (ValueError, TimeoutError) as exc:
        if required:
            raise ValueError(
                f"invalid configured wake phrase(s) {base_phrases!r}: {exc}"
            ) from exc
        logger.warning("configured wake phrase(s) %r failed to compile: %s", base_phrases, exc)
        return base_phrases, None, kws_compiler


class ShowroomDirectorKwsSource(RuntimeKwsSource):
    """RuntimeKwsSource variant for ShowroomDirectorApp that refuses silent fake-alive."""

    def __init__(
        self,
        app: Any,
        *,
        phrases: list[str] | tuple[str, ...],
        model_config: dict[str, Any] | None = None,
        compiler_config: dict[str, Any] | None = None,
        cooldown_s: float = 2.0,
        backend: Any = None,
        compiler: Any = None,
        precompiled: Any = None,
        required: bool = True,
    ) -> None:
        super().__init__(
            app,
            phrases=phrases,
            model_config=model_config,
            compiler_config=compiler_config,
            cooldown_s=cooldown_s,
            backend=backend,
            compiler=compiler,
        )
        self._precompiled = precompiled
        self._required = bool(required)

    def setup(self) -> bool:
        try:
            compiled = self._precompiled or self._compiler.compile(self._phrases)
        except (FileNotFoundError, OSError) as exc:
            if self._required:
                raise RuntimeError(f"runtime KWS dependency missing: {exc}") from exc
            logger.exception("runtime KWS setup failed; wake source disabled")
            return False
        except (ValueError, TimeoutError):
            if self._required:
                raise
            logger.exception("runtime KWS setup failed; wake source disabled")
            return False
        except Exception as exc:
            if self._required:
                raise RuntimeError(f"runtime KWS compilation failed: {exc}") from exc
            logger.exception("runtime KWS setup failed; wake source disabled")
            return False

        try:
            stream = self._backend.create_stream(compiled)
        except (ImportError, ModuleNotFoundError) as exc:
            if self._required:
                raise RuntimeError(f"runtime KWS dependency missing: {exc}") from exc
            logger.exception("runtime KWS setup failed; wake source disabled")
            return False
        except FileNotFoundError as exc:
            if self._required:
                raise RuntimeError(f"runtime KWS model asset missing: {exc}") from exc
            logger.exception("runtime KWS setup failed; wake source disabled")
            return False
        except RuntimeError:
            if self._required:
                raise
            logger.exception("runtime KWS setup failed; wake source disabled")
            return False
        except Exception as exc:
            if self._required:
                raise RuntimeError(
                    f"runtime KWS model/backend initialization failed: {exc}"
                ) from exc
            logger.exception("runtime KWS setup failed; wake source disabled")
            return False

        self._precompiled = None
        self._phrases = compiled.phrases
        self._stream = stream
        logger.info("ShowroomDirectorKwsSource ready: %d phrase(s)", len(self._phrases))
        return True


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
    dashboard_control_auth_prefixes: tuple[str, ...] = ("/api/showroom/",)
    dashboard_auth_all_routes: bool = True
    dashboard_require_control_auth: bool = True
    dashboard_auth_exempt_paths: tuple[str, ...] = (
        "/health",
        "/healthz",
        "/",
        "/api/auth/status",
        "/api/auth/setup",
        "/api/auth/login",
        "/api/auth/logout",
    )
    dashboard_auth_exempt_prefixes: tuple[str, ...] = ("/static/",)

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

        # 2. Wake-word phrase setup (mirrors ConversationApp) before showroom
        #    self-trigger validation so wake_phrases are active in the router check.
        wake = dict(meta.get("wakeword", {}) or {})
        kws_enabled = (
            getattr(config, "pipeline_mode", "always_on") == "wake_word"
            and wake.get("backend") == "sherpa_onnx"
        )
        other_wake_sources = [s for s in (getattr(config, "wake_sources", None) or []) if s]
        kws_required = kws_enabled and not other_wake_sources
        wake_model = dict(wake.get("model", {}) or {})
        wake_compiler_cfg = dict(wake.get("compiler", {}) or {})
        phrases = wake.get("phrases") or []
        if isinstance(phrases, str):
            phrases = [phrases]
        phrases = [str(p).strip() for p in phrases if str(p).strip()]
        precompiled_kws: Any = None
        kws_compiler: Any = None
        if kws_enabled:
            phrases, precompiled_kws, kws_compiler = _resolve_showroom_kws_phrases(
                wake,
                phrases,
                model_config=wake_model,
                compiler_config=wake_compiler_cfg,
                required=kws_required,
            )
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
        if (not self.showroom_config.dialogue_enabled) or raw_llm_backend == "noop" or not raw_llm_url:
            config.llm_backend = "noop"
            config.llm_availability_enabled = False

        super().__init__(config)

        # 3. Guarantee an isolated, empty ToolRegistry (arm is NEVER an LLM tool).
        self.tool_registry = ToolRegistry()

        # 4. Build arm target store (persisted state overrides YAML/env fallback),
        #    auth manager, arm client, optional Reachy plugin, unified service, router, and mode.
        self.arm_target_store = ArmTargetStore(self.showroom_config.arm.state_path)
        self.auth_manager = ShowroomAuthManager(self.showroom_config.auth_state_path)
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

        if kws_enabled:
            self.register(
                ShowroomDirectorKwsSource(
                    self,
                    phrases=phrases,
                    model_config=wake_model,
                    compiler_config=wake_compiler_cfg,
                    cooldown_s=float(wake.get("cooldown_s", 2.0)),
                    compiler=kws_compiler,
                    precompiled=precompiled_kws,
                    required=kws_required,
                )
            )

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

    def _suppress_speaking_head_echo_eos(self) -> bool:
        """M3 #9: Keep head-500ms speaker leak from flipping SPEAKING -> THINKING."""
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

    def check_dashboard_auth(self, request: Any) -> bool:
        """Accept valid ovs_session cookie (+ same-origin check on writes / /ws)."""
        mgr = getattr(self, "auth_manager", None)
        if mgr is None:
            return False
        return mgr.check_cookie_auth(request, enforce_origin=True)

    def register_dashboard_routes(self, web_app: Any, dashboard: Any) -> None:  # noqa: ARG002
        """Mount showroom button, pairing, observability, auth, and health endpoints onto :18000."""
        # Re-verify bind security right before binding the socket.
        validate_dashboard_bind_security()
        web_app.router.add_get("/health", self._api_showroom_health)
        web_app.router.add_get("/healthz", self._api_showroom_health)
        # First-run password & session auth endpoints
        web_app.router.add_get("/api/auth/status", self._api_auth_status)
        web_app.router.add_post("/api/auth/setup", self._api_auth_setup)
        web_app.router.add_post("/api/auth/login", self._api_auth_login)
        web_app.router.add_post("/api/auth/logout", self._api_auth_logout)
        web_app.router.add_post("/api/auth/password", self._api_auth_password)
        # Showroom control, observability, and runtime arm pairing endpoints
        web_app.router.add_post("/api/showroom/action", self._api_showroom_action)
        web_app.router.add_post("/api/showroom/stop", self._api_showroom_stop)
        web_app.router.add_post("/api/showroom/wake", self._api_showroom_wake)
        web_app.router.add_get("/api/showroom/actions", self._api_showroom_actions)
        web_app.router.add_get("/api/showroom/status", self._api_showroom_status)
        web_app.router.add_post("/api/showroom/arm/test", self._api_showroom_arm_test)
        web_app.router.add_put("/api/showroom/arm", self._api_showroom_arm_put)
        web_app.router.add_delete("/api/showroom/arm", self._api_showroom_arm_delete)

    async def _api_showroom_health(self, request: Any) -> Any:  # noqa: ARG002
        from aiohttp import web

        return web.json_response({"ok": True, "app": "showroom_director"})

    # ── /api/auth/* ─────────────────────────────────────────────────

    async def _api_auth_status(self, request: Any) -> Any:
        from aiohttp import web

        return web.json_response(self.auth_manager.status_payload(request))

    async def _api_auth_setup(self, request: Any) -> Any:
        from aiohttp import web

        if self.auth_manager.has_password() or self.auth_manager.env_keys():
            return web.json_response(
                {
                    "ok": False,
                    "code": "ALREADY_CONFIGURED",
                    "message": "authentication is already configured",
                },
                status=409,
            )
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
        try:
            password = validate_password_strength(body.get("password"))
        except ValueError as exc:
            return web.json_response(
                {"ok": False, "code": "INVALID_PASSWORD", "message": str(exc)},
                status=422,
            )
        await asyncio.to_thread(self.auth_manager.set_password, password)
        self.auth_manager.clear_login_failures(request)
        cookie_val = self.auth_manager.issue_session_cookie(kind="p")
        resp = web.json_response(
            {
                "ok": True,
                "auth_mode": "password",
                "authenticated": True,
                "setup_required": False,
                "password_configured": True,
                "env_api_key_active": bool(self.auth_manager.env_keys()),
            }
        )
        self.auth_manager.set_cookie_on_response(resp, request, cookie_val)
        return resp

    async def _api_auth_login(self, request: Any) -> Any:
        from aiohttp import web

        allowed, retry_after = self.auth_manager.check_rate_limit(request)
        if not allowed:
            return web.json_response(
                {
                    "ok": False,
                    "code": "RATE_LIMITED",
                    "message": f"too many failed login attempts; retry in {retry_after}s",
                },
                status=429,
                headers={"Retry-After": str(retry_after)},
            )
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
        password = body.get("password")
        token = body.get("token")
        cookie_kind: str | None = None
        if isinstance(password, str) and password:
            if await asyncio.to_thread(self.auth_manager.verify_password, password):
                cookie_kind = "p"
            elif not self.auth_manager.has_password() and self.auth_manager.verify_env_token(password):
                cookie_kind = "t"
        elif isinstance(token, str) and token.strip():
            if self.auth_manager.verify_env_token(token):
                cookie_kind = "t"
        else:
            return web.json_response(
                {"ok": False, "code": "MISSING_CREDENTIALS", "message": "provide password or token"},
                status=422,
            )

        if cookie_kind is None:
            self.auth_manager.record_login_failure(request)
            return web.json_response(
                {"ok": False, "code": "INVALID_CREDENTIALS", "message": "invalid credentials"},
                status=401,
            )

        self.auth_manager.clear_login_failures(request)
        cookie_val = self.auth_manager.issue_session_cookie(kind=cookie_kind)
        resp = web.json_response(
            {
                "ok": True,
                "auth_mode": "password" if self.auth_manager.has_password() else "token",
                "authenticated": True,
                "setup_required": False,
                "password_configured": self.auth_manager.has_password(),
                "env_api_key_active": bool(self.auth_manager.env_keys()),
            }
        )
        self.auth_manager.set_cookie_on_response(resp, request, cookie_val)
        return resp

    async def _api_auth_logout(self, request: Any) -> Any:  # noqa: ARG002
        from aiohttp import web

        resp = web.json_response({"ok": True, "authenticated": False})
        self.auth_manager.clear_cookie_on_response(resp)
        return resp

    async def _api_auth_password(self, request: Any) -> Any:
        from aiohttp import web

        has_pw = self.auth_manager.has_password()
        has_env = bool(self.auth_manager.env_keys())
        if not has_pw and not has_env:
            return web.json_response(
                {
                    "ok": False,
                    "code": "PASSWORD_NOT_CONFIGURED",
                    "message": "password is not configured yet; use /api/auth/setup first",
                },
                status=409,
            )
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
        current_pw = body.get("current_password")
        new_pw = body.get("new_password")
        if not isinstance(current_pw, str) or not current_pw:
            return web.json_response(
                {"ok": False, "code": "INVALID_PASSWORD", "message": "current password is incorrect"},
                status=401,
            )
        if has_pw:
            valid_current = await asyncio.to_thread(self.auth_manager.verify_password, current_pw)
        else:
            valid_current = self.auth_manager.verify_env_token(current_pw)
        if not valid_current:
            return web.json_response(
                {"ok": False, "code": "INVALID_PASSWORD", "message": "current password is incorrect"},
                status=401,
            )
        try:
            validated_new = validate_password_strength(new_pw)
        except ValueError as exc:
            return web.json_response(
                {"ok": False, "code": "INVALID_PASSWORD", "message": str(exc)},
                status=422,
            )
        await asyncio.to_thread(self.auth_manager.set_password, validated_new)
        cookie_val = self.auth_manager.issue_session_cookie(kind="p")
        resp = web.json_response(
            {
                "ok": True,
                "message": "password updated",
                "auth_mode": "password",
                "password_configured": True,
                "env_api_key_active": has_env,
            }
        )
        self.auth_manager.set_cookie_on_response(resp, request, cookie_val)
        return resp

    # ── /api/showroom/* ─────────────────────────────────────────────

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
            "paired": self.arm_client.is_paired,
            "base_url": self.arm_client.base_url,
            "has_token": self.arm_client.has_token,
            "auth_required": auth_required,
            "auth_hint": ARM_AUTH_REQUIRED_HINT if auth_required else None,
            "catalog": catalog_status,
            "last_asr": self.showroom_service.last_asr,
            "last_route": self.showroom_service.last_route,
            "last_arm_result": self.showroom_service.last_arm_result,
        }

    async def _api_showroom_status(self, request: Any) -> Any:  # noqa: ARG002
        from aiohttp import web

        return web.json_response(self._build_showroom_status_payload())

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
                await self.showroom_service.close()


App = ShowroomDirectorApp

__all__ = [
    "App",
    "ShowroomDirectorApp",
    "ShowroomDirectorKwsSource",
    "ShowroomStopBridgePlugin",
]
