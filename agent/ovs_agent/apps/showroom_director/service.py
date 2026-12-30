"""Unified trigger and stop service shared by voice routing and HTTP buttons.

Implements contract §8.2 & §8.3:
- New UUID request_id per intent; retry at most ONCE with the SAME request_id
  ONLY on connect error or timeout. Never change request_id on retry.
- Speak "started" ONLY on HTTP 202 with status == "running".
- Visitor-safe 401/403 reply ("机械臂暂时用不了"), details to logs (no token).
- Trigger vs Stop race: if stop() occurs while a trigger HTTP request is in
  flight, a late 202 MUST immediately issue a compensating POST /api/actions/stop
  and MUST NOT announce "started".
- Stop cascade sends POST /api/actions/stop FIRST (timeout <= 2s) without
  waiting for TTS, LLM, or Reachy; if arm stop fails, announces
  "机械臂没有响应，请马上按下现场红色紧急按钮。".
"""
from __future__ import annotations

import asyncio
from collections import deque
import logging
import math
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable

from .arm_client import ArmClient, ArmStopResponse, ArmTriggerResponse
from .catalog import ActionSnapshot, build_yaml_snapshot
from .config import ShowroomConfig, locked_reply_language, normalize_phrase

logger = logging.getLogger(__name__)

_MAX_PENDING_EARLY_STOP_ECHOES = 64
_TERMINAL_RUN_STATUSES = frozenset({"completed", "stopped", "failed"})


@dataclass(frozen=True)
class TriggerResult:
    ok: bool
    started: bool
    action: str
    request_id: str
    http_status: int | None = None
    run_id: str | None = None
    status: str | None = None
    expected_duration_s: float | None = None
    code: str | None = None
    spoken_text: str = ""
    attempts: int = 0
    cancelled_by_stop: bool = False
    compensated_stop: bool = False


@dataclass(frozen=True)
class StopResult:
    ok: bool
    source: str
    http_status: int | None = None
    spoken_text: str = ""
    error_kind: str | None = None


class ShowroomService:
    """Single source of truth for triggering and stopping arm actions."""

    def __init__(
        self,
        config: ShowroomConfig,
        arm_client: ArmClient,
        *,
        app: Any = None,
        reachy: Any = None,
        uuid_factory: Callable[[], str] | None = None,
        cleanup_timeout_s: float = 0.5,
        reachy_stop_timeout_s: float = 4.0,
        speak_timeout_s: float = 2.0,
        unconsumed_alert_delay_s: float = 1.5,
        echo_window_s: float = 15.0,
        active_run_unknown_failure_limit: int = 3,
        active_run_unknown_max_s: float = 120.0,
        snapshot_provider: Any = None,
    ) -> None:
        self.config = config
        self.arm_client = arm_client
        self.app = app
        self.reachy = reachy
        self._snapshot_provider = snapshot_provider
        self._static_snapshot: ActionSnapshot = build_yaml_snapshot(config)
        self._uuid_factory = uuid_factory or (lambda: str(uuid.uuid4()))
        self._cleanup_timeout_s = cleanup_timeout_s
        self._reachy_stop_timeout_s = max(0.5, float(reachy_stop_timeout_s))
        self._speak_timeout_s = speak_timeout_s
        self._unconsumed_alert_delay_s = max(0.05, float(unconsumed_alert_delay_s))
        self._echo_window_s = max(0.0, float(echo_window_s))
        self._active_run_unknown_failure_limit = max(1, int(active_run_unknown_failure_limit))
        self._active_run_unknown_max_s = max(1.0, float(active_run_unknown_max_s))

        self._stop_generation: int = 0
        self._trigger_epoch: int = 0
        # In-flight early-stop coalescing (only while task is NOT done).
        self._inflight_early_stop_task: asyncio.Task[StopResult] | None = None
        self._inflight_early_stop_coalesced: bool = False
        # Most recent early-stop task for same-utterance downstream consume/retry.
        self._last_early_stop_task: asyncio.Task[StopResult] | None = None
        self._last_early_stop_epoch: int | None = None
        # Stale downstream echo suppression across trigger epochs: (norm_text, epoch), bounded.
        self._pending_early_stop_echoes: list[tuple[str, int]] = []
        # Fallback alert timer when early stop fails and downstream never consumes (e.g. hung abort).
        self._fallback_alert_task: asyncio.Task[Any] | None = None
        self._fallback_alert_token: int = 0
        # Stop-failed emergency alert protection & single-speak state (M2 #6 & M3 #8).
        self._stop_failed_alert_active: bool = False
        self._stop_failed_alert_started_at: float = 0.0
        self._stop_failed_alert_saw_playback: bool = False
        self._stop_failed_alert_speaking_in_flight: bool = False
        self._utterance_alert_spoken: bool = False
        # Reachy-only per-utterance stop dedup (M2 #4): avoids head stutter on
        # incremental stop partials while NEVER deduplicating arm POST /api/actions/stop.
        self._reachy_utterance_stopped: bool = False
        self._reachy_utterance_stopped_at: float = 0.0
        self._reachy_stop_inflight: bool = False
        self._reachy_utterance_dedup_window_s: float = 3.0
        # Active arm run tracking for auto-sleep deferral (P0 #2).
        self._active_run_id: str | None = None
        self._active_action: str | None = None
        self._active_run_started_at: float = 0.0
        self._active_run_expected_duration_s: float | None = None
        self._active_run_poll_failures: int = 0
        # Recently spoken assistant TTS texts for own-echo suppression (P0 #1).
        self._recent_spoken_norm: deque[tuple[str, float]] = deque(maxlen=16)

        # End-to-end in-memory observability snapshots for :18000 status panel.
        self.last_asr: dict[str, Any] | None = None
        self.last_route: dict[str, Any] | None = None
        self.last_route_kind: str | None = None
        self.last_stop_result: dict[str, Any] | None = None
        self.last_arm_result: dict[str, Any] | None = None
        self._arm_auth_required: bool = False

        self._inflight_triggers: set[asyncio.Task[Any]] = set()
        self._bg_tasks: set[asyncio.Task[Any]] = set()

    @property
    def arm_auth_required(self) -> bool:
        return self._arm_auth_required

    def clear_arm_auth_required(self) -> None:
        self._arm_auth_required = False

    def record_asr(self, text: str, language: str | None = None) -> None:
        """Record the latest final ASR transcript for :18000 observability."""
        cleaned = (text or "").strip()
        if not cleaned:
            return
        self.last_asr = {
            "text": cleaned,
            "language": language,
            "ts": time.time(),
        }

    def _emit_route_event(self, payload: dict[str, Any]) -> None:
        bus = getattr(self.app, "events", None) if self.app is not None else None
        emit = getattr(bus, "emit", None)
        if callable(emit):
            try:
                emit("on_showroom_route", payload)
            except Exception:
                logger.debug("on_showroom_route emit failed", exc_info=True)

    def record_route_kind(
        self, route_kind: str, *, action: str | None = None, text: str = ""
    ) -> None:
        """Record coarse track ('action' | 'chat') and broadcast to /console."""
        self.last_route_kind = route_kind
        self._emit_route_event({
            "route_kind": route_kind,
            "action": action,
            "text": (text or "").strip(),
            "ts": time.time(),
        })

    def record_route(self, kind: str, action: str | None, text: str) -> None:
        """Record the latest routing outcome (ACTION / STOP / BLOCKED / AMBIGUOUS / UNKNOWN)."""
        cleaned = (text or "").strip()
        ts = time.time()
        self.last_route = {
            "kind": kind,
            "action": action,
            "text": cleaned,
            "ts": ts,
        }
        if kind in ("ACTION", "STOP", "AMBIGUOUS") or not self.config.dialogue_enabled:
            self.last_route_kind = "action"
            self._emit_route_event({
                "route_kind": "action",
                "kind": kind,
                "action": action,
                "text": cleaned,
                "ts": ts,
            })

    def record_arm_result(
        self,
        *,
        action: str | None,
        source: str,
        started: bool,
        http_status: int | None = None,
        code: str | None = None,
        error_kind: str | None = None,
        spoken_text: str = "",
    ) -> None:
        self.last_arm_result = {
            "action": action,
            "source": source,
            "started": bool(started),
            "http_status": http_status,
            "code": code,
            "error_kind": error_kind,
            "spoken_text": spoken_text,
            "ts": time.time(),
        }

    def record_spoken_text(self, text: str) -> None:
        """Record assistant TTS text so speaker-to-mic echo cannot trigger replies/loops."""
        norm = normalize_phrase(text)
        if norm:
            self._recent_spoken_norm.append((norm, time.monotonic()))

    def is_own_tts_echo(self, text: str) -> bool:
        """Return True iff *text* matches a recently spoken assistant TTS line within echo window."""
        norm = normalize_phrase(text)
        if len(norm) < 2:
            return False
        now = time.monotonic()
        for spoken_norm, ts in reversed(self._recent_spoken_norm):
            if (now - ts) > self._echo_window_s:
                continue
            if norm == spoken_norm or norm in spoken_norm:
                return True
        return False

    async def _read_run_status(self, run_id: str) -> str | None:
        try:
            info = await self.arm_client.get_run(
                run_id, timeout_s=min(self.config.arm.connect_timeout_s, 1.0)
            )
        except Exception:
            return None
        if not isinstance(info, dict) or info.get("run_id", run_id) != run_id:
            return None
        status = info.get("status")
        return status if isinstance(status, str) else None

    async def execution_snapshot(self) -> dict[str, str | None]:
        """Observe execution without consuming the auto-sleep poll failure budget."""
        run_id = self._active_run_id
        if run_id:
            status = await self._read_run_status(run_id)
            # A stop or a new trigger may have completed during the request.
            if run_id == self._active_run_id:
                if status == "running":
                    return {"status": "running", "action": self._active_action}
                if status in _TERMINAL_RUN_STATUSES:
                    self._clear_active_run()
        return {"status": "unknown" if self._active_run_id else "idle", "action": None}

    async def is_arm_run_active(self) -> bool:
        """Return True while the last triggered arm run is still active (for auto-sleep deferral).

        Returns False once the run reaches a terminal status, after stop() succeeds,
        or once unreachable-run queries hit the bounded failure/duration cap.
        """
        run_id = self._active_run_id
        if not run_id:
            return False

        now = time.monotonic()
        elapsed = now - self._active_run_started_at
        expected = self._active_run_expected_duration_s
        has_expected = expected is not None and math.isfinite(expected) and expected > 0
        unknown_cap_s = (
            min(self._active_run_unknown_max_s, max(float(expected) * 2.0 + 15.0, 30.0))
            if has_expected
            else self._active_run_unknown_max_s
        )
        absolute_hard_cap_s = max(self._active_run_unknown_max_s * 5.0, 600.0)
        if elapsed >= absolute_hard_cap_s:
            self._clear_active_run()
            return False

        status = await self._read_run_status(run_id)
        if run_id != self._active_run_id:
            return bool(self._active_run_id)
        if status in _TERMINAL_RUN_STATUSES:
            self._clear_active_run()
            return False
        if status == "running":
            self._active_run_poll_failures = 0
            return True

        # Unreachable or malformed run status -> enforce bounded cap so auto-sleep isn't wedged forever.
        self._active_run_poll_failures += 1
        if (
            self._active_run_poll_failures >= self._active_run_unknown_failure_limit
            or elapsed >= unknown_cap_s
        ):
            logger.warning(
                "clearing active arm run %s after %d unreachable polls (elapsed=%.1fs)",
                run_id,
                self._active_run_poll_failures,
                elapsed,
            )
            self._clear_active_run()
            return False
        return True

    def _clear_active_run(self) -> None:
        self._active_run_id = None
        self._active_action = None
        self._active_run_started_at = 0.0
        self._active_run_expected_duration_s = None
        self._active_run_poll_failures = 0

    def _prune_pending_echoes(self) -> None:
        """Drop stale echo entries from old epochs and enforce max size (P2 #12)."""
        min_keep_epoch = max(0, self._trigger_epoch - 2)
        self._pending_early_stop_echoes = [
            (n, e) for (n, e) in self._pending_early_stop_echoes if e >= min_keep_epoch
        ]
        if len(self._pending_early_stop_echoes) > _MAX_PENDING_EARLY_STOP_ECHOES:
            self._pending_early_stop_echoes = self._pending_early_stop_echoes[
                -_MAX_PENDING_EARLY_STOP_ECHOES:
            ]

    def _cancel_fallback_alert(self) -> None:
        self._fallback_alert_token += 1
        task = self._fallback_alert_task
        self._fallback_alert_task = None
        if task is not None and not task.done():
            task.cancel()

    def mark_stop_failed_alert_done(self) -> None:
        """Clear protected stop-failed alert flag once its playback finishes."""
        self._stop_failed_alert_active = False
        self._stop_failed_alert_saw_playback = False

    def is_stop_failed_alert_playing(self) -> bool:
        """Return True while the emergency stop-failed alert is actively playing (M2 #6 / M3 #8)."""
        if not self._stop_failed_alert_active:
            return False
        now = time.monotonic()
        if (now - self._stop_failed_alert_started_at) >= 10.0:
            self._stop_failed_alert_active = False
            self._stop_failed_alert_saw_playback = False
            return False
        if self._stop_failed_alert_speaking_in_flight:
            return True
        if self.app is not None:
            audio = getattr(self.app, "audio", None)
            is_playing = bool(getattr(audio, "is_playing", False))
            state = getattr(self.app, "_state", None)
            state_val = getattr(state, "value", state)
            drain = getattr(self.app, "_playback_drain_task", None)
            drain_active = drain is not None and not drain.done()
            if is_playing or state_val == "speaking" or drain_active:
                self._stop_failed_alert_saw_playback = True
                return True
            if self._stop_failed_alert_saw_playback:
                self._stop_failed_alert_active = False
                self._stop_failed_alert_saw_playback = False
                return False
            # Brief grace window between slv.speak() returning and first TTS audio chunk.
            if (now - self._stop_failed_alert_started_at) >= 0.5:
                self._stop_failed_alert_active = False
                return False
        return True

    def _locked_language(self, ctx: Any = None) -> str | None:
        cfg = getattr(ctx, "config", None) or getattr(self.app, "config", None)
        return locked_reply_language(cfg)

    async def _speak_stop_failed_alert(
        self, *, ctx: Any = None, utterance: str | None = None
    ) -> str:
        """Speak stop_failed emergency alert with playback protection enabled."""
        text = self.config.reply_text(
            "stop_failed",
            utterance=utterance,
            locked_language=self._locked_language(ctx),
        )
        self._stop_failed_alert_active = True
        self._stop_failed_alert_started_at = time.monotonic()
        self._stop_failed_alert_saw_playback = False
        self._stop_failed_alert_speaking_in_flight = True
        self._utterance_alert_spoken = True
        try:
            await self._speak_text(text, ctx=ctx, rearm_audio=True, best_effort=True)
        finally:
            self._stop_failed_alert_speaking_in_flight = False
        return text

    def _schedule_unconsumed_stop_failed_alert(
        self, *, stop_started_at: float | None = None, utterance: str | None = None
    ) -> None:
        """Schedule a bounded fallback alert if downstream never consumes a failed early stop.

        Delay stays strictly longer than typical real VAD+SLV finalize (~750-950 ms)
        after fast failures so normal ASRFinal consumes cleanly without cutting off
        the alert, while capping total shout-to-speak latency under 3.0 s (M2 #6).
        """
        self._cancel_fallback_alert()
        token = self._fallback_alert_token
        delay = self._unconsumed_alert_delay_s
        if stop_started_at is not None:
            elapsed = max(0.0, time.monotonic() - stop_started_at)
            delay = min(delay, max(0.05, 2.7 - elapsed))

        async def _fallback() -> None:
            try:
                await asyncio.sleep(delay)
                if token != self._fallback_alert_token:
                    return
                if self._utterance_alert_spoken:
                    return
                await self._speak_stop_failed_alert(utterance=utterance)
            except asyncio.CancelledError:
                pass
            finally:
                if self._fallback_alert_task is asyncio.current_task():
                    self._fallback_alert_task = None

        self._fallback_alert_task = self._track_bg(
            _fallback(), name="showroom-stop-failed-fallback"
        )

    async def _run_early_stop(
        self,
        *,
        source: str,
        utterance: str | None = None,
    ) -> StopResult:
        """Execute an early stop WITHOUT speaking immediately (P0 #3, M2 #5, M2 #6).

        - On first failure, immediately auto-retries ONCE (M2 #5) without waiting
          for any subsequent ASRFinal (critical when old J4012 server drops ASR).
        - Speaking is deferred to `finalize_utterance_stop` (after slv.abort and
          stop_playback finish) so our own abort/stop_playback never mutes the
          emergency alert. If downstream never consumes (e.g. hung slv.abort),
          a bounded fallback timer (> real VAD+final latency, <= 3 s total)
          re-arms audio and speaks the alert once.
        """
        stop_started_at = time.monotonic()
        try:
            res = await self.stop(
                source=source,
                cancel_dialogue=False,
                _increment_generation=False,
                speak_on_failure=False,
            )
            if not res.ok:
                self._inflight_early_stop_coalesced = False
                logger.warning(
                    "early stop attempt 1 failed (source=%s); issuing immediate auto-retry",
                    source,
                )
                res = await self.stop(
                    source=f"{source}_auto_retry",
                    cancel_dialogue=False,
                    _increment_generation=False,
                    speak_on_failure=False,
                )
            while not res.ok and self._inflight_early_stop_coalesced:
                self._inflight_early_stop_coalesced = False
                logger.warning(
                    "in-flight coalesced stop failed; issuing immediate follow-up stop (source=%s)",
                    source,
                )
                res = await self.stop(
                    source=f"{source}_coalesced_retry",
                    cancel_dialogue=False,
                    _increment_generation=False,
                    speak_on_failure=False,
                )

            if res.ok:
                self._cancel_fallback_alert()
                self._utterance_alert_spoken = False
                return res

            # Arm bounded fallback alert in case downstream never consumes (e.g. hung abort).
            if not self._utterance_alert_spoken:
                self._schedule_unconsumed_stop_failed_alert(
                    stop_started_at=stop_started_at, utterance=utterance
                )
            return res
        finally:
            if self._inflight_early_stop_task is asyncio.current_task():
                self._inflight_early_stop_task = None
                self._inflight_early_stop_coalesced = False

    def dispatch_early_stop(
        self,
        utterance_text: str,
        *,
        source: str = "utterance_stop",
    ) -> asyncio.Task[StopResult]:
        """Fire an immediate background arm+Reachy stop from on_user_utterance / partial."""
        norm = normalize_phrase(utterance_text)
        epoch = self._trigger_epoch
        self._stop_generation += 1

        inflight = self._inflight_early_stop_task
        if inflight is not None and not inflight.done():
            self._inflight_early_stop_coalesced = True
            self._last_early_stop_task = inflight
            self._last_early_stop_epoch = epoch
            if norm and (norm, epoch) not in self._pending_early_stop_echoes:
                self._pending_early_stop_echoes.append((norm, epoch))
                self._prune_pending_echoes()
            return inflight

        self._inflight_early_stop_coalesced = False
        if norm:
            self._pending_early_stop_echoes.append((norm, epoch))
            self._prune_pending_echoes()
        task: asyncio.Task[StopResult] = self._track_bg(
            self._run_early_stop(source=source, utterance=utterance_text),
            name=f"showroom-early-stop-{source}",
        )
        self._inflight_early_stop_task = task
        self._last_early_stop_task = task
        self._last_early_stop_epoch = epoch
        return task

    async def finalize_utterance_stop(
        self,
        utterance_text: str,
        *,
        source: str,
        ctx: Any = None,
        cancel_dialogue: bool = False,
    ) -> StopResult | None:
        """Downstream handler for `on_user_stop_intent` / `ShowroomMode` STOP.

        - Shields awaiting the early-stop task so outer cancellation never aborts
          an in-flight arm stop and never swallows outer CancelledError (P1 #9).
        - Runs bounded dialogue/playback abort BEFORE speaking any failure alert
          and cancels the unconsumed fallback timer so the alert is spoken once
          AFTER stop_playback + audio re-arm (P0 #3).
        - Retries POST /api/actions/stop if early stop failed or was cancelled.
        """
        norm = normalize_phrase(utterance_text)

        # 1) Same-epoch early stop exists -> await (shielded) and retry if failed.
        if (
            self._last_early_stop_task is not None
            and self._last_early_stop_epoch == self._trigger_epoch
        ):
            task = self._last_early_stop_task
            self._last_early_stop_task = None
            self._last_early_stop_epoch = None
            self._drop_echo(norm, epoch=self._trigger_epoch)
            # Claim responsibility for any failure alert so fallback does not double-speak.
            self._cancel_fallback_alert()

            dialogue_cleanup: list[asyncio.Task[Any]] = []
            if cancel_dialogue:
                dialogue_cleanup = self.cancel_dialogue_best_effort()

            try:
                res: StopResult | None = await asyncio.shield(task)
            except asyncio.CancelledError:
                if task.cancelled():
                    res = None
                else:
                    raise
            except Exception:
                res = None

            # Ensure fallback armed by _run_early_stop right before it returned is cancelled.
            self._cancel_fallback_alert()

            if res is not None and res.ok:
                self._reachy_utterance_stopped = False
                self._utterance_alert_spoken = False
                return res

            # Wait boundedly for local abort/stop_playback before retrying & speaking alert.
            if dialogue_cleanup:
                await asyncio.gather(*dialogue_cleanup, return_exceptions=True)

            already_spoke_alert = self._utterance_alert_spoken
            retry_res = await self.stop(
                source=f"{source}_retry",
                ctx=ctx,
                cancel_dialogue=False,
                speak_on_failure=not already_spoke_alert,
                utterance=utterance_text,
            )
            self._reachy_utterance_stopped = False
            self._utterance_alert_spoken = False
            return retry_res

        # 2) Stale echo from an earlier trigger epoch -> ignore so new action is NOT mis-stopped!
        if norm and self._consume_stale_echo(norm):
            return None

        # 3) No prior early stop -> execute fresh stop normally.
        self._cancel_fallback_alert()
        already_spoke_alert = self._utterance_alert_spoken and self.is_stop_failed_alert_playing()
        res = await self.stop(
            source=source,
            ctx=ctx,
            cancel_dialogue=cancel_dialogue and not self.is_stop_failed_alert_playing(),
            speak_on_failure=not already_spoke_alert,
            utterance=utterance_text,
        )
        self._reachy_utterance_stopped = False
        self._utterance_alert_spoken = False
        return res

    def _drop_echo(self, norm: str, *, epoch: int) -> None:
        if norm:
            self._pending_early_stop_echoes = [
                (n, e)
                for (n, e) in self._pending_early_stop_echoes
                if not (n == norm and e == epoch)
            ]
        else:
            self._pending_early_stop_echoes = [
                (n, e) for (n, e) in self._pending_early_stop_echoes if e != epoch
            ]

    def _consume_stale_echo(self, norm: str) -> bool:
        for idx, (n, e) in enumerate(self._pending_early_stop_echoes):
            if n == norm and e < self._trigger_epoch:
                self._pending_early_stop_echoes.pop(idx)
                return True
        return False

    def clear_active_early_stop(self) -> None:
        """Reset per-utterance early-stop state on non-stop finalization."""
        self._last_early_stop_task = None
        self._last_early_stop_epoch = None
        self._reachy_utterance_stopped = False
        self._utterance_alert_spoken = False
        self._pending_early_stop_echoes = [
            (n, e) for (n, e) in self._pending_early_stop_echoes if e < self._trigger_epoch
        ]
        self._prune_pending_echoes()

    def cancel_dialogue_best_effort(self) -> list[asyncio.Task[Any]]:
        """Abort TTS / audio / LLM turn in bounded background tasks without re-stopping arm."""
        tasks: list[asyncio.Task[Any]] = []
        if self.app is None:
            return tasks
        current = asyncio.current_task()
        llm_task = getattr(self.app, "_llm_turn_task", None)
        if llm_task is not None and llm_task is not current and not llm_task.done():
            llm_task.cancel()

            async def _await_cancelled_llm(t: asyncio.Task[Any]) -> None:
                try:
                    await asyncio.wait_for(asyncio.shield(t), timeout=self._cleanup_timeout_s)
                except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                    pass

            tasks.append(self._track_bg(_await_cancelled_llm(llm_task), name="showroom-stop-llm"))

        slv = getattr(self.app, "slv", None)
        abort_fn = getattr(slv, "abort", None)
        if callable(abort_fn):
            tasks.append(
                self._track_bg(
                    self._safe_call(abort_fn(), "slv.abort", timeout_s=self._cleanup_timeout_s),
                    name="showroom-stop-slv",
                )
            )

        audio = getattr(self.app, "audio", None)
        stop_pb = getattr(audio, "stop_playback", None)
        if callable(stop_pb):
            tasks.append(
                self._track_bg(
                    self._safe_call(
                        stop_pb(), "audio.stop_playback", timeout_s=self._cleanup_timeout_s
                    ),
                    name="showroom-stop-audio",
                )
            )
        return tasks

    def _track_bg(self, coro: Any, *, name: str) -> asyncio.Task[Any]:
        task = asyncio.create_task(coro, name=name)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)
        return task

    async def _speak_text(
        self,
        text: str,
        *,
        ctx: Any = None,
        rearm_audio: bool = False,
        best_effort: bool = False,
    ) -> None:
        if not text or not text.strip():
            return
        self.record_spoken_text(text)
        try:
            if ctx is not None:
                if rearm_audio:
                    audio = getattr(ctx, "audio", None)
                    arm_fn = getattr(audio, "arm_for_next_turn", None)
                    if callable(arm_fn):
                        arm_fn()
                if best_effort:
                    await asyncio.wait_for(ctx.speak(text), timeout=self._speak_timeout_s)
                else:
                    await ctx.speak(text)
                return

            if self.app is None:
                return
            if rearm_audio:
                audio = getattr(self.app, "audio", None)
                arm_fn = getattr(audio, "arm_for_next_turn", None)
                if callable(arm_fn):
                    try:
                        arm_fn()
                    except Exception:
                        pass
            slv = getattr(self.app, "slv", None)
            if slv is None:
                return
            speak_fn = getattr(slv, "speak", None)
            if callable(speak_fn):
                coro = speak_fn(text, conversation="none")
            else:
                async def _send_and_flush() -> None:
                    await slv.send_text(text)
                    await slv.flush_tts()

                coro = _send_and_flush()
            await asyncio.wait_for(coro, timeout=self._speak_timeout_s)
        except Exception:
            if best_effort:
                logger.warning("best-effort speak failed for %r", text, exc_info=True)
            else:
                logger.warning("speak failed for %r", text, exc_info=True)

    def _notify_reachy_arm_started(
        self,
        expected_duration_s: float | None,
        *,
        run_id: str | None = None,
    ) -> None:
        if self.reachy is None:
            return
        fn = getattr(self.reachy, "on_arm_started", None)
        if callable(fn):
            async def _invoke() -> None:
                try:
                    await fn(
                        expected_duration_s,
                        run_id=run_id,
                        get_run=self.arm_client.get_run,
                    )
                except TypeError:
                    # Fallback for simple test doubles accepting only expected_duration_s.
                    await fn(expected_duration_s)

            self._track_bg(
                self._safe_call(_invoke(), "reachy.on_arm_started"),
                name="showroom-reachy-arm-started",
            )

    async def _safe_call(self, awaitable: Any, label: str, *, timeout_s: float | None = None) -> None:
        try:
            if timeout_s is not None:
                await asyncio.wait_for(awaitable, timeout=timeout_s)
            else:
                await awaitable
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("%s failed (degraded)", label, exc_info=True)

    async def _issue_compensating_stop(
        self,
        action_key: str,
        request_id: str,
        resp: ArmTriggerResponse | None,
    ) -> bool:
        logger.warning(
            "stop raced with uncertain in-flight trigger "
            "(action=%s request_id=%s status=%s error=%s); issuing compensating stop",
            action_key,
            request_id,
            resp.http_status if resp else None,
            resp.error_kind if resp else None,
        )
        comp_res = await self.arm_client.stop(timeout_s=self.config.arm.stop_timeout_s)
        if not comp_res.ok:
            logger.critical(
                "compensating arm stop FAILED after stop/trigger race (action=%s request_id=%s)",
                action_key,
                request_id,
            )
            await self._speak_text(
                self.config.reply_text("stop_failed", locked_language=self._locked_language()),
                rearm_audio=True,
                best_effort=True,
            )
        return comp_res.ok

    async def _execute_trigger_http(
        self,
        action_key: str,
        request_id: str,
        stop_gen_at_start: int,
    ) -> tuple[ArmTriggerResponse | None, int, bool, bool, bool]:
        """Run HTTP trigger + at most 1 retry with same request_id + compensating stop on stop race.

        Compensating stop rule (safety-first):
        If a stop occurred while this trigger was in flight, ALWAYS issue a
        compensating `POST /api/actions/stop` UNLESS EVERY attempt was provably
        not accepted (`connect_refused`, `connect_timeout`, or 4xx with JSON `code`).
        This covers 202, 5xx, invalid_json, timeout, ServerDisconnectedError / reset,
        AND attempt-1-uncertain followed by attempt-2-connect-refused!

        Returns: (response, attempts, cancelled_by_stop, compensated_stop, any_attempt_uncertain).
        """
        attempts = 0
        resp: ArmTriggerResponse | None = None
        any_attempt_uncertain = False

        for attempt in (1, 2):
            if self._stop_generation != stop_gen_at_start:
                compensated = False
                if any_attempt_uncertain:
                    compensated = await self._issue_compensating_stop(action_key, request_id, resp)
                return resp, attempts, True, compensated, any_attempt_uncertain

            attempts = attempt
            resp = await self.arm_client.trigger(action_key, request_id)
            if not resp.request_definitely_not_accepted:
                any_attempt_uncertain = True

            # Check stop race immediately after response returns!
            if self._stop_generation != stop_gen_at_start:
                compensated = False
                if any_attempt_uncertain:
                    compensated = await self._issue_compensating_stop(action_key, request_id, resp)
                return resp, attempts, True, compensated, any_attempt_uncertain

            # Retry ONLY on transport errors, at most once, with the SAME request_id.
            if resp.error_kind in ("connect_refused", "connect_timeout", "timeout", "disconnected") and attempt == 1:
                logger.info(
                    "retrying arm trigger once with same request_id=%s after %s",
                    request_id,
                    resp.error_kind,
                )
                continue
            break

        # If transport outcome is uncertain (timeout, disconnect/reset, or connect fail
        # after an earlier uncertain attempt), probe /api/state for observability and
        # NEVER claim started.
        if resp is not None and (
            resp.error_kind in ("timeout", "disconnected")
            or (any_attempt_uncertain and resp.error_kind in ("connect_refused", "connect_timeout"))
        ):
            state = await self.arm_client.get_state(timeout_s=min(self.config.arm.connect_timeout_s, 1.0))
            logger.warning(
                "arm trigger still uncertain after %d attempts (action=%s request_id=%s error=%s state=%s)",
                attempts,
                action_key,
                request_id,
                resp.error_kind,
                state.get("state") if isinstance(state, dict) else None,
            )
            # P1 #10: stop may have arrived while get_state() probe was in flight!
            if self._stop_generation != stop_gen_at_start and any_attempt_uncertain:
                compensated = await self._issue_compensating_stop(action_key, request_id, resp)
                return resp, attempts, True, compensated, any_attempt_uncertain

        return resp, attempts, False, False, any_attempt_uncertain

    def _current_snapshot(self) -> ActionSnapshot:
        provider = self._snapshot_provider
        if provider is not None:
            current = getattr(provider, "current", None)
            if callable(current):
                return current()
            if callable(provider):
                return provider()
        return self._static_snapshot

    async def trigger(
        self,
        action_key: str,
        *,
        source: str = "voice",
        ctx: Any = None,
        speak: bool = True,
        snapshot: ActionSnapshot | None = None,
        utterance: str | None = None,
    ) -> TriggerResult:
        """Trigger a configured arm action through the shared service."""
        request_id = self._uuid_factory()
        locked_lang = self._locked_language(ctx)
        if not getattr(self.arm_client, "is_paired", True):
            reply = self.config.reply_text("arm_unpaired", utterance=utterance, locked_language=locked_lang)
            if speak:
                await self._speak_text(
                    reply,
                    ctx=ctx,
                    rearm_audio=(source == "button"),
                    best_effort=(ctx is None),
                )
            spoken = reply if speak else ""
            self.record_arm_result(
                action=action_key,
                source=source,
                started=False,
                http_status=503,
                code="ARM_UNPAIRED",
                error_kind="unpaired",
                spoken_text=spoken,
            )
            return TriggerResult(
                ok=False,
                started=False,
                action=action_key,
                request_id=request_id,
                http_status=503,
                code="ARM_UNPAIRED",
                spoken_text=spoken,
                attempts=0,
            )

        snap = snapshot if snapshot is not None else self._current_snapshot()
        action_cfg = snap.actions.get(action_key)
        if action_cfg is None:
            reply = self.config.error_reply("UNKNOWN_ACTION", utterance=utterance, locked_language=locked_lang)
            if speak:
                await self._speak_text(reply, ctx=ctx, best_effort=(ctx is None))
            spoken = reply if speak else ""
            self.record_arm_result(
                action=action_key,
                source=source,
                started=False,
                http_status=404,
                code="UNKNOWN_ACTION",
                error_kind="unknown_action",
                spoken_text=spoken,
            )
            return TriggerResult(
                ok=False,
                started=False,
                action=action_key,
                request_id=request_id,
                http_status=404,
                code="UNKNOWN_ACTION",
                spoken_text=spoken,
                attempts=0,
            )

        # New trigger starts a fresh epoch so any subsequent voice stop is never
        # deduped against an earlier turn's stop (while stale echoes remain tracked).
        self._trigger_epoch += 1
        self._last_early_stop_task = None
        self._last_early_stop_epoch = None
        self._reachy_utterance_stopped = False
        self._utterance_alert_spoken = False
        self._prune_pending_echoes()

        stop_gen = self._stop_generation
        http_task = asyncio.create_task(
            self._execute_trigger_http(action_key, request_id, stop_gen),
            name=f"showroom-trigger-{action_key}",
        )
        self._inflight_triggers.add(http_task)
        http_task.add_done_callback(self._inflight_triggers.discard)

        resp, attempts, cancelled_by_stop, compensated_stop, any_attempt_uncertain = await asyncio.shield(http_task)

        if cancelled_by_stop or self._stop_generation != stop_gen:
            # P1 #10: cover the boundary where stop() arrived right after http_task
            # returned without compensating yet; never double-compensate.
            if not compensated_stop and any_attempt_uncertain:
                compensated_stop = await self._issue_compensating_stop(action_key, request_id, resp)
            self.record_arm_result(
                action=action_key,
                source=source,
                started=False,
                http_status=resp.http_status if resp else None,
                code=resp.code if resp else "CANCELLED_BY_STOP",
                error_kind="cancelled_by_stop",
                spoken_text="",
            )
            return TriggerResult(
                ok=False,
                started=False,
                action=action_key,
                request_id=request_id,
                http_status=resp.http_status if resp else None,
                run_id=resp.run_id if resp else None,
                status=resp.status if resp else None,
                expected_duration_s=resp.expected_duration_s if resp else None,
                code=resp.code if resp else None,
                spoken_text="",
                attempts=attempts,
                cancelled_by_stop=True,
                compensated_stop=compensated_stop,
            )

        assert resp is not None

        # ONLY 202 + status == "running" may announce started.
        if resp.is_running_accepted:
            self._arm_auth_required = False
            self._active_run_id = resp.run_id
            self._active_action = action_key
            self._active_run_started_at = time.monotonic()
            self._active_run_expected_duration_s = resp.expected_duration_s
            self._active_run_poll_failures = 0
            self._notify_reachy_arm_started(
                resp.expected_duration_s,
                run_id=resp.run_id,
            )
            reply = action_cfg.start
            spoken = reply if (speak and reply) else ""
            if spoken:
                await self._speak_text(
                    spoken,
                    ctx=ctx,
                    rearm_audio=(source == "button"),
                    best_effort=(ctx is None),
                )
            self.record_arm_result(
                action=action_key,
                source=source,
                started=True,
                http_status=202,
                code=None,
                error_kind=None,
                spoken_text=spoken,
            )
            return TriggerResult(
                ok=True,
                started=True,
                action=action_key,
                request_id=request_id,
                http_status=202,
                run_id=resp.run_id,
                status="running",
                expected_duration_s=resp.expected_duration_s,
                spoken_text=spoken,
                attempts=attempts,
            )

        # Determine honest non-started reply.
        if resp.error_kind == "unpaired":
            reply = self.config.reply_text("arm_unpaired", utterance=utterance, locked_language=locked_lang)
            code = "ARM_UNPAIRED"
        elif resp.http_status in (401, 403):
            self._arm_auth_required = True
            logger.error(
                "arm auth error on trigger: status=%s code=%r action=%s request_id=%s source=%s",
                resp.http_status,
                resp.code,
                action_key,
                request_id,
                source,
            )
            reply = self.config.reply_text("auth_error", utterance=utterance, locked_language=locked_lang)
            code = resp.code or ("UNAUTHORIZED" if resp.http_status == 401 else "FORBIDDEN")
        elif resp.http_status == 202 and resp.status == "stopped":
            reply = self.config.reply_text("stopped", utterance=utterance, locked_language=locked_lang)
            code = "STOPPED"
        elif resp.error_kind in ("timeout", "disconnected") or (
            any_attempt_uncertain and resp.error_kind in ("connect_refused", "connect_timeout")
        ):
            # Connection drop/reset or read timeout: request may have reached arm.
            # Report honestly as uncertain (NOT "offline").
            reply = self.config.reply_text("timeout", utterance=utterance, locked_language=locked_lang)
            code = "TIMEOUT" if resp.error_kind == "timeout" else "UNCERTAIN_TRANSPORT"
        elif resp.error_kind in ("connect_refused", "connect_timeout"):
            reply = self.config.reply_text("ARM_OFFLINE", utterance=utterance, locked_language=locked_lang)
            code = "ARM_OFFLINE"
        elif resp.error_kind == "invalid_json":
            reply = self.config.reply_text("unknown", utterance=utterance, locked_language=locked_lang)
            code = "INVALID_RESPONSE"
        elif resp.http_status == 202:
            # 202 with unexpected/missing status != "running" — NEVER claim started!
            logger.warning(
                "arm trigger returned 202 with non-running status=%r run_id=%r",
                resp.status,
                resp.run_id,
            )
            reply = self.config.reply_text("unknown", utterance=utterance, locked_language=locked_lang)
            code = "UNEXPECTED_STATUS"
        else:
            code = resp.code
            reply = self.config.error_reply(code, utterance=utterance, locked_language=locked_lang)

        if speak:
            await self._speak_text(
                reply,
                ctx=ctx,
                rearm_audio=(source == "button"),
                best_effort=(ctx is None),
            )
        spoken = reply if speak else ""
        self.record_arm_result(
            action=action_key,
            source=source,
            started=False,
            http_status=resp.http_status,
            code=code,
            error_kind=resp.error_kind,
            spoken_text=spoken,
        )
        return TriggerResult(
            ok=False,
            started=False,
            action=action_key,
            request_id=request_id,
            http_status=resp.http_status,
            run_id=resp.run_id,
            status=resp.status,
            expected_duration_s=resp.expected_duration_s,
            code=code,
            spoken_text=spoken,
            attempts=attempts,
        )

    async def stop(
        self,
        *,
        source: str = "voice",
        ctx: Any = None,
        cancel_dialogue: bool = True,
        _increment_generation: bool = True,
        speak_on_failure: bool = True,
        utterance: str | None = None,
    ) -> StopResult:
        """Stop cascade: send arm stop FIRST without waiting for TTS/LLM/Reachy."""
        if _increment_generation:
            self._stop_generation += 1

        # 1. Dispatch arm stop FIRST, tracked & shielded so outer cancellation
        #    cannot abort an in-flight POST /api/actions/stop (P1 #9).
        arm_stop_task: asyncio.Task[ArmStopResponse] = self._track_bg(
            self.arm_client.stop(timeout_s=self.config.arm.stop_timeout_s),
            name=f"showroom-arm-stop-{source}",
        )
        # Yield once so arm_stop_task enters ArmClient.stop() before any side-effect tasks run.
        await asyncio.sleep(0)

        # 2. Fire concurrent, bounded cleanup tasks (NEVER block arm stop or stop() return).
        cleanup_tasks: list[asyncio.Task[Any]] = []
        dialogue_cleanup: list[asyncio.Task[Any]] = []

        if cancel_dialogue and self.app is not None:
            dialogue_cleanup = self.cancel_dialogue_best_effort()
            cleanup_tasks.extend(dialogue_cleanup)

        if self.reachy is not None:
            reachy_stop = getattr(self.reachy, "stop_motion", None)
            if callable(reachy_stop):
                now_mono = time.monotonic()
                if (
                    self._reachy_utterance_stopped
                    and (now_mono - self._reachy_utterance_stopped_at) > self._reachy_utterance_dedup_window_s
                ):
                    self._reachy_utterance_stopped = False
                should_stop_reachy = (
                    not self._reachy_stop_inflight
                    and (source == "button" or not self._reachy_utterance_stopped)
                )
                if should_stop_reachy:
                    self._reachy_stop_inflight = True

                    async def _run_reachy_stop() -> None:
                        try:
                            res = await asyncio.wait_for(
                                reachy_stop(),
                                timeout=self._reachy_stop_timeout_s,
                            )
                            # ReachyPlugin.stop_motion returns bool (True=neutralized,
                            # False=failed); simple test doubles returning None count as ok.
                            if res is False:
                                self._reachy_utterance_stopped = False
                            else:
                                self._reachy_utterance_stopped = True
                                self._reachy_utterance_stopped_at = time.monotonic()
                        except asyncio.CancelledError:
                            raise
                        except Exception:
                            self._reachy_utterance_stopped = False
                            logger.warning("reachy.stop_motion failed (degraded)", exc_info=True)
                        finally:
                            self._reachy_stop_inflight = False

                    # P0 #5 & M2 #4: give Reachy neutralization 3-5s (default 4.0s) in
                    # background without delaying arm stop, and deduplicate per utterance
                    # when succeeded (retrying automatically if previous call failed).
                    cleanup_tasks.append(
                        self._track_bg(_run_reachy_stop(), name="showroom-stop-reachy")
                    )

        # 3. Await ONLY the shielded arm stop request (bounded <= 2.0s).
        #    If outer caller is cancelled, arm_stop_task keeps running to completion
        #    and outer CancelledError propagates cleanly (never swallowed).
        arm_res = await asyncio.shield(arm_stop_task)
        self.last_stop_result = {
            "ok": arm_res.ok, "http_status": arm_res.http_status,
            "source": source, "ts": time.time(),
        }

        if arm_res.ok:
            if arm_res.error_kind != "unpaired":
                self._arm_auth_required = False
            self._clear_active_run()
            self.mark_stop_failed_alert_done()
        elif arm_res.http_status in (401, 403):
            self._arm_auth_required = True

        # Let fast local cleanup tasks advance a tick without blocking on any hung dependency.
        if cleanup_tasks:
            await asyncio.sleep(0)

        spoken = ""
        if not arm_res.ok:
            logger.critical(
                "arm stop FAILED (source=%s http_status=%s error_kind=%s); advising physical e-stop",
                source,
                arm_res.http_status,
                arm_res.error_kind,
            )
            if speak_on_failure:
                # Wait boundedly for local abort/stop_playback before re-arming & speaking alert.
                if dialogue_cleanup:
                    await asyncio.gather(*dialogue_cleanup, return_exceptions=True)
                spoken = await self._speak_stop_failed_alert(ctx=ctx, utterance=utterance)

        return StopResult(
            ok=arm_res.ok,
            source=source,
            http_status=arm_res.http_status,
            spoken_text=spoken,
            error_kind=arm_res.error_kind,
        )

    async def close(self) -> None:
        """Cancel and await any pending background/in-flight tasks on shutdown."""
        provider = self._snapshot_provider
        stop_provider = getattr(provider, "stop", None)
        if callable(stop_provider):
            try:
                await stop_provider()
            except Exception:
                logger.debug("snapshot provider stop failed", exc_info=True)
        pending = list(self._inflight_triggers) + list(self._bg_tasks)
        for task in pending:
            if not task.done():
                task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        self._inflight_triggers.clear()
        self._bg_tasks.clear()
        await self.arm_client.close()


__all__ = ["ShowroomService", "StopResult", "TriggerResult"]
