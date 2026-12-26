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
  "没能停下来，请按现场急停。".
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass
from typing import Any, Callable

from .arm_client import ArmClient, ArmStopResponse, ArmTriggerResponse
from .config import ShowroomConfig, normalize_phrase

logger = logging.getLogger(__name__)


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
        speak_timeout_s: float = 2.0,
    ) -> None:
        self.config = config
        self.arm_client = arm_client
        self.app = app
        self.reachy = reachy
        self._uuid_factory = uuid_factory or (lambda: str(uuid.uuid4()))
        self._cleanup_timeout_s = cleanup_timeout_s
        self._speak_timeout_s = speak_timeout_s
        self._stop_generation: int = 0
        self._trigger_epoch: int = 0
        self._active_early_stop_task: asyncio.Task[StopResult] | None = None
        self._active_early_stop_epoch: int | None = None
        self._pending_early_stop_echoes: list[str] = []
        self._inflight_triggers: set[asyncio.Task[Any]] = set()
        self._bg_tasks: set[asyncio.Task[Any]] = set()

    def dispatch_early_stop(
        self,
        utterance_text: str,
        *,
        source: str = "utterance_stop",
    ) -> asyncio.Task[StopResult]:
        """Fire an immediate background arm+Reachy stop from on_user_utterance.

        Contract v1.5 §8 & B13:
        - Never wait for BaseApp's slv.abort() (which can hang indefinitely).
        - Deduplicate repeated broadcasts for the same utterance (mid-utterance
          ASR segments + final + downstream on_user_stop_intent / ShowroomMode).
        - Increment _stop_generation synchronously so any in-flight trigger
          sees the stop immediately, while any LATER trigger starts with the
          newer generation and is never mis-stopped by this stop.
        """
        norm = normalize_phrase(utterance_text)
        if (
            self._active_early_stop_task is not None
            and self._active_early_stop_epoch == self._trigger_epoch
        ):
            if norm and norm not in self._pending_early_stop_echoes:
                self._pending_early_stop_echoes.append(norm)
            return self._active_early_stop_task

        self._stop_generation += 1
        self._active_early_stop_epoch = self._trigger_epoch
        if norm:
            self._pending_early_stop_echoes.append(norm)
        task: asyncio.Task[StopResult] = self._track_bg(
            self.stop(
                source=source,
                cancel_dialogue=False,
                _increment_generation=False,
            ),
            name=f"showroom-early-stop-{source}",
        )
        self._active_early_stop_task = task
        return task

    def consume_early_stop(
        self,
        utterance_text: str = "",
    ) -> tuple[bool, asyncio.Task[StopResult] | None]:
        """Check whether an early stop already handled *utterance_text*.

        Returns (already_handled, task_to_await_or_None):
        - If an active early stop belongs to the current trigger epoch, clears
          and returns (True, task).
        - If a delayed downstream echo arrives AFTER a newer trigger started,
          matches and pops from `_pending_early_stop_echoes` and returns
          (True, None) so the stale echo NEVER mis-stops the new action.
        - Otherwise returns (False, None) so the caller issues a fresh stop().
        """
        norm = normalize_phrase(utterance_text)
        if (
            self._active_early_stop_task is not None
            and self._active_early_stop_epoch == self._trigger_epoch
        ):
            task = self._active_early_stop_task
            self._active_early_stop_task = None
            self._active_early_stop_epoch = None
            if norm and norm in self._pending_early_stop_echoes:
                self._pending_early_stop_echoes.remove(norm)
            elif self._pending_early_stop_echoes:
                self._pending_early_stop_echoes.clear()
            return True, task

        if norm and norm in self._pending_early_stop_echoes:
            self._pending_early_stop_echoes.remove(norm)
            return True, None
        return False, None

    def clear_active_early_stop(self) -> None:
        """Reset active utterance early-stop slot on non-stop finalization."""
        self._active_early_stop_task = None
        self._active_early_stop_epoch = None
        self._pending_early_stop_echoes.clear()

    def cancel_dialogue_best_effort(self) -> None:
        """Abort TTS / audio / LLM turn in bounded background tasks without re-stopping arm."""
        if self.app is None:
            return
        current = asyncio.current_task()
        llm_task = getattr(self.app, "_llm_turn_task", None)
        if llm_task is not None and llm_task is not current and not llm_task.done():
            llm_task.cancel()

            async def _await_cancelled_llm(t: asyncio.Task[Any]) -> None:
                try:
                    await asyncio.wait_for(asyncio.shield(t), timeout=self._cleanup_timeout_s)
                except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                    pass

            self._track_bg(_await_cancelled_llm(llm_task), name="showroom-stop-llm")

        slv = getattr(self.app, "slv", None)
        abort_fn = getattr(slv, "abort", None)
        if callable(abort_fn):
            self._track_bg(
                self._safe_call(abort_fn(), "slv.abort", timeout_s=self._cleanup_timeout_s),
                name="showroom-stop-slv",
            )

        audio = getattr(self.app, "audio", None)
        stop_pb = getattr(audio, "stop_playback", None)
        if callable(stop_pb):
            self._track_bg(
                self._safe_call(
                    stop_pb(), "audio.stop_playback", timeout_s=self._cleanup_timeout_s
                ),
                name="showroom-stop-audio",
            )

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
                self.config.replies.stop_failed,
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

        return resp, attempts, False, False, any_attempt_uncertain

    async def trigger(
        self,
        action_key: str,
        *,
        source: str = "voice",
        ctx: Any = None,
        speak: bool = True,
    ) -> TriggerResult:
        """Trigger a configured arm action through the shared service."""
        request_id = self._uuid_factory()
        action_cfg = self.config.actions.get(action_key)
        if action_cfg is None:
            reply = self.config.replies.for_error_code("UNKNOWN_ACTION")
            if speak:
                await self._speak_text(reply, ctx=ctx, best_effort=(ctx is None))
            return TriggerResult(
                ok=False,
                started=False,
                action=action_key,
                request_id=request_id,
                http_status=404,
                code="UNKNOWN_ACTION",
                spoken_text=reply if speak else "",
                attempts=0,
            )

        # New trigger starts a fresh epoch so any subsequent voice stop is never
        # deduped against an earlier turn's stop (while stale echoes remain tracked).
        self._trigger_epoch += 1
        self._active_early_stop_task = None
        self._active_early_stop_epoch = None

        stop_gen = self._stop_generation
        http_task = asyncio.create_task(
            self._execute_trigger_http(action_key, request_id, stop_gen),
            name=f"showroom-trigger-{action_key}",
        )
        self._inflight_triggers.add(http_task)
        http_task.add_done_callback(self._inflight_triggers.discard)

        resp, attempts, cancelled_by_stop, compensated_stop, any_attempt_uncertain = await asyncio.shield(http_task)

        if cancelled_by_stop or self._stop_generation != stop_gen:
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
            self._notify_reachy_arm_started(
                resp.expected_duration_s,
                run_id=resp.run_id,
            )
            reply = action_cfg.start
            if speak:
                await self._speak_text(reply, ctx=ctx, best_effort=(ctx is None))
            return TriggerResult(
                ok=True,
                started=True,
                action=action_key,
                request_id=request_id,
                http_status=202,
                run_id=resp.run_id,
                status="running",
                expected_duration_s=resp.expected_duration_s,
                spoken_text=reply if speak else "",
                attempts=attempts,
            )

        # Determine honest non-started reply.
        if resp.http_status in (401, 403):
            logger.error(
                "arm auth error on trigger: status=%s code=%r action=%s request_id=%s source=%s",
                resp.http_status,
                resp.code,
                action_key,
                request_id,
                source,
            )
            reply = self.config.replies.auth_error
            code = resp.code or ("UNAUTHORIZED" if resp.http_status == 401 else "FORBIDDEN")
        elif resp.http_status == 202 and resp.status == "stopped":
            reply = self.config.replies.stopped
            code = "STOPPED"
        elif resp.error_kind in ("timeout", "disconnected") or (
            any_attempt_uncertain and resp.error_kind in ("connect_refused", "connect_timeout")
        ):
            # Connection drop/reset or read timeout: request may have reached arm.
            # Report honestly as uncertain (NOT "offline").
            reply = self.config.replies.timeout
            code = "TIMEOUT" if resp.error_kind == "timeout" else "UNCERTAIN_TRANSPORT"
        elif resp.error_kind in ("connect_refused", "connect_timeout"):
            reply = self.config.replies.ARM_OFFLINE
            code = "ARM_OFFLINE"
        elif resp.error_kind == "invalid_json":
            reply = self.config.replies.unknown
            code = "INVALID_RESPONSE"
        elif resp.http_status == 202:
            # 202 with unexpected/missing status != "running" — NEVER claim started!
            logger.warning(
                "arm trigger returned 202 with non-running status=%r run_id=%r",
                resp.status,
                resp.run_id,
            )
            reply = self.config.replies.unknown
            code = "UNEXPECTED_STATUS"
        else:
            code = resp.code
            reply = self.config.replies.for_error_code(code)

        if speak:
            await self._speak_text(reply, ctx=ctx, best_effort=(ctx is None))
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
            spoken_text=reply if speak else "",
            attempts=attempts,
        )

    async def stop(
        self,
        *,
        source: str = "voice",
        ctx: Any = None,
        cancel_dialogue: bool = True,
        _increment_generation: bool = True,
    ) -> StopResult:
        """Stop cascade: send arm stop FIRST without waiting for TTS/LLM/Reachy."""
        if _increment_generation:
            self._stop_generation += 1

        # 1. Dispatch arm stop FIRST, before touching TTS, LLM, or Reachy.
        arm_stop_task: asyncio.Task[ArmStopResponse] = asyncio.create_task(
            self.arm_client.stop(timeout_s=self.config.arm.stop_timeout_s),
            name=f"showroom-arm-stop-{source}",
        )
        # Yield once so arm_stop_task enters ArmClient.stop() before any side-effect tasks run.
        await asyncio.sleep(0)

        # 2. Fire concurrent, bounded cleanup tasks (NEVER block arm stop or stop() return).
        cleanup_tasks: list[asyncio.Task[Any]] = []

        if cancel_dialogue and self.app is not None:
            current = asyncio.current_task()
            llm_task = getattr(self.app, "_llm_turn_task", None)
            if llm_task is not None and llm_task is not current and not llm_task.done():
                llm_task.cancel()

                async def _await_cancelled_llm(t: asyncio.Task[Any]) -> None:
                    try:
                        await asyncio.wait_for(asyncio.shield(t), timeout=self._cleanup_timeout_s)
                    except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                        pass

                cleanup_tasks.append(
                    self._track_bg(_await_cancelled_llm(llm_task), name="showroom-stop-llm")
                )

            slv = getattr(self.app, "slv", None)
            abort_fn = getattr(slv, "abort", None)
            if callable(abort_fn):
                cleanup_tasks.append(
                    self._track_bg(
                        self._safe_call(abort_fn(), "slv.abort", timeout_s=self._cleanup_timeout_s),
                        name="showroom-stop-slv",
                    )
                )

            audio = getattr(self.app, "audio", None)
            stop_pb = getattr(audio, "stop_playback", None)
            if callable(stop_pb):
                cleanup_tasks.append(
                    self._track_bg(
                        self._safe_call(
                            stop_pb(), "audio.stop_playback", timeout_s=self._cleanup_timeout_s
                        ),
                        name="showroom-stop-audio",
                    )
                )

        if self.reachy is not None:
            reachy_stop = getattr(self.reachy, "stop_motion", None)
            if callable(reachy_stop):
                cleanup_tasks.append(
                    self._track_bg(
                        self._safe_call(
                            reachy_stop(), "reachy.stop_motion", timeout_s=self._cleanup_timeout_s
                        ),
                        name="showroom-stop-reachy",
                    )
                )

        # 3. Await ONLY the arm stop request (bounded <= 2.0s).
        arm_res = await arm_stop_task

        # Let fast local cleanup tasks finish a tick without blocking on any hung dependency.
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
            spoken = self.config.replies.stop_failed
            await self._speak_text(spoken, ctx=ctx, rearm_audio=True, best_effort=True)

        return StopResult(
            ok=arm_res.ok,
            source=source,
            http_status=arm_res.http_status,
            spoken_text=spoken,
            error_kind=arm_res.error_kind,
        )

    async def close(self) -> None:
        """Cancel and await any pending background/in-flight tasks on shutdown."""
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
