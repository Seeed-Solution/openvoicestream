"""ShowroomMode: deterministic voice routing mode for showroom_director."""
from __future__ import annotations

import asyncio
import logging
from typing import Any

from ovs_agent.app_mode import AppMode, LLMTimeoutError, ModeContext
from ovs_agent.llm.noop import NoopLLM
from ovs_agent.plugins.llm_availability import LLMUnavailable

from .config import ShowroomConfig
from .router import RouteKind, ShowroomRouter
from .service import ShowroomService

logger = logging.getLogger(__name__)


class ShowroomMode(AppMode):
    """Single deterministic mode for showroom_director.

    Routes normalized final utterances through ShowroomRouter first:
      1. STOP      -> ShowroomService.stop (arm stop first, cancel dialogue/Reachy)
      2. BLOCKED   -> fallback to default LLM dialogue (0 arm triggers)
      3. AMBIGUOUS -> ask visitor to clarify (0 arm triggers, no LLM call)
      4. ACTION    -> ShowroomService.trigger (0 LLM calls)
      5. CHAT      -> default LLM dialogue; fixed reply when LLM is unavailable
    """

    name = "showroom"
    display_name = "Showroom Director"
    icon = "🤖"
    description = "Deterministic showroom arm control with optional chat fallback."
    produces_tts = True

    def __init__(
        self,
        router: ShowroomRouter,
        service: ShowroomService,
        config: ShowroomConfig,
        *,
        on_silent_turn: Any = None,
    ) -> None:
        self.router = router
        self.service = service
        self.config = config
        self._on_silent_turn = on_silent_turn
        self._hint_spoken_this_wake: bool = False

    def reset_wake_hint(self) -> None:
        """Reset per-wake hint budget (called on wake/sleep/mode enter)."""
        self._hint_spoken_this_wake = False

    async def enter(self, ctx: ModeContext) -> None:  # noqa: ARG002
        self.reset_wake_hint()

    def _restore_idle_if_silent(self) -> None:
        if callable(self._on_silent_turn):
            try:
                self._on_silent_turn()
            except Exception:
                logger.debug("on_silent_turn callback failed", exc_info=True)

    async def _run_dialogue_with_fallback(self, ctx: ModeContext, text: str) -> None:
        """Run default dialogue turn; speak fixed fallback line if LLM is unavailable."""
        cfg = getattr(ctx, "config", None)
        if cfg is not None:
            sl_fn = getattr(cfg, "server_loop_enabled", None)
            if (callable(sl_fn) and sl_fn()) or bool(getattr(cfg, "server_loop", False)):
                raise RuntimeError("showroom_director forbids server-loop mode")

        if isinstance(getattr(ctx, "llm", None), NoopLLM) or (
            cfg is not None and not str(getattr(cfg, "llm_base_url", "") or "").strip()
        ):
            logger.info("LLM not configured; speaking fixed showroom fallback")
            await ctx.speak(self.config.replies.llm_unavailable)
            return

        try:
            await ctx.run_default_dialogue_turn(text)
        except asyncio.CancelledError:
            raise
        except (LLMUnavailable, LLMTimeoutError) as exc:
            logger.warning("LLM unavailable during showroom chat (%s); speaking fallback", exc)
            await ctx.speak(self.config.replies.llm_unavailable)
        except Exception as exc:
            # Any network/API/client error from the LLM backend degrades cleanly
            # to the fixed fallback line without breaking arm control.
            logger.warning(
                "LLM dialogue turn failed (%s: %s); speaking fallback",
                type(exc).__name__,
                exc,
            )
            await ctx.speak(self.config.replies.llm_unavailable)

    async def on_user_utterance(self, ctx: ModeContext, text: str) -> None:
        decision = self.router.route(text)
        logger.info(
            "showroom route: kind=%s action=%s reason=%s norm=%r",
            decision.kind.value,
            decision.action_key,
            decision.reason,
            decision.normalized,
        )

        if decision.kind == RouteKind.EMPTY:
            self.service.clear_active_early_stop()
            self._restore_idle_if_silent()
            return

        if decision.kind == RouteKind.STOP:
            already_handled, early_task = self.service.consume_early_stop(text)
            if already_handled:
                self.service.cancel_dialogue_best_effort()
                res = await early_task if early_task is not None else None
            else:
                res = await self.service.stop(source="voice_mode", ctx=ctx, cancel_dialogue=True)
            if res is None or not res.spoken_text:
                self._restore_idle_if_silent()
            return

        self.service.clear_active_early_stop()

        if decision.kind == RouteKind.AMBIGUOUS:
            await ctx.speak(self.config.replies.ambiguous)
            return

        if decision.kind == RouteKind.ACTION and decision.action_key is not None:
            res = await self.service.trigger(
                decision.action_key,
                source="voice_mode",
                ctx=ctx,
                speak=True,
            )
            if not res.spoken_text:
                self._restore_idle_if_silent()
            return

        # BLOCKED (negation/question/reported speech) or CHAT ->
        # Action-only mode (dialogue_enabled=False): never call LLM; speak fixed
        # hint at most once per wake, then stay silent on subsequent non-commands.
        if not self.config.dialogue_enabled:
            if not self._hint_spoken_this_wake:
                self._hint_spoken_this_wake = True
                await ctx.speak(self.config.replies.action_only_hint)
            else:
                logger.info("action-only mode: hint already spoken this wake; staying silent")
                self._restore_idle_if_silent()
            return

        # dialogue_enabled=True -> normal dialogue turn with LLM-unavailable fallback.
        await self._run_dialogue_with_fallback(ctx, text)


__all__ = ["ShowroomMode"]
