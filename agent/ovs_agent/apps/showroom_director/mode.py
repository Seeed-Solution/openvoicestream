"""ShowroomMode: deterministic voice routing mode for showroom_director."""
from __future__ import annotations

import asyncio
import logging
from types import MappingProxyType
from typing import Any

from ovs_agent.app_mode import AppMode, ModeContext
from ovs_agent.llm.noop import NoopLLM

from .catalog import ActionSnapshot
from .config import ShowroomConfig, locked_reply_language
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
        snapshot_provider: Any = None,
    ) -> None:
        self.router = router
        self.service = service
        self.config = config
        self._on_silent_turn = on_silent_turn
        self._snapshot_provider = snapshot_provider
        self._static_snapshot = ActionSnapshot(
            source="yaml",
            revision=None,
            actions=MappingProxyType(dict(config.actions)),
            router=router,
            rejected=(),
        )
        self._hint_spoken_this_wake: bool = False

    def _current_snapshot(self) -> ActionSnapshot:
        provider = self._snapshot_provider
        if provider is not None:
            current = getattr(provider, "current", None)
            if callable(current):
                return current()
            if callable(provider):
                return provider()
        return self._static_snapshot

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

        locked = locked_reply_language(getattr(ctx, "config", None))
        if isinstance(getattr(ctx, "llm", None), NoopLLM) or (
            cfg is not None and not str(getattr(cfg, "llm_base_url", "") or "").strip()
        ):
            logger.info("LLM not configured; speaking fixed showroom fallback")
            fallback_text = self.config.reply_text("llm_unavailable", utterance=text, locked_language=locked)
            self.service.record_spoken_text(fallback_text)
            await ctx.speak(fallback_text)
            return

        try:
            options = {}
            if isinstance(ctx, ModeContext):
                # Showroom has no tool messages. Keep room for the incoming pair.
                turns = int((cfg.metadata or {}).get("max_history_turns", 5))
                keep = 2 * (max(4, min(6, turns)) - 1)
                history = ctx.session.history
                if len(history) > keep:
                    del history[:-keep]
                    ctx.session.prefix_cache_warmed = False
                if locked:
                    rule = "Reply only in English." if locked == "en" else "请只用中文回答。"
                    options["system_prompt_override"] = ctx._resolve_system_prompt(None) + "\n" + rule
            lease = getattr(getattr(self.service, "app", None), "dialogue_client", None)
            if callable(lease):
                async with lease(ctx.llm):
                    await ctx.run_default_dialogue_turn(text, **options)
            else:
                await ctx.run_default_dialogue_turn(text, **options)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # Provider errors can include echoed Authorization headers.
            logger.warning("LLM dialogue failed (%s); speaking fallback", type(exc).__name__)
            fallback_text = self.config.reply_text("llm_unavailable", utterance=text, locked_language=locked)
            self.service.record_spoken_text(fallback_text)
            await ctx.speak(fallback_text)

    async def on_user_utterance(self, ctx: ModeContext, text: str) -> None:
        snapshot = self._current_snapshot()
        decision = snapshot.router.route(text)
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
            self.service.record_route("STOP", None, text)
            res = await self.service.finalize_utterance_stop(
                text,
                source="voice_mode",
                ctx=ctx,
                cancel_dialogue=True,
            )
            if res is None or not res.spoken_text:
                self._restore_idle_if_silent()
            return

        self.service.clear_active_early_stop()

        # P0 #1: Drop assistant's own TTS echo silently so it never triggers
        # actions, hints, or a self-dialogue loop. (STOP already ran above.)
        if self.service.is_own_tts_echo(text):
            logger.info("showroom mode: ignoring own TTS echo %r", text)
            self._restore_idle_if_silent()
            return

        if decision.kind == RouteKind.AMBIGUOUS:
            self.service.record_route("AMBIGUOUS", None, text)
            ambiguous_text = self.config.reply_text(
                "ambiguous",
                utterance=text,
                locked_language=locked_reply_language(getattr(ctx, "config", None)),
            )
            self.service.record_spoken_text(ambiguous_text)
            await ctx.speak(ambiguous_text)
            return

        if decision.kind == RouteKind.ACTION and decision.action_key is not None:
            self.service.record_route("ACTION", decision.action_key, text)
            res = await self.service.trigger(
                decision.action_key,
                source="voice_mode",
                ctx=ctx,
                speak=True,
                snapshot=snapshot,
                utterance=text,
            )
            if not res.spoken_text:
                self._restore_idle_if_silent()
            return

        self.service.record_route(
            "BLOCKED" if decision.kind == RouteKind.BLOCKED else "UNKNOWN",
            None,
            text,
        )

        # BLOCKED (negation/question/reported speech) or CHAT ->
        # Action-only mode (dialogue_enabled=False): never call LLM; speak fixed
        # hint at most once per wake, then stay silent on subsequent non-commands.
        if not self.config.dialogue_enabled:
            if not self._hint_spoken_this_wake:
                self._hint_spoken_this_wake = True
                hint_text = self.config.reply_text(
                    "action_only_hint",
                    utterance=text,
                    locked_language=locked_reply_language(getattr(ctx, "config", None)),
                )
                self.service.record_spoken_text(hint_text)
                await ctx.speak(hint_text)
            else:
                logger.info("action-only mode: hint already spoken this wake; staying silent")
                self._restore_idle_if_silent()
            return

        # dialogue_enabled=True -> normal dialogue turn with LLM-unavailable fallback.
        self.service.record_route_kind("chat", text=text)
        await self._run_dialogue_with_fallback(ctx, text)


__all__ = ["ShowroomMode"]
