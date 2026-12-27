"""Arm action catalog sync (contract v1.6 §10.1–§10.3).

Polls the arm's `GET /api/catalog`, merges catalog invocations with YAML
fallbacks, validates each catalog action with the same safety rules as the
YAML path (rejecting only bad actions), and atomically swaps an immutable
action snapshot (actions + router). One utterance routes, looks up, and
speaks from the same snapshot.
"""
from __future__ import annotations

import asyncio
from collections import defaultdict
from dataclasses import dataclass
import logging
import time
from types import MappingProxyType
from typing import Any, Iterable, Mapping

from .arm_client import ArmClient, CATALOG_MAX_ACTIONS
from .config import (
    ACTION_KEY_RE,
    ActionConfig,
    ShowroomConfig,
    iter_spoken_fragments,
    normalize_phrase,
    parse_action_config,
    spoken_text_entries,
)
from .router import RouteKind, ShowroomRouter

logger = logging.getLogger(__name__)


class CatalogInvalidResponse(ValueError):
    """Raised when the catalog response envelope/structure is unusable."""


@dataclass(frozen=True)
class ActionSnapshot:
    """Immutable view of the active action set plus its router."""

    source: str  # "yaml" | "catalog"
    revision: str | None
    actions: Mapping[str, ActionConfig]
    router: ShowroomRouter
    rejected: tuple[tuple[str, str], ...] = ()


def build_yaml_snapshot(
    config: ShowroomConfig, *, wake_phrases: Iterable[str] = ()
) -> ActionSnapshot:
    actions = dict(sorted(config.actions.items()))
    router = ShowroomRouter(
        actions,
        stop_phrases=config.stop_phrases,
        wake_phrases=wake_phrases,
    )
    return ActionSnapshot(
        source="yaml",
        revision=None,
        actions=MappingProxyType(actions),
        router=router,
        rejected=(),
    )


def _parse_catalog_envelope(data: Any) -> tuple[str, list[tuple[str, Any]]]:
    """Validate top-level structure; malformed envelope invalidates the whole response."""
    if not isinstance(data, dict):
        raise CatalogInvalidResponse("response must be a JSON object")
    revision = data.get("revision")
    if not isinstance(revision, str) or not revision.strip():
        raise CatalogInvalidResponse("missing or invalid revision")
    raw_actions = data.get("actions")
    if not isinstance(raw_actions, list):
        raise CatalogInvalidResponse("actions must be a list")
    if len(raw_actions) > CATALOG_MAX_ACTIONS:
        raise CatalogInvalidResponse(
            f"too many actions ({len(raw_actions)} > {CATALOG_MAX_ACTIONS})"
        )
    items: list[tuple[str, Any]] = []
    seen_keys: set[str] = set()
    for idx, item in enumerate(raw_actions):
        if not isinstance(item, dict):
            raise CatalogInvalidResponse(f"actions[{idx}] must be an object")
        key = item.get("key")
        if not isinstance(key, str) or not key:
            raise CatalogInvalidResponse(f"actions[{idx}].key must be a non-empty string")
        if key in seen_keys:
            raise CatalogInvalidResponse(f"duplicate action key {key!r}")
        seen_keys.add(key)
        items.append((key, item.get("invocation")))
    return revision, items


def _dedupe_reasons(reasons: Mapping[str, list[str]]) -> dict[str, list[str]]:
    deduped: dict[str, list[str]] = {}
    for key, items in reasons.items():
        seen: set[str] = set()
        unique: list[str] = []
        for item in items:
            if item not in seen:
                seen.add(item)
                unique.append(item)
        if unique:
            deduped[key] = unique
    return deduped


def _compute_intrinsic_rejections(
    candidates: Mapping[str, ActionConfig],
    *,
    stop_phrases: Iterable[str],
    wake_phrases: Iterable[str],
    replies_cfg: Any,
) -> dict[str, list[str]]:
    """Checks that do not depend on other actions' whitelist grammar.

    Run before set-dependent route checks so one bad action (e.g. a
    single-character phrase that is a substring of a valid action's phrase)
    cannot drag the valid action down with it.
    """
    reasons: dict[str, list[str]] = defaultdict(list)
    if not candidates:
        return {}

    router = ShowroomRouter(
        candidates,
        stop_phrases=stop_phrases,
        wake_phrases=wake_phrases,
    )

    for key, cfg in candidates.items():
        for raw_p in cfg.phrases:
            norm = normalize_phrase(raw_p)
            if len(norm) < 2:
                reasons[key].append(
                    f"phrase {raw_p!r} is shorter than 2 characters after normalization"
                )
            decision = router.route(raw_p)
            if decision.kind == RouteKind.STOP:
                reasons[key].append(
                    f"phrase {raw_p!r} routes to STOP (matched={decision.matched_phrase!r})"
                )

    # Fixed replies must not contain any action phrase.
    for field_path, spoken_text in spoken_text_entries({}, replies_cfg):
        norm_spoken = normalize_phrase(spoken_text)
        for key, cfg in candidates.items():
            for raw_p in cfg.phrases:
                np = normalize_phrase(raw_p)
                if np and np in norm_spoken:
                    reasons[key].append(
                        f"fixed reply {field_path} ({spoken_text!r}) contains action phrase "
                        f"{raw_p!r} from action {key!r} (self-trigger risk)"
                    )

    return _dedupe_reasons(reasons)


def _compute_set_rejections(
    candidates: Mapping[str, ActionConfig],
    *,
    stop_phrases: Iterable[str],
    wake_phrases: Iterable[str],
    replies_cfg: Any,
) -> dict[str, list[str]]:
    """Set-dependent checks: phrase grammar route, start lines, reply slices."""
    reasons: dict[str, list[str]] = defaultdict(list)
    if not candidates:
        return {}
    # Duplicate normalized phrases across actions -> reject every owner.
    norm_owners: dict[str, set[str]] = defaultdict(set)
    for key, cfg in candidates.items():
        for raw_p in cfg.phrases:
            norm = normalize_phrase(raw_p)
            if norm:
                norm_owners[norm].add(key)
    for norm, owners in sorted(norm_owners.items()):
        if len(owners) > 1:
            ordered = sorted(owners)
            for key in ordered:
                others = ", ".join(k for k in ordered if k != key)
                reasons[key].append(
                    f"duplicate phrase {norm!r} is also used by action(s) {others}"
                )

    # Overlapping (substring) phrases across actions are mutually conflicting:
    # reject both owners so the outcome is independent of catalog order.
    ordered_keys = sorted(candidates)
    for i, key_a in enumerate(ordered_keys):
        norms_a = {normalize_phrase(p) for p in candidates[key_a].phrases}
        for key_b in ordered_keys[i + 1 :]:
            norms_b = {normalize_phrase(p) for p in candidates[key_b].phrases}
            overlap = any(
                pa and pb and pa != pb and (pa in pb or pb in pa)
                for pa in norms_a
                for pb in norms_b
            )
            if overlap:
                reasons[key_a].append(
                    f"phrase overlaps with action {key_b!r} (conflict)"
                )
                reasons[key_b].append(
                    f"phrase overlaps with action {key_a!r} (conflict)"
                )

    router = ShowroomRouter(
        candidates,
        stop_phrases=stop_phrases,
        wake_phrases=wake_phrases,
    )

    for key, cfg in candidates.items():
        for raw_p in cfg.phrases:
            decision = router.route(raw_p)
            if decision.kind == RouteKind.STOP:
                reasons[key].append(
                    f"phrase {raw_p!r} routes to STOP (matched={decision.matched_phrase!r})"
                )
            elif decision.kind != RouteKind.ACTION or decision.action_key != key:
                reasons[key].append(
                    f"phrase {raw_p!r} routes to {decision.kind.value.upper()} "
                    f"instead of action {key!r} (matched={decision.matched_phrase!r})"
                )

        if not cfg.start:
            continue
        norm_start = normalize_phrase(cfg.start)
        for other_key, other_cfg in candidates.items():
            for raw_p in other_cfg.phrases:
                np = normalize_phrase(raw_p)
                if np and np in norm_start:
                    reasons[key].append(
                        f"start {cfg.start!r} contains action phrase {raw_p!r} "
                        f"from action {other_key!r} (self-trigger risk)"
                    )
        for slice_kind, fragment in iter_spoken_fragments(cfg.start):
            decision = router.route(fragment)
            if decision.kind in (RouteKind.STOP, RouteKind.ACTION):
                reasons[key].append(
                    f"start {cfg.start!r} self-trigger risk: {slice_kind} {fragment!r} "
                    f"routes to {decision.kind.value.upper()} "
                    f"(matched={decision.matched_phrase!r})"
                )
                break

    # Fixed replies: prefix/suffix slices must not route to an action.
    for field_path, spoken_text in spoken_text_entries({}, replies_cfg):
        for slice_kind, fragment in iter_spoken_fragments(spoken_text):
            decision = router.route(fragment)
            if decision.kind == RouteKind.ACTION and decision.action_key:
                reasons[decision.action_key].append(
                    f"fixed reply {field_path} ({spoken_text!r}) self-trigger risk: "
                    f"{slice_kind} {fragment!r} routes to ACTION "
                    f"(matched={decision.matched_phrase!r})"
                )
    return _dedupe_reasons(reasons)


def build_catalog_snapshot(
    config: ShowroomConfig,
    raw_data: Any,
    *,
    wake_phrases: Iterable[str] = (),
) -> ActionSnapshot:
    """Parse, merge, validate, and build a catalog snapshot.

    Raises CatalogInvalidResponse when the envelope is malformed; individual
    bad actions are reported in snapshot.rejected and excluded from active.
    """
    revision, items = _parse_catalog_envelope(raw_data)
    rejected: dict[str, str] = {}
    candidates: dict[str, ActionConfig] = {}

    for key, invocation in items:
        if not ACTION_KEY_RE.match(key):
            rejected[key] = (
                f"invalid action key {key!r}: must match {ACTION_KEY_RE.pattern}"
            )
            continue
        if invocation is None:
            yaml_cfg = config.actions.get(key)
            if yaml_cfg is not None:
                candidates[key] = yaml_cfg
            else:
                # Button-only action (no voice phrases, nothing to speak).
                candidates[key] = ActionConfig(key=key, phrases=(), start="", objects=())
            continue
        if not isinstance(invocation, Mapping):
            rejected[key] = "invocation must be an object or null"
            continue
        try:
            candidates[key] = parse_action_config(key, invocation, path="catalog.actions")
        except ValueError as exc:
            rejected[key] = str(exc)

    # Iterative simultaneous rejection; once rejected an action never returns.
    while candidates:
        intrinsic = _compute_intrinsic_rejections(
            candidates,
            stop_phrases=config.stop_phrases,
            wake_phrases=wake_phrases,
            replies_cfg=config.replies,
        )
        if intrinsic:
            for key, rs in intrinsic.items():
                if key in candidates:
                    rejected[key] = "; ".join(rs)
                    candidates.pop(key)
            continue
        set_reasons = _compute_set_rejections(
            candidates,
            stop_phrases=config.stop_phrases,
            wake_phrases=wake_phrases,
            replies_cfg=config.replies,
        )
        if not set_reasons:
            break
        for key, rs in set_reasons.items():
            if key in candidates:
                rejected[key] = "; ".join(rs)
                candidates.pop(key)

    accepted = dict(sorted(candidates.items()))
    router = ShowroomRouter(
        accepted,
        stop_phrases=config.stop_phrases,
        wake_phrases=wake_phrases,
    )
    return ActionSnapshot(
        source="catalog",
        revision=revision,
        actions=MappingProxyType(accepted),
        router=router,
        rejected=tuple(sorted(rejected.items())),
    )


class CatalogSync:
    """Owns the current action snapshot and the background catalog poller."""

    def __init__(
        self,
        config: ShowroomConfig,
        arm_client: ArmClient,
        *,
        wake_phrases: Iterable[str] = (),
    ) -> None:
        self.config = config
        self.arm_client = arm_client
        self._wake_phrases = tuple(wake_phrases)
        self._snapshot: ActionSnapshot = build_yaml_snapshot(
            config, wake_phrases=self._wake_phrases
        )
        self._last_sync_ok: bool | None = None
        self._last_sync_at: float | None = None
        self._failing_sig: tuple[str, str | None, int | None] | None = None
        self._last_logged_revision: str | None = None
        self._task: asyncio.Task[Any] | None = None
        self._stop_event: asyncio.Event | None = None
        self._sync_lock = asyncio.Lock()
        self._poll_interval_s = float(config.arm.catalog_poll_s)

    # ── snapshot access ─────────────────────────────────────────────

    def current(self) -> ActionSnapshot:
        return self._snapshot

    def status(self) -> dict[str, Any]:
        snap = self._snapshot
        now = time.monotonic()
        age: float | None = None
        if self._last_sync_at is not None:
            age = max(0.0, now - self._last_sync_at)
        return {
            "source": snap.source,
            "revision": snap.revision,
            "last_sync_ok": self._last_sync_ok,
            "last_sync_age_s": age,
            "active": [
                {"key": key, "phrases": list(cfg.phrases), "start": cfg.start}
                for key, cfg in sorted(snap.actions.items())
            ],
            "rejected": [
                {"key": key, "reason": reason} for key, reason in snap.rejected
            ],
        }

    # ── sync ────────────────────────────────────────────────────────

    def _record_failure(
        self,
        error_kind: str,
        detail: str | None,
        http_status: int | None = None,
    ) -> bool:
        self._last_sync_ok = False
        sig = (error_kind, detail, http_status)
        if self._failing_sig != sig:
            status_part = f" status={http_status}" if http_status is not None else ""
            logger.warning(
                "catalog sync failed (%s%s): %s; keeping last valid action set "
                "(source=%s revision=%s)",
                error_kind,
                status_part,
                detail or "no detail",
                self._snapshot.source,
                self._snapshot.revision,
            )
            self._failing_sig = sig
        return False

    def _record_success(self, snapshot: ActionSnapshot, *, rebuilt: bool) -> None:
        was_failing = self._failing_sig is not None
        self._failing_sig = None
        self._last_sync_ok = True
        self._snapshot = snapshot
        self._last_sync_at = time.monotonic()
        if not rebuilt and not was_failing:
            return
        if rebuilt and (was_failing or snapshot.revision != self._last_logged_revision):
            logger.info(
                "catalog sync %s: revision=%s active=%d rejected=%d",
                "recovered" if was_failing else "applied",
                snapshot.revision,
                len(snapshot.actions),
                len(snapshot.rejected),
            )
            if snapshot.rejected:
                summary = "; ".join(
                    f"{k}: {reason}" for k, reason in snapshot.rejected
                )
                logger.warning("catalog rejected action(s): %s", summary)
            self._last_logged_revision = snapshot.revision
        elif was_failing:
            logger.info(
                "catalog sync recovered: revision=%s unchanged",
                snapshot.revision,
            )

    async def sync_once(self) -> bool:
        """Perform one catalog poll/apply cycle. Never raises on bad arm data."""
        if not self.config.arm.catalog_sync:
            return False
        async with self._sync_lock:
            try:
                etag = (
                    self._snapshot.revision
                    if self._snapshot.source == "catalog"
                    else None
                )
                resp = await self.arm_client.get_catalog(etag=etag)
                if not resp.ok:
                    return self._record_failure(
                        resp.error_kind or "error",
                        resp.error_detail,
                        resp.http_status,
                    )
                if resp.not_modified:
                    self._last_sync_at = time.monotonic()
                    self._record_success(self._snapshot, rebuilt=False)
                    return True
                try:
                    revision, _items = _parse_catalog_envelope(resp.data)
                except CatalogInvalidResponse as exc:
                    return self._record_failure(
                        "invalid_response", str(exc), resp.http_status
                    )
                if (
                    self._snapshot.source == "catalog"
                    and revision == self._snapshot.revision
                ):
                    # Revision unchanged -> do not rebuild snapshot/router.
                    self._record_success(self._snapshot, rebuilt=False)
                    return True
                try:
                    new_snapshot = build_catalog_snapshot(
                        self.config,
                        resp.data,
                        wake_phrases=self._wake_phrases,
                    )
                except CatalogInvalidResponse as exc:
                    return self._record_failure(
                        "invalid_response", str(exc), resp.http_status
                    )
                self._record_success(new_snapshot, rebuilt=True)
                return True
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # pragma: no cover - defensive
                return self._record_failure("internal_error", type(exc).__name__)

    async def _poll_loop(self) -> None:
        while True:
            try:
                await self.sync_once()
            except asyncio.CancelledError:
                raise
            except Exception:  # pragma: no cover - defensive
                logger.warning("catalog sync loop error", exc_info=True)
            stop_event = self._stop_event
            if stop_event is None:
                return
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=self._poll_interval_s)
                return
            except asyncio.TimeoutError:
                continue

    def start(self) -> None:
        """Start the background poller (no-op when catalog_sync is disabled)."""
        if not self.config.arm.catalog_sync:
            return
        if self._task is not None and not self._task.done():
            return
        self._stop_event = asyncio.Event()
        self._task = asyncio.create_task(self._poll_loop(), name="showroom-catalog-sync")

    async def stop(self) -> None:
        """Cancel and await the poller cleanly."""
        if self._stop_event is not None:
            self._stop_event.set()
        task = self._task
        self._task = None
        if task is None:
            return
        if not task.done():
            task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception:  # pragma: no cover - defensive
            logger.debug("catalog sync task ended with error", exc_info=True)


__all__ = [
    "ActionSnapshot",
    "CatalogInvalidResponse",
    "CatalogSync",
    "build_catalog_snapshot",
    "build_yaml_snapshot",
]
