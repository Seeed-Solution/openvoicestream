"""Arm action catalog sync (contract v1.6 §10.1–§10.3).

Polls the arm's `GET /api/catalog`, merges catalog invocations with YAML
fallbacks, validates each catalog action with the same safety rules as the
YAML path (rejecting only bad actions), and atomically swaps an immutable
action snapshot (actions + router). One utterance routes, looks up, and
speaks from the same snapshot.

Safety invariants:
- Every phrase ever seen in this process (YAML, past catalogs, rejected
  actions) stays usable for "negation + phrase = STOP" even after the action
  is removed or rejected, while never triggering the action again.
- Validation runs in a worker thread so a large catalog cannot block stop.
"""
from __future__ import annotations

import asyncio
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
import logging
import time
from types import MappingProxyType
from typing import Any, Iterable, Mapping
import unicodedata

from .arm_client import ARM_AUTH_REQUIRED_HINT, ArmClient, CATALOG_MAX_ACTIONS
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

MAX_NEGATED_STOP_PHRASES = 2000
MAX_VALIDATION_ROUNDS = 64
MAX_VALIDATION_SECONDS = 4.0
CATALOG_MAX_PHRASES = 10
CATALOG_MAX_OBJECTS = 20
CATALOG_MAX_PHRASE_CHARS = 32
CATALOG_MAX_START_CHARS = 60
CATALOG_MAX_REVISION_CHARS = 128


class CatalogInvalidResponse(ValueError):
    """Raised when the catalog response envelope/structure is unusable."""


class CatalogValidationBudgetExceeded(RuntimeError):
    """Raised when catalog validation exhausts its time/round safety budget."""


@dataclass(frozen=True)
class ActionSnapshot:
    """Immutable view of the active action set plus its router."""

    source: str  # "yaml" | "catalog"
    revision: str | None
    actions: Mapping[str, ActionConfig]
    router: ShowroomRouter
    rejected: tuple[tuple[str, str], ...] = ()
    warnings: tuple[str, ...] = ()


def _normalized_phrase_list(*sources: Iterable[Any] | None) -> list[str]:
    """Normalize phrase sources, drop single-character/empty phrases, dedupe."""
    ordered: OrderedDict[str, None] = OrderedDict()
    for source in sources:
        if not source:
            continue
        for raw in source:
            if not isinstance(raw, str):
                continue
            norm = normalize_phrase(raw)
            if len(norm) >= 2:
                ordered[norm] = None
    return list(ordered.keys())


def _has_control_chars(text: str) -> bool:
    return any(unicodedata.category(ch) == "Cc" for ch in text)


def _catalog_item_phrases(items: Iterable[tuple[str, Any]]) -> list[str]:
    """Extract only contract-compliant catalog phrases for stop history.

    Historical stop phrases accept at most 10 compliant phrases per action
    (1..32 chars after stripping, no control characters); rejected actions
    therefore cannot grow the history beyond the cap.
    """
    phrases: list[str] = []
    for _key, invocation in items:
        if not isinstance(invocation, Mapping):
            continue
        raw_phrases = invocation.get("phrases")
        if not isinstance(raw_phrases, list):
            continue
        taken = 0
        for raw in raw_phrases:
            if taken >= CATALOG_MAX_PHRASES:
                break
            if not isinstance(raw, str) or _has_control_chars(raw):
                continue
            stripped = raw.strip()
            if not (1 <= len(stripped) <= CATALOG_MAX_PHRASE_CHARS):
                continue
            phrases.append(stripped)
            taken += 1
    return phrases


def _validate_catalog_invocation_limits(invocation: Mapping[str, Any]) -> None:
    """Contract §10.1 field limits (catalog only; YAML parsing is unchanged)."""
    raw_phrases = invocation.get("phrases")
    if not isinstance(raw_phrases, list) or not raw_phrases:
        raise ValueError("catalog.actions.phrases must be a non-empty list")
    if len(raw_phrases) > CATALOG_MAX_PHRASES:
        raise ValueError(
            f"catalog.actions.phrases has too many items "
            f"({len(raw_phrases)} > {CATALOG_MAX_PHRASES})"
        )
    for idx, raw in enumerate(raw_phrases):
        if not isinstance(raw, str):
            raise ValueError(f"catalog.actions.phrases[{idx}] must be a string")
        if _has_control_chars(raw):
            raise ValueError(
                f"catalog.actions.phrases[{idx}] must not contain control characters"
            )
        stripped = raw.strip()
        if not (1 <= len(stripped) <= CATALOG_MAX_PHRASE_CHARS):
            raise ValueError(
                f"catalog.actions.phrases[{idx}] length must be 1.."
                f"{CATALOG_MAX_PHRASE_CHARS} after stripping; got {len(stripped)}"
            )

    raw_objects = invocation.get("objects", [])
    if raw_objects is None:
        raw_objects = []
    if not isinstance(raw_objects, list):
        raise ValueError("catalog.actions.objects must be a list")
    if len(raw_objects) > CATALOG_MAX_OBJECTS:
        raise ValueError(
            f"catalog.actions.objects has too many items "
            f"({len(raw_objects)} > {CATALOG_MAX_OBJECTS})"
        )
    for idx, raw in enumerate(raw_objects):
        if not isinstance(raw, str):
            raise ValueError(f"catalog.actions.objects[{idx}] must be a string")
        if _has_control_chars(raw):
            raise ValueError(
                f"catalog.actions.objects[{idx}] must not contain control characters"
            )
        stripped = raw.strip()
        if not (1 <= len(stripped) <= CATALOG_MAX_PHRASE_CHARS):
            raise ValueError(
                f"catalog.actions.objects[{idx}] length must be 1.."
                f"{CATALOG_MAX_PHRASE_CHARS} after stripping; got {len(stripped)}"
            )

    raw_start = invocation.get("start")
    if raw_start is None:
        return
    if not isinstance(raw_start, str):
        raise ValueError("catalog.actions.start must be a string")
    if _has_control_chars(raw_start):
        raise ValueError("catalog.actions.start must not contain control characters")
    stripped_start = raw_start.strip()
    if len(stripped_start) > CATALOG_MAX_START_CHARS:
        raise ValueError(
            f"catalog.actions.start length must be 0..{CATALOG_MAX_START_CHARS} "
            f"after stripping; got {len(stripped_start)}"
        )


def build_yaml_snapshot(
    config: ShowroomConfig,
    *,
    wake_phrases: Iterable[str] = (),
    seen_phrases: Iterable[str] = (),
) -> ActionSnapshot:
    actions = dict(sorted(config.actions.items()))
    yaml_phrases = [p for cfg in config.actions.values() for p in cfg.phrases]
    neg_stop = _normalized_phrase_list(seen_phrases, yaml_phrases)
    router = ShowroomRouter(
        actions,
        stop_phrases=config.stop_phrases,
        wake_phrases=wake_phrases,
        negated_stop_phrases=neg_stop,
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
    if (
        not isinstance(revision, str)
        or not revision.strip()
        or len(revision) > CATALOG_MAX_REVISION_CHARS
        or '"' in revision
        or _has_control_chars(revision)
    ):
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


def _check_budget(deadline: float) -> None:
    if time.monotonic() > deadline:
        raise CatalogValidationBudgetExceeded("catalog validation budget exceeded")


def _phase_router(
    candidates: Mapping[str, ActionConfig],
    *,
    stop_phrases: Iterable[str],
    wake_phrases: Iterable[str],
    negated_stop_phrases: Iterable[str],
) -> ShowroomRouter:
    ordered = {key: candidates[key] for key in sorted(candidates)}
    return ShowroomRouter(
        ordered,
        stop_phrases=stop_phrases,
        wake_phrases=wake_phrases,
        negated_stop_phrases=negated_stop_phrases,
    )


def _conflict_description(
    raw_phrase: str,
    key: str,
    decision: Any,
    candidates: Mapping[str, ActionConfig],
) -> list[str]:
    norm_phrase = normalize_phrase(raw_phrase)
    conflicts: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for other_key in sorted(candidates):
        if other_key == key:
            continue
        for other_raw in candidates[other_key].phrases:
            other_norm = normalize_phrase(other_raw)
            if other_norm and other_norm in norm_phrase:
                pair = (other_key, other_raw)
                if pair not in seen:
                    seen.add(pair)
                    conflicts.append(pair)
    if not conflicts:
        for other_key in sorted(getattr(decision, "action_keys", ()) or ()):
            if other_key == key or other_key not in candidates:
                continue
            for other_raw in candidates[other_key].phrases:
                pair = (other_key, other_raw)
                if pair not in seen:
                    seen.add(pair)
                    conflicts.append(pair)
    return [
        f"action {ok!r} phrase {oraw!r}" for ok, oraw in conflicts
    ]


def _compute_independent_rejections(
    candidates: Mapping[str, ActionConfig],
    *,
    replies_cfg: Any,
    replies_zh_cfg: Any = None,
    replies_en_cfg: Any = None,
    deadline: float,
) -> dict[str, list[str]]:
    """Per-action checks with no dependence on other actions' routing."""
    reasons: dict[str, list[str]] = defaultdict(list)
    if not candidates:
        return {}

    for key in sorted(candidates):
        _check_budget(deadline)
        cfg = candidates[key]
        for raw_p in cfg.phrases:
            norm = normalize_phrase(raw_p)
            if len(norm) < 2:
                reasons[key].append(
                    f"phrase {raw_p!r} is shorter than 2 characters after normalization"
                )

    # Fixed replies must not contain any candidate action phrase (reject phrase owner only).
    for field_path, spoken_text in spoken_text_entries({}, replies_cfg, replies_zh_cfg, replies_en_cfg):
        _check_budget(deadline)
        norm_spoken = normalize_phrase(spoken_text)
        for key in sorted(candidates):
            cfg = candidates[key]
            for raw_p in cfg.phrases:
                np = normalize_phrase(raw_p)
                if np and np in norm_spoken:
                    reasons[key].append(
                        f"fixed reply {field_path} ({spoken_text!r}) contains action phrase "
                        f"{raw_p!r} from action {key!r} (self-trigger risk)"
                    )

    return _dedupe_reasons(reasons)


def _compute_phrase_rejections(
    candidates: Mapping[str, ActionConfig],
    *,
    stop_phrases: Iterable[str],
    wake_phrases: Iterable[str],
    history_stop_phrases: Iterable[str],
    deadline: float,
) -> dict[str, list[str]]:
    """Exact phrase duplicates + per-phrase route check.

    Validation routers only include stop phrases, wake phrases, and the
    currently-candidate action phrases. The sole use of historical phrases
    here is the exception where an action's *own* phrase still routes to
    STOP because of a historical phrase.
    """
    reasons: dict[str, list[str]] = defaultdict(list)
    if not candidates:
        return {}

    # Exact normalized duplicates: both/all owners are mutually conflicting.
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

    router = _phase_router(
        candidates,
        stop_phrases=stop_phrases,
        wake_phrases=wake_phrases,
        negated_stop_phrases=(),
    )
    history_router = _phase_router(
        candidates,
        stop_phrases=stop_phrases,
        wake_phrases=wake_phrases,
        negated_stop_phrases=history_stop_phrases,
    )
    for key in sorted(candidates):
        _check_budget(deadline)
        cfg = candidates[key]
        for raw_p in cfg.phrases:
            decision = router.route(raw_p)
            if decision.kind == RouteKind.STOP:
                reasons[key].append(
                    f"phrase {raw_p!r} routes to STOP (matched={decision.matched_phrase!r})"
                )
                continue
            history_decision = history_router.route(raw_p)
            if history_decision.kind == RouteKind.STOP:
                reasons[key].append(
                    f"phrase {raw_p!r} routes to STOP via historical phrase "
                    f"(matched={history_decision.matched_phrase!r})"
                )
                continue
            if decision.kind != RouteKind.ACTION or decision.action_key != key:
                conflicts = _conflict_description(raw_p, key, decision, candidates)
                if conflicts:
                    reasons[key].append(
                        f"phrase {raw_p!r} conflicts with {'; '.join(conflicts)} "
                        f"(routes to {decision.kind.value.upper()} instead of ACTION {key!r})"
                    )
                else:
                    reasons[key].append(
                        f"phrase {raw_p!r} routes to {decision.kind.value.upper()} "
                        f"instead of ACTION {key!r} (matched={decision.matched_phrase!r})"
                    )
    return _dedupe_reasons(reasons)


def _compute_spoken_rejections(
    candidates: Mapping[str, ActionConfig],
    *,
    stop_phrases: Iterable[str],
    wake_phrases: Iterable[str],
    replies_cfg: Any,
    replies_zh_cfg: Any = None,
    replies_en_cfg: Any = None,
    deadline: float,
) -> dict[str, list[str]]:
    """Start-line + fixed-reply self-trigger checks.

    Uses only stop/wake phrases and the currently-candidate action phrases;
    historical phrases never reject an action (they are downgraded to a
    per-revision warning computed after the active set is chosen).
    """
    reasons: dict[str, list[str]] = defaultdict(list)
    if not candidates:
        return {}

    router = _phase_router(
        candidates,
        stop_phrases=stop_phrases,
        wake_phrases=wake_phrases,
        negated_stop_phrases=(),
    )

    for key in sorted(candidates):
        _check_budget(deadline)
        cfg = candidates[key]
        if not cfg.start:
            continue
        norm_start = normalize_phrase(cfg.start)
        for other_key in sorted(candidates):
            other_cfg = candidates[other_key]
            for raw_p in other_cfg.phrases:
                np = normalize_phrase(raw_p)
                if np and np in norm_start:
                    reasons[key].append(
                        f"start {cfg.start!r} contains action phrase {raw_p!r} "
                        f"from action {other_key!r} (self-trigger risk)"
                    )
        for slice_kind, fragment in iter_spoken_fragments(cfg.start):
            _check_budget(deadline)
            decision = router.route(fragment)
            if decision.kind in (RouteKind.STOP, RouteKind.ACTION):
                reasons[key].append(
                    f"start {cfg.start!r} self-trigger risk: {slice_kind} {fragment!r} "
                    f"routes to {decision.kind.value.upper()} "
                    f"(matched={decision.matched_phrase!r})"
                )
                break

    # Fixed replies: prefix/suffix slices must not route to any candidate action.
    for field_path, spoken_text in spoken_text_entries({}, replies_cfg, replies_zh_cfg, replies_en_cfg):
        _check_budget(deadline)
        norm_spoken = normalize_phrase(spoken_text)
        relevant_present = any(
            normalize_phrase(raw_p) and normalize_phrase(raw_p) in norm_spoken
            for cfg in candidates.values()
            for raw_p in cfg.phrases
        )
        if not relevant_present:
            continue
        for slice_kind, fragment in iter_spoken_fragments(spoken_text):
            _check_budget(deadline)
            decision = router.route(fragment)
            if decision.kind == RouteKind.ACTION and decision.action_key:
                if decision.action_key in candidates:
                    reasons[decision.action_key].append(
                        f"fixed reply {field_path} ({spoken_text!r}) self-trigger risk: "
                        f"{slice_kind} {fragment!r} routes to ACTION "
                        f"(matched={decision.matched_phrase!r})"
                    )
            elif decision.kind == RouteKind.STOP:
                norm_frag = normalize_phrase(fragment)
                owners = [
                    key
                    for key in sorted(candidates)
                    if any(
                        normalize_phrase(raw_p) and normalize_phrase(raw_p) in norm_frag
                        for raw_p in candidates[key].phrases
                    )
                ]
                for key in owners:
                    reasons[key].append(
                        f"fixed reply {field_path} ({spoken_text!r}) self-trigger risk: "
                        f"{slice_kind} {fragment!r} routes to STOP "
                        f"(matched={decision.matched_phrase!r})"
                    )
    return _dedupe_reasons(reasons)


def build_catalog_snapshot(
    config: ShowroomConfig,
    raw_data: Any,
    *,
    wake_phrases: Iterable[str] = (),
    seen_phrases: Iterable[str] = (),
) -> ActionSnapshot:
    """Parse, merge, validate, and build a catalog snapshot (pure/CPU-bound).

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
            _validate_catalog_invocation_limits(invocation)
            candidates[key] = parse_action_config(
                key,
                invocation,
                path="catalog.actions",
                allow_empty_start=True,
            )
        except ValueError as exc:
            rejected[key] = str(exc)

    # Negated-stop history: external history + YAML + every phrase in this
    # catalog response (including rejected/not-yet-validated actions).
    yaml_phrases = [p for cfg in config.actions.values() for p in cfg.phrases]
    catalog_phrases = _catalog_item_phrases(items)
    candidate_phrases = [p for cfg in candidates.values() for p in cfg.phrases]
    neg_stop_phrases = _normalized_phrase_list(
        seen_phrases,
        yaml_phrases,
        catalog_phrases,
        candidate_phrases,
    )

    deadline = time.monotonic() + MAX_VALIDATION_SECONDS
    rounds = 0
    while candidates:
        rounds += 1
        if rounds > MAX_VALIDATION_ROUNDS:
            raise CatalogValidationBudgetExceeded("catalog validation budget exceeded")
        _check_budget(deadline)

        independent = _compute_independent_rejections(
            candidates,
            replies_cfg=config.replies,
            replies_zh_cfg=config.replies_zh,
            replies_en_cfg=config.replies_en,
            deadline=deadline,
        )
        if independent:
            for key, rs in independent.items():
                if key in candidates:
                    rejected[key] = "; ".join(rs)
                    candidates.pop(key)
            continue

        phrase_reasons = _compute_phrase_rejections(
            candidates,
            stop_phrases=config.stop_phrases,
            wake_phrases=wake_phrases,
            history_stop_phrases=neg_stop_phrases,
            deadline=deadline,
        )
        if phrase_reasons:
            for key, rs in phrase_reasons.items():
                if key in candidates:
                    rejected[key] = "; ".join(rs)
                    candidates.pop(key)
            continue

        spoken_reasons = _compute_spoken_rejections(
            candidates,
            stop_phrases=config.stop_phrases,
            wake_phrases=wake_phrases,
            replies_cfg=config.replies,
            replies_zh_cfg=config.replies_zh,
            replies_en_cfg=config.replies_en,
            deadline=deadline,
        )
        if spoken_reasons:
            for key, rs in spoken_reasons.items():
                if key in candidates:
                    rejected[key] = "; ".join(rs)
                    candidates.pop(key)
            continue
        break

    accepted = dict(sorted(candidates.items()))
    router = ShowroomRouter(
        accepted,
        stop_phrases=config.stop_phrases,
        wake_phrases=wake_phrases,
        negated_stop_phrases=neg_stop_phrases,
    )

    # Historical phrases never reject a live action, but if they make a kept
    # spoken text route to STOP we retain the action and surface one warning
    # for this catalog revision (possible false stop, safety-biased).
    warnings: list[str] = []
    for field_path, spoken_text in spoken_text_entries(
        accepted, config.replies, config.replies_zh, config.replies_en
    ):
        for slice_kind, fragment in iter_spoken_fragments(spoken_text):
            _check_budget(deadline)
            decision = router.route(fragment)
            if decision.kind == RouteKind.STOP:
                kind = (
                    "fixed reply"
                    if field_path.startswith((
                        "metadata.showroom.replies.",
                        "metadata.showroom.replies_zh.",
                        "metadata.showroom.replies_en.",
                    ))
                    else "start"
                )
                warnings.append(
                    f"{kind} {field_path} ({spoken_text!r}) may self-trigger STOP via "
                    f"historical phrase: {slice_kind} {fragment!r} routes to STOP "
                    f"(matched={decision.matched_phrase!r})"
                )
                break

    return ActionSnapshot(
        source="catalog",
        revision=revision,
        actions=MappingProxyType(accepted),
        router=router,
        rejected=tuple(sorted(rejected.items())),
        warnings=tuple(warnings),
    )


def _task_is_cancelling(task: Any) -> bool:
    """Task.cancelling() exists on Python >=3.11; tolerate 3.10."""
    cancelling = getattr(task, "cancelling", None)
    if callable(cancelling):
        try:
            return bool(cancelling())
        except Exception:
            return False
    return bool(getattr(task, "_must_cancel", False))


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
        self._yaml_phrase_norms = tuple(
            _normalized_phrase_list(
                p for cfg in config.actions.values() for p in cfg.phrases
            )
        )
        self._seen_phrases: OrderedDict[str, None] = OrderedDict(
            (p, None) for p in self._yaml_phrase_norms
        )
        self._snapshot: ActionSnapshot = build_yaml_snapshot(
            config,
            wake_phrases=self._wake_phrases,
            seen_phrases=list(self._seen_phrases),
        )
        self._last_sync_ok: bool | None = None
        self._last_sync_at: float | None = None
        self._auth_required: bool = False
        self._last_http_status: int | None = None
        self._last_error: str | None = None
        self._runtime_sync_enabled: bool = bool(config.arm.catalog_sync)
        self._failing_sig: tuple[str, str | None, int | None] | None = None
        self._last_logged_revision: str | None = None
        self._task: asyncio.Task[Any] | None = None
        self._stop_event: asyncio.Event | None = None
        self._sync_lock = asyncio.Lock()
        self._poll_interval_s = float(config.arm.catalog_poll_s)

    # ── snapshot access ─────────────────────────────────────────────

    def current(self) -> ActionSnapshot:
        return self._snapshot

    def _merge_seen_phrases(
        self,
        new_phrases: Iterable[str],
        *,
        protected: Iterable[str],
    ) -> OrderedDict[str, None]:
        merged = OrderedDict(self._seen_phrases)
        for phrase in _normalized_phrase_list(new_phrases):
            if phrase in merged:
                merged.move_to_end(phrase)
            else:
                merged[phrase] = None
        protect = set(self._yaml_phrase_norms) | set(
            _normalized_phrase_list(protected)
        )
        if len(merged) > MAX_NEGATED_STOP_PHRASES:
            excess = len(merged) - MAX_NEGATED_STOP_PHRASES
            evict: list[str] = []
            for phrase in merged:  # oldest first
                if excess <= 0:
                    break
                if phrase not in protect:
                    evict.append(phrase)
                    excess -= 1
            for phrase in evict:
                del merged[phrase]
        # Hard cap guarantee even if protected phrases alone exceed the limit.
        while len(merged) > MAX_NEGATED_STOP_PHRASES:
            del merged[next(iter(merged))]
        return merged

    def status(self) -> dict[str, Any]:
        snap = self._snapshot
        now = time.monotonic()
        age: float | None = None
        if self._last_sync_at is not None:
            age = max(0.0, now - self._last_sync_at)
        return {
            "paired": bool(getattr(self.arm_client, "is_paired", True)),
            "source": snap.source,
            "revision": snap.revision,
            "last_sync_ok": self._last_sync_ok,
            "last_sync_age_s": age,
            "auth_required": self._auth_required,
            "last_http_status": self._last_http_status,
            "last_error": self._last_error,
            "active": [
                {"key": key, "phrases": list(cfg.phrases), "start": cfg.start}
                for key, cfg in sorted(snap.actions.items())
            ],
            "rejected": [
                {"key": key, "reason": reason} for key, reason in snap.rejected
            ],
            "warnings": list(snap.warnings),
        }

    # ── sync ────────────────────────────────────────────────────────

    def _record_failure(
        self,
        error_kind: str,
        detail: str | None,
        http_status: int | None = None,
    ) -> bool:
        self._last_sync_ok = False
        self._last_http_status = http_status
        if http_status in (401, 403):
            self._auth_required = True
            self._last_error = ARM_AUTH_REQUIRED_HINT
        else:
            self._auth_required = False
            self._last_error = detail or error_kind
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

    def _record_success(
        self,
        snapshot: ActionSnapshot,
        *,
        rebuilt: bool,
        http_status: int | None = 200,
    ) -> None:
        was_failing = self._failing_sig is not None
        self._failing_sig = None
        self._last_sync_ok = True
        self._auth_required = False
        self._last_http_status = http_status
        self._last_error = None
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
            if snapshot.warnings:
                logger.warning(
                    "catalog spoken text may self-trigger STOP via historical phrase: %s",
                    "; ".join(snapshot.warnings),
                )
            self._last_logged_revision = snapshot.revision
        elif was_failing:
            logger.info(
                "catalog sync recovered: revision=%s unchanged",
                snapshot.revision,
            )

    async def on_arm_reconfigured(self, *, paired: bool) -> bool:
        """Reset sync state on runtime arm pairing/unpairing and refresh if paired."""
        async with self._sync_lock:
            self._failing_sig = None
            self._last_logged_revision = None
            self._auth_required = False
            self._last_http_status = None
            self._last_error = None
            self._last_sync_ok = None
            self._last_sync_at = None
            self._snapshot = build_yaml_snapshot(
                self.config,
                wake_phrases=self._wake_phrases,
                seen_phrases=list(self._seen_phrases),
            )
        if not paired:
            return False
        self._runtime_sync_enabled = True
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            self.start()
        return await self.sync_once(force=True)

    async def sync_once(self, *, force: bool = False) -> bool:
        """Perform one catalog poll/apply cycle. Never raises on bad arm data."""
        if not force and not self._runtime_sync_enabled:
            return False
        if not getattr(self.arm_client, "is_paired", True):
            self._last_sync_ok = None
            self._auth_required = False
            self._last_http_status = None
            self._last_error = None
            return False
        async with self._sync_lock:
            if not getattr(self.arm_client, "is_paired", True):
                self._last_sync_ok = None
                self._auth_required = False
                self._last_http_status = None
                self._last_error = None
                return False
            try:
                etag = (
                    self._snapshot.revision
                    if self._snapshot.source == "catalog"
                    else None
                )
                resp = await self.arm_client.get_catalog(etag=etag)
                if not resp.ok:
                    if resp.error_kind == "unpaired":
                        return False
                    return self._record_failure(
                        resp.error_kind or "error",
                        resp.error_detail,
                        resp.http_status,
                    )
                if resp.not_modified:
                    self._last_sync_at = time.monotonic()
                    self._record_success(
                        self._snapshot, rebuilt=False, http_status=resp.http_status
                    )
                    return True
                try:
                    revision, items = _parse_catalog_envelope(resp.data)
                except CatalogInvalidResponse as exc:
                    return self._record_failure(
                        "invalid_response", str(exc), resp.http_status
                    )
                if (
                    self._snapshot.source == "catalog"
                    and revision == self._snapshot.revision
                ):
                    # Revision unchanged -> do not rebuild snapshot/router.
                    self._record_success(
                        self._snapshot, rebuilt=False, http_status=resp.http_status
                    )
                    return True

                catalog_phrases = _normalized_phrase_list(
                    _catalog_item_phrases(items)
                )
                merged_seen = self._merge_seen_phrases(
                    catalog_phrases, protected=catalog_phrases
                )
                try:
                    new_snapshot = await asyncio.to_thread(
                        build_catalog_snapshot,
                        self.config,
                        resp.data,
                        wake_phrases=self._wake_phrases,
                        seen_phrases=list(merged_seen.keys()),
                    )
                except CatalogValidationBudgetExceeded as exc:
                    return self._record_failure(
                        "validation_budget", str(exc), resp.http_status
                    )
                except CatalogInvalidResponse as exc:
                    return self._record_failure(
                        "invalid_response", str(exc), resp.http_status
                    )
                # A build that finished after cancellation/stop must NOT apply.
                current_task = asyncio.current_task()
                if current_task is not None and _task_is_cancelling(current_task):
                    raise asyncio.CancelledError
                stop_event = self._stop_event
                if stop_event is not None and stop_event.is_set():
                    raise asyncio.CancelledError
                if not getattr(self.arm_client, "is_paired", True):
                    return False
                if not isinstance(new_snapshot, ActionSnapshot):
                    return self._record_failure(
                        "invalid_response",
                        "catalog builder returned no snapshot",
                        resp.http_status,
                    )
                self._seen_phrases = merged_seen
                self._record_success(
                    new_snapshot, rebuilt=True, http_status=resp.http_status
                )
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
        if not self._runtime_sync_enabled:
            return
        if self._task is not None and not self._task.done():
            return
        self._stop_event = asyncio.Event()
        self._task = asyncio.create_task(self._poll_loop(), name="showroom-catalog-sync")

    async def stop(self) -> None:
        """Cancel and await the poller cleanly."""
        stop_event = self._stop_event
        if stop_event is not None:
            stop_event.set()
        task = self._task
        self._task = None
        if task is not None:
            if not task.done():
                task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:  # pragma: no cover - defensive
                logger.debug("catalog sync task ended with error", exc_info=True)
        self._stop_event = None


__all__ = [
    "ActionSnapshot",
    "CatalogInvalidResponse",
    "CatalogSync",
    "CatalogValidationBudgetExceeded",
    "MAX_NEGATED_STOP_PHRASES",
    "build_catalog_snapshot",
    "build_yaml_snapshot",
]
