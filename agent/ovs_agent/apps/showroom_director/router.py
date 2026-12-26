"""Deterministic showroom voice intent router.

Follows contract §8.1 strictly:
  0. Normalize text (traditional->simplified, strip punctuation/whitespace, strip wake phrases)
  1. Stop intent ("停", "停下", "小智停下", "别跳了", "不要动了", ...)
  2. Negation / question / reported-speech / hypothetical / commentary block
     (polite requests such as "能不能跳个舞", "可以跳个舞吗" pass as commands)
  3. Action phrase matching (YAML phrases); multiple matched actions -> AMBIGUOUS (no trigger)
  4. Everything else -> CHAT

Safety rule: when uncertain, NEVER trigger physical motion.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Mapping

from .config import ActionConfig, normalize_phrase

_WAKE_GREETING_PREFIXES = ("你好", "嗨", "哈喽", "喂", "hello", "hi", "hey")
_LEADING_SEPARATORS = " \t\r\n\u3000.,!?;:'\"`~，。！？；：、‘’“”（）【】—…·"
_TRAILING_PARTICLES_RE = re.compile(r"(?:啊|呀|吧|啦|哦|喔|嘛|呢|哈|噢)+$")

# Core Chinese & English stop phrases (exact after stripping wrappers & particles).
_BUILTIN_STOP_EXACT = frozenset(
    {
        "停",
        "停下",
        "停下来",
        "停止",
        "停一下",
        "停一停",
        "暂停",
        "暂停一下",
        "别动",
        "别动了",
        "不要动",
        "不要动了",
        "别再动了",
        "停止动作",
        "停止演示",
        "停止表演",
        "别演了",
        "别演示了",
        "别表演了",
        "不用演了",
        "不用演示了",
        "不用跳了",
        "不跳了",
        "别跳了",
        "别再跳了",
        "别举了",
        "别再举了",
        "不用举了",
        "不举了",
        "放下来停",
        "stop",
        "stopit",
        "stopnow",
        "stopplease",
        "halt",
    }
)

# Wrappers that can precede a stop command without negating it.
_STOP_PREFIX_RE = re.compile(
    r"^(?:"
    r"哎呀|哎|诶|喂|呃|嗯|好了|行了|算了|快点|快|赶紧|赶快|马上|立刻|立即|现在|"
    r"先|请|麻烦|帮我|给我|叫它|让它|把机械臂|让机械臂|把手臂|让手臂|机械臂|手臂|"
    r"你能不能|能不能|你可以|可以|你能|能|请帮我|麻烦帮我"
    r")+"
)
_STOP_SUFFIX_RE = re.compile(
    r"(?:一下|一停|了好吗|了吗|了啊|了呀|了吧|了|好吗|行吗|可以吗|吗|么|啊|呀|吧|啦|哦|嘛|呢)+$"
)

# Phrases that contain "停" or stop-words but mean the opposite or unrelated things.
_ANTI_STOP_MARKERS = (
    "别停",
    "不要停",
    "不用停",
    "不停",
    "停不下",
    "停顿",
    "停车",
    "停留",
    "停电",
    "停机",
    "停产",
    "停水",
)

# Meta/reported markers that block even a substring stop phrase (e.g. "他说别跳了", "怎么停下来").
_STOP_META_MARKERS = (
    "他说",
    "她说",
    "他们说",
    "她们说",
    "有人说",
    "别人说",
    "刚才说",
    "刚刚说",
    "听说",
    "写着",
    "为什么",
    "为啥",
    "怎么",
    "怎样",
    "如何",
    "如果",
    "要是",
    "假如",
    "之后会",
    "以后会",
    "停下来会",
)

# ── Step 2 hard blockers (block action trigger even if a polite marker is present) ──

_REPORTED_SPEECH_MARKERS = (
    "他说",
    "她说",
    "他们说",
    "她们说",
    "有人说",
    "别人说",
    "朋友说",
    "老师说",
    "导游说",
    "主持人说",
    "工作人员说",
    "讲解员说",
    "爸爸说",
    "妈妈说",
    "老板说",
    "客户说",
    "同事说",
    "小孩说",
    "孩子说",
    "旁边说",
    "刚才说",
    "刚刚说",
    "听说",
    "据说",
    "写着",
    "上面写",
    "牌子上写",
    "牌子写",
    "立牌写",
    "说明书",
    "介绍里写",
    "新闻里说",
    "视频里说",
    "让我说",
    "叫我说",
    "教我说",
    "问你会",
    "问你能",
    "问它",
    "跟他说",
    "跟她说",
    "告诉他",
    "告诉她",
    "对他说",
    "对她说",
    "说要",
    "说想",
    "说可以",
    "说能",
    "说会",
    "引用",
    "举例",
    "比如",
)

# Note: "不能" and "不可以" are checked via regex so "能不能" and "可不可以" do NOT trigger negation.
_NEGATION_MARKERS = (
    "不要",
    "别",
    "不想",
    "不愿",
    "不用",
    "不需",
    "不必",
    "没让",
    "没叫",
    "没有让",
    "没有叫",
    "不是要",
    "不是让",
    "不是叫",
    "不是说",
    "不准",
    "禁止",
    "先不",
    "暂时不",
    "暂不",
    "拒绝",
    "取消",
    "算了",
    "还是不",
    "千万不",
    "绝不",
)
_NEGATION_REGEXES = (
    re.compile(r"(?<!能)不能"),
    re.compile(r"(?<!可)不可以"),
    re.compile(r"(?<!能)不行"),
)

_HYPOTHETICAL_OR_META_MARKERS = (
    "如果",
    "要是",
    "假如",
    "假设",
    "万一",
    "一旦",
    "等会",
    "等一下再",
    "待会",
    "一会儿再",
    "稍后再",
    "过会儿再",
    "下次",
    "以后再",
    "明天再",
    "刚才",
    "刚刚",
    "上次",
    "之前",
    "以前",
    "曾经",
    "昨天",
    "真好看",
    "很好看",
    "挺好看",
    "好厉害",
    "真厉害",
    "很酷",
    "真酷",
    "有意思",
    "太快",
    "太慢",
    "不错",
    "怎么样",
    "好不好看",
    "好不好玩",
    "关于",
    "聊聊",
    "介绍一下",
    "讲讲",
    "说说",
    "我看见",
    "我看到",
    "我看过",
    "我见过",
    "有个",
    "有一个",
    "这里有",
    "那边有",
    "原来",
    "难怪",
    "怪不得",
    "以为",
    "觉得",
    "感觉",
    "好像",
    "似乎",
    "应该会",
    "可能会",
    "大概会",
    "肯定会",
    "居然会",
    "竟然会",
    "居然能",
    "竟然能",
    "真会",
    "挺会",
    "很会",
    "特别会",
    "用来",
    "用于",
    "功能是",
    "特点是",
    "原理是",
    "意思是",
    "指的是",
    "叫做",
    "称为",
)

_INTERROGATIVE_CONTENT_MARKERS = (
    "为什么",
    "为啥",
    "怎么",
    "怎样",
    "如何",
    "多久",
    "多长",
    "多高",
    "多重",
    "多快",
    "多远",
    "多少",
    "几公斤",
    "几斤",
    "几克",
    "几秒",
    "几分钟",
    "几次",
    "几个",
    "什么",
    "啥",
    "哪个",
    "哪儿",
    "哪里",
    "谁",
    "何时",
    "什么时候",
    "会不会",
    "是不是",
    "有没有",
    "懂不懂",
    "喜不喜欢",
    "安全吗",
    "危险吗",
    "好看吗",
    "好玩吗",
    "累吗",
    "难吗",
    "真的会",
    "真的能",
    "真的可以",
    "除了",
    "还会",
    "还能",
    "也会",
    "也能",
    "能不能撑",
    "能不能扛",
    "能不能承受",
    "可以撑",
    "可以扛",
)

_CAPABILITY_RE = re.compile(
    r"(?:你|您|它|机械臂|机器人|这个|手臂|大家)(?:会|懂|喜欢|擅长|真的会|真的能)"
)
# Third-person capability question like "它能跳舞吗" / "机械臂可以举起来吗"
# (NOT preceded by causative "让"/"叫"/"把" as in "可以让机械臂跳个舞吗").
_THIRD_PERSON_CAPABILITY_RE = re.compile(
    r"(?<![让叫把])(?:它|机械臂|机器人|这个|手臂)(?:能|可以|能不能|可不可以)"
)

# Polite request forms that ARE allowed to have question markers ("能不能跳个舞", "可以跳个舞吗", ...).
_POLITE_PREFIX_RE = re.compile(
    r"^(?:请问|麻烦|拜托|请|你好|哈喽|喂|诶|哎)*"
    r"(?:你|您)?"
    r"(?:能不能|可不可以|可以|能|方便|方不方便)"
)
_POLITE_SUFFIX_RE = re.compile(
    r"(?:一下|看看|给我看|给我看看|演示一下|表演一下)?"
    r"(?:可以吗|可以嘛|行吗|行嘛|行不行|好吗|好嘛|好不好|成吗|方便吗|吗|么)$"
)
_POLITE_SUFFIX_ONLY_RE = re.compile(
    r"(?:可以吗|可以嘛|行吗|行嘛|行不行|好吗|好嘛|好不好|成吗)$"
)


class RouteKind(str, Enum):
    EMPTY = "empty"
    STOP = "stop"
    BLOCKED = "blocked"
    AMBIGUOUS = "ambiguous"
    ACTION = "action"
    CHAT = "chat"


@dataclass(frozen=True)
class RouteDecision:
    kind: RouteKind
    raw_text: str
    normalized: str
    action_key: str | None = None
    action_keys: tuple[str, ...] = ()
    matched_phrase: str | None = None
    reason: str | None = None


def _derive_wake_variants(wake_phrases: Iterable[str]) -> tuple[str, ...]:
    variants: set[str] = set()
    for raw in wake_phrases:
        norm = normalize_phrase(raw)
        if not norm:
            continue
        variants.add(norm)
        for prefix in _WAKE_GREETING_PREFIXES:
            if norm.startswith(prefix) and len(norm) - len(prefix) >= 2:
                variants.add(norm[len(prefix) :])
    # Longest first so "你好小智" strips before "小智".
    return tuple(sorted(variants, key=len, reverse=True))


def _phrase_matches(norm_text: str, norm_phrase: str) -> bool:
    if not norm_phrase:
        return False
    if norm_phrase.isascii():
        return re.search(rf"(?<![a-z0-9]){re.escape(norm_phrase)}(?![a-z0-9])", norm_text) is not None
    return norm_phrase in norm_text


class ShowroomRouter:
    """Deterministic showroom command router."""

    def __init__(
        self,
        actions: Mapping[str, ActionConfig],
        stop_phrases: Iterable[str] = (),
        wake_phrases: Iterable[str] = (),
    ) -> None:
        self._actions: dict[str, tuple[tuple[str, str], ...]] = {}
        for key, cfg in actions.items():
            pairs = tuple((p, normalize_phrase(p)) for p in cfg.phrases if normalize_phrase(p))
            self._actions[key] = pairs

        self._custom_stop_phrases: tuple[str, ...] = tuple(
            sorted(
                {normalize_phrase(p) for p in stop_phrases if normalize_phrase(p)},
                key=len,
                reverse=True,
            )
        )
        self._all_stop_exact: frozenset[str] = _BUILTIN_STOP_EXACT | frozenset(
            self._custom_stop_phrases
        )
        self._wake_variants: tuple[str, ...] = _derive_wake_variants(wake_phrases)

    def _strip_wake_prefixes(self, text: str) -> str:
        """Strip wake phrases (and separators) from the beginning of *text*."""
        s = text.strip().lstrip(_LEADING_SEPARATORS)
        if not s or not self._wake_variants:
            return s
        changed = True
        while changed and s:
            changed = False
            norm_s = normalize_phrase(s)
            if not norm_s:
                return ""
            for w in self._wake_variants:
                if norm_s == w:
                    return ""
                if norm_s.startswith(w):
                    # Consume the matching characters from the raw string while
                    # preserving punctuation (like '?') in the remainder.
                    consumed = 0
                    matched_norm_len = 0
                    while consumed < len(s) and matched_norm_len < len(w):
                        ch = s[consumed]
                        consumed += 1
                        if normalize_phrase(ch):
                            matched_norm_len += len(normalize_phrase(ch))
                    s = s[consumed:].lstrip(_LEADING_SEPARATORS)
                    changed = True
                    break
        return s

    def _match_stop(self, norm: str) -> str | None:
        if not norm:
            return None
        for anti in _ANTI_STOP_MARKERS:
            if anti in norm:
                return None
        for meta in _STOP_META_MARKERS:
            if meta in norm:
                return None

        # Direct exact match (including trailing particles stripped)
        if norm in self._all_stop_exact:
            return norm
        no_tail = _TRAILING_PARTICLES_RE.sub("", norm)
        if no_tail in self._all_stop_exact:
            return no_tail

        # Repeated stop phrase like "停下停下", "别跳了别跳了", "停停停"
        if set(no_tail) == {"停"} and len(no_tail) >= 1:
            return "停"
        for sp in self._all_stop_exact:
            if len(sp) >= 2 and no_tail == sp * 2:
                return sp

        # Wrapper stripping: "快停下吧", "请帮我把机械臂停一下", "可以停下来了吗"
        core = _STOP_PREFIX_RE.sub("", norm)
        core = _STOP_SUFFIX_RE.sub("", core)
        if core in self._all_stop_exact:
            return core
        if core and set(core) == {"停"}:
            return "停"

        # Explicit multi-char configured stop phrases (e.g. "别跳了", "不要动了")
        for sp in self._custom_stop_phrases:
            if len(sp) >= 2 and _phrase_matches(norm, sp):
                return sp
        # Also allow clear multi-char core stop phrases like "停下来", "别动了", "停止演示", "停止动作"
        for sp in ("停下来", "别动了", "不要动了", "别再跳了", "别再动了", "停止演示", "停止动作", "停止表演", "别演示了", "别表演了", "不用跳了", "别举了", "别再举了"):
            if sp in norm:
                return sp

        return None

    def _check_block_reason(self, norm: str, *, has_question_mark: bool) -> str | None:
        # 1. Reported speech / quotes
        for m in _REPORTED_SPEECH_MARKERS:
            if m in norm:
                return f"reported_speech:{m}"

        # 2. Negation
        for m in _NEGATION_MARKERS:
            if m in norm:
                return f"negation:{m}"
        for rx in _NEGATION_REGEXES:
            if rx.search(norm):
                return f"negation:{rx.pattern}"

        # 3. Hypothetical / past / commentary / descriptive
        for m in _HYPOTHETICAL_OR_META_MARKERS:
            if m in norm:
                return f"meta_or_hypothetical:{m}"

        # 4. Interrogative content words (wh-questions, capability A-not-A)
        for m in _INTERROGATIVE_CONTENT_MARKERS:
            if m in norm:
                return f"question_word:{m}"

        # 5. Capability verb ("你会跳舞吗", "机械臂会跳舞", "它懂跳舞")
        if _CAPABILITY_RE.search(norm):
            return "capability_question"

        # 6. Third-person capability ("它能跳舞吗", "机械臂可以举起来吗")
        if _THIRD_PERSON_CAPABILITY_RE.search(norm):
            return "third_person_capability"

        # 7. Question form gate: allow ONLY explicit polite requests
        is_question_form = (
            has_question_mark
            or norm.endswith(("吗", "么", "呢", "嘛"))
            or any(q in norm for q in ("能不能", "可不可以", "行不行", "好不好", "方不方便"))
        )
        if is_question_form:
            is_polite_prefix = _POLITE_PREFIX_RE.search(norm) is not None
            is_polite_suffix = _POLITE_SUFFIX_ONLY_RE.search(norm) is not None
            if is_polite_prefix:
                # Polite prefix like "能不能跳个舞" / "可以跳个舞吗" / "你可以帮我举起来吗"
                # Reject if it ends with non-request question particle like "呢" with no request cue?
                # Note: "能不能跳个舞呢" is still a polite request; "你会跳舞吗" was already blocked above.
                return None
            if is_polite_suffix:
                # Suffix request like "跳个舞好不好" / "举起来行吗" / "跳个舞可以吗"
                return None
            return "question_form"

        return None

    def route(self, raw_text: str) -> RouteDecision:
        """Deterministically classify *raw_text* per contract §8.1."""
        remainder = self._strip_wake_prefixes(raw_text or "")
        has_question_mark = ("?" in remainder) or ("？" in remainder)
        norm = normalize_phrase(remainder)

        if not norm:
            return RouteDecision(
                kind=RouteKind.EMPTY,
                raw_text=raw_text or "",
                normalized="",
                reason="empty_or_bare_wake",
            )

        # 1. Stop intent
        stop_hit = self._match_stop(norm)
        if stop_hit is not None:
            return RouteDecision(
                kind=RouteKind.STOP,
                raw_text=raw_text,
                normalized=norm,
                matched_phrase=stop_hit,
                reason="stop_intent",
            )

        # Find candidate action matches
        matched_actions: list[tuple[str, str]] = []
        for action_key, phrase_pairs in self._actions.items():
            for raw_p, norm_p in phrase_pairs:
                if _phrase_matches(norm, norm_p):
                    matched_actions.append((action_key, raw_p))
                    break

        if not matched_actions:
            return RouteDecision(
                kind=RouteKind.CHAT,
                raw_text=raw_text,
                normalized=norm,
                reason="no_action_match",
            )

        # 2. Negation / question / reported speech / hypothetical intercept
        block_reason = self._check_block_reason(norm, has_question_mark=has_question_mark)
        if block_reason is not None:
            return RouteDecision(
                kind=RouteKind.BLOCKED,
                raw_text=raw_text,
                normalized=norm,
                action_keys=tuple(k for k, _ in matched_actions),
                reason=block_reason,
            )

        # 3. Multi-action ambiguity check
        if len(matched_actions) > 1:
            return RouteDecision(
                kind=RouteKind.AMBIGUOUS,
                raw_text=raw_text,
                normalized=norm,
                action_keys=tuple(k for k, _ in matched_actions),
                reason="multiple_actions_matched",
            )

        action_key, matched_phrase = matched_actions[0]
        return RouteDecision(
            kind=RouteKind.ACTION,
            raw_text=raw_text,
            normalized=norm,
            action_key=action_key,
            action_keys=(action_key,),
            matched_phrase=matched_phrase,
            reason="action_matched",
        )


__all__ = ["RouteDecision", "RouteKind", "ShowroomRouter"]
