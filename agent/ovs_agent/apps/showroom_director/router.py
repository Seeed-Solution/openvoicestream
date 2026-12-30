"""Deterministic showroom voice intent router.

Design principles (safety-asymmetric):
  1. STOP is permissive (false stop is cheap & idempotent; missed stop is unsafe):
     - Strip known non-stop compounds containing "停" ("别停", "不要停", "不停",
       "停车", "停电", "停留", "停顿", "暂停营业", ...) ONLY on a
       working copy; if ANY "停" remains in the cleaned Chinese text (including
       "停不下来" / "停不下"), route to STOP (no fragile collocation enumeration).
     - Explicit non-"停" stop substrings ("放下来", "放下", "住手", "关掉",
       "关机", "别动", "不要动", "不许动", "不准动", "别转", "不要转", "别跳",
       "不要跳", "别举", "不要举", YAML stop_phrases) -> STOP.
     - English word-boundary matching (`stop` / `halt`) runs on the
       pre-normalized lowercase text BEFORE spaces are stripped so "please stop"
       matches while "nonstop" and "stopwatch" do NOT.
     - Negation + any configured action phrase (e.g. "不要跳舞", "别举起来")
       -> STOP (idempotent when idle; never triggers motion).
  2. ACTION is a strict full-sentence whitelist grammar (ZERO leftover chars):
     `[opener]* [request_modal]? [beneficiary/address]* [verb]? [action.objects]? <phrase> [suffix]*`
     - Any unrecognized character/word (e.g. "她在跳舞", "我想学跳舞", "跳舞机",
       "大家把手举起来", "一起跳舞吧", "我可以跳舞", "小朋友跳舞", "咱们跳舞",
       "把手举起来") fails the full-sentence match and NEVER triggers motion.
     - Bare statements like "可以跳舞" and bare capability questions like
       "能跳舞吗" / "你会跳舞吗" / "它能跳舞吗" do NOT trigger; polite requests
       ("能不能跳个舞", "可以跳个舞吗", "你能跳个舞吗", "可以帮我举起来吗",
       "你可以跳个舞吗", "能帮我跳个舞吗") DO trigger.
  3. Multi-action commands matching >= 2 distinct actions -> AMBIGUOUS (no trigger).
  4. Everything else -> CHAT / BLOCKED (0 arm triggers).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Mapping

from .config import ActionConfig, normalize_phrase

_WAKE_GREETING_PREFIXES = ("你好", "嗨", "哈喽", "喂", "hello", "hi", "hey")
_LEADING_SEPARATORS = " \t\r\n\u3000.,!?;:'\"`~，。！？；：、‘’“”（）【】—…·"

# ── 1. Permissive STOP patterns ──────────────────────────────────────────

# Emergency "won't stop" cues (checked BEFORE stripping non-stop compounds so
# "怎么还不停", "怎么不停啊", "它不停", "怎么停不下来", "机械臂停不下来了"
# always route to STOP while adverbial "不停地跳舞" / "请不停" stay non-stop).
_EMERGENCY_WONT_STOP_RE = re.compile(
    r"(?:怎么|为啥|为什么|咋|机械臂|手臂|机器人|它|这).{0,4}(?:不停|停不下)"
)

# Non-stop phrases containing "停" (or "结束") stripped ONLY from the stop-detection copy;
# after stripping these, ANY remaining "停" triggers STOP (safety-first).
_NON_STOP_COMPOUNDS = (
    "不要停下来",
    "别停下来",
    "不要停下",
    "别停下",
    "暂停营业",
    "暂停服务",
    "暂停开放",
    "暂停使用",
    "不要停",
    "不用停",
    "别再停",
    "别停",
    "请不停",
    "不停地",
    "不停的",
    "停车场",
    "停车位",
    "停车费",
    "停车",
    "停留",
    "停顿",
    "停电",
    "停水",
    "停产",
    "停业",
    "停靠",
    "停泊",
    "停放",
    "停课",
    "停工",
    "停职",
    "停薪",
    "停牌",
    "停刊",
    "停播",
    "停航",
    "停飞",
    "停运",
    "停暖",
    "停气",
    "停摆",
)

# Permissive explicit non-"停" stop substrings (Chinese).
# Any remaining "停" after stripping _NON_STOP_COMPOUNDS is handled directly.
_STOP_SUBSTRINGS = (
    "放下来",
    "放下",
    "住手",
    "打住",
    "关掉",
    "关机",
    "取消",
    "结束",
    "退出",
    "终止",
    "中止",
    "算了",
    "够了",
    "别动",
    "不要动",
    "别再动",
    "不要再动",
    "不许动",
    "不准动",
    "别乱动",
    "不要乱动",
    "别做",
    "不要做",
    "别再做",
    "不要再做",
    "不用做",
    "不做了",
    "别转",
    "不要转",
    "别再转",
    "不要再转",
    "不转了",
    "不用转",
    "别演",
    "不要演",
    "别跳",
    "不要跳",
    "别再跳",
    "不要再跳",
    "不要继续跳",
    "别继续跳",
    "不用跳",
    "不跳了",
    "别举",
    "不要举",
    "别再举",
    "不要再举",
    "不要继续举",
    "别继续举",
    "不用举",
    "不举了",
    "别抬",
    "不要抬",
    "别再抬",
    "不要再抬",
    "不要继续抬",
    "别继续抬",
    "不用抬",
    "不抬了",
)

# English word-boundary stop check runs on pre-normalized lowercase text BEFORE
# spaces/punctuation are stripped so "please stop" matches while "nonstop" /
# "stopwatch" / "waiter" do NOT.
_EN_STOP_WORD_RE = re.compile(
    r"(?<![a-z0-9])(?:stop|halt|freeze|cancel|quit|abort|enough|wait|hold\s+on|no\s+more)(?![a-z0-9])"
)

_CURLY_APOSTROPHE_TRANS = str.maketrans({
    "\u2019": "'",
    "\u2018": "'",
    "\u02bc": "'",
    "\uff07": "'",
})
_EN_PUNCT_TO_SPACE_RE = re.compile(r"[^a-z0-9'\u4e00-\u9fff]+")
_MULTI_SPACE_RE = re.compile(r"\s+")
_HAS_ASCII_LETTER_RE = re.compile(r"[a-z]")

_EN_OPENERS = (
    "go ahead and",
    "go ahead",
    "please",
    "kindly",
    "okay",
    "ok",
    "alright",
    "now",
    "hey",
)
_EN_MODALS = (
    "could you please",
    "would you please",
    "can you please",
    "will you please",
    "could you",
    "would you",
    "can you",
    "will you",
)
_EN_VERBS = (
    "perform a",
    "perform the",
    "perform",
    "show me a",
    "show me the",
    "show us a",
    "show us the",
    "show me",
    "show us",
    "do a",
    "do the",
    "do",
    "start a",
    "start the",
    "start",
)
_EN_CONNECTORS = (
    "and then",
    "after that",
    "and",
    "then",
    "plus",
    "or",
)
_EN_NEG_MAX_GAP = 6
_EN_VOWEL_GROUP_RE = re.compile(r"[aeiouy]+")
_EN_VOWELS = frozenset("aeiou")
_EN_NEG_EXACT = frozenset({
    "not", "cannot", "never", "no", "n't",
    "dont", "cant", "wont", "shouldnt", "wouldnt", "couldnt",
    "doesnt", "didnt", "isnt", "arent", "wasnt", "werent",
    "mustnt", "havent", "hasnt", "hadnt", "aint", "neednt", "darent",
})


def _is_en_neg_token(token: str) -> bool:
    if token in _EN_NEG_EXACT:
        return True
    return len(token) >= 4 and token.endswith("n't")


def _en_ing_form(word: str) -> str | None:
    """Derive regular -ing participle for a single lowercase ASCII verb (STOP-only)."""
    if len(word) < 3 or not (word.isascii() and word.isalpha() and word.islower()):
        return None
    if word.endswith("ie"):
        return word[:-2] + "ying"
    if word.endswith("e") and not word.endswith(("ee", "oe", "ye")):
        return word[:-1] + "ing"
    if (
        len(_EN_VOWEL_GROUP_RE.findall(word)) == 1
        and word[-1] not in _EN_VOWELS
        and word[-1] not in ("w", "x", "y")
        and word[-2] in _EN_VOWELS
        and word[-3] not in _EN_VOWELS
    ):
        return word + word[-1] + "ing"
    return word + "ing"


def _normalize_en_surface(text: str) -> str:
    """Lowercase, fold curly apostrophes to ASCII ', turn punctuation into single spaces."""
    if not text:
        return ""
    s = text.strip().lower().translate(_CURLY_APOSTROPHE_TRANS)
    s = _EN_PUNCT_TO_SPACE_RE.sub(" ", s)
    s = _MULTI_SPACE_RE.sub(" ", s).strip()
    return s


def _en_phrase_to_pattern(en_phrase: str) -> str:
    parts = [re.escape(tok) for tok in en_phrase.split() if tok]
    if not parts:
        return ""
    body = r"\s+".join(parts)
    prefix = r"(?<![a-z0-9])" if parts[0][0].isalnum() and parts[0][0].isascii() else ""
    suffix = r"(?![a-z0-9])" if parts[-1][-1].isalnum() and parts[-1][-1].isascii() else ""
    return f"{prefix}{body}{suffix}"

# Negation markers that, when followed by a configured action phrase, route to STOP.
_NEG_ACTION_PREFIX_ALTS = (
    "不要继续",
    "别继续",
    "不要再",
    "别再",
    "千万不要",
    "千万别",
    "暂时不要",
    "暂时别",
    "先不要",
    "先别",
    "不用再",
    "不要",
    "不用",
    "不准",
    "不许",
    "禁止",
    "取消",
    "停止",
    "别",
)
_NEG_ACTION_FILLER = (
    r"(?:帮我们|给我们|给大家|给我|帮我|给它|把机械臂|把手臂|把它|把盒子|把箱子|把东西"
    r"|机械臂|手臂|表演|演示|展示|一直|老是|总是|老|总|开始|来个|做个|再|继续|去|着)*"
)

# ── 2. Strict Whitelist Full-Sentence ACTION Grammar ─────────────────────
# Stage order prevents third-person capability questions ("机械臂可以举起来吗",
# "它能跳舞吗", "你会跳舞吗") from parsing while admitting natural imperative
# and polite requests ("能不能跳个舞", "可以跳个舞吗", "你能跳个舞吗",
# "麻烦帮我把盒子举起来好吗").

_OPENERS = (
    "请问",
    "麻烦",
    "拜托",
    "请",
    "嗯",
    "诶",
    "哎",
    "喂",
    "那",
    "来吧",
    "来",
    "现在",
    "先",
    "再",
    "快点",
    "快",
    "赶紧",
    "赶快",
    "马上",
    "立刻",
)

# Unconditional polite-request modals (always a request, even without "吗"/suffix).
_UNCONDITIONAL_POLITE_MODALS = (
    "你能不能",
    "您能不能",
    "你可不可以",
    "您可不可以",
    "能不能",
    "可不可以",
    "方不方便",
)

# Modals that form a polite request ONLY with a question/request tail
# ("可以跳个舞吗", "你能跳个舞吗", "你可以跳个舞吗", "可以帮我举起来吗",
# "方便抬起来一下吗"), NOT as bare statements ("可以跳舞").
_QUESTION_POLITE_MODALS = (
    "你可以",
    "您可以",
    "你能",
    "您能",
    "可以",
    "方便",
)

# Bare "能" without 2nd-person subject ("能跳舞吗") is a capability question and
# must NOT trigger unless accompanied by an explicit request beneficiary
# ("能帮我跳个舞吗") or polite suffix ("能跳舞好吗").
_BARE_NENG_MODALS = ("能",)

_POLITE_REQUEST_MODALS = (
    *_UNCONDITIONAL_POLITE_MODALS,
    *_QUESTION_POLITE_MODALS,
    *_BARE_NENG_MODALS,
)

_NON_POLITE_SUBJECT_PREFIXES = (
    "你",
    "您",
)

_BENEFICIARY_AND_ADDRESS = (
    "帮我们",
    "帮大家",
    "帮我",
    "给我们",
    "给大家",
    "给我",
    "为我们",
    "为大家",
    "为我",
    "让机械臂",
    "叫机械臂",
    "让手臂",
    "叫手臂",
    "让机器人",
    "叫机器人",
    "机械臂",
    "机器人",
)

_REQUEST_BENEFICIARIES = (
    "帮我们",
    "帮大家",
    "帮我",
    "给我们",
    "给大家",
    "给我",
    "为我们",
    "为大家",
    "为我",
)

_PERFORMANCE_VERBS = (
    "表演一下",
    "表演一个",
    "表演个",
    "表演",
    "演示一下",
    "演示一个",
    "演示个",
    "演示",
    "展示一下",
    "展示",
    "来一个",
    "来个",
    "做一个",
    "做个",
    "开始",
)

_POLITE_REQUEST_SUFFIXES = (
    "可以吗",
    "可以嘛",
    "行不行",
    "行吗",
    "行嘛",
    "好不好",
    "好吗",
    "好嘛",
    "成吗",
    "方便吗",
)

_SOFT_SUFFIXES = (
    "给大家看看",
    "给我们看看",
    "给我看看",
    "给大家看",
    "给我们看",
    "给我看",
    "看一看",
    "看看",
    "一下",
    "谢谢你",
    "谢谢",
    "感谢",
    "吧",
    "呗",
    "啊",
    "呀",
    "哦",
    "哈",
)

# Physical-arm objects whose trailing "可以吗" ("把机械臂抬起来可以吗") is a
# safety/permission question rather than a command unless accompanied by a
# leading polite request cue.
_ARM_PERMISSION_OBJECTS = ("把机械臂", "把手臂")
_PERMISSION_QUESTION_SUFFIXES = ("可以吗", "可以嘛")
_LEADING_POLITE_OPENERS = ("请问", "麻烦", "拜托", "请")

# Bare robot/arm nouns ("机械臂"/"机器人", NOT preceded by imperative "让"/"叫")
# combined with exclamation/narration openers, verb "开始", or exclamatory
# trailing particles ("啊"/"呀"/"哦"/"哈") describe bystander commentary rather
# than a direct command (M1 #2).
_BARE_ROBOT_ADDRESSES = ("机械臂", "机器人")
_IMPERATIVE_ROBOT_ADDRESSES = (
    "让机械臂",
    "叫机械臂",
    "让手臂",
    "叫手臂",
    "让机器人",
    "叫机器人",
)
_NARRATION_EXCL_OPENERS = ("诶", "哎", "嗯", "那", "现在")
_EXCL_SUFFIX_PARTICLES = ("啊", "呀", "哦", "哈")

_QUESTION_TAIL_PARTICLES = ("吗", "么")

_MULTI_ACTION_CONNECTORS = (
    "然后再",
    "然后",
    "接着再",
    "接着",
    "并且",
    "顺便",
    "或者",
    "还是",
    "以及",
    "并",
    "和",
    "又",
    "跟",
    "与",
)


def _alt(items: Iterable[str]) -> str:
    ordered = sorted({x for x in items if x}, key=len, reverse=True)
    return "|".join(re.escape(x) for x in ordered)


_OPENER_ALT = _alt(_OPENERS)
_MULTI_OPENER_ALT = _alt((*_OPENERS, "一起"))
_UNCOND_MODAL_ALT = _alt(_UNCONDITIONAL_POLITE_MODALS)
_Q_MODAL_ALT = _alt(_QUESTION_POLITE_MODALS)
_BARE_NENG_ALT = _alt(_BARE_NENG_MODALS)
_POLITE_MODAL_ALT = _alt(_POLITE_REQUEST_MODALS)
_PLAIN_SUBJ_ALT = _alt(_NON_POLITE_SUBJECT_PREFIXES)
_BENEFICIARY_ALT = _alt(_BENEFICIARY_AND_ADDRESS)
_VERB_ALT = _alt(_PERFORMANCE_VERBS)
_POLITE_SUFFIX_ALT = _alt(_POLITE_REQUEST_SUFFIXES)
_SOFT_SUFFIX_ALT = _alt(_SOFT_SUFFIXES)
_Q_TAIL_ALT = _alt(_QUESTION_TAIL_PARTICLES)
_CONNECTOR_ALT = _alt(_MULTI_ACTION_CONNECTORS)
_EN_OPENER_ALT = _alt(_EN_OPENERS)
_EN_MODAL_ALT = _alt(_EN_MODALS)
_EN_VERB_ALT = _alt(_EN_VERBS)
_EN_CONNECTOR_ALT = _alt(_EN_CONNECTORS)

# Lightweight diagnostic hints for logging why a non-matching sentence wasn't triggered.
_LOG_REASON_QUESTION = ("吗", "么", "为什么", "为啥", "怎么", "多久", "多高", "多重", "会不会", "是不是")
_LOG_REASON_REPORTED = ("他说", "她说", "有人说", "别人说", "听说", "写着", "朋友说", "导游说", "主持人说")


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
    return tuple(sorted(variants, key=len, reverse=True))


def _phrase_present(norm_text: str, norm_phrase: str) -> bool:
    if not norm_phrase:
        return False
    if norm_phrase.isascii():
        return re.search(rf"(?<![a-z0-9]){re.escape(norm_phrase)}(?![a-z0-9])", norm_text) is not None
    return norm_phrase in norm_text


def _phrase_present_en(en_text: str, en_phrase: str) -> bool:
    if not en_text or not en_phrase:
        return False
    return re.search(_en_phrase_to_pattern(en_phrase), en_text) is not None


def _build_action_clause_pattern(phrases: Iterable[str], objects: Iterable[str]) -> str:
    phrase_alt = _alt(phrases)
    obj_list = [o for o in objects if o]
    obj_part = f"(?:{_alt(obj_list)})?" if obj_list else ""
    return f"(?:{_VERB_ALT})?{obj_part}(?:{phrase_alt})"


class ShowroomRouter:
    """Deterministic showroom command router (whitelist actions + permissive stop)."""

    def __init__(
        self,
        actions: Mapping[str, ActionConfig],
        stop_phrases: Iterable[str] = (),
        wake_phrases: Iterable[str] = (),
        negated_stop_phrases: Iterable[str] = (),
    ) -> None:
        self._actions: dict[str, tuple[tuple[str, str], ...]] = {}
        self._action_en_phrases: dict[str, tuple[tuple[str, str], ...]] = {}
        self._action_objects: dict[str, tuple[str, ...]] = {}
        self._single_action_regexes: dict[str, re.Pattern[str]] = {}
        self._en_action_regexes: dict[str, re.Pattern[str]] = {}
        self._action_clause_patterns: dict[str, str] = {}
        self._en_clause_patterns: dict[str, str] = {}

        all_norm_phrases: list[str] = []
        all_en_neg_patterns: list[str] = []
        for key, cfg in actions.items():
            pairs = tuple((p, normalize_phrase(p)) for p in cfg.phrases if normalize_phrase(p))
            self._actions[key] = pairs
            en_pairs = tuple(
                (p, _normalize_en_surface(p))
                for p in cfg.phrases
                if _normalize_en_surface(p)
            )
            self._action_en_phrases[key] = en_pairs
            norm_phrases = [np for _, np in pairs]
            if not norm_phrases:
                # Button-only action (or phrases that normalize away): never
                # compile empty-matching action regexes, but keep it in the
                # action map for button triggering.
                self._action_objects[key] = ()
                continue
            objs = tuple(normalize_phrase(o) for o in getattr(cfg, "objects", ()) if normalize_phrase(o))
            self._action_objects[key] = objs
            all_norm_phrases.extend(norm_phrases)

            clause = _build_action_clause_pattern(norm_phrases, objs)
            self._action_clause_patterns[key] = clause

            # English / code-switching full-sentence whitelist regex (space-delimited, linear):
            en_pats = []
            for _raw_p, en_p in en_pairs:
                pat = _en_phrase_to_pattern(en_p)
                if pat:
                    en_pats.append(pat)
                    all_en_neg_patterns.append(pat)
            if en_pats:
                en_phrase_alt = "|".join(sorted(set(en_pats), key=len, reverse=True))
                en_clause = rf"(?:(?:{_EN_VERB_ALT})\s+)?(?:{en_phrase_alt})"
                self._en_clause_patterns[key] = en_clause
                self._en_action_regexes[key] = re.compile(
                    rf"^(?P<en_lead>(?:(?:{_EN_OPENER_ALT})\s+){{0,3}})"
                    rf"(?:(?P<en_modal>{_EN_MODAL_ALT})\s+)?"
                    rf"(?P<en_mid>(?:(?:please|kindly)\s+){{0,2}})"
                    rf"(?:{en_clause})"
                    rf"(?:\s+(?:for me|for us))?"
                    rf"(?:\s+(?:now|right now|again|once|once more))?"
                    rf"(?P<en_tail_polite>\s+please)?"
                    rf"(?:\s+(?:now|right now))?$"
                )

            # Full-sentence whitelist regex for single action:
            #   opener* + (uncond_modal | q_modal | bare_neng | plain_subj)? + opener* + beneficiary* + clause + soft* + (polite_suffix | q_tail)? + soft*
            pattern = (
                rf"^(?P<leading_opener>(?:{_OPENER_ALT})*)"
                rf"(?:(?P<uncond_modal>{_UNCOND_MODAL_ALT})"
                rf"|(?P<q_modal>{_Q_MODAL_ALT})"
                rf"|(?P<bare_neng>{_BARE_NENG_ALT})"
                rf"|(?P<plain_subj>{_PLAIN_SUBJ_ALT}))?"
                rf"(?P<mid_opener>(?:{_OPENER_ALT})*)"
                rf"(?P<beneficiary>(?:{_BENEFICIARY_ALT})*)"
                rf"(?P<clause>{clause})"
                rf"(?P<tail_soft_1>(?:{_SOFT_SUFFIX_ALT})*)"
                rf"(?:(?P<polite_suffix>{_POLITE_SUFFIX_ALT})|(?P<q_tail>{_Q_TAIL_ALT}))?"
                rf"(?P<tail_soft_2>(?:{_SOFT_SUFFIX_ALT})*)$"
            )
            self._single_action_regexes[key] = re.compile(pattern)

        # Dynamic negation + any configured action phrase -> STOP. Historical
        # (seen-but-no-longer-active) phrases only participate here so a
        # deleted/rejected action can never lose its negated stop command.
        all_neg_phrases = list(all_norm_phrases)
        for p in negated_stop_phrases:
            norm = normalize_phrase(p)
            if norm and len(norm) >= 2:
                all_neg_phrases.append(norm)
        if all_neg_phrases:
            all_neg_phrases = list(dict.fromkeys(all_neg_phrases))
            self._neg_action_re: re.Pattern[str] | None = re.compile(
                rf"(?:{_alt(_NEG_ACTION_PREFIX_ALTS)}){_NEG_ACTION_FILLER}(?:{_alt(all_neg_phrases)})"
            )
        else:
            self._neg_action_re = None

        # English negation + any configured or historical action phrase (incl. -ing
        # for single-word ASCII verbs) -> STOP. Stored as token tuples for strictly
        # linear O(N * _EN_NEG_MAX_GAP) matching within the same sentence.
        en_neg_phrases: list[str] = []
        for raw_list in (
            [p for pairs in self._action_en_phrases.values() for _, p in pairs],
            [_normalize_en_surface(p) for p in negated_stop_phrases if len(normalize_phrase(p)) >= 2],
        ):
            for en_p in raw_list:
                if en_p:
                    en_neg_phrases.append(en_p)
                    parts = en_p.split()
                    if len(parts) == 1:
                        ing = _en_ing_form(parts[0])
                        if ing:
                            en_neg_phrases.append(ing)
        en_neg_unique = list(dict.fromkeys(en_neg_phrases))
        self._en_neg_phrase_tokens: dict[str, set[tuple[str, ...]]] = {}
        self._en_neg_max_phrase_len: int = 0
        self._en_neg_cjk_phrases: list[str] = []
        unspaced_pats: list[str] = []
        for en_p in en_neg_unique:
            toks = tuple(en_p.split())
            if not toks:
                continue
            self._en_neg_phrase_tokens.setdefault(toks[0], set()).add(toks)
            if len(toks) > self._en_neg_max_phrase_len:
                self._en_neg_max_phrase_len = len(toks)
            if any("\u4e00" <= ch <= "\u9fff" for ch in en_p):
                self._en_neg_cjk_phrases.append(en_p)
            pat = _en_phrase_to_pattern(en_p).replace(r"(?<![a-z0-9])", "")
            if pat:
                unspaced_pats.append(pat)
        if unspaced_pats:
            en_neg_nolead_alt = "|".join(sorted(set(unspaced_pats), key=len, reverse=True))
            # Unspaced ASR joins like "don'tdance" / "can'tdancing" / "don't跳舞"
            self._en_neg_unspaced_re: re.Pattern[str] | None = re.compile(
                rf"(?<![a-z0-9])(?:[a-z]+n't|dont|cant|wont|shouldnt|wouldnt|couldnt)(?:{en_neg_nolead_alt})"
            )
        else:
            self._en_neg_unspaced_re = None

        # Multi-action command regex: parses commands joining >=2 action clauses.
        if len(self._action_clause_patterns) >= 2:
            any_clause = "|".join(f"(?:{c})" for c in self._action_clause_patterns.values())
            self._multi_action_re: re.Pattern[str] | None = re.compile(
                rf"^(?:{_MULTI_OPENER_ALT})*"
                rf"(?:{_POLITE_MODAL_ALT}|{_PLAIN_SUBJ_ALT})?"
                rf"(?:{_MULTI_OPENER_ALT})*"
                rf"(?:{_BENEFICIARY_ALT})*"
                rf"(?:{any_clause})"
                rf"(?:(?:{_CONNECTOR_ALT})?(?:{_MULTI_OPENER_ALT})*(?:{_BENEFICIARY_ALT})*(?:{any_clause})){{1,5}}"
                rf"(?:{_SOFT_SUFFIX_ALT})*"
                rf"(?:{_POLITE_SUFFIX_ALT}|{_Q_TAIL_ALT})?"
                rf"(?:{_SOFT_SUFFIX_ALT})*$"
            )
        else:
            self._multi_action_re = None

        if len(self._en_clause_patterns) >= 2:
            any_en_clause = "|".join(f"(?:{c})" for c in self._en_clause_patterns.values())
            self._en_multi_action_re: re.Pattern[str] | None = re.compile(
                rf"^(?:(?:{_EN_OPENER_ALT})\s+){{0,3}}"
                rf"(?:(?:{_EN_MODAL_ALT})\s+)?"
                rf"(?:(?:please|kindly)\s+){{0,2}}"
                rf"(?:{any_en_clause})"
                rf"(?:\s+(?:{_EN_CONNECTOR_ALT})\s+(?:{any_en_clause})){{1,5}}"
                rf"(?:\s+(?:for me|for us))?"
                rf"(?:\s+(?:now|right now|again|once|once more))?"
                rf"(?:\s+please)?"
                rf"(?:\s+(?:now|right now))?$"
            )
        else:
            self._en_multi_action_re = None

        self._custom_stop_phrases: tuple[str, ...] = tuple(
            sorted(
                {normalize_phrase(p) for p in stop_phrases if normalize_phrase(p)},
                key=len,
                reverse=True,
            )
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
                    consumed = 0
                    matched_norm_len = 0
                    while consumed < len(s) and matched_norm_len < len(w):
                        ch = s[consumed]
                        consumed += 1
                        norm_ch = normalize_phrase(ch)
                        if norm_ch:
                            matched_norm_len += len(norm_ch)
                    s = s[consumed:].lstrip(_LEADING_SEPARATORS)
                    changed = True
                    break
        return s

    def _match_en_neg_stop(self, raw_remainder: str, eff_en: str) -> str | None:
        del raw_remainder
        if not self._en_neg_phrase_tokens:
            return None
        if self._en_neg_unspaced_re is not None:
            m_u = self._en_neg_unspaced_re.search(eff_en)
            if m_u is not None:
                return m_u.group(0)
        # Scan across the whole normalized utterance (do NOT split on sentence
        # punctuation, so ASR-fragmented "Don't. Dance." / "Do not. Dance." still STOP).
        tokens = eff_en.split()
        n = len(tokens)
        for i, tok in enumerate(tokens):
            if not _is_en_neg_token(tok):
                continue
            upper = min(n, i + 1 + _EN_NEG_MAX_GAP + 1)
            for j in range(i + 1, upper):
                cands = self._en_neg_phrase_tokens.get(tokens[j])
                if cands:
                    for phrase_toks in cands:
                        plen = len(phrase_toks)
                        if j + plen <= n and tuple(tokens[j : j + plen]) == phrase_toks:
                            return " ".join(tokens[i : j + plen])
                if self._en_neg_cjk_phrases:
                    for cjk_p in self._en_neg_cjk_phrases:
                        if cjk_p in tokens[j]:
                            return f"{tok} {cjk_p}"
        return None

    def _match_stop(self, norm: str, raw_remainder: str = "", en_text: str = "") -> str | None:
        if not norm:
            return None

        eff_en = en_text or _normalize_en_surface(raw_remainder)

        # 0. English word-boundary match on pre-normalized lowercase text so
        #    "please stop" / "hold on" / "no more" match while "nonstop" /
        #    "stopwatch" / "waiter" do NOT.
        if eff_en and _HAS_ASCII_LETTER_RE.search(eff_en):
            m_en = _EN_STOP_WORD_RE.search(eff_en)
            if m_en is not None:
                return m_en.group(0)
            neg_hit = self._match_en_neg_stop(raw_remainder, eff_en)
            if neg_hit is not None:
                return neg_hit

        # 0.5 Emergency "won't stop" cues ("怎么还不停", "它不停", "怎么停不下来",
        #     "机械臂停不下来了") checked BEFORE stripping non-stop compounds.
        m_emerg = _EMERGENCY_WONT_STOP_RE.search(norm)
        if m_emerg is not None:
            return m_emerg.group(0)

        # Strip non-stop compounds ("别停", "不要停", "不停", "停车", "停电",
        # "停留", "停顿", "停不下", "暂停营业", ...) ONLY on a working copy.
        cleaned = norm
        for compound in _NON_STOP_COMPOUNDS:
            if compound in cleaned:
                cleaned = cleaned.replace(compound, "")
        if not cleaned:
            return None

        # 1. Explicit YAML stop_phrases
        for sp in self._custom_stop_phrases:
            if len(sp) >= 2 and _phrase_present(cleaned, sp):
                return sp
            if len(sp) == 1 and cleaned == sp:
                return sp

        # 2. Chinese safety-first rule: after stripping non-stop compounds, ANY
        #    remaining "停" is STOP (covers "快让它停", "叫停", "可以停了", ...).
        if "停" in cleaned:
            return "停"

        # 3. Permissive built-in non-"停" stop substrings
        for sp in _STOP_SUBSTRINGS:
            if sp in cleaned:
                return sp

        # 4. Negation + any configured action phrase ("不要跳舞", "别举起来", "不要 dance", ...) -> STOP
        if self._neg_action_re is not None:
            m = self._neg_action_re.search(cleaned)
            if m is not None:
                return m.group(0)

        # Fallback English word-boundary check on normalized text (e.g. "stop")
        m_en_norm = _EN_STOP_WORD_RE.search(cleaned)
        if m_en_norm is not None:
            return m_en_norm.group(0)

        return None

    def _classify_non_command_reason(self, norm: str, *, has_question_mark: bool) -> str:
        if any(m in norm for m in _LOG_REASON_REPORTED):
            return "not_command:reported_or_narration"
        if has_question_mark or any(m in norm for m in _LOG_REASON_QUESTION):
            return "not_command:question"
        return "not_command:outside_whitelist"

    def route(self, raw_text: str) -> RouteDecision:
        """Deterministically classify *raw_text*: permissive STOP, strict whitelist ACTION."""
        remainder = self._strip_wake_prefixes(raw_text or "")
        has_question_mark = ("?" in remainder) or ("？" in remainder)
        norm = normalize_phrase(remainder)
        en_text = _normalize_en_surface(remainder)
        has_ascii = bool(_HAS_ASCII_LETTER_RE.search(en_text))

        if not norm:
            return RouteDecision(
                kind=RouteKind.EMPTY,
                raw_text=raw_text or "",
                normalized="",
                reason="empty_or_bare_wake",
            )

        # 1. Permissive STOP check (safety-first: runs before action matching!)
        stop_hit = self._match_stop(norm, raw_remainder=remainder, en_text=en_text)
        if stop_hit is not None:
            return RouteDecision(
                kind=RouteKind.STOP,
                raw_text=raw_text,
                normalized=norm,
                matched_phrase=stop_hit,
                reason="stop_intent",
            )

        # Identify which actions' phrases appear anywhere in the sentence (for ambiguity/logging).
        mentioned_actions: list[tuple[str, str]] = []
        for action_key, phrase_pairs in self._actions.items():
            hit: str | None = None
            for raw_p, norm_p in phrase_pairs:
                if _phrase_present(norm, norm_p):
                    hit = raw_p
                    break
            if hit is None and has_ascii:
                for raw_p, en_p in self._action_en_phrases.get(action_key, ()):
                    if _phrase_present_en(en_text, en_p):
                        hit = raw_p
                        break
            if hit is not None:
                mentioned_actions.append((action_key, hit))

        if not mentioned_actions:
            return RouteDecision(
                kind=RouteKind.CHAT,
                raw_text=raw_text,
                normalized=norm,
                reason="no_action_match",
            )

        # 2. Multi-action ambiguity check (whitelist multi-action command mentioning >=2 actions)
        if len(mentioned_actions) >= 2:
            zh_amb = self._multi_action_re is not None and self._multi_action_re.match(norm)
            en_amb = (
                has_ascii
                and self._en_multi_action_re is not None
                and self._en_multi_action_re.match(en_text)
            )
            if zh_amb or en_amb:
                return RouteDecision(
                    kind=RouteKind.AMBIGUOUS,
                    raw_text=raw_text,
                    normalized=norm,
                    action_keys=tuple(k for k, _ in mentioned_actions),
                    reason="multiple_actions_matched",
                )
            return RouteDecision(
                kind=RouteKind.BLOCKED,
                raw_text=raw_text,
                normalized=norm,
                action_keys=tuple(k for k, _ in mentioned_actions),
                reason=self._classify_non_command_reason(norm, has_question_mark=has_question_mark),
            )

        # 3. Single-action STRICT whitelist full-sentence match (zero leftover chars!)
        action_key, matched_phrase = mentioned_actions[0]
        if has_ascii:
            en_re = self._en_action_regexes.get(action_key)
            if en_re is not None:
                m_en = en_re.match(en_text)
                if m_en is not None:
                    has_en_polite_or_modal = bool(
                        m_en.group("en_modal")
                        or m_en.group("en_tail_polite")
                        or "please" in (m_en.group("en_lead") or "")
                        or "kindly" in (m_en.group("en_lead") or "")
                        or "please" in (m_en.group("en_mid") or "")
                        or "kindly" in (m_en.group("en_mid") or "")
                    )
                    if has_question_mark and not has_en_polite_or_modal:
                        return RouteDecision(
                            kind=RouteKind.BLOCKED,
                            raw_text=raw_text,
                            normalized=norm,
                            action_keys=(action_key,),
                            reason="not_command:bare_question",
                        )
                    return RouteDecision(
                        kind=RouteKind.ACTION,
                        raw_text=raw_text,
                        normalized=norm,
                        action_key=action_key,
                        action_keys=(action_key,),
                        matched_phrase=matched_phrase,
                        reason="action_whitelist_matched",
                    )
        m = self._single_action_regexes[action_key].match(norm)
        if m is not None:
            has_uncond_modal = bool(m.group("uncond_modal"))
            has_q_modal = bool(m.group("q_modal"))
            has_bare_neng = bool(m.group("bare_neng"))
            beneficiary_text = m.group("beneficiary") or ""
            has_request_beneficiary = any(b in beneficiary_text for b in _REQUEST_BENEFICIARIES)
            has_polite_suffix = bool(m.group("polite_suffix"))
            has_q_tail = bool(m.group("q_tail"))
            has_question_cue = has_question_mark or has_q_tail

            # Rule 1: Bare "能" ("能跳舞", "能跳舞吗") is a capability statement/question
            # and must NOT trigger unless framed as an explicit request with a beneficiary
            # ("能帮我跳个舞吗") or polite suffix ("能跳舞好吗").
            if has_bare_neng:
                if not (has_polite_suffix or (has_request_beneficiary and has_question_cue)):
                    return RouteDecision(
                        kind=RouteKind.BLOCKED,
                        raw_text=raw_text,
                        normalized=norm,
                        action_keys=(action_key,),
                        reason="not_command:bare_neng_capability",
                    )

            # Rule 2: "可以/你可以/你能/方便" WITHOUT a question/polite tail ("可以跳舞")
            # is a bare statement (or playback echo fragment) and must NOT trigger.
            if has_q_modal and not (has_question_cue or has_polite_suffix):
                return RouteDecision(
                    kind=RouteKind.BLOCKED,
                    raw_text=raw_text,
                    normalized=norm,
                    action_keys=(action_key,),
                    reason="not_command:bare_modal_statement",
                )

            # Rule 3: Question-form utterances without any polite-request cue
            # ("跳舞吗？", "你跳舞吗") must NOT trigger.
            if has_question_cue and not (
                has_uncond_modal or has_q_modal or has_bare_neng or has_polite_suffix
            ):
                return RouteDecision(
                    kind=RouteKind.BLOCKED,
                    raw_text=raw_text,
                    normalized=norm,
                    action_keys=(action_key,),
                    reason="not_command:bare_question",
                )

            # Rule 4: Physical-arm permission questions ("把机械臂抬起来可以吗",
            # "把手臂抬起来可以吗") without a leading request cue must NOT trigger.
            clause_text = m.group("clause") or ""
            polite_suffix_text = m.group("polite_suffix") or ""
            leading_opener_text = m.group("leading_opener") or ""
            mid_opener_text = m.group("mid_opener") or ""
            tail_soft_text = (m.group("tail_soft_1") or "") + (m.group("tail_soft_2") or "")
            has_leading_polite = any(p in leading_opener_text for p in _LEADING_POLITE_OPENERS)
            if (
                polite_suffix_text in _PERMISSION_QUESTION_SUFFIXES
                and any(obj in clause_text for obj in _ARM_PERMISSION_OBJECTS)
                and not (has_uncond_modal or has_q_modal or has_bare_neng or has_request_beneficiary or has_leading_polite)
            ):
                return RouteDecision(
                    kind=RouteKind.BLOCKED,
                    raw_text=raw_text,
                    normalized=norm,
                    action_keys=(action_key,),
                    reason="not_command:arm_permission_question",
                )

            # Rule 5 (M1 #2): Bare "机械臂"/"机器人" (not preceded by imperative
            # "让"/"叫") combined with narration/exclamation openers ("诶"/"哎"/"嗯"/
            # "那"/"现在"), verb "开始", or exclamatory tail ("啊"/"呀"/"哦"/"哈")
            # is bystander commentary ("诶，机械臂跳舞啊", "现在机械臂跳舞",
            # "机械臂开始跳舞", "机器人跳舞呀") and must NOT trigger.
            stripped_beneficiary = beneficiary_text
            for imp in _IMPERATIVE_ROBOT_ADDRESSES:
                stripped_beneficiary = stripped_beneficiary.replace(imp, "")
            has_bare_robot_address = any(
                noun in stripped_beneficiary for noun in _BARE_ROBOT_ADDRESSES
            )
            if has_bare_robot_address:
                all_openers = leading_opener_text + mid_opener_text
                has_narration_opener = any(op in all_openers for op in _NARRATION_EXCL_OPENERS)
                has_kaishi_verb = clause_text.startswith("开始")
                has_excl_tail = any(p in tail_soft_text for p in _EXCL_SUFFIX_PARTICLES)
                if has_narration_opener or has_kaishi_verb or has_excl_tail:
                    return RouteDecision(
                        kind=RouteKind.BLOCKED,
                        raw_text=raw_text,
                        normalized=norm,
                        action_keys=(action_key,),
                        reason="not_command:bare_robot_narration",
                    )

            return RouteDecision(
                kind=RouteKind.ACTION,
                raw_text=raw_text,
                normalized=norm,
                action_key=action_key,
                action_keys=(action_key,),
                matched_phrase=matched_phrase,
                reason="action_whitelist_matched",
            )

        # Sentence mentions an action word but has leftover words outside the command whitelist -> NO trigger.
        return RouteDecision(
            kind=RouteKind.BLOCKED,
            raw_text=raw_text,
            normalized=norm,
            action_keys=(action_key,),
            reason=self._classify_non_command_reason(norm, has_question_mark=has_question_mark),
        )


__all__ = ["RouteDecision", "RouteKind", "ShowroomRouter"]
