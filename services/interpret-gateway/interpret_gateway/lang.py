"""Language mapping, Qwen3 ASR prefix stripping, and CJK-ratio fallback."""
from __future__ import annotations

import re

VALID_SRC = ("auto", "zh", "en")
VALID_TGT = ("zh", "en", "other")


def resolve_tgt(tgt: str, src_lang: str) -> str:
    """Concrete output language for a seg. ``tgt="other"`` flips zh<->en."""
    if tgt == "other":
        return "en" if src_lang == "zh" else "zh"
    return tgt


SRC_TO_ASR_LANGUAGE: dict[str, str] = {
    "zh": "Chinese",
    "en": "English",
    "auto": "auto",
}

SHORT_TO_FLORES: dict[str, str] = {
    "zh": "zho_Hans",
    "en": "eng_Latn",
}

# Normalize ASR-reported language names / codes into gateway short codes.
_ASR_REPORTED_TO_SHORT: dict[str, str] = {
    "chinese": "zh",
    "mandarin": "zh",
    "cantonese": "zh",
    "zh": "zh",
    "zh-cn": "zh",
    "zh-hans": "zh",
    "zh-hant": "zh",
    "zho_hans": "zh",
    "zho_hant": "zh",
    "yue_hant": "zh",
    "english": "en",
    "en": "en",
    "en-us": "en",
    "en-gb": "en",
    "eng_latn": "en",
}

# Qwen3-ASR may prepend "language Chinese<asr_text>..." or "language None<asr_text>..."
_QWEN3_PREFIX_RE = re.compile(
    r"^\s*language\s+([A-Za-z0-9_-]+)\s*<asr_text>\s*",
    re.IGNORECASE,
)


def strip_qwen3_prefix(text: str) -> tuple[str, str | None]:
    """Strip Qwen3-ASR language prefix if present.

    Returns ``(clean_text, normalized_short_lang_or_none)``.
    """
    if not text:
        return "", None
    match = _QWEN3_PREFIX_RE.match(text)
    if not match:
        return text, None
    raw_lang = match.group(1)
    clean_text = text[match.end() :]
    return clean_text, normalize_asr_language(raw_lang)


def normalize_asr_language(raw: str | None) -> str | None:
    """Map an ASR-reported language string to ``'zh'`` or ``'en'``, or ``None``."""
    if not raw:
        return None
    cleaned = raw.strip().lower()
    if not cleaned or cleaned == "none" or cleaned == "auto":
        return None
    return _ASR_REPORTED_TO_SHORT.get(cleaned)


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF  # CJK Unified Ideographs
        or 0x3400 <= code <= 0x4DBF  # CJK Extension A
        or 0xF900 <= code <= 0xFAFF  # CJK Compatibility Ideographs
    )


def detect_lang_by_cjk_ratio(text: str, threshold: float = 0.30) -> str:
    """Return ``'zh'`` if CJK character ratio exceeds ``threshold``, else ``'en'``."""
    non_ws = [ch for ch in text if not ch.isspace()]
    if not non_ws:
        return "en"
    cjk_count = sum(1 for ch in non_ws if _is_cjk_char(ch))
    if (cjk_count / len(non_ws)) > threshold:
        return "zh"
    return "en"


_EN_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9'\-]*")


def dominant_language_scores(text: str) -> tuple[int, float]:
    """Return ``(zh_score, en_score)`` per the spec's per-sentence rule.

    zh = number of CJK chars; en = English words x 1.5, not counting tokens
    containing digits (RK3576, Qwen3) or all-caps acronyms of <= 5 letters
    (NPU, TOPS, ASR).
    """
    zh = sum(1 for ch in text if _is_cjk_char(ch))
    words = 0
    for tok in _EN_WORD_RE.findall(text):
        if any(c.isdigit() for c in tok):
            continue
        letters = tok.replace("'", "").replace("-", "")
        if letters.isupper() and len(letters) <= 5:
            continue
        words += 1
    return zh, words * 1.5


def resolve_segment_language(
    src_param: str,
    asr_reported_lang: str | None,
    text: str,
) -> str:
    """Decide segment source language (``'zh'`` or ``'en'``).

    - Fixed ``src_param`` (``'zh'``/``'en'``) wins.
    - ``auto``: the dominant language of the text wins (see
      :func:`dominant_language_scores`); on a tie use the ASR-reported
      language, else ``'zh'``.
    """
    if src_param in ("zh", "en"):
        return src_param
    zh, en = dominant_language_scores(text)
    if zh > en:
        return "zh"
    if en > zh:
        return "en"
    normalized = normalize_asr_language(asr_reported_lang)
    return normalized if normalized is not None else "zh"


def to_asr_language(src_param: str) -> str:
    """Convert gateway ``src`` query param to `/asr/stream` ``language`` param."""
    return SRC_TO_ASR_LANGUAGE[src_param]


def to_flores(short_lang: str) -> str:
    """Convert gateway short code (``'zh'``/``'en'``) to NLLB FLORES code."""
    return SHORT_TO_FLORES[short_lang]
