"""Low-latency clause buffer for streaming synthesis.

Behaviour + sizing mirror ``server/core/v2v.py::LowLatencyTTSBuffer`` (CJK
first clause 6 / 22 / 22, steady-state min 15 / target 24 / max 40; Latin first
clause 12 / 24 / 40, steady-state 24 / 48 / 80) so the Wyoming path chunks text
the same way our own v2v path does. It is re-implemented here rather than
imported because this adapter is a standalone service that must not depend on
the voice image.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Iterator, Optional

MIN_SENTENCE_CHARS = 2

_CJK_LANGS = ("zh", "chinese", "ja", "japanese", "ko", "korean")


def _env_int(key: str, default: int) -> int:
    try:
        return int(os.environ.get(key, default))
    except (TypeError, ValueError):
        return default


def _env_truthy(value: Optional[str], *, default: bool = False) -> bool:
    if value is None:
        return default
    v = str(value).strip()
    if len(v) >= 2 and v[0] == v[-1] and v[0] in ('"', "'"):
        v = v[1:-1].strip()
    if not v:
        return default
    low = v.lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    return default


def _has_speakable_text(text: str) -> bool:
    return any(ch.isalnum() for ch in text)


def contains_cjk(text: str) -> bool:
    for ch in text:
        o = ord(ch)
        if (
            0x4E00 <= o <= 0x9FFF      # CJK unified ideographs
            or 0x3400 <= o <= 0x4DBF   # ext A
            or 0x3040 <= o <= 0x30FF   # kana
            or 0xAC00 <= o <= 0xD7AF   # hangul
        ):
            return True
    return False


@dataclass
class ClauseBuffer:
    language: Optional[str] = None
    min_chars: Optional[int] = None
    target_chars: Optional[int] = None
    max_chars: Optional[int] = None
    first_min_chars: Optional[int] = None
    first_target_chars: Optional[int] = None
    first_max_chars: Optional[int] = None
    first_clause_enabled: Optional[bool] = None
    _buf: str = field(default="", init=False, repr=False)
    _emitted_chunks: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        lang = (self.language or "").strip().lower()
        cjk = lang in _CJK_LANGS
        prefix = "OVS_TTS_LOW_LATENCY_CJK" if cjk else "OVS_TTS_LOW_LATENCY_LATIN"
        explicit_steady = any(v is not None for v in (self.min_chars, self.target_chars, self.max_chars))
        explicit_first = any(v is not None for v in (self.first_min_chars, self.first_target_chars, self.first_max_chars))

        self.min_chars = max(2, int(_env_int(f"{prefix}_MIN_CHARS", 15 if cjk else 24) if self.min_chars is None else self.min_chars))
        self.target_chars = max(self.min_chars, int(_env_int(f"{prefix}_TARGET_CHARS", 24 if cjk else 48) if self.target_chars is None else self.target_chars))
        self.max_chars = max(self.target_chars, int(_env_int(f"{prefix}_MAX_CHARS", 40 if cjk else 80) if self.max_chars is None else self.max_chars))

        if self.first_clause_enabled is None:
            self.first_clause_enabled = (
                False if (explicit_steady and not explicit_first)
                else _env_truthy(os.environ.get("OVS_TTS_LOW_LATENCY_FIRST_CLAUSE"), default=True)
            )
        if self.first_clause_enabled:
            self.first_min_chars = max(2, int(_env_int(f"{prefix}_FIRST_MIN_CHARS", 6 if cjk else 12) if self.first_min_chars is None else self.first_min_chars))
            self.first_target_chars = max(self.first_min_chars, int(_env_int(f"{prefix}_FIRST_TARGET_CHARS", 22 if cjk else 24) if self.first_target_chars is None else self.first_target_chars))
            self.first_max_chars = max(self.first_target_chars, int(_env_int(f"{prefix}_FIRST_MAX_CHARS", 22 if cjk else 40) if self.first_max_chars is None else self.first_max_chars))
        else:
            self.first_min_chars, self.first_target_chars, self.first_max_chars = self.min_chars, self.target_chars, self.max_chars

    def _active_limits(self) -> tuple[int, int, int]:
        if self._emitted_chunks == 0:
            return (int(self.first_min_chars), int(self.first_target_chars), int(self.first_max_chars))
        return (int(self.min_chars), int(self.target_chars), int(self.max_chars))

    def add(self, chunk: str) -> Iterator[str]:
        if not chunk:
            return
        self._buf += chunk
        yield from self._emit(final=False)

    def flush(self) -> Iterator[str]:
        try:
            yield from self._emit(final=True)
        finally:
            self._emitted_chunks = 0

    def reset(self) -> None:
        self._buf = ""
        self._emitted_chunks = 0

    def is_empty(self) -> bool:
        return not self._buf.strip()

    # ------------------------------------------------------------------ impl
    def _emit(self, *, final: bool) -> Iterator[str]:
        while True:
            part = self._next(final=final)
            if part is None:
                return
            if not part:
                continue
            self._emitted_chunks += 1
            yield part

    def _next(self, *, final: bool) -> Optional[str]:
        stripped = self._buf.lstrip(" \t\r\n。！？!?；;，,、：:")
        if stripped != self._buf:
            self._buf = stripped
        if not self._buf:
            return None

        if final:
            out = self._buf.strip()
            self._buf = ""
            return out if out and _has_speakable_text(out) else None

        min_chars, target_chars, max_chars = self._active_limits()
        is_cjk = contains_cjk(self._buf) or (self.language or "").lower() in _CJK_LANGS
        hard_breaks = "。！？!?；;\n"
        soft_breaks = "，,、：:" if is_cjk else ",;:"
        bound = min(len(self._buf), max_chars)

        hard_idx = self._first_break(self._buf[:bound], hard_breaks)
        if hard_idx >= 0:
            end = hard_idx + 1
            if len(self._buf[:end].strip()) >= MIN_SENTENCE_CHARS:
                return self._take(end)

        soft_idx = self._last_break(self._buf, soft_breaks, limit=bound)
        if soft_idx >= 0 and len(self._buf[: soft_idx + 1].strip()) >= min_chars:
            return self._take(soft_idx + 1)
        if soft_idx >= 0 and len(self._buf.strip()) >= target_chars:
            return self._take(bound)

        threshold = max_chars if is_cjk else target_chars
        if len(self._buf.strip()) < threshold:
            return None

        end = self._length_cut(
            is_cjk=is_cjk,
            min_chars=min_chars,
            target_chars=target_chars,
            max_chars=max_chars,
        )
        if end <= 0:
            return None
        return self._take(end)

    def _take(self, end: int) -> str:
        out = self._buf[:end].strip()
        self._buf = self._buf[end:].lstrip()
        return out if out and _has_speakable_text(out) else ""

    @staticmethod
    def _first_break(text: str, chars: str) -> int:
        found = [text.find(c) for c in chars if text.find(c) >= 0]
        return min(found) if found else -1

    @staticmethod
    def _last_break(text: str, chars: str, *, limit: int) -> int:
        window = text[:limit]
        found = [window.rfind(c) for c in chars if window.rfind(c) >= 0]
        return max(found) if found else -1

    def _length_cut(
        self,
        *,
        is_cjk: bool,
        min_chars: int,
        target_chars: int,
        max_chars: int,
    ) -> int:
        limit = min(len(self._buf), max_chars)
        if is_cjk:
            soft_idx = self._last_break(self._buf, "，,、：:", limit=limit)
            if soft_idx >= min_chars - 1:
                return soft_idx + 1
            return limit
        window = self._buf[:limit]
        for idx in range(len(window) - 1, min_chars - 2, -1):
            if window[idx].isspace():
                return idx + 1
        return min(len(self._buf), target_chars)
