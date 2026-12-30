"""Generic ASR-backed wake source reusing resident Silero VAD and SLV WebSocket."""
from __future__ import annotations

import logging
import re
import time
import unicodedata
from typing import Any, Sequence

from ovs_agent.kws.compiler import PhraseCompiler
from ovs_agent.wake_source import WakeSource

logger = logging.getLogger(__name__)

_CJK_RE = re.compile(r"[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_KEEP_CHARS_RE = re.compile(r"[^\w\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af\s]+")
_WS_RE = re.compile(r"\s+")


def normalise_wake_phrases(phrases: Sequence[str]) -> tuple[str, ...]:
    """Validate and normalise wake phrases (same contract as PhraseCompiler)."""
    return PhraseCompiler.normalise(phrases)


def _normalise_text(text: str) -> str:
    value = unicodedata.normalize("NFKC", str(text or "")).lower()
    value = value.replace("_", " ")
    value = _KEEP_CHARS_RE.sub(" ", value)
    return _WS_RE.sub(" ", value).strip()


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if abs(len(a) - len(b)) > 1:
        return abs(len(a) - len(b))
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _match_once(
    norm_text: str,
    norm_phrase: str,
    *,
    fuzzy: bool,
) -> tuple[int, int] | None:
    """Return (start, end) span in ``norm_text`` if ``norm_phrase`` matches."""
    if not norm_text or not norm_phrase:
        return None
    if _CJK_RE.search(norm_phrase):
        target = norm_phrase.replace(" ", "")
        chars: list[str] = []
        orig_idx: list[int] = []
        for idx, ch in enumerate(norm_text):
            if not ch.isspace():
                chars.append(ch)
                orig_idx.append(idx)
        compact = "".join(chars)
        pos = compact.find(target)
        if pos < 0:
            return None
        return (orig_idx[pos], orig_idx[pos + len(target) - 1] + 1)

    # Pure ASCII/alphanumeric phrase: enforce word boundaries first.
    m = re.search(rf"(?<!\w){re.escape(norm_phrase)}(?!\w)", norm_text)
    if m is not None:
        return (m.start(), m.end())

    # Controlled fuzzy match: only for ASCII phrases >= 7 chars, edit distance <= 1.
    if fuzzy and norm_phrase.isascii() and len(norm_phrase) >= 7:
        phrase_words = norm_phrase.split()
        span_matches = list(re.finditer(r"\S+", norm_text))
        k = len(phrase_words)
        for i in range(len(span_matches) - k + 1):
            s = span_matches[i].start()
            e = span_matches[i + k - 1].end()
            window = norm_text[s:e]
            if _levenshtein(window, norm_phrase) <= 1:
                return (s, e)
    return None


def match_wake_phrase(
    text: str,
    phrases: Sequence[str],
    *,
    fuzzy: bool = True,
) -> tuple[str, str] | None:
    """Match a wake phrase at the start of ``text`` and return ``(phrase, remainder)``.

    ``remainder`` strips the matched wake phrase prefix and any repeated
    occurrences of that phrase (e.g. ``"Hey Jarvis. Hey Jarvis."`` -> ``""``).
    """
    norm_text = _normalise_text(text)
    if not norm_text:
        return None
    for phrase in phrases:
        norm_phrase = _normalise_text(phrase)
        span = _match_once(norm_text, norm_phrase, fuzzy=fuzzy)
        if span is None or span[0] != 0:
            continue
        remainder = norm_text[span[1]:].strip()
        # Strip repeated wake phrases from the start of the remainder.
        while remainder:
            rep = _match_once(remainder, norm_phrase, fuzzy=False)
            if rep is None or rep[0] != 0:
                break
            remainder = remainder[rep[1]:].strip()
        # Require exact recognition for commands. Fuzzy matches can still wake alone.
        if remainder and _match_once(norm_text, norm_phrase, fuzzy=False) != span:
            continue
        return (str(phrase), remainder)
    return None


class AsrWakeSource(WakeSource):
    """Wake source driven by Silero VAD + resident Qwen3-ASR over SLV WS.

    Exposes a pure synchronous ``process_sleep_chunk()`` state machine so sleep
    gating, RMS filtering, EOS timing, and awaiting-final guards are tested
    deterministically without sleeps or live audio devices.
    """

    name = "asr_wake"
    is_runtime_wake_source = True
    asr_sleep_wake = True
    local_audio = False

    def __init__(
        self,
        app,
        *,
        phrases: Sequence[str],
        model_name: str = "Qwen3-ASR-0.6B",
        min_rms: float = 0.035,
        speech_min_ms: int = 200,
        silence_ms: int = 450,
        max_speech_ms: int = 3000,
        # Allow a cold TRT worker to load and finish its first inference before WS recovery.
        awaiting_final_timeout_s: float = 12.0,
        cooldown_s: float = 2.0,
        fuzzy: bool = True,
        one_shot_command: bool = True,
    ) -> None:
        super().__init__(app)
        self._phrases = tuple(phrases)
        self._model_name = str(model_name)
        self._min_rms = float(min_rms)
        self._speech_min_ms = max(0, int(speech_min_ms))
        self._silence_ms = max(1, int(silence_ms))
        self._max_speech_ms = max(1, int(max_speech_ms))
        self._awaiting_final_timeout_s = max(0.1, float(awaiting_final_timeout_s))
        self._cooldown_s = float(cooldown_s)
        self._fuzzy = bool(fuzzy)
        self._one_shot_command = bool(one_shot_command)

        self._ready = False
        self._vad_ok = False
        self._last_chunk_ts: float | None = None
        self._last_wake_ts = 0.0
        # Sleep VAD FSM state
        self._active = False
        self._candidate_ms = 0
        self._speech_ms = 0
        self._silence_acc_ms = 0
        self._peak_rms = 0.0
        self._awaiting_final_until = 0.0
        self.speech_window: tuple[float, float] | None = None
        self._speech_start = 0.0
        self._last_voiced = 0.0

    @property
    def min_rms(self) -> float:
        return self._min_rms

    @min_rms.setter
    def min_rms(self, value: float) -> None:
        self._min_rms = max(0.0, float(value))

    @property
    def phrases(self) -> tuple[str, ...]:
        return self._phrases

    def last_chunk_ts(self) -> float | None:
        return self._last_chunk_ts

    def request_restart(self) -> None:
        self.reset_sleep_vad_state()

    def _sync_app_phrases(self, old_phrases: set[str] | None = None) -> None:
        cfg = getattr(self.app, "config", None)
        if cfg is None:
            return
        old = old_phrases or set()
        existing = [
            p for p in (getattr(cfg, "wake_phrases", []) or []) if p not in old
        ]
        cfg.wake_phrases = list(dict.fromkeys([*self._phrases, *existing]))

    @property
    def requested_language(self) -> str:
        cfg = getattr(getattr(self.app, "config", None), "slv_config", {}) or {}
        return str(cfg.get("asr_language") or "auto").strip().lower()

    def language_status(self) -> dict[str, Any]:
        requested = self.requested_language
        conflict = (
            (requested == "en" and any(_CJK_RE.search(p) for p in self._phrases))
            or (requested == "zh" and any(re.search("[a-zA-Z]", p) for p in self._phrases))
        )
        return {
            "effective_asr_language": "auto" if conflict else requested,
            "asr_language_conflict": conflict,
        }

    def recognition_config(self) -> dict[str, str]:
        """Choose one language for the shared wake/command connection."""
        config = getattr(getattr(self.app, "config", None), "slv_config", {}) or {}
        hints = list(self._phrases)
        commands = getattr(self.app, "asr_command_phrases", None)
        if callable(commands):
            hints.extend(commands())
        # Preserve explicit operator hints and never split a phrase at the limit.
        context = str(config.get("asr_context") or "").strip()
        for phrase in dict.fromkeys(hints):
            term = " ".join(phrase.split())
            if term and len(context) + len(term) + 2 <= 4096:
                context = f"{context}, {term}" if context else term
        return {
            "asr_language": self.language_status()["effective_asr_language"],
            "asr_context": context,
        }

    def sync_recognition(self) -> None:
        config = self.recognition_config()
        requested = self.requested_language
        if requested != config["asr_language"]:
            logger.warning("ASR language conflict requested=%s effective=auto for wake and commands", requested)
        slv = getattr(self.app, "slv", None)
        if isinstance(getattr(slv, "config", None), dict):
            slv.config.update(config)

    def setup(self) -> bool:
        try:
            self._phrases = normalise_wake_phrases(self._phrases)
        except Exception:
            logger.exception("AsrWakeSource setup failed: invalid wake phrases")
            self._ready = False
            return False
        self._sync_app_phrases()
        self.sync_recognition()
        self._vad_ok = getattr(self.app, "_client_vad", True) is not None
        if not self._vad_ok:
            logger.error("ASR wake requires client VAD. Check client_vad_backend and model installation.")
        slv = getattr(self.app, "slv", None)
        if hasattr(slv, "asr_config_provider"):
            slv.asr_config_provider = self.recognition_config
        self._ready = True
        logger.info("AsrWakeSource ready: %d phrase(s) model=%s", len(self._phrases), self._model_name)
        return True

    def status(self) -> dict[str, Any]:
        return {
            "available": self._ready,
            "running": self._ready and self._vad_ok,
            "backend": "asr",
            "vad_backend": str(getattr(getattr(self.app, "_client_vad", None), "name", "") or ""),
            "min_rms": self._min_rms,
            **self.language_status(),
            "phrases": list(self._phrases),
            "last_audio_chunk_ts": self._last_chunk_ts,
            "last_wake_ts": self._last_wake_ts or None,
            "model_name": self._model_name,
            "tokens_type": "asr",
            "language_profile": "multilingual",
        }

    async def validate_phrases(self, phrases: Sequence[str]) -> tuple[str, ...]:
        return normalise_wake_phrases(phrases)

    async def update_phrases(self, phrases: Sequence[str]) -> tuple[str, ...]:
        normalised = normalise_wake_phrases(phrases)
        previous = self._phrases
        if normalised == previous:
            return previous
        old_phrases = set(previous)
        self._phrases = normalised
        self._sync_app_phrases(old_phrases)
        self.sync_recognition()
        reconnect = getattr(getattr(self.app, "slv", None), "reconnect", None)
        if callable(reconnect):
            try:
                await reconnect()
            except Exception:
                self._phrases = previous
                self._sync_app_phrases(set(normalised))
                self.sync_recognition()
                raise
        return self._phrases

    def reset_sleep_vad_state(self) -> None:
        self.speech_window = None
        self._active = False
        self._candidate_ms = 0
        self._speech_ms = 0
        self._silence_acc_ms = 0
        self._peak_rms = 0.0
        self._awaiting_final_until = 0.0

    def process_sleep_chunk(
        self,
        chunk: bytes,
        *,
        chunk_ms: int,
        is_speech: bool,
        rms: float,
        now: float | None = None,
    ) -> str:
        """Return idle, start, stream, eos, abort_quiet, waiting or timeout."""
        ts = time.monotonic() if now is None else float(now)
        self._last_chunk_ts = ts
        dt = max(1, int(chunk_ms))
        rms_val = max(0.0, float(rms))

        if self._awaiting_final_until > 0.0:
            if ts < self._awaiting_final_until:
                return "waiting"
            logger.warning("sleep ASR final timeout")
            self.reset_sleep_vad_state()
            return "timeout"

        if not self._active:
            if is_speech:
                self._candidate_ms += dt
                self._peak_rms = max(self._peak_rms, rms_val)
                if self._candidate_ms >= self._speech_min_ms:
                    if self._peak_rms < self._min_rms:
                        logger.info("sleep VAD quiet peak_rms=%.4f min_rms=%.4f", self._peak_rms, self._min_rms)
                        self._candidate_ms = 0
                        self._peak_rms = 0.0
                        return "abort_quiet"
                    self._speech_start = ts - self._candidate_ms / 1000.0
                    self._last_voiced = ts
                    self.speech_window = None
                    self._active = True
                    self._speech_ms = self._candidate_ms
                    self._candidate_ms = 0
                    self._silence_acc_ms = 0
                    return "start"
            else:
                self._candidate_ms = 0
                self._peak_rms = 0.0
            return "idle"

        # Active sleep utterance streaming to SLV.
        self._speech_ms += dt
        self._peak_rms = max(self._peak_rms, rms_val)
        if is_speech:
            self._last_voiced = ts
            self._silence_acc_ms = 0
        else:
            self._silence_acc_ms += dt

        if self._silence_acc_ms >= self._silence_ms or self._speech_ms >= self._max_speech_ms:
            self.speech_window = (self._speech_start, self._last_voiced)
            logger.info("sleep VAD eos duration_ms=%d tail_ms=%d peak_rms=%.4f min_rms=%.4f",
                        self._speech_ms, self._silence_acc_ms, self._peak_rms, self._min_rms)
            self._active = False
            self._candidate_ms = 0
            self._speech_ms = 0
            self._silence_acc_ms = 0
            self._peak_rms = 0.0
            self._awaiting_final_until = ts + self._awaiting_final_timeout_s
            return "eos"
        return "stream"

    async def handle_sleep_asr_final(self, text: str) -> tuple[bool, str]:
        """Match an ASRFinal received while SLEEPING; returns ``(matched, remainder)``."""
        now = time.monotonic()
        if not self._awaiting_final_until or now >= self._awaiting_final_until:
            logger.info("sleep ASR ignored unsolicited or late final")
            return (False, "")
        window = self.speech_window
        self.reset_sleep_vad_state()
        logger.info("sleep ASR final text=%r", text[:256])
        match = match_wake_phrase(text, self._phrases, fuzzy=self._fuzzy)
        if match is None:
            logger.info("sleep ASR no wake match")
            return (False, "")
        phrase, remainder = match
        if self._last_wake_ts > 0.0 and (now - self._last_wake_ts) <= self._cooldown_s:
            logger.info("sleep ASR wake suppressed by cooldown")
            return (False, "")
        self.speech_window = window
        self._last_wake_ts = now
        logger.info("WAKE detected (asr): phrase=%r", phrase)
        return (True, remainder if self._one_shot_command else "")


__all__ = ["AsrWakeSource", "match_wake_phrase", "normalise_wake_phrases"]
