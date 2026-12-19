"""Production adapter for the Supertonic 3 RKNN voice.

The RKNN runner is kept in :mod:`supertonic_rk`.  This module owns the
service contract, text preprocessing and WAV/PCM conversion.
"""
from __future__ import annotations

import io
import json
from concurrent.futures import CancelledError
from time import perf_counter
import os
import re
import threading
from pathlib import Path
from typing import Optional
from unicodedata import normalize

import numpy as np

from server.core.supertonic_rk import Runtime, CapacityError
from server.core import supertonic_normalize
from server.core.tts_backend import TTSBackend, TTSCapability, TTSInputError

_SENTENCE_END = re.compile(r"(?<=\.)\s+|(?<=[!?。।؟])(?![!?。।؟])|\n+")
_LANGS = frozenset(
    "en ko ja ar bg cs da de el es et fi fr hi hr hu id it lt lv nl pl pt ro ru sk sl sv tr uk vi".split()
)
_LANGUAGE_ALIASES = {
    "english": "en",
    "japanese": "ja",
    "korean": "ko",
}


class _UnicodeText:
    """Small copy of the upstream Unicode front end, without model imports."""

    def __init__(self, path: Path):
        self.index = json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def clean(text: str) -> str:
        # Keep composed syllables intact until an individual segment is encoded.
        text = normalize("NFKC", text)
        text = text.translate(str.maketrans({"–": "-", "‑": "-", "—": "-", "_": " "}))
        text = text.translate(str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'",
                                            "´": "'", "`": "'", "«": '"', "»": '"'}))
        text = re.sub(r"[\[\]|/#→←]", " ", text)
        text = text.replace("@", " at ")
        text = re.sub(r"[^\S\n]+", " ", text).strip()
        if not text:
            raise TTSInputError("Supertonic text is empty after preprocessing")
        return text

    def encode(self, text: str, lang: str) -> np.ndarray:
        text = normalize("NFKD", text)
        if any(ord(char) > 0xFFFF for char in text):
            raise TTSInputError("Supertonic cannot encode non-BMP characters")
        if lang not in _LANGS:
            raise TTSInputError(f"unsupported Supertonic language: {lang}")
        if not text:
            raise TTSInputError("Supertonic text is empty after preprocessing")
        if "<" in text or ">" in text:
            raise TTSInputError("Supertonic text cannot contain tags")
        if not re.search(r"[.!?;:,'\"')\]}…。」』】〉》›»]$", text):
            text += "."
        tagged = f"<{lang}>{text}</{lang}>"
        ids = []
        for char in tagged:
            value = self.index[ord(char)] if ord(char) < len(self.index) else -1
            if value < 0:
                raise TTSInputError(f"Supertonic cannot encode U+{ord(char):04X}")
            ids.append(value)
        return np.asarray(ids, dtype=np.int64)


class SupertonicBackend(TTSBackend):
    supports_hot_reload = False
    supports_full_text_stream = True
    supports_finite_cancellation = True

    def __init__(self) -> None:
        self._root = Path(os.environ.get("TTS_SUPERTONIC_MODEL_DIR", "/opt/tts/models/supertonic3"))
        self._runner = None
        self._unicode = None
        self._lock = threading.RLock()

    @property
    def name(self) -> str:
        return "rk.supertonic3"

    @property
    def capabilities(self) -> set[TTSCapability]:
        return {TTSCapability.BASIC_TTS, TTSCapability.STREAMING,
                TTSCapability.MULTI_LANGUAGE, TTSCapability.MULTI_SPEAKER}

    @property
    def sample_rate(self) -> int:
        return 44100

    def is_ready(self) -> bool:
        return self._runner is not None

    def preload(self) -> None:
        with self._lock:
            if self.is_ready():
                return
            processor = _UnicodeText(self._root / "onnx" / "unicode_indexer.json")
            runner = Runtime(self._root)
            self._unicode, self._runner = processor, runner

    def unload(self) -> None:
        with self._lock:
            runner, self._runner = self._runner, None
            self._unicode = None
            if runner is not None:
                runner.close()

    def _prepare(self, text, speaker_id=None, speed=None, pitch_shift=None,
                 language=None, voice=None, speaker_embedding=None, **kwargs):
        if pitch_shift not in (None, 0) or speaker_embedding is not None:
            raise TTSInputError("Supertonic does not support pitch_shift or cloning")
        if speaker_id not in (None, 0, 1):
            raise TTSInputError(f"unsupported Supertonic speaker_id: {speaker_id}")
        if voice is None:
            voice = "M3" if speaker_id == 1 else "F1"
        if voice not in ("F1", "M3"):
            raise TTSInputError(f"unsupported Supertonic voice: {voice}")
        speed = 1.05 if speed is None else speed
        if not 0.5 <= speed <= 2.0:
            raise TTSInputError("Supertonic speed must be between 0.5 and 2")
        requested_language = (language or "en").strip().lower()
        requested_language = _LANGUAGE_ALIASES.get(requested_language, requested_language)
        lang = re.split("[-_]", requested_language)[0]
        if lang not in _LANGS:
            raise TTSInputError(f"unsupported Supertonic language: {language!r}")
        if not isinstance(text, str) or not text.strip() or len(text) > 2000:
            raise TTSInputError("Supertonic text must contain 1 to 2000 characters")
        cooked = _UnicodeText.clean(supertonic_normalize.normalize_text(text, lang))
        pieces = [s.strip() for s in _SENTENCE_END.split(cooked) if s.strip()]
        with self._lock:
            if not self.is_ready():
                raise RuntimeError("Supertonic is not loaded")
            # Validate the entire request before generating any audio.
            for piece in pieces:
                self._unicode.encode(piece, lang)
        return pieces, lang, voice, speed

    def _chunks(self, pieces, lang, voice, speed, cancel):
        pending = list(reversed(pieces))
        while pending:
            if cancel is not None and cancel.is_set():
                raise CancelledError()
            piece = pending.pop()
            with self._lock:
                if not self.is_ready():
                    raise RuntimeError("Supertonic is not loaded")
                ids = self._unicode.encode(piece, lang)
                try:
                    audio = self._runner.render(ids, voice, speed, cancel)
                except CapacityError:
                    # Prefer a nearby word boundary. Languages without spaces
                    # are split before NFKD, keeping Hangul syllables intact.
                    if len(piece) < 2:
                        raise
                    mid = len(piece) // 2
                    boundaries = [m.end() for m in re.finditer(r"[\s,;，、]", piece)
                                  if len(piece) / 4 <= m.end() <= 3 * len(piece) / 4]
                    cut = min(boundaries, key=lambda i: abs(i - mid), default=mid)
                    pending.extend((piece[cut:].strip(), piece[:cut].strip()))
                    continue
                # Detach from NPU-owned memory before another call can reuse it.
                pcm = np.clip(np.floor(audio * 32768), -32768, 32767).astype("<i2").tobytes()
            if cancel is not None and cancel.is_set():
                raise CancelledError()
            yield pcm

    def synthesize(self, text: str, speaker_id: Optional[int] = None,
                   speed: Optional[float] = None, pitch_shift: Optional[float] = None,
                   language: Optional[str] = None, **kwargs) -> tuple[bytes, dict]:
        import wave
        started = perf_counter()
        args = self._prepare(text, speaker_id, speed, pitch_shift, language, **kwargs)
        pcm = b"".join(self._chunks(*args, kwargs.get("cancel_event")))
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav:
            wav.setparams((1, 2, self.sample_rate, 0, "NONE", "not compressed"))
            wav.writeframes(pcm)
        samples = len(pcm) // 2
        duration = samples / self.sample_rate
        elapsed = perf_counter() - started
        return buf.getvalue(), {"backend": self.name, "sample_rate": self.sample_rate,
                                "language": args[1], "voice": args[2], "num_samples": samples,
                                "duration": duration, "inference_time": elapsed, "rtf": elapsed / duration}

    def generate_streaming(self, text: str, **kwargs):
        """Yield one PCM16 block per sentence or capacity-limited fragment."""
        try:
            yield from self._chunks(*self._prepare(text, **kwargs), kwargs.get("cancel_event"))
        except CancelledError:
            return
