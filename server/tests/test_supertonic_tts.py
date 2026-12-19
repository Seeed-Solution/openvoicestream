import io
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from server.core.supertonic_tts import SupertonicBackend, _UnicodeText
from server.core.supertonic_rk import CapacityError


def _index(tmp_path: Path) -> Path:
    values = [-1] * 65536
    for i in range(65536):
        values[i] = i
    path = tmp_path / "unicode_indexer.json"
    path.write_text(json.dumps(values), encoding="utf-8")
    return path


class FakeRunner:
    def __init__(self):
        self.calls = []

    def render(self, ids, voice, speed, cancel_event=None):
        self.calls.append((ids.copy(), voice, speed, cancel_event))
        return np.full(441, 0.1, dtype=np.float32)

    def close(self):
        self.closed = True


class RecordingRunner(FakeRunner):
    def __init__(self, limit=None, failure=None):
        super().__init__()
        self.limit = limit
        self.failure = failure

    def render(self, ids, voice, speed, cancel_event=None):
        if self.failure is not None:
            raise self.failure
        if self.limit is not None and len(ids) > self.limit:
            raise CapacityError(f"{len(ids)} tokens")
        return super().render(ids, voice, speed, cancel_event)


def _backend(tmp_path, runner=None):
    backend = SupertonicBackend()
    backend._unicode = _UnicodeText(_index(tmp_path))
    backend._runner = runner or FakeRunner()
    return backend


def test_unicode_frontend_rejects_unknown_codepoint(tmp_path):
    index = _index(tmp_path)
    index.write_text(json.dumps([-1] * 65536), encoding="utf-8")
    with pytest.raises(ValueError, match="cannot encode"):
        _UnicodeText(index).encode("hello", "en")


def test_synthesize_writes_44100_wav_and_normalizes(monkeypatch, tmp_path):
    backend = _backend(tmp_path)
    monkeypatch.setattr(
        "server.core.supertonic_normalize.normalize_text",
        lambda text, lang: "normalized " + text,
    )
    wav, meta = backend.synthesize("at 8:30", speaker_id=1, language="de-DE")
    audio, rate = sf.read(io.BytesIO(wav), dtype="float32")
    assert rate == 44100 and audio.shape == (441,)
    assert meta["voice"] == "M3" and meta["language"] == "de"
    ids, voice, speed, _ = backend._runner.calls[0]
    assert voice == "M3" and speed == 1.05 and ids.ndim == 1


@pytest.mark.parametrize(
    ("requested", "expected"),
    [("english", "en"), ("japanese", "ja"), ("korean", "ko"),
     ("ja-JP", "ja"), (" KO ", "ko")],
)
def test_accepts_v2v_language_aliases(tmp_path, requested, expected):
    backend = _backend(tmp_path)
    _, meta = backend.synthesize("hello", language=requested)
    assert meta["language"] == expected
    call_count = len(backend._runner.calls)
    blocks = list(backend.generate_streaming("hello", language=requested))
    assert blocks and all(blocks)
    assert len(backend._runner.calls) == call_count + 1
    ids = backend._runner.calls[-1][0]
    assert "".join(map(chr, ids)).startswith(f"<{expected}>")
    assert "".join(map(chr, ids)).endswith(f"</{expected}>")


@pytest.mark.parametrize("requested", ["Chinese", "auto", "swedish"])
def test_rejects_non_supertonic_aliases(tmp_path, requested):
    backend = _backend(tmp_path)
    with pytest.raises(ValueError, match="language"):
        backend.synthesize("hello", language=requested)


def test_rejects_unknown_language_voice_and_pitch(tmp_path):
    backend = _backend(tmp_path)
    for kwargs, message in (
        ({"language": "zh"}, "language"),
        ({"language": "en", "voice": "F9"}, "voice"),
        ({"language": "en", "pitch_shift": 1}, "pitch_shift"),
    ):
        with pytest.raises(ValueError, match=message):
            backend.synthesize("hello", **kwargs)


def test_streaming_yields_pcm16_sentence_chunks(monkeypatch, tmp_path):
    backend = _backend(tmp_path)
    monkeypatch.setattr("server.core.supertonic_normalize.normalize_text", lambda text, lang: text)
    chunks = list(backend.generate_streaming("one. two.", language="en"))
    assert len(chunks) == 2 and all(len(chunk) == 882 for chunk in chunks)


def test_long_sentence_reports_capacity_and_does_not_truncate(tmp_path, monkeypatch):
    backend = _backend(tmp_path, RecordingRunner(limit=20))
    monkeypatch.setattr("server.core.supertonic_normalize.normalize_text", lambda text, lang: text)
    text = "word " * 40
    wav, _ = backend.synthesize(text, language="en")
    pieces = ["".join(map(chr, row[0]))[4:-6] for row in backend._runner.calls]
    assert len(pieces) > 1 and " ".join(pieces) == text.strip()
    blocks = list(backend.generate_streaming(text, language="en"))
    assert b"".join(blocks) == sf.read(io.BytesIO(wav), dtype="int16")[0].tobytes()
    assert len(list(backend.generate_streaming("朝です。昼です。", language="ja"))) == 2
    assert len(list(backend.generate_streaming("今日は！元気？はい。", language="ja"))) == 3


def test_normalized_text_is_the_same_input_seen_by_stream_and_wav(tmp_path, monkeypatch):
    backend = _backend(tmp_path)
    observed = []

    def normalize(text, lang):
        observed.append((text, lang))
        return "normalized"

    monkeypatch.setattr("server.core.supertonic_normalize.normalize_text", normalize)
    wav, _ = backend.synthesize("raw", language="ja")
    stream = list(backend.generate_streaming("raw", language="ja"))
    assert len(observed) == 2 and all(item == ("raw", "ja") for item in observed)
    audio, _ = sf.read(io.BytesIO(wav), dtype="float32")
    assert np.frombuffer(stream[0], dtype="<i2").shape[0] == audio.shape[0]


def test_unload_closes_runner_and_next_stream_can_recover(tmp_path, monkeypatch):
    backend = _backend(tmp_path)
    monkeypatch.setattr("server.core.supertonic_normalize.normalize_text", lambda text, lang: text)
    old = backend._runner
    backend.unload()
    assert old.closed and not backend.is_ready()
    with pytest.raises(RuntimeError):
        list(backend.generate_streaming("hello", language="en"))
    backend._runner = FakeRunner()
    backend._unicode = _UnicodeText(_index(tmp_path))
    assert list(backend.generate_streaming("hello", language="en"))


def test_non_capacity_errors_and_cancel_are_not_swallowed(tmp_path):
    backend = _backend(tmp_path, RecordingRunner(failure=RuntimeError("NPU")))
    with pytest.raises(RuntimeError, match="NPU"):
        list(backend.generate_streaming("hello", language="en"))
    with pytest.raises(ValueError):
        backend.synthesize("hello", language="en", speed=0)
    with pytest.raises(ValueError):
        backend.synthesize("hello", speaker_id=9, language="en")


def test_cancel_between_sentences_and_resume(tmp_path):
    from threading import Event
    backend = _backend(tmp_path)
    cancel = Event()
    gen = backend.generate_streaming("one. two.", cancel_event=cancel)
    assert next(gen)
    cancel.set()
    assert list(gen) == []
    assert len(backend._runner.calls) == 1
    assert backend.synthesize("8:30 Uhr", language="de")[0].startswith(b"RIFF")
    assert "".join(map(chr, backend._runner.calls[-1][0])) == "<de>halb neun.</de>"


def test_japanese_kana_dictionary_is_opt_in_and_preserves_spacing(monkeypatch):
    from server.core import supertonic_normalize
    monkeypatch.delenv("TTS_SUPERTONIC_JA_KANA", raising=False)
    assert supertonic_normalize.normalize_text("受付で 上着。\n", "ja") == "受付で 上着。\n"
    monkeypatch.setenv("TTS_SUPERTONIC_JA_KANA", "1")
    assert supertonic_normalize.normalize_text("受付で 上着。\n", "ja") == "うけつけで うわぎ。\n"
    expanded = supertonic_normalize.normalize_text("\n15分、8:30\t", "ja")
    assert expanded.startswith("\n") and expanded.endswith("\t")
    assert expanded == "\n十五分、八時三十分\t"


@pytest.mark.parametrize(("text", "expected"), [
    ("10分", "十分"), ("4:00", "四時"), ("9:01", "九時一分"),
    ("8:30", "八時三十分"),
])
def test_japanese_kana_flag_preserves_existing_numeric_normalization(monkeypatch, text, expected):
    from server.core import supertonic_normalize
    monkeypatch.setenv("TTS_SUPERTONIC_JA_KANA", "1")
    assert supertonic_normalize.normalize_text(text, "ja") == expected


@pytest.mark.parametrize("text", ["15 分", "15 分後", "15  分", "10分", "受付で15分", "１５分", "١٥分"])
def test_japanese_digits_bypass_dictionary(monkeypatch, text):
    from server.core import supertonic_normalize
    monkeypatch.setenv("TTS_SUPERTONIC_JA_KANA", "1")
    monkeypatch.setattr(
        supertonic_normalize, "_japanese_reading",
        lambda _text: (_ for _ in ()).throw(AssertionError("dictionary must be bypassed")),
    )
    supertonic_normalize.normalize_text(text, "ja")


def test_japanese_kana_dictionary_leaves_unknown_tokens_and_other_languages(monkeypatch):
    from server.core import supertonic_normalize
    monkeypatch.setenv("TTS_SUPERTONIC_JA_KANA", "1")
    result = supertonic_normalize.normalize_text("𠮷野家、受付", "ja")
    assert "𠮷野家" in result and result.endswith("、うけつけ")
    assert supertonic_normalize.normalize_text("雨が降ります", "ja") == "あめが降ります"
    assert supertonic_normalize.normalize_text("受付", "en") == "受付"


def test_stream_error_is_a_client_error_only_for_invalid_input(tmp_path):
    from server.api.tts_stream_errors import stream_error_response
    backend = _backend(tmp_path)
    with pytest.raises(ValueError) as caught:
        list(backend.generate_streaming("hello", language="zh"))
    assert stream_error_response(caught.value, (False, None)).status_code == 400
    assert stream_error_response(ValueError("runtime"), (False, None)).status_code == 503
    assert stream_error_response(RuntimeError("busy"), (True, 1)).status_code == 429


@pytest.mark.parametrize("text,lang", [("a" * 120 + "/" * 120, "en"), ("책" * 120, "ko")])
def test_capacity_splits_only_clean_composed_text(tmp_path, text, lang):
    from unicodedata import normalize

    backend = _backend(tmp_path, RecordingRunner(limit=128))
    blocks = list(backend.generate_streaming(text, language=lang))
    assert len(blocks) >= 2
    for ids, *_ in backend._runner.calls:
        part = normalize("NFC", "".join(map(chr, ids))[4:-6])
        assert part and set(part) == {text[0]}
    wav, _ = backend.synthesize(text, language=lang)
    assert b"".join(blocks) == sf.read(io.BytesIO(wav), dtype="int16")[0].tobytes()
    with pytest.raises(ValueError, match="empty"):
        next(backend.generate_streaming("///"))
