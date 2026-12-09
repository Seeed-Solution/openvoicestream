"""Unit tests for language helpers and WAV resampling tool."""
from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

from interpret_gateway.lang import (
    detect_lang_by_cjk_ratio,
    normalize_asr_language,
    resolve_segment_language,
    strip_qwen3_prefix,
    to_asr_language,
    to_flores,
)
from interpret_gateway.session import build_asr_ws_url
from tools.stream_wav import build_gateway_url, load_wav_16k_mono_pcm16


def test_strip_qwen3_prefix() -> None:
    text, lang = strip_qwen3_prefix("language Chinese<asr_text>今天天气很好")
    assert text == "今天天气很好"
    assert lang == "zh"

    text2, lang2 = strip_qwen3_prefix("language English<asr_text>Hello everyone")
    assert text2 == "Hello everyone"
    assert lang2 == "en"

    text3, lang3 = strip_qwen3_prefix("language None<asr_text>...")
    assert text3 == "..."
    assert lang3 is None

    text4, lang4 = strip_qwen3_prefix("plain text without prefix")
    assert text4 == "plain text without prefix"
    assert lang4 is None


def test_cjk_ratio_and_resolve_language() -> None:
    assert detect_lang_by_cjk_ratio("今天我们介绍新产品") == "zh"
    assert detect_lang_by_cjk_ratio("Hello world from RK3576") == "en"
    # 2 CJK out of 6 non-ws chars = 33.3% > 30% -> zh
    assert detect_lang_by_cjk_ratio("AI技术go") == "zh"
    # 2 CJK out of 8 non-ws chars = 25.0% <= 30% -> en
    assert detect_lang_by_cjk_ratio("AI技术test") == "en"
    # 1 CJK out of 5 non-ws chars = 20% <= 30% -> en
    assert detect_lang_by_cjk_ratio("test中") == "en"

    # Fixed src overrides everything
    assert resolve_segment_language("zh", "English", "Hello") == "zh"
    assert resolve_segment_language("en", "Chinese", "你好") == "en"

    # auto: dominant language of the text wins; ASR lang only breaks ties
    assert resolve_segment_language("auto", "Chinese", "AI") == "zh"
    assert resolve_segment_language("auto", "English", "AI") == "en"
    assert resolve_segment_language("auto", None, "AI") == "zh"
    assert resolve_segment_language("auto", "English", "你好") == "zh"
    assert resolve_segment_language("auto", "None", "今天我们介绍") == "zh"
    assert resolve_segment_language("auto", None, "Hello world") == "en"

    assert normalize_asr_language("zho_Hans") == "zh"
    assert normalize_asr_language("eng_Latn") == "en"
    assert to_asr_language("zh") == "Chinese"
    assert to_asr_language("en") == "English"
    assert to_asr_language("auto") == "auto"
    assert to_flores("zh") == "zho_Hans"
    assert to_flores("en") == "eng_Latn"


def test_build_asr_ws_url_uses_server_vad() -> None:
    url = build_asr_ws_url("ws://127.0.0.1:8621/asr/stream", "zh", vad_silence_ms=900)
    assert "language=Chinese" in url
    assert "vad_silence_ms=900" in url
    assert "vad=none" not in url

    url_auto = build_asr_ws_url("ws://127.0.0.1:8621/asr/stream", "auto", vad_silence_ms=None)
    assert "language=auto" in url_auto
    assert "vad_silence_ms" not in url_auto


def test_wav_resample_48k_stereo_to_16k_mono(tmp_path: Path) -> None:
    wav_path = tmp_path / "tone_48k_stereo.wav"
    sr = 48000
    duration_s = 0.25
    nframes = int(sr * duration_s)

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(nframes):
            val = int(16000 * math.sin(2.0 * math.pi * 440.0 * i / sr))
            frames += struct.pack("<hh", val, val)
        wf.writeframes(bytes(frames))

    pcm = load_wav_16k_mono_pcm16(wav_path)
    # 0.25s * 16000 samples/s * 2 bytes/sample = 8000 bytes
    assert len(pcm) == 8000

    gw_url = build_gateway_url("ws://127.0.0.1:8630", src="zh", tgt="en")
    assert gw_url == "ws://127.0.0.1:8630/v1/interpret?src=zh&tgt=en"


def test_mixed_sentence_uses_dominant_language() -> None:
    from interpret_gateway.lang import dominant_language_scores

    # spec examples
    assert resolve_segment_language("auto", "English", "我们这个 NPU 有 6 TOPS 的算力") == "zh"
    assert resolve_segment_language("auto", "English", "这个 demo 用的是 Qwen3 ASR model") == "zh"
    assert (
        resolve_segment_language("auto", "Chinese", "Today we will talk about 边缘计算 and its applications")
        == "en"
    )
    # digits / short acronyms do not count as English words
    assert dominant_language_scores("RK3576 NPU TOPS") == (0, 0.0)
    assert dominant_language_scores("reCamera 很好") == (2, 1.5)
    assert resolve_segment_language("auto", "English", "reCamera 很好") == "zh"
    assert resolve_segment_language("auto", "Chinese", "reCamera is good 好") == "en"
