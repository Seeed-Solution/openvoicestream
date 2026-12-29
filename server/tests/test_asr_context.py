"""Unit tests for generic ASR hotword/context passthrough & TRT config hooks.

Covers:
  1. Language normalization & auto-language non-injection invariant.
  2. Per-language default isolation (zh vs en) and mtime-cached file reload.
  3. Explicit context clearing (``""``), sanitization, and max-length enforcement.
  4. HTTP ``POST /asr`` and ``POST /v1/asr`` context passthrough (form, query,
     header, precedence, segmented long audio, legacy backend fallback).
  5. WebSocket ``WS /asr/stream`` context passthrough (query, header,
     initial & mid-session JSON ``{"type": "config", ...}``, re-arm persistence,
     slot-safe close-before-reopen, short single-utterance audio retention,
     legacy backend fallback).
  6. ``build_trt_edge_llm_asr_config`` operator overrides
     (``OVS_ASR_FORCE_ACCUMULATE``, ``OVS_ASR_STREAM_MODE``, optional
     ``min_single_segment_s``) without breaking defaults or slot contracts.
  7. ``_v2v_asr_stream_options`` context resolution and ``auto`` isolation.
"""

from __future__ import annotations

import dataclasses
import io
import logging
import os
import time
import wave
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from server.core import asr_context
from server.core.asr_backend import ASRCapability, TranscriptionResult


def _make_wav(duration_s: float = 0.5, sample_rate: int = 16000) -> bytes:
    n = int(round(duration_s * sample_rate))
    pcm = (np.sin(np.linspace(0, 20.0, n)) * 8000).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _pcm16_bytes(duration_s: float, sample_rate: int = 16000) -> bytes:
    n = int(round(duration_s * sample_rate))
    return (np.ones(n, dtype=np.int16) * 500).tobytes()


# ── 1. Resolution & Language Isolation ──────────────────────────────────────


def test_normalize_context_language_auto_and_aliases():
    for auto_val in (None, "", "   ", "auto", "AUTO", "detect", "default"):
        assert asr_context.normalize_context_language(auto_val) is None
    assert asr_context.normalize_context_language("Chinese") == "zh"
    assert asr_context.normalize_context_language("zh-CN") == "zh"
    assert asr_context.normalize_context_language("zh_hans") == "zh"
    assert asr_context.normalize_context_language("English") == "en"
    assert asr_context.normalize_context_language("en-US") == "en"
    assert asr_context.normalize_context_language("Japanese") == "ja"
    assert asr_context.normalize_context_language("fr-CA") == "fr_ca"


def test_auto_language_never_injects_default_hotwords(tmp_path: Path):
    zh_file = tmp_path / "zh.txt"
    en_file = tmp_path / "en.txt"
    generic_file = tmp_path / "generic.txt"
    zh_file.write_text("term_zh_a term_zh_b\n", encoding="utf-8")
    en_file.write_text("term_en_a term_en_b\n", encoding="utf-8")
    generic_file.write_text("generic_term\n", encoding="utf-8")

    # Even with every server-side default configured, language="auto" MUST return None.
    env_all = {
        "OVS_ASR_CONTEXT_FILE_ZH": str(zh_file),
        "OVS_ASR_CONTEXT_FILE_EN": str(en_file),
        "OVS_ASR_CONTEXT_PROMPT_ZH": "inline_zh",
        "OVS_ASR_CONTEXT_DIR": str(tmp_path),
        "OVS_ASR_CONTEXT_FILE": str(generic_file),
        "OVS_ASR_CONTEXT_PROMPT": "inline_generic",
    }
    for auto_val in (None, "", "auto", "detect", "default"):
        assert asr_context.resolve_default_asr_context(auto_val, env=env_all) is None
        assert asr_context.resolve_asr_context(auto_val, None, env=env_all) is None

    # Generic-only env must also NEVER fire for language="auto".
    env_generic = {"OVS_ASR_CONTEXT_FILE": str(generic_file)}
    assert asr_context.resolve_asr_context("auto", None, env=env_generic) is None
    assert asr_context.resolve_asr_context("zh", None, env=env_generic) == "generic_term"


def test_per_language_hotwords_are_strictly_isolated(tmp_path: Path):
    zh_file = tmp_path / "zh.txt"
    en_file = tmp_path / "en.txt"
    zh_file.write_text("alpha_zh beta_zh", encoding="utf-8")
    en_file.write_text("alpha_en beta_en", encoding="utf-8")

    env = {
        "OVS_ASR_CONTEXT_FILE_ZH": str(zh_file),
        "OVS_ASR_CONTEXT_FILE_EN": str(en_file),
        # Generic fallback must NOT bleed into unconfigured languages when
        # per-language isolation is active.
        "OVS_ASR_CONTEXT_PROMPT": "must_not_bleed",
    }
    assert asr_context.resolve_asr_context("Chinese", None, env=env) == "alpha_zh beta_zh"
    assert asr_context.resolve_asr_context("zh-CN", None, env=env) == "alpha_zh beta_zh"
    assert asr_context.resolve_asr_context("English", None, env=env) == "alpha_en beta_en"
    assert asr_context.resolve_asr_context("en-US", None, env=env) == "alpha_en beta_en"
    assert asr_context.resolve_asr_context("Japanese", None, env=env) is None
    assert asr_context.resolve_asr_context("auto", None, env=env) is None


def test_context_dir_lookup_and_mtime_hot_reload(tmp_path: Path):
    asr_context.clear_context_file_cache()
    zh_file = tmp_path / "zh.txt"
    zh_file.write_text("v1_term", encoding="utf-8")
    env = {"OVS_ASR_CONTEXT_DIR": str(tmp_path)}

    assert asr_context.resolve_asr_context("zh", None, env=env) == "v1_term"
    assert asr_context.resolve_asr_context("en", None, env=env) is None
    assert asr_context.resolve_asr_context("auto", None, env=env) is None

    # Update file content and bump mtime so hot-reload refreshes cache.
    zh_file.write_text("v2_updated_term", encoding="utf-8")
    st = os.stat(zh_file)
    os.utime(zh_file, (st.st_atime + 2, st.st_mtime + 2))
    assert asr_context.resolve_asr_context("zh", None, env=env) == "v2_updated_term"


def test_explicit_empty_context_clears_server_default_and_length_enforced():
    env = {"OVS_ASR_CONTEXT_PROMPT_ZH": "default_zh_terms", "OVS_ASR_CONTEXT_MAX_CHARS": "16"}
    assert asr_context.resolve_asr_context("zh", None, env=env) == "default_zh_terms"
    assert asr_context.resolve_asr_context("zh", "", env=env) is None
    assert asr_context.resolve_asr_context("zh", "   ", env=env) is None
    assert asr_context.resolve_asr_context("zh", "custom_term", env=env) == "custom_term"

    with pytest.raises(ValueError, match="exceeds maximum length"):
        asr_context.resolve_asr_context("zh", "x" * 17, strict=True, env=env)

    # Non-strict (server default) truncates instead of crashing.
    env_long = {"OVS_ASR_CONTEXT_PROMPT_ZH": "a" * 30, "OVS_ASR_CONTEXT_MAX_CHARS": "10"}
    assert asr_context.resolve_asr_context("zh", None, strict=False, env=env_long) == "a" * 10


def test_explicit_context_with_auto_logs_warning_but_honors_caller(caplog):
    with caplog.at_level(logging.WARNING, logger="server.core.asr_context"):
        resolved = asr_context.resolve_asr_context("auto", "explicit_term", strict=True)
    assert resolved == "explicit_term"
    assert "language='auto'" in caplog.text


# ── 2. HTTP /asr & /v1/asr Context Passthrough ──────────────────────────────


def _install_http_asr_fake(monkeypatch, backend):
    import server.main as main_mod
    from server.core import coordinator, profile_loader, session_limiter

    class _Manager:
        def __init__(self, be):
            self.backend = be

        def is_ready(self):
            return True

        def get_backend_unsafe(self):
            return self.backend

        @asynccontextmanager
        async def acquire(self):
            yield self.backend

    monkeypatch.setattr(main_mod, "_get_asr_manager", lambda: _Manager(backend))
    monkeypatch.setattr(
        profile_loader,
        "current_profile",
        lambda: {"asr_backend": "jetson.trt_edge_llm", "asr_model_id": "qwen3-asr"},
    )
    coordinator._coordinator = None
    coordinator.init_coordinator({"mode": "concurrent"})
    session_limiter._reset_for_tests()
    session_limiter.init_limiter({"max_concurrent_sessions": 4})
    return TestClient(main_mod.app)


def test_http_asr_and_v1_asr_context_passthrough_and_precedence(monkeypatch):
    from server.core import session_limiter

    calls: list[tuple[str, str | None]] = []

    class _ContextAwareBackend:
        name = "trt_edgellm"
        model_id = "qwen3-asr"

        def is_ready(self):
            return True

        def transcribe(self, audio, language="auto", context=None):
            calls.append((language, context))
            return TranscriptionResult(text=f"ok:{context or ''}", language=language)

    monkeypatch.setenv("OVS_ASR_CONTEXT_PROMPT_ZH", "default_zh_bias")
    monkeypatch.setenv("OVS_ASR_CONTEXT_PROMPT_EN", "default_en_bias")
    client = _install_http_asr_fake(monkeypatch, _ContextAwareBackend())
    wav = _make_wav(0.2)
    try:
        # 1. language=auto -> NO server default injected
        r_auto = client.post("/asr?language=auto", files={"file": ("a.wav", wav, "audio/wav")})
        assert r_auto.status_code == 200
        assert calls[-1] == ("auto", None)

        # 2. language=zh -> zh default injected (en isolated)
        r_zh = client.post("/asr?language=zh", files={"file": ("a.wav", wav, "audio/wav")})
        assert r_zh.status_code == 200
        assert calls[-1] == ("zh", "default_zh_bias")

        # 3. language=en -> en default injected
        r_en = client.post("/v1/asr?model=qwen3-asr&language=en", files={"file": ("a.wav", wav, "audio/wav")})
        assert r_en.status_code == 200
        assert calls[-1] == ("en", "default_en_bias")

        # 4. Header < Query < Form precedence
        r_hdr = client.post(
            "/asr?language=zh",
            headers={"X-OVS-ASR-Context": "from_header"},
            files={"file": ("a.wav", wav, "audio/wav")},
        )
        assert r_hdr.status_code == 200
        assert calls[-1] == ("zh", "from_header")

        r_qry = client.post(
            "/v1/asr?model=qwen3-asr&language=zh&context=from_query",
            headers={"X-OVS-ASR-Context": "from_header"},
            files={"file": ("a.wav", wav, "audio/wav")},
        )
        assert r_qry.status_code == 200
        assert calls[-1] == ("zh", "from_query")

        r_form = client.post(
            "/v1/asr?model=qwen3-asr&language=zh&context=from_query",
            headers={"X-OVS-ASR-Context": "from_header"},
            data={"context": "from_form"},
            files={"file": ("a.wav", wav, "audio/wav")},
        )
        assert r_form.status_code == 200
        assert calls[-1] == ("zh", "from_form")

        # 5. Explicit empty form context clears server default
        r_clear = client.post(
            "/asr?language=zh",
            data={"context": ""},
            files={"file": ("a.wav", wav, "audio/wav")},
        )
        assert r_clear.status_code == 200
        assert calls[-1] == ("zh", None)

        # 6. Over-length explicit context rejected cleanly with 400
        monkeypatch.setenv("OVS_ASR_CONTEXT_MAX_CHARS", "8")
        r_bad_legacy = client.post(
            "/asr?language=zh",
            data={"context": "too_long_context"},
            files={"file": ("a.wav", wav, "audio/wav")},
        )
        assert r_bad_legacy.status_code == 400
        assert r_bad_legacy.json()["param"] == "context"

        r_bad_v1 = client.post(
            "/v1/asr?model=qwen3-asr&language=zh",
            data={"context": "too_long_context"},
            files={"file": ("a.wav", wav, "audio/wav")},
        )
        assert r_bad_v1.status_code == 400
        assert r_bad_v1.json()["error"]["code"] == "invalid_request"
        assert r_bad_v1.json()["error"]["param"] == "context"
    finally:
        session_limiter._reset_for_tests()


def test_http_asr_legacy_backend_without_context_arg_still_works(monkeypatch):
    from server.core import session_limiter

    calls: list[str] = []

    class _LegacyBackend:
        name = "legacy_asr_no_ctx"
        model_id = "qwen3-asr"

        def is_ready(self):
            return True

        def transcribe(self, audio, language="auto"):
            calls.append(language)
            return TranscriptionResult(text="legacy_ok", language=language)

    client = _install_http_asr_fake(monkeypatch, _LegacyBackend())
    wav = _make_wav(0.2)
    try:
        r = client.post(
            "/v1/asr?model=qwen3-asr&language=zh",
            data={"context": "ignored_safely"},
            files={"file": ("a.wav", wav, "audio/wav")},
        )
        assert r.status_code == 200
        assert r.json()["text"] == "legacy_ok"
        assert calls == ["zh"]
    finally:
        session_limiter._reset_for_tests()


def test_asr_segmenter_forwards_context_to_every_segment():
    from server.core import asr_segmenter

    seen: list[tuple[str, str | None]] = []

    class _SenseVoiceLike:
        name = "sensevoice_trt"

        def transcribe(self, audio_bytes: bytes, language: str = "auto", context: str | None = None):
            seen.append((language, context))
            return TranscriptionResult(text=f"seg{len(seen)}", language=language)

    long_wav = _make_wav(3.0)
    res = asr_segmenter.maybe_transcribe_segmented(
        _SenseVoiceLike(),
        long_wav,
        language="zh",
        env={
            "OVS_ASR_AUTO_SEGMENT": "1",
            "OVS_ASR_MAX_SEGMENT_SECONDS": "1.2",
            "OVS_ASR_SEGMENT_VAD": "none",
        },
        context="segment_bias_ctx",
    )
    assert res is not None
    assert len(seen) >= 2
    assert all(lang == "zh" and ctx == "segment_bias_ctx" for lang, ctx in seen)


# ── 3. WebSocket /asr/stream Context Config, Re-arm, and Short Audio ────────


def _setup_ws_asr(monkeypatch, backend):
    import server.main as main_mod
    from server.core import coordinator, session_limiter

    coordinator._coordinator = None
    coordinator.init_coordinator({"mode": "concurrent"})
    session_limiter._reset_for_tests()
    session_limiter.init_limiter({"max_concurrent_sessions": 4})
    monkeypatch.setattr(main_mod, "_get_asr_backend", lambda: backend)
    monkeypatch.setattr(main_mod, "_try_asr_manager", lambda: None)
    monkeypatch.setattr(main_mod, "_asr_sentence_level_locking", False)
    return TestClient(main_mod.app)


def test_ws_asr_stream_config_frame_query_header_slot_safety_and_short_audio(monkeypatch):
    from server.core import session_limiter

    events: list[tuple] = []
    active_slots = {"count": 0, "max_seen": 0}

    class _Stream:
        def __init__(self, idx: int, language: str, stream_options: dict | None):
            self.idx = idx
            self.language = language
            self.stream_options = dict(stream_options or {})
            self.samples_count = 0
            self.closed = False
            active_slots["count"] += 1
            active_slots["max_seen"] = max(active_slots["max_seen"], active_slots["count"])
            events.append(("open", idx, language, self.stream_options))

        def accept_waveform(self, sr: int, samples: np.ndarray) -> None:
            self.samples_count += len(samples)

        def get_partial(self):
            return "", False

        def prepare_finalize(self) -> None:
            pass

        def finalize(self):
            ctx = self.stream_options.get("context", "")
            return f"n={self.samples_count}|lang={self.language}|ctx={ctx}", self.language

        def close(self) -> None:
            if not self.closed:
                self.closed = True
                active_slots["count"] -= 1
                events.append(("close", self.idx))

    class _Backend:
        name = "trt_edgellm"
        sample_rate = 16000

        def __init__(self):
            self.counter = 0

        def is_ready(self):
            return True

        def has_capability(self, cap):
            return cap == ASRCapability.STREAMING

        def create_stream(self, language: str = "auto", stream_options: dict | None = None):
            # Enforce max_slots=1 contract: old stream MUST be closed before new opens.
            assert active_slots["count"] == 0, "slot leak: previous stream not closed before create_stream"
            self.counter += 1
            return _Stream(self.counter, language, stream_options)

    monkeypatch.setenv("OVS_ASR_CONTEXT_PROMPT_ZH", "zh_default_terms")
    monkeypatch.setenv("OVS_ASR_CONTEXT_PROMPT_EN", "en_default_terms")
    backend = _Backend()
    client = _setup_ws_asr(monkeypatch, backend)
    try:
        # Case A: language=auto -> NO default injected; first-frame config sets
        # language=zh + custom context, closes old stream before opening new one,
        # persists across manual EOU re-arm, and preserves short 0.18s audio!
        with client.websocket_connect("/asr/stream?language=auto&vad=none") as ws:
            # First frame config updates language + context
            ws.send_json({"type": "config", "language": "zh", "context": "term_A term_B"})
            ack = ws.receive_json()
            assert ack == {
                "type": "config_ack",
                "language": "zh",
                "context_applied": True,
            }

            # Short single-utterance audio (0.18s = 2880 samples @ 16kHz) must not be dropped.
            ws.send_bytes(_pcm16_bytes(0.18))
            ws.send_json({"type": "eou"})
            f1 = ws.receive_json()
            assert f1["type"] == "final"
            assert f1["text"] == "n=2880|lang=zh|ctx=term_A term_B"

            # Second utterance after re-arm must still carry the configured context.
            ws.send_bytes(_pcm16_bytes(0.16))
            ws.send_bytes(b"")
            f2 = ws.receive_json()
            assert f2["type"] == "final"
            assert f2["text"] == "n=2560|lang=zh|ctx=term_A term_B"

        # Initial stream opened with language=auto had NO context injected!
        assert events[0] == ("open", 1, "auto", {})
        # Old stream was closed BEFORE new stream opened (max_slots=1 respected).
        assert events[1] == ("close", 1)
        assert events[2] == ("open", 2, "zh", {"context": "term_A term_B"})
        assert active_slots["max_seen"] == 1
        assert active_slots["count"] == 0

        # Case B: mid-session clear ("") and language switch to en default
        events.clear()
        with client.websocket_connect("/asr/stream?language=zh&vad=none") as ws:
            # Connected with zh -> gets zh_default_terms automatically
            ws.send_bytes(_pcm16_bytes(0.20))
            ws.send_json({"type": "eou"})
            f_def = ws.receive_json()
            assert f_def["text"] == "n=3200|lang=zh|ctx=zh_default_terms"

            # Clear context explicitly
            ws.send_json({"type": "config", "context": ""})
            ack_clear = ws.receive_json()
            assert ack_clear == {"type": "config_ack", "language": "zh", "context_applied": False}
            ws.send_bytes(_pcm16_bytes(0.20))
            ws.send_json({"type": "eou"})
            f_cleared = ws.receive_json()
            assert f_cleared["text"] == "n=3200|lang=zh|ctx="

            # Reset to language default (context=None) and switch language to en
            ws.send_json({"type": "config", "language": "en", "context": None})
            ack_en = ws.receive_json()
            assert ack_en == {"type": "config_ack", "language": "en", "context_applied": True}
            ws.send_bytes(_pcm16_bytes(0.20))
            ws.send_bytes(b"")
            f_en = ws.receive_json()
            assert f_en["text"] == "n=3200|lang=en|ctx=en_default_terms"

        # Case C: Query param and header passthrough
        with client.websocket_connect(
            "/asr/stream?language=zh&vad=none&context=query_ctx",
            headers={"X-OVS-ASR-Context": "header_ctx"},
        ) as ws:
            ws.send_bytes(_pcm16_bytes(0.15))
            ws.send_bytes(b"")
            f_q = ws.receive_json()
            assert f_q["text"] == "n=2400|lang=zh|ctx=query_ctx"

        with client.websocket_connect(
            "/asr/stream?language=zh&vad=none",
            headers={"X-OVS-ASR-Context": "header_ctx"},
        ) as ws:
            ws.send_bytes(_pcm16_bytes(0.15))
            ws.send_bytes(b"")
            f_h = ws.receive_json()
            assert f_h["text"] == "n=2400|lang=zh|ctx=header_ctx"

        # Case D: Over-length context in config frame returns error without killing session
        monkeypatch.setenv("OVS_ASR_CONTEXT_MAX_CHARS", "6")
        with client.websocket_connect("/asr/stream?language=auto&vad=none") as ws:
            ws.send_json({"type": "config", "context": "way_too_long"})
            err = ws.receive_json()
            assert err["type"] == "error"
            assert err["param"] == "context"
            ws.send_bytes(_pcm16_bytes(0.15))
            ws.send_bytes(b"")
            f_alive = ws.receive_json()
            assert f_alive["type"] == "final"

        # Case E: Over-length query context rejected cleanly on connect (code 1008)
        with client.websocket_connect("/asr/stream?language=zh&vad=none&context=way_too_long") as ws:
            err = ws.receive_json()
            assert err["type"] == "error"
            assert err["code"] == "invalid_request"
            assert err["param"] == "context"
    finally:
        session_limiter._reset_for_tests()


def test_create_stream_with_options_direct_context_kwarg_fallback():
    seen: list[tuple[str, str | None]] = []

    class _DirectContextBackend:
        name = "direct_ctx_backend"

        def create_stream(self, language: str = "auto", context: str | None = None):
            seen.append((language, context))
            return "stream_obj"

    s = asr_context.create_stream_with_options(
        _DirectContextBackend(),
        language="zh",
        stream_options={"context": "direct_hotwords"},
    )
    assert s == "stream_obj"
    assert seen == [("zh", "direct_hotwords")]


def test_ws_asr_stream_legacy_backend_without_stream_options(monkeypatch):
    from server.core import session_limiter

    class _LegacyStream:
        def accept_waveform(self, sr, samples):
            pass

        def get_partial(self):
            return "", False

        def prepare_finalize(self):
            pass

        def finalize(self):
            return "legacy_stream_ok", None

        def close(self):
            pass

    class _LegacyBackend:
        name = "legacy_stream_no_opts"
        sample_rate = 16000

        def is_ready(self):
            return True

        def has_capability(self, cap):
            return cap == ASRCapability.STREAMING

        def create_stream(self, language: str = "auto"):
            return _LegacyStream()

    client = _setup_ws_asr(monkeypatch, _LegacyBackend())
    try:
        with client.websocket_connect("/asr/stream?language=zh&vad=none&context=foo") as ws:
            ws.send_bytes(_pcm16_bytes(0.18))
            ws.send_bytes(b"")
            f = ws.receive_json()
            assert f["type"] == "final"
            assert f["text"] == "legacy_stream_ok"
    finally:
        session_limiter._reset_for_tests()


# ── 4. TRTEdgeLLMASRConfig Operator Overrides ───────────────────────────────


def test_trt_edge_llm_asr_config_force_accumulate_preserves_slots_and_ifb():
    from server.core import voxedge_backend_config as vbc

    base_env = {
        "EDGE_LLM_ASR_STREAM_MODE": "worker",
        "EDGE_LLM_ASR_MAX_CONCURRENT": "2",
        "EDGE_LLM_ASR_REQUIRE_IFB": "1",
    }
    # Default unchanged when OVS_ASR_* overrides are unset
    cfg_default = vbc.build_trt_edge_llm_asr_config(env=base_env)
    assert cfg_default.stream_mode == "worker"
    assert cfg_default.max_slots == 2
    assert cfg_default.require_ifb is True

    # OVS_ASR_FORCE_ACCUMULATE overrides profile-owned EDGE_LLM_ASR_STREAM_MODE
    # without touching max_slots or require_ifb.
    cfg_acc = vbc.build_trt_edge_llm_asr_config(
        env={**base_env, "OVS_ASR_FORCE_ACCUMULATE": "1"}
    )
    assert cfg_acc.stream_mode == "accumulate"
    assert cfg_acc.max_slots == 2
    assert cfg_acc.require_ifb is True

    # OVS_ASR_STREAM_MODE overrides EDGE_LLM_ASR_STREAM_MODE directly
    cfg_mode = vbc.build_trt_edge_llm_asr_config(
        env={**base_env, "OVS_ASR_STREAM_MODE": "accumulate"}
    )
    assert cfg_mode.stream_mode == "accumulate"
    assert cfg_mode.max_slots == 2


def test_trt_edge_llm_asr_config_optional_min_single_segment_s(monkeypatch, caplog):
    from server.core import voxedge_backend_config as vbc
    import voxedge.backends.jetson.trt_edge_llm_asr as trt_mod

    # On voxedge>=0.0.15a6 (min_single_segment_s present on TRTEdgeLLMASRConfig):
    # forwards the override cleanly without logging a warning.
    with caplog.at_level(logging.WARNING, logger="server.core.voxedge_backend_config"):
        cfg = vbc.build_trt_edge_llm_asr_config(env={"OVS_ASR_MIN_SINGLE_SEGMENT_S": "0.25"})
    assert cfg.stream_mode == "accumulate"
    assert cfg.min_single_segment_s == pytest.approx(0.25)
    assert "min_single_segment_s" not in caplog.text

    # On legacy voxedge (no min_single_segment_s field): logs warning, does not crash.
    @dataclasses.dataclass
    class _LegacyCfg:
        stream_mode: str = "accumulate"
        max_slots: int = 1

    caplog.clear()
    monkeypatch.setattr(trt_mod, "build_config_from_env", lambda env=None: _LegacyCfg())
    with caplog.at_level(logging.WARNING, logger="server.core.voxedge_backend_config"):
        cfg_legacy = vbc.build_trt_edge_llm_asr_config(
            env={"OVS_ASR_MIN_SINGLE_SEGMENT_S": "0.15"}
        )
    assert cfg_legacy.stream_mode == "accumulate"
    assert "min_single_segment_s" in caplog.text


# ── 5. _v2v_asr_stream_options Context Support ──────────────────────────────


def test_v2v_asr_stream_options_context_and_auto_isolation(monkeypatch):
    from server.main import _v2v_asr_stream_options

    monkeypatch.delenv("OVS_V2V_VAD_ENDPOINT_SILENCE_MS", raising=False)
    monkeypatch.setenv("OVS_ASR_CONTEXT_PROMPT_ZH", "zh_v2v_default")
    monkeypatch.setenv("OVS_ASR_CONTEXT_PROMPT_EN", "en_v2v_default")

    assert _v2v_asr_stream_options({}) == {}
    assert _v2v_asr_stream_options({}, language="auto") == {}
    assert _v2v_asr_stream_options({}, language="zh") == {"context": "zh_v2v_default"}
    assert _v2v_asr_stream_options({}, language="en") == {"context": "en_v2v_default"}
    assert _v2v_asr_stream_options({"asr_context": "session_ctx"}, language="zh") == {
        "context": "session_ctx"
    }
    assert _v2v_asr_stream_options({"asr_context": ""}, language="zh") == {}


# ── 6. Context Echo-Leak Detection & Deterministic Fallbacks ────────────────

_SAMPLE_HOTWORDS_217 = (
    "螺母 M4，伺服电机 400W，步进电机 42BYGH，Jetson Orin NX 16G，"
    "拖链电缆 4x0.75，树莓派 CM4 模组，螺栓 M4x12，深沟球轴承 6204，"
    "圆锥滚子轴承 30206，直线导轨 HGR15，滚珠丝杠 SFU1605，减速箱 PLF60，"
    "光电传感器 E3Z，接近开关 LJ12A3，温湿度传感器 SHT30，工业电源 24V 5A，"
    "继电器模块 8路，网线 Cat6 305m，出库，入库，移库，库存。"
)

# Real on-device J4012 (18:37:25) echo leak with minor first-term mutation ("螺丝母 M4")
_REAL_J4012_ECHO_LEAK = (
    "螺丝母 M4，伺服电机 400W，步进电机 42BYGH，Jetson Orin NX 16G，"
    "拖链电缆 4x0.75，树莓派 CM4 模组，螺栓 M4x12，深沟球轴承 6204，"
    "圆锥滚子轴承 30206，直线导轨 HGR15，滚珠丝杠 SFU1605，减速箱 PLF60，"
    "光电传感器 E3Z，接近开关 LJ12A3，温湿度传感器 SHT30，工业电源 24V 5A，"
    "继电器模块 8路，网线 Cat6 305m，出库，入库，移库，库存。"
)


def test_is_context_echo_leak_detects_recitation_and_preserves_normal_queries():
    # 1. Empty inputs and short (<4 terms) hotword lists MUST return False.
    assert asr_context.is_context_echo_leak("", _SAMPLE_HOTWORDS_217) is False
    assert asr_context.is_context_echo_leak(_REAL_J4012_ECHO_LEAK, None) is False
    assert asr_context.is_context_echo_leak(_REAL_J4012_ECHO_LEAK, "") is False
    short_ctx = "螺母 M4, 伺服电机 400W, 出库"
    assert asr_context.is_context_echo_leak("螺母 M4 伺服电机 400W 出库", short_ctx) is False

    # 2. Real J4012 217-char recitation leak MUST return True.
    assert asr_context.is_context_echo_leak(_REAL_J4012_ECHO_LEAK, _SAMPLE_HOTWORDS_217) is True

    # 3. Partial recitation (>=5 terms, >70% char coverage) MUST return True.
    partial_echo = "伺服电机 400W，步进电机 42BYGH，拖链电缆 4x0.75，树莓派 CM4 模组，螺栓 M4x12"
    assert asr_context.is_context_echo_leak(partial_echo, _SAMPLE_HOTWORDS_217) is True

    # 4. Contiguous LCS >= 40 chars covering >= 50% of normalized text MUST return True.
    lcs_echo = (
        "嗯 拖链电缆 4x0.75 树莓派 CM4 模组 螺栓 M4x12 深沟球轴承 6204 "
        "圆锥滚子轴承 30206 直线导轨 HGR15"
    )
    assert asr_context.is_context_echo_leak(lcs_echo, _SAMPLE_HOTWORDS_217) is True

    # 5. Normal utterances containing 1-3 hotwords MUST NEVER be flagged.
    for normal in (
        "查一下螺母M4和伺服电机400W",
        "帮我出库一个螺栓 M4x12",
        "Jetson Orin NX 16G 还有多少",
        "帮我查一下拖链电缆 4x0.75、树莓派 CM4 模组和工业电源 24V 5A的库存情况",
        "Hello, can you check the status for me?",
    ):
        assert asr_context.is_context_echo_leak(normal, _SAMPLE_HOTWORDS_217) is False, normal


def test_http_asr_and_v1_asr_retry_without_context_on_echo_leak(monkeypatch, caplog):
    from server.core import session_limiter

    calls: list[tuple[str, str | None]] = []

    class _LeakingBackend:
        name = "trt_edgellm"
        model_id = "qwen3-asr"

        def is_ready(self):
            return True

        def transcribe(self, audio, language="auto", context=None):
            calls.append((language, context))
            if context:
                return TranscriptionResult(text=_REAL_J4012_ECHO_LEAK, language="Chinese")
            return TranscriptionResult(text="hello world", language="English")

    client = _install_http_asr_fake(monkeypatch, _LeakingBackend())
    wav = _make_wav(0.3)
    try:
        with caplog.at_level(logging.WARNING, logger="server.core.asr_context"):
            r1 = client.post(
                "/asr?language=zh",
                data={"context": _SAMPLE_HOTWORDS_217},
                files={"file": ("a.wav", wav, "audio/wav")},
            )
        assert r1.status_code == 200
        assert r1.json()["text"] == "hello world"
        assert calls == [("zh", _SAMPLE_HOTWORDS_217), ("zh", "")]
        assert "ASR context echo leak detected; retrying without context" in caplog.text

        calls.clear()
        r2 = client.post(
            "/v1/asr?model=qwen3-asr&language=zh",
            data={"context": _SAMPLE_HOTWORDS_217},
            files={"file": ("a.wav", wav, "audio/wav")},
        )
        assert r2.status_code == 200
        assert r2.json()["text"] == "hello world"
        assert calls == [("zh", _SAMPLE_HOTWORDS_217), ("zh", "")]
    finally:
        session_limiter._reset_for_tests()


def test_asr_segmenter_retries_leaking_segment_without_context():
    from server.core import asr_segmenter

    seen: list[tuple[str, str | None]] = []

    class _SenseVoiceLeak:
        name = "sensevoice_trt"

        def transcribe(self, audio_bytes: bytes, language: str = "auto", context: str | None = None):
            seen.append((language, context))
            if context and len(seen) == 1:
                return TranscriptionResult(text=_REAL_J4012_ECHO_LEAK, language="Chinese")
            return TranscriptionResult(text="clean", language=language)

    long_wav = _make_wav(3.0)
    res = asr_segmenter.maybe_transcribe_segmented(
        _SenseVoiceLeak(),
        long_wav,
        language="zh",
        env={
            "OVS_ASR_AUTO_SEGMENT": "1",
            "OVS_ASR_MAX_SEGMENT_SECONDS": "1.2",
            "OVS_ASR_SEGMENT_VAD": "none",
        },
        context=_SAMPLE_HOTWORDS_217,
    )
    assert res is not None
    assert "螺丝母" not in res.text
    assert seen[0] == ("zh", _SAMPLE_HOTWORDS_217)
    assert seen[1] == ("zh", "")


def test_ws_asr_stream_echo_leak_retry_and_clear_fallback_with_slot_safety(monkeypatch, caplog):
    from server.core import session_limiter

    active_slots = {"count": 0, "max_seen": 0}
    transcribe_calls: list[tuple[str, str | None, int]] = []

    class _LeakingStream:
        def __init__(self, leak_text: str):
            self._leak_text = leak_text
            self.closed = False
            active_slots["count"] += 1
            active_slots["max_seen"] = max(active_slots["max_seen"], active_slots["count"])

        def accept_waveform(self, sr: int, samples: np.ndarray) -> None:
            pass

        def get_partial(self):
            return "", False

        def prepare_finalize(self) -> None:
            pass

        def finalize(self):
            return self._leak_text, "Chinese"

        def close(self) -> None:
            if not self.closed:
                self.closed = True
                active_slots["count"] -= 1

    class _RetryCapableBackend:
        name = "trt_edgellm"
        sample_rate = 16000

        def is_ready(self):
            return True

        def has_capability(self, cap):
            return cap in (ASRCapability.STREAMING, ASRCapability.OFFLINE)

        def create_stream(self, language: str = "auto", stream_options: dict | None = None):
            assert active_slots["count"] == 0, "slot leak: previous stream not closed"
            return _LeakingStream(_REAL_J4012_ECHO_LEAK)

        def transcribe(self, audio_bytes: bytes, language: str = "auto", context: str | None = None):
            transcribe_calls.append((language, context, len(audio_bytes)))
            return TranscriptionResult(text="hello from retry", language="English")

    class _StreamOnlyBackend:
        name = "stream_only_no_transcribe"
        sample_rate = 16000

        def is_ready(self):
            return True

        def has_capability(self, cap):
            return cap == ASRCapability.STREAMING

        def create_stream(self, language: str = "auto", stream_options: dict | None = None):
            assert active_slots["count"] == 0, "slot leak: previous stream not closed"
            return _LeakingStream(_REAL_J4012_ECHO_LEAK)

    # Case 1: Backend supports offline transcribe -> retries with context="" and returns clean text.
    client = _setup_ws_asr(monkeypatch, _RetryCapableBackend())
    try:
        with caplog.at_level(logging.WARNING, logger="server.core.asr_context"):
            with client.websocket_connect("/asr/stream?language=zh&vad=none") as ws:
                ws.send_json({"type": "config", "context": _SAMPLE_HOTWORDS_217})
                assert ws.receive_json()["type"] == "config_ack"
                ws.send_bytes(_pcm16_bytes(0.25))
                ws.send_json({"type": "eou"})
                f1 = ws.receive_json()
                assert f1["type"] == "final"
                assert f1["text"] == "hello from retry"
                assert f1["language"] == "English"

                # Follow-up utterance via EOS b"" also recovers cleanly.
                ws.send_bytes(_pcm16_bytes(0.25))
                ws.send_bytes(b"")
                f2 = ws.receive_json()
                assert f2["type"] == "final"
                assert f2["text"] == "hello from retry"

        assert len(transcribe_calls) == 2
        assert all(lang == "zh" and ctx == "" and nbytes > 44 for lang, ctx, nbytes in transcribe_calls)
        assert active_slots["max_seen"] == 1
        assert active_slots["count"] == 0
        assert "ASR context echo leak detected; retrying without context" in caplog.text
    finally:
        session_limiter._reset_for_tests()

    # Case 2: Stream-only backend (no transcribe) -> clears leaked final to "" (never emits hotwords).
    active_slots["count"] = 0
    active_slots["max_seen"] = 0
    client2 = _setup_ws_asr(monkeypatch, _StreamOnlyBackend())
    try:
        with caplog.at_level(logging.WARNING, logger="server.core.asr_context"):
            with client2.websocket_connect("/asr/stream?language=zh&vad=none") as ws:
                ws.send_json({"type": "config", "context": _SAMPLE_HOTWORDS_217})
                assert ws.receive_json()["type"] == "config_ack"
                ws.send_bytes(_pcm16_bytes(0.25))
                ws.send_bytes(b"")
                f_cleared = ws.receive_json()
                assert f_cleared["type"] == "final"
                assert f_cleared["text"] == ""
        assert active_slots["max_seen"] == 1
        assert active_slots["count"] == 0
        assert "clearing leaked final text" in caplog.text
    finally:
        session_limiter._reset_for_tests()

    # Case 3: Normal query containing 2 hotwords MUST NOT trigger retry or clearing.
    active_slots["count"] = 0
    transcribe_calls.clear()

    class _NormalSentenceBackend(_RetryCapableBackend):
        def create_stream(self, language: str = "auto", stream_options: dict | None = None):
            assert active_slots["count"] == 0
            return _LeakingStream("查一下螺母M4和伺服电机400W")

    client3 = _setup_ws_asr(monkeypatch, _NormalSentenceBackend())
    try:
        with client3.websocket_connect("/asr/stream?language=zh&vad=none") as ws:
            ws.send_json({"type": "config", "context": _SAMPLE_HOTWORDS_217})
            assert ws.receive_json()["type"] == "config_ack"
            ws.send_bytes(_pcm16_bytes(0.25))
            ws.send_bytes(b"")
            f_ok = ws.receive_json()
            assert f_ok["type"] == "final"
            assert f_ok["text"] == "查一下螺母M4和伺服电机400W"
        assert transcribe_calls == []
        assert active_slots["count"] == 0
    finally:
        session_limiter._reset_for_tests()


def test_recover_stream_context_echo_leak_handles_retry_failure_or_persistent_leak():
    class _FailingBackend:
        name = "failing_retry_be"

        def transcribe(self, audio_bytes, language="auto", context=None):
            raise RuntimeError("retry boom")

    class _PersistentLeakBackend:
        name = "persistent_leak_be"

        def transcribe(self, audio_bytes, language="auto", context=None):
            return TranscriptionResult(text=_REAL_J4012_ECHO_LEAK, language="Chinese")

    chunk = np.ones(3200, dtype=np.float32) * 0.1
    text1, _ = asr_context.recover_stream_context_echo_leak(
        _FailingBackend(),
        _REAL_J4012_ECHO_LEAK,
        "Chinese",
        context=_SAMPLE_HOTWORDS_217,
        language="zh",
        audio_chunks=[chunk],
        sample_rate=16000,
    )
    assert text1 == ""

    text2, _ = asr_context.recover_stream_context_echo_leak(
        _PersistentLeakBackend(),
        _REAL_J4012_ECHO_LEAK,
        "Chinese",
        context=_SAMPLE_HOTWORDS_217,
        language="zh",
        audio_chunks=[chunk],
        sample_rate=16000,
    )
    assert text2 == ""

