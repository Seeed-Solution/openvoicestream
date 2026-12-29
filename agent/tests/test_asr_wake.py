"""Deterministic tests for AsrWakeSource, BaseApp SLEEPING integration, and dashboard API."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import numpy as np
import pytest

from ovs_agent.app_base import BaseApp
from ovs_agent.audio_io import AudioIO
from ovs_agent.event_bus import EventBus
from ovs_agent.plugins.debug_dashboard import DebugDashboardPlugin
from ovs_agent.slv_client import ASRFinal
from ovs_agent.state import ConvState
from ovs_agent.wake_sources.asr_wake import (
    AsrWakeSource,
    match_wake_phrase,
    normalise_wake_phrases,
)


def test_normalise_and_match_wake_phrase():
    assert normalise_wake_phrases(["  Hey   Jarvis ", "Hey Jarvis"]) == ("Hey Jarvis",)
    with pytest.raises(ValueError):
        normalise_wake_phrases(["   "])
    with pytest.raises(ValueError):
        normalise_wake_phrases(["x" * 65])
    with pytest.raises(ValueError):
        normalise_wake_phrases([f"p{i}" for i in range(9)])

    # Punctuation and case insensitive English wake phrase.
    assert match_wake_phrase("Hey, Jarvis.", ["Hey Jarvis"]) == ("Hey Jarvis", "")
    # Repeated wake phrase stripped cleanly.
    assert match_wake_phrase("Hey Jarvis. Hey Jarvis.", ["Hey Jarvis"]) == ("Hey Jarvis", "")
    # One-shot command preserved.
    assert match_wake_phrase("Hey, Jarvis, dance", ["Hey Jarvis"]) == ("Hey Jarvis", "dance")
    # Chinese punctuation & command remainder.
    assert match_wake_phrase("你好，小智！跳个舞", ["你好小智"]) == ("你好小智", "跳个舞")
    # Controlled fuzzy match for ASCII phrases >= 7 chars (edit distance <= 1).
    assert match_wake_phrase("Hey Javis, wave", ["Hey Jarvis"]) == ("Hey Jarvis", "wave")
    # Short phrases (< 7 chars) must NOT fuzzy match.
    assert match_wake_phrase("day there", ["hey"]) is None
    # Word boundaries enforced for ASCII phrases.
    assert match_wake_phrase("theyard sale", ["hey"]) is None


def test_process_sleep_chunk_fsm():
    app = SimpleNamespace(config=SimpleNamespace(wake_phrases=[]))
    src = AsrWakeSource(
        app,
        phrases=["Hey Jarvis"],
        min_rms=0.05,
        speech_min_ms=200,
        silence_ms=400,
        max_speech_ms=1000,
        awaiting_final_timeout_s=4.0,
    )
    assert src.setup() is True
    chunk = b"\x00" * 3200

    # Silence stays idle (preroll only).
    assert src.process_sleep_chunk(chunk, chunk_ms=100, is_speech=False, rms=0.001, now=1.0) == "idle"

    # Quiet distant speech aborts without sending to SLV.
    assert src.process_sleep_chunk(chunk, chunk_ms=100, is_speech=True, rms=0.02, now=1.1) == "idle"
    assert src.process_sleep_chunk(chunk, chunk_ms=100, is_speech=True, rms=0.02, now=1.2) == "abort_quiet"

    # Near-field speech: start -> stream -> eos.
    assert src.process_sleep_chunk(chunk, chunk_ms=100, is_speech=True, rms=0.08, now=2.0) == "idle"
    assert src.process_sleep_chunk(chunk, chunk_ms=100, is_speech=True, rms=0.08, now=2.1) == "start"
    assert src.process_sleep_chunk(chunk, chunk_ms=100, is_speech=True, rms=0.08, now=2.2) == "stream"
    assert src.process_sleep_chunk(chunk, chunk_ms=200, is_speech=False, rms=0.01, now=2.4) == "stream"
    assert src.process_sleep_chunk(chunk, chunk_ms=200, is_speech=False, rms=0.01, now=2.6) == "eos"

    # Guard window blocks overlapping segments until timeout or ASRFinal.
    assert src.process_sleep_chunk(chunk, chunk_ms=200, is_speech=True, rms=0.1, now=3.0) == "idle"
    assert src.process_sleep_chunk(chunk, chunk_ms=200, is_speech=True, rms=0.1, now=5.0) == "idle"

    # Timeout recovers and max_speech_ms forces eos.
    assert src.process_sleep_chunk(chunk, chunk_ms=200, is_speech=True, rms=0.1, now=7.0) == "start"
    assert src.process_sleep_chunk(chunk, chunk_ms=900, is_speech=True, rms=0.1, now=7.9) == "eos"


def _mk_sleeping_base_app():
    app = BaseApp.__new__(BaseApp)
    app.config = SimpleNamespace(
        pipeline_mode="wake_word",
        wake_phrases=["Hey Jarvis"],
        wake_mic_skip_ms=120,
        sleep_timeout_s=30.0,
        reconnect_on_wake=False,
        audio_input_sample_rate=16000,
    )
    app.events = EventBus()
    app._state = ConvState.SLEEPING
    app._eos_sent_this_turn = False
    app._wake_mic_skip_until = 0.0
    app._sleep_task = None
    app._slv_reconnect_count = 0
    app._first_tts_seen = False
    app._client_vad = SimpleNamespace(reset=MagicMock(), is_speech=MagicMock(return_value=True))
    app.audio = SimpleNamespace(arm_for_next_turn=MagicMock())
    app.slv = SimpleNamespace(
        is_healthy=MagicMock(return_value=True),
        is_reconnecting=MagicMock(return_value=False),
        seconds_since_activity=MagicMock(return_value=1.0),
        reconnect=AsyncMock(),
        asr_eos=AsyncMock(),
    )
    app._broadcast = AsyncMock()
    app._readvertise_after_reconnect = AsyncMock()
    app._reset_sleep_timer = MagicMock()
    app._arm_wake_command_timeout = MagicMock()
    app._play_wake_tone = MagicMock()
    app._speak_wake_reply = AsyncMock()
    app._set_state = lambda st: setattr(app, "_state", st)
    app.on_user_utterance = AsyncMock()

    asr_wake = AsrWakeSource(app, phrases=["Hey Jarvis"], cooldown_s=0.0)
    assert asr_wake.setup() is True
    app.plugins = [asr_wake]
    return app, asr_wake


@pytest.mark.asyncio
async def test_base_app_sleeping_asr_final_routing():
    # 1. Non-wake phrase keeps SLEEPING and never calls wake or on_user_utterance.
    app, asr_wake = _mk_sleeping_base_app()
    await app._dispatch_one(ASRFinal(text="random office talk", session_complete=False))
    assert app._state == ConvState.SLEEPING
    app.on_user_utterance.assert_not_awaited()
    assert asr_wake.status()["last_wake_ts"] is None

    # 2. Pure wake phrase transitions SLEEPING -> IDLE and updates last_wake_ts.
    await app._dispatch_one(ASRFinal(text="Hey, Jarvis.", session_complete=False))
    assert app._state == ConvState.IDLE
    assert asr_wake.status()["last_wake_ts"] is not None
    app.on_user_utterance.assert_not_awaited()
    assert app._eos_sent_this_turn is False

    # 3. One-shot command wakes AND dispatches remainder utterance (no _is_low_signal stub).
    app2, asr_wake2 = _mk_sleeping_base_app()
    await app2._dispatch_one(ASRFinal(text="Hey, Jarvis, dance", session_complete=False))
    assert app2._state == ConvState.THINKING
    app2.on_user_utterance.assert_awaited_once_with("dance")
    assert asr_wake2.status()["last_wake_ts"] is not None

    # 4. Low-signal filler remainder wakes to IDLE without dispatching an utterance.
    app3, asr_wake3 = _mk_sleeping_base_app()
    await app3._dispatch_one(ASRFinal(text="Hey, Jarvis, 嗯", session_complete=False))
    assert app3._state == ConvState.IDLE
    app3.on_user_utterance.assert_not_awaited()
    assert asr_wake3.status()["last_wake_ts"] is not None


@pytest.mark.asyncio
async def test_dashboard_wakeword_api_and_capabilities_with_asr_wake(unused_tcp_port, tmp_path):
    app = MagicMock()
    app.name = "AsrWakeVoiceApp"
    app.config = SimpleNamespace(
        metadata={
            "dashboard_port": unused_tcp_port,
            "wakeword": {"state_path": str(tmp_path / "wakeword.json")},
            "audio_output_state_path": str(tmp_path / "audio_output.json"),
        },
        pipeline_mode="wake_word",
        wake_phrases=["Hey Jarvis"],
        system_prompt="Be brief.",
        audio_input_sample_rate=16000,
        audio_output_sample_rate=24000,
    )
    app.events = EventBus()
    app.audio = AudioIO(input_device="mock-in", output_device="mock-out")
    app.slv = SimpleNamespace(_ws=None, reconnect=AsyncMock(), abort=AsyncMock(), send_text=AsyncMock(), flush_tts=AsyncMock())
    app.modes = None
    app.has_tts = False
    app.session = SimpleNamespace(history=[])
    asr_wake = AsrWakeSource(app, phrases=["Hey Jarvis"])
    assert asr_wake.setup() is True
    app.plugins = [asr_wake]

    plugin = DebugDashboardPlugin(app)
    assert plugin.setup() is True
    await plugin.start()
    try:
        base = f"http://127.0.0.1:{unused_tcp_port}"
        async with aiohttp.ClientSession() as s:
            caps = await (await s.get(base + "/api/console/capabilities")).json()
            assert caps["has_kws"] is True
            assert caps["wakeword"]["model_name"] == "Qwen3-ASR-0.6B"
            assert caps["wakeword"]["language_profile"] == "multilingual"
            assert caps["wakeword"]["backend"] == "asr"

            rt = await (await s.get(base + "/api/wakeword/runtime")).json()
            assert rt["enabled"] is True
            assert rt["phrases"] == ["Hey Jarvis"]

            val = await (await s.post(base + "/api/wakeword/validate", json={"phrases": ["  你好  小智 "]})).json()
            assert val == {"ok": True, "phrases": ["你好 小智"]}

            upd = await (await s.patch(base + "/api/wakeword/runtime", json={"phrases": ["你好小智", "Hey Seeed"]})).json()
            assert upd["ok"] is True
            assert upd["phrases"] == ["你好小智", "Hey Seeed"]
            assert asr_wake.phrases == ("你好小智", "Hey Seeed")
    finally:
        await plugin.stop()


@pytest.mark.asyncio
async def test_mic_pump_sleeping_asr_wake_does_not_touch_turn_state():
    app, asr_wake = _mk_sleeping_base_app()
    asr_wake._speech_min_ms = 100
    asr_wake._silence_ms = 100
    app._send_audio_nonblocking = AsyncMock()
    app.config.mic_drop_while_speaking = False
    app.config.energy_gate_enabled = False
    app.config.mic_makeup_gain = 1.0
    app.config.audio_chunk_ms = 100
    app._advertise_ready = None
    app._last_mic_chunk_ts = 0.0
    app._wake_mic_skip_until = 0.0
    app._local_output_mic_suppress_until = 0.0

    loud = (np.ones(1600, dtype=np.int16) * 5000).tobytes()
    quiet = np.zeros(1600, dtype=np.int16).tobytes()
    seq = iter([(True, loud), (False, quiet)])

    async def fake_capture():
        for speech, data in seq:
            app._client_vad.is_speech = MagicMock(return_value=speech)
            yield data

    app.audio.start_capture = fake_capture
    await app._mic_pump()

    assert app._state == ConvState.SLEEPING
    assert app._eos_sent_this_turn is False
    app.slv.asr_eos.assert_awaited_once()
    assert app._send_audio_nonblocking.await_count >= 2


@pytest.mark.asyncio
async def test_mic_pump_sleeping_asr_wake_reconnects_after_idle_over_30s():
    app, asr_wake = _mk_sleeping_base_app()
    asr_wake._speech_min_ms = 100
    asr_wake._silence_ms = 100
    app._send_audio_nonblocking = AsyncMock()
    app.slv.is_healthy = MagicMock(return_value=True)
    app.slv.seconds_since_activity = MagicMock(return_value=45.0)
    app.config.mic_drop_while_speaking = False
    app.config.energy_gate_enabled = False
    app.config.mic_makeup_gain = 1.0
    app.config.audio_chunk_ms = 100
    app._advertise_ready = None
    app._last_mic_chunk_ts = 0.0
    app._wake_mic_skip_until = 0.0
    app._local_output_mic_suppress_until = 0.0

    loud = (np.ones(1600, dtype=np.int16) * 5000).tobytes()

    async def fake_capture():
        app._client_vad.is_speech = MagicMock(return_value=True)
        yield loud

    app.audio.start_capture = fake_capture
    await app._mic_pump()

    app.slv.reconnect.assert_awaited_once()
    app._send_audio_nonblocking.assert_awaited_once()


def test_wake_watchdog_skips_asr_wake_source():
    app = BaseApp.__new__(BaseApp)
    asr_wake = AsrWakeSource(app, phrases=["Hey Jarvis"])
    kws_like = SimpleNamespace(
        name="runtime_kws",
        last_chunk_ts=lambda: 123.0,
        request_restart=lambda: None,
    )
    app.plugins = [asr_wake]
    assert app._find_wake_source() is None
    app.plugins = [asr_wake, kws_like]
    assert app._find_wake_source() is kws_like


@pytest.mark.asyncio
async def test_agent_settings_asr_language_live_reconnect_and_persist(unused_tcp_port, tmp_path, monkeypatch):
    import json
    import logging
    import os
    from ovs_agent.plugins.debug_dashboard import load_agent_settings_overrides

    ro_dir = tmp_path / "ro_cfg"
    ro_dir.mkdir()
    ro_yaml = ro_dir / "mode-a.yaml"
    ro_yaml.write_text("pipeline_mode: wake_word\nslv_config:\n  asr_language: auto\n", encoding="utf-8")
    state_json = tmp_path / "writable" / "agent_settings.json"

    cfg = SimpleNamespace(
        metadata={
            "dashboard_port": unused_tcp_port,
            "agent_settings_state_path": str(state_json),
        },
        pipeline_mode="wake_word",
        sleep_timeout_s=30.0,
        stop_words=[],
        exit_words=[],
        wake_reply_text="",
        exit_reply_text="",
        slv_config={"asr_language": "auto"},
        _source_path=str(ro_yaml),
    )
    app = MagicMock()
    app.name = "AsrLangApp"
    app.config = cfg
    app.events = EventBus()
    app.plugins = []
    app.broadcast = AsyncMock()
    app.audio = AudioIO(input_device="mock-in", output_device="mock-out")
    app.slv = SimpleNamespace(
        _ws=None,
        config={"asr_language": "auto"},
        reconnect=AsyncMock(),
        abort=AsyncMock(),
        send_text=AsyncMock(),
        flush_tts=AsyncMock(),
    )
    app.modes = None
    app.has_tts = False
    app.session = SimpleNamespace(history=[])

    real_access = os.access
    monkeypatch.setattr(
        os,
        "access",
        lambda path, mode: False if os.fspath(path) == str(ro_dir) else real_access(path, mode),
    )

    plugin = DebugDashboardPlugin(app)
    assert plugin.setup() is True
    await plugin.start()
    try:
        base = f"http://127.0.0.1:{unused_tcp_port}"
        async with aiohttp.ClientSession() as s:
            g = await (await s.get(base + "/api/agent/settings")).json()
            assert g["asr_language"] == "auto"

            caps = await (await s.get(base + "/api/console/capabilities")).json()
            assert caps["asr_language"] == "auto"

            # Invalid value -> 400.
            r_bad = await s.post(base + "/api/agent/settings", json={"asr_language": "fr"})
            assert r_bad.status == 400
            app.slv.reconnect.assert_not_awaited()

            # Valid switch -> updates cfg + slv.config, reconnects, persists to fallback JSON.
            r_ok = await s.post(base + "/api/agent/settings", json={"asr_language": "en"})
            assert r_ok.status == 200
            body = await r_ok.json()
            assert body["asr_language"] == "en"
            assert body["slv_reconnected"] is True
            assert body["persisted"] is True
            assert cfg.slv_config["asr_language"] == "en"
            assert app.slv.config["asr_language"] == "en"
            app.slv.reconnect.assert_awaited_once()
            assert json.loads(state_json.read_text(encoding="utf-8"))["asr_language"] == "en"
    finally:
        await plugin.stop()

    # Restart restores persisted asr_language via load_agent_settings_overrides().
    cfg2 = SimpleNamespace(
        metadata={"agent_settings_state_path": str(state_json)},
        slv_config={"asr_language": "auto"},
    )
    applied = load_agent_settings_overrides(cfg2)
    assert applied == ["asr_language"]
    assert cfg2.slv_config["asr_language"] == "en"


def _mk_idle_vad_app(*, energy_gate_enabled=True, energy_gate_open_rms=0.055):
    app = BaseApp.__new__(BaseApp)
    app.config = SimpleNamespace(
        pipeline_mode="always_on",
        energy_gate_enabled=energy_gate_enabled,
        energy_gate_open_rms=energy_gate_open_rms,
        energy_gate_close_rms=0.03,
        energy_gate_hangover_ms=250.0,
        mic_makeup_gain=1.0,
        mic_drop_while_speaking=False,
        audio_chunk_ms=100,
        client_vad_speech_min_ms=200,
        client_vad_silence_ms=300,
        client_vad_drive_eos=True,
    )
    app._state = ConvState.IDLE
    app._vad_state = "idle"
    app._vad_speech_ms = 0
    app._vad_silence_ms = 0
    app._vad_eos_sent = False
    app._vad_echo_segment = False
    app._vad_onset_peak_rms = 0.0
    app._eos_sent_this_turn = False
    app._thinking_watchdog_task = None
    app._client_vad = SimpleNamespace(is_speech=MagicMock(return_value=True), reset=MagicMock())
    app.audio = SimpleNamespace(is_playing=False)
    app.plugins = []
    app._cancel_bargein_eos_fallback = MagicMock()
    app._cancel_asr_watchdog = MagicMock()
    app._cancel_wake_command_timeout = MagicMock()
    app._barge_in_enabled = MagicMock(return_value=False)
    app._set_state = lambda st: setattr(app, "_state", st)
    app.send_asr_eos_once = AsyncMock(return_value=True)
    app.slv = SimpleNamespace(is_reconnecting=MagicMock(return_value=False))
    app._send_audio_nonblocking = AsyncMock()
    app._broadcast = AsyncMock()
    app._advertise_ready = None
    app._last_mic_chunk_ts = 0.0
    app._wake_mic_skip_until = 0.0
    app._local_output_mic_suppress_until = 0.0
    return app


@pytest.mark.asyncio
async def test_client_vad_onset_energy_gate_blocks_distant_and_keeps_tail():
    app = _mk_idle_vad_app(energy_gate_enabled="true", energy_gate_open_rms="0.055")
    quiet_chunk = (np.ones(1600, dtype=np.int16) * 1147).tobytes()   # rms ~= 0.035
    loud_chunk = (np.ones(1600, dtype=np.int16) * 3932).tobytes()    # rms ~= 0.120
    tail_chunk = (np.ones(1600, dtype=np.int16) * 655).tobytes()     # rms ~= 0.020
    silence_chunk = np.zeros(1600, dtype=np.int16).tobytes()

    steps = (
        [(True, quiet_chunk)] * 5
        + [(True, loud_chunk)] * 2
        + [(True, tail_chunk)] * 3
        + [(False, silence_chunk)] * 3
    )

    states_seen = []

    async def fake_capture():
        for speech, data in steps:
            app._client_vad.is_speech = MagicMock(return_value=speech)
            yield data
            states_seen.append((app._vad_state, app._state))

    app.audio.start_capture = fake_capture
    await app._mic_pump()

    # First 500ms of distant chatter (rms=0.035 < 0.055) never opens LISTENING.
    assert all(vs == "idle" and st == ConvState.IDLE for vs, st in states_seen[:5])
    # Next 200ms of near-field speech (rms=0.120 >= 0.055) opens speech/LISTENING.
    assert states_seen[6] == ("speech", ConvState.LISTENING)
    # Soft trailing syllables (rms=0.020) stay in speech without premature truncation.
    assert all(vs == "speech" for vs, _ in states_seen[7:10])
    # Trailing silence ends utterance cleanly with asr_eos.
    app.send_asr_eos_once.assert_awaited_once()


@pytest.mark.asyncio
async def test_client_vad_no_side_effect_when_energy_gate_disabled():
    app = _mk_idle_vad_app(energy_gate_enabled=False, energy_gate_open_rms=0.055)
    soft_chunk = (np.ones(1600, dtype=np.int16) * 328).tobytes()  # rms ~= 0.010

    async def fake_capture():
        for _ in range(2):
            app._client_vad.is_speech = MagicMock(return_value=True)
            yield soft_chunk

    app.audio.start_capture = fake_capture
    await app._mic_pump()

    assert app._vad_state == "speech"
    assert app._state == ConvState.LISTENING
