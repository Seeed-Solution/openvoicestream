"""Deterministic tests for AsrWakeSource, BaseApp SLEEPING integration, and dashboard API."""
from __future__ import annotations

import os
import wave
from pathlib import Path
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
    assert match_wake_phrase("Hey Javis, wave", ["Hey Jarvis"]) is None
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
    assert src.process_sleep_chunk(chunk, chunk_ms=200, is_speech=True, rms=0.1, now=3.0) == "waiting"
    assert src.process_sleep_chunk(chunk, chunk_ms=200, is_speech=True, rms=0.1, now=5.0) == "waiting"

    # Timeout recovers and max_speech_ms forces eos.
    assert src.process_sleep_chunk(chunk, chunk_ms=200, is_speech=True, rms=0.1, now=7.0) == "timeout"
    assert src.process_sleep_chunk(chunk, chunk_ms=200, is_speech=True, rms=0.1, now=7.1) == "start"
    assert src.process_sleep_chunk(chunk, chunk_ms=900, is_speech=True, rms=0.1, now=7.9) == "eos"


def _finish_wake_audio(app):
    source = app._asr_wake_source()
    assert source.process_sleep_chunk(b"", chunk_ms=200, is_speech=True, rms=0.1) == "start"
    assert source.process_sleep_chunk(b"", chunk_ms=500, is_speech=False, rms=0) == "eos"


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
    _finish_wake_audio(app)
    await app._dispatch_one(ASRFinal(text="random office talk", session_complete=False))
    assert app._state == ConvState.SLEEPING
    app.on_user_utterance.assert_not_awaited()
    assert asr_wake.status()["last_wake_ts"] is None

    # 2. Pure wake phrase transitions SLEEPING -> IDLE and updates last_wake_ts.
    _finish_wake_audio(app)
    await app._dispatch_one(ASRFinal(text="Hey, Jarvis.", session_complete=False))
    assert app._state == ConvState.IDLE
    assert asr_wake.status()["last_wake_ts"] is not None
    app.on_user_utterance.assert_not_awaited()
    assert app._eos_sent_this_turn is False

    # 3. One-shot command wakes AND dispatches remainder utterance (no _is_low_signal stub).
    app2, asr_wake2 = _mk_sleeping_base_app()
    _finish_wake_audio(app2)
    await app2._dispatch_one(ASRFinal(text="Hey, Jarvis, dance", session_complete=False))
    assert app2._state == ConvState.THINKING
    app2.on_user_utterance.assert_awaited_once_with("dance")
    assert asr_wake2.status()["last_wake_ts"] is not None

    # 4. Low-signal filler remainder wakes to IDLE without dispatching an utterance.
    app3, asr_wake3 = _mk_sleeping_base_app()
    _finish_wake_audio(app3)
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
            # A failed WS handoff must be retried even when the requested
            # language has already reached disk and thus compares equal.
            app.slv.reconnect.side_effect = [OSError("connection refused"), None, None]
            result = await s.post(base + "/api/agent/settings", json={"asr_language": "zh"})
            assert (await result.json())["slv_reconnected"] is False
            retry = await s.post(base + "/api/agent/settings", json={"asr_language": "zh"})
            assert (await retry.json())["slv_reconnected"] is True
            assert app.slv.reconnect.await_count == 3
            restored = await s.post(base + "/api/agent/settings", json={"asr_language": "en"})
            assert (await restored.json())["persisted"] is True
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

@pytest.mark.parametrize("language, phrases, effective", [
    ("en", ["你好小哥"], "auto"),
    ("zh", ["Hey Jarvis"], "auto"),
    ("auto", ["你好小哥", "Hey Jarvis"], "auto"),
    ("en", ["Hey Jarvis"], "en"),
    ("zh", ["你好小哥"], "zh"),
])
@pytest.mark.asyncio
async def test_wake_language_and_context_on_wire(language, phrases, effective):
    from ovs_agent.slv_client import SLVClient

    app, source = _mk_sleeping_base_app()
    app.config.slv_config = {"asr_language": language, "asr_context": "Seeed"}
    app.slv = SLVClient("ws://unused", app.config.slv_config)
    app.asr_command_phrases = lambda: ["跳个舞", "dance", "dance"]
    source = AsrWakeSource(app, phrases=phrases)
    assert source.setup()
    assert app.config.slv_config["asr_language"] == language
    assert app.slv.config["asr_language"] == effective
    transcript = app.slv._session_update_payload()["session"]["audio"]["input"]["transcription"]
    assert transcript == {"language": effective, "context": ", ".join(["Seeed", *phrases, "跳个舞", "dance"])}
    assert source.status()["asr_language_conflict"] == (effective != language)


@pytest.mark.asyncio
async def test_sleep_pcm_exact_preroll_tail_and_delayed_doa(caplog, monkeypatch):
    from ovs_agent.vad import EnergyVAD
    from ovs_agent.audio.xvf3800 import DoaSample
    from ovs_agent.plugins.doa_lock import DoaLockPlugin
    from ovs_agent.wake_sources import asr_wake

    caplog.set_level("INFO")
    app, source = _mk_sleeping_base_app()
    source._min_rms = 0.055
    app._client_vad = EnergyVAD(threshold=0.01)
    app.config.mic_drop_while_speaking = False
    app.config.energy_gate_enabled = True
    app.config.energy_gate_open_rms = 0.055
    app.config.mic_makeup_gain = 1.0
    app.config.audio_chunk_ms = 100
    app._advertise_ready = None
    app._wake_mic_skip_until = app._local_output_mic_suppress_until = 0.0
    app._send_audio_nonblocking = AsyncMock()
    clock = [100.0]
    monkeypatch.setattr(asr_wake, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    doa = DoaLockPlugin(app, clock=lambda: clock[0], tolerance_deg=25, lock_duration_s=15, agc_max_gain=8)
    doa.available = True
    app.plugins.append(doa)

    def pcm(value):
        return np.full(1600, value, dtype=np.int16).tobytes()

    # Rejected background, lead-in, weak consonant, vowel, soft tail,
    # 500 ms endpoint, then another speaker during inference.
    chunks = list(map(pcm, [800, 900, 16, 1000, 1803, 700, 0, 0, 0, 0, 0, 9000]))

    async def capture():
        for i, chunk in enumerate(chunks):
            clock[0] = 100 + i / 10
            angle = 359 if i == 3 else 1 if i in (4, 5) else 125
            doa.record_sample(DoaSample(clock[0], angle, False, 0.0))
            yield chunk

    app.audio.start_capture = capture
    await app._mic_pump()
    assert [c.args[0] for c in app._send_audio_nonblocking.await_args_list] == chunks[1:-1]
    app.slv.asr_eos.assert_awaited_once()
    assert source.speech_window == pytest.approx((100.2, 100.5))
    clock[0] = 101.6
    await app._dispatch_one(ASRFinal(text=source.phrases[0], session_complete=False))
    assert app._state == ConvState.IDLE
    assert doa.status()["locked"]
    assert doa.status()["locked_deg"] == pytest.approx(0.3, abs=0.1)
    assert doa.status()["remaining_s"] == 15.0
    assert "source=vad" in caplog.text
    assert "sleep ASR final" in caplog.text
    assert "peak_rms=0.055" in caplog.text
    assert not doa.allows_onset()[0]


@pytest.mark.asyncio
async def test_sleep_rejection_and_late_final_cannot_route(caplog):
    caplog.set_level("INFO")
    app, src = _mk_sleeping_base_app()
    await app._dispatch_one(ASRFinal(text=src.phrases[0], session_complete=False))
    assert app._state == ConvState.SLEEPING
    _finish_wake_audio(app)
    await app._dispatch_one(ASRFinal(text="Who is it?", session_complete=False))
    assert app._client_vad.reset.call_count == 2
    assert "Who is it?" in caplog.text
    assert app._state == ConvState.SLEEPING
    app.on_user_utterance.assert_not_awaited()


@pytest.mark.parametrize("text", ["不要说你好小哥跳舞", "don't say Hey Jarvis dance", "办公室里有人说你好小哥跳舞"])
def test_never_discard_negation_before_wake(text):
    assert match_wake_phrase(text, ["你好小哥", "Hey Jarvis"]) is None

@pytest.mark.asyncio
async def test_pcm_onset_gate_and_doa_clear_rejected_history(caplog):
    from ovs_agent.audio.xvf3800 import DoaSample
    from ovs_agent.plugins.doa_lock import DoaLockPlugin
    from ovs_agent.vad import EnergyVAD

    caplog.set_level("INFO")
    app = _mk_idle_vad_app()
    app._client_vad = EnergyVAD()
    now = [60.0]
    direction = DoaLockPlugin(app, clock=lambda: now[0], tolerance_deg=25)
    direction.available = True
    app.plugins = [direction]
    direction.record_sample(DoaSample(59.9, 0, False))
    assert direction.lock_from_recent(speech_window=(59.7, 60.0)) == 0.0
    levels = [1799, 1799, 4500, 4501, 655, 1803, 900]
    frames = [np.full(1600, level, dtype=np.int16).tobytes() for level in levels]

    async def capture():
        for i, frame in enumerate(frames):
            now[0] += 0.1
            angle = 70 if i in (2, 3) else 25
            direction.record_sample(DoaSample(now[0], angle, False))
            yield frame

    app.audio.start_capture = capture
    await app._mic_pump()
    assert [call.args[0] for call in app._send_audio_nonblocking.await_args_list] == frames[4:]
    assert "DOA lock rejected onset" in caplog.text
    assert "quiet onset" in caplog.text
    assert app._state == ConvState.LISTENING


@pytest.mark.asyncio
async def test_live_phrase_edit_recomputes_session_and_rolls_back():
    app, source = _mk_sleeping_base_app()
    app.config.slv_config = {"asr_language": "en"}
    app.slv.config = {}
    source.sync_recognition()
    original = source.phrases
    assert app.slv.config["asr_language"] == "en"
    await source.update_phrases(["你好小哥"])
    assert app.slv.config == {"asr_language": "auto", "asr_context": "你好小哥"}
    app.slv.reconnect.side_effect = OSError("disconnected")
    with pytest.raises(OSError):
        await source.update_phrases(original)
    assert source.phrases == ("你好小哥",)
    assert app.slv.config == {"asr_language": "auto", "asr_context": "你好小哥"}
    assert app.config.wake_phrases == ["你好小哥"]
    await source.update_phrases(["你好小哥"])
    assert app.slv.reconnect.await_count == 2


@pytest.mark.asyncio
async def test_real_silero_wake_preroll_and_state_boundary():
    from ovs_agent.vad import SileroVAD

    if os.getenv("REQUIRE_SILERO") != "1":
        pytest.importorskip("onnxruntime")
        import importlib.util

        if importlib.util.find_spec("silero_vad") is None:
            pytest.skip("silero-vad package absent")
    with wave.open(str(Path(__file__).parent / "fixtures" / "user_input.wav")) as wav:
        assert (wav.getframerate(), wav.getsampwidth(), wav.getnchannels()) == (16000, 2, 1)
        pcm = wav.readframes(wav.getnframes())

    app, source = _mk_sleeping_base_app()
    app._client_vad = SileroVAD()
    app._send_audio_nonblocking = AsyncMock()
    app.config.mic_drop_while_speaking = False
    app.config.energy_gate_enabled = True
    app.config.audio_chunk_ms = 100
    app.config.mic_makeup_gain = 1.0
    app._advertise_ready = None
    app._wake_mic_skip_until = app._local_output_mic_suppress_until = 0.0
    app._vad_speech_ms = 70
    app._vad_onset_peak_rms = 0.42
    source._min_rms = 0.055
    chunk_size = 3200
    voiced = pcm[:chunk_size * 5]
    silent = bytes(chunk_size)
    forwarded = []

    async def capture():
        for chunk in [silent, silent] + [voiced[i:i + chunk_size] for i in range(0, len(voiced), chunk_size)]:
            yield chunk
        for _ in range(15):
            yield silent
        forwarded.extend(c.args[0] for c in app._send_audio_nonblocking.await_args_list)
        await app._dispatch_one(ASRFinal(text=source.phrases[0], session_complete=False))
        assert app._state == ConvState.IDLE
        assert app._vad_state == "idle"
        assert app._vad_speech_ms == app._vad_onset_peak_rms == 0
        assert not app._client_vad._buf.size
        assert not np.any(app._client_vad._state)
        assert not np.any(app._client_vad._ctx)

    app.audio.start_capture = capture
    await app._mic_pump()
    assert app._state == ConvState.IDLE
    app.slv.asr_eos.assert_awaited_once()
    assert b"".join(forwarded).startswith(silent * 2 + voiced)
    assert len(forwarded) >= 5 + 2 + 5
    assert all(frame == silent for frame in forwarded[7:])

@pytest.mark.asyncio
async def test_followup_during_asr_latency_keeps_first_syllable_without_wake_audio():
    from ovs_agent.vad import EnergyVAD

    app = _mk_idle_vad_app()
    app._state = ConvState.SLEEPING
    app.config.pipeline_mode = "wake_word"
    app.config.wake_phrases = []
    app.config.reconnect_on_wake = False
    app.config.audio_input_sample_rate = 16000
    app._client_vad = EnergyVAD()
    app.slv = SimpleNamespace(
        is_healthy=lambda: True, is_reconnecting=lambda: False,
        seconds_since_activity=lambda: 0, asr_eos=AsyncMock(),
    )
    app._reset_sleep_timer = MagicMock()
    app._arm_wake_command_timeout = MagicMock()
    app._play_wake_tone = MagicMock()
    app._speak_wake_reply = AsyncMock()
    app._sleep_task = None
    source = AsrWakeSource(app, phrases=["你好小哥"], silence_ms=200, min_rms=0.055)
    assert source.setup()
    app.plugins = [source]
    frames = [np.full(1600, value, dtype=np.int16).tobytes()
              for value in (3100, 3101, 0, 0, 900, 2700, 2701, 1000)]

    async def capture():
        for index, frame in enumerate(frames):
            if index == 7:
                await app._dispatch_one(ASRFinal(text="你好小哥", session_complete=False))
            yield frame

    app.audio.start_capture = capture
    await app._mic_pump()
    assert app._state == ConvState.LISTENING
    assert [c.args[0] for c in app._send_audio_nonblocking.await_args_list] == frames
    app.slv.asr_eos.assert_awaited_once()


@pytest.mark.parametrize("name", ["mode-a.yaml", "mode-b1.yaml", "mode-b2.yaml"])
def test_all_showroom_profile_onset_and_max_duration_contract(name, monkeypatch):
    from ovs_agent.config import load_config
    from ovs_agent.plugins.doa_lock import DoaLockPlugin

    for var in [
        "WAKEWORD_MIN_RMS", "ENERGY_GATE_OPEN_RMS", "ENERGY_GATE_ENABLED",
        "CLIENT_VAD_MAX_SPEECH_S", "DOA_LOCK_DURATION_S", "DOA_LOCK_TOLERANCE_DEG",
        "XVF3800_AGC_MAX_GAIN",
    ]:
        monkeypatch.delenv(var, raising=False)
    cfg = load_config(Path(__file__).resolve().parents[2] / "deploy" / "showroom" / name)
    assert cfg.client_vad_backend == "silero" and cfg.client_vad_drive_eos
    assert str(cfg.energy_gate_enabled).lower() == "true"
    meta = cfg.metadata
    min_rms = float(meta["wakeword"]["min_rms"])
    assert min_rms == float(cfg.energy_gate_open_rms)
    assert 0.005 <= min_rms <= 0.20
    assert 3.0 <= float(meta["client_vad_max_speech_s"]) <= 30.0
    plugin = DoaLockPlugin(None, **meta["doa_lock"])
    assert 1.0 <= plugin.agc_max_gain <= 64.0
    assert 5.0 <= plugin.tolerance_deg <= 60.0
    assert 5.0 <= plugin.lock_duration_s <= 60.0
    assert plugin.enabled
