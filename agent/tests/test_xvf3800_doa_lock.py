"""Deterministic tests for XVF3800 USB client, DoaLockPlugin, and client_vad max speech cap."""
from __future__ import annotations

import math
import struct
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from ovs_agent.app_base import BaseApp
from ovs_agent.audio.xvf3800 import DoaSample, Xvf3800Client, discover_xvf3800_usb
from ovs_agent.plugins.doa_lock import (
    DoaLockPlugin,
    angular_distance_deg,
    circular_mean_deg,
)
from ovs_agent.state import ConvState


class FakeClock:
    def __init__(self, start: float = 100.0):
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def test_angular_math_handles_zero_wraparound():
    assert angular_distance_deg(355, 5) == pytest.approx(10.0)
    assert angular_distance_deg(5, 355) == pytest.approx(10.0)
    assert angular_distance_deg(0, 180) == pytest.approx(180.0)
    assert circular_mean_deg([355, 5]) == pytest.approx(0.0, abs=1e-6)
    assert circular_mean_deg([350, 20], weights=[1.0, 2.0]) == pytest.approx(10.0, abs=0.5)


def test_discover_xvf3800_usb_and_missing(tmp_path: Path):
    sys_root = tmp_path / "sys_usb"
    dev_root = tmp_path / "dev_usb"
    sys_root.mkdir()
    assert discover_xvf3800_usb(str(sys_root), str(dev_root)) is None

    dev_dir = sys_root / "1-2"
    dev_dir.mkdir()
    (dev_dir / "idVendor").write_text("38fb\n")
    (dev_dir / "idProduct").write_text("1001\n")
    (dev_dir / "busnum").write_text("1\n")
    (dev_dir / "devnum").write_text("7\n")
    (dev_dir / "product").write_text("Reachy Mini Audio\n")
    node = dev_root / "001" / "007"
    node.parent.mkdir(parents=True)
    node.write_text("")

    info = discover_xvf3800_usb(str(sys_root), str(dev_root))
    assert info is not None
    assert (info.vid, info.pid, info.dev_path, info.label) == ("38fb", "1001", str(node), "Reachy Mini Audio")


def test_xvf3800_client_version_doa_retry_fallback_and_agc():
    writes: list[tuple[int, int, bytes]] = []
    az_retries = {"n": 0}
    state = {"agc_max": 64.0, "agc_cur": 20.0, "use_fallback": False}

    def transport(req_type, req, w_value, w_index, data_or_len):
        cmdid = w_value & 0x7F
        if req_type == 0x40:
            writes.append((w_index, cmdid, bytes(data_or_len)))
            if (w_index, cmdid) == (17, 11):
                state["agc_max"] = struct.unpack("<f", data_or_len)[0]
            elif (w_index, cmdid) == (17, 13):
                state["agc_cur"] = struct.unpack("<f", data_or_len)[0]
            return b""
        # Reads
        if (w_index, cmdid) == (48, 0):
            return bytes([0, 2, 1, 2])
        if (w_index, cmdid) == (33, 75):
            if state["use_fallback"]:
                return bytes([1])
            if az_retries["n"] < 2:
                az_retries["n"] += 1
                return bytes([64])  # SERVICER_COMMAND_RETRY
            rad = math.radians(90.0)
            return bytes([0]) + struct.pack("<4f", 0.0, 0.0, 0.0, rad)
        if (w_index, cmdid) == (33, 80):
            return bytes([0]) + struct.pack("<4f", 0.0, 0.0, 0.0, 0.0 if state.get("zero_energy") else 0.42)
        if (w_index, cmdid) == (20, 18):
            return bytes([0]) + struct.pack("<HH", 215, 1)
        if (w_index, cmdid) == (17, 11):
            return bytes([0]) + struct.pack("<f", state["agc_max"])
        if (w_index, cmdid) == (17, 13):
            return bytes([0]) + struct.pack("<f", state["agc_cur"])
        return bytes([1])

    client = Xvf3800Client(transport=transport, retry_delay_s=0.0)
    assert client.read_version() == (2, 1, 2)

    # Retries on status=64 and parses AEC_AZIMUTH + AEC_SPENERGY.
    sample = client.read_doa(now=1.0)
    assert sample is not None
    assert sample.azimuth_deg == pytest.approx(90.0)
    assert sample.speech_detected is True
    assert sample.energy == pytest.approx(0.42, abs=1e-5)
    assert sample.source == "aec_azimuth"

    # Falls back to Seeed DOA_VALUE when AEC_AZIMUTH fails.
    state["zero_energy"] = True
    silent = client.read_doa(now=1.1)
    assert silent is not None and silent.energy == 0
    assert not silent.speech_detected and silent.azimuth_deg == pytest.approx(90.0)
    state["use_fallback"] = True
    fb = client.read_doa(now=2.0)
    assert fb is not None
    assert fb.azimuth_deg == pytest.approx(215.0)
    assert fb.speech_detected is True
    assert fb.source == "doa_value"

    # AGC cap clamps current gain when > cap and restores original on close().
    assert client.set_agc_max_gain(8.0) is True
    assert state["agc_max"] == pytest.approx(8.0)
    assert state["agc_cur"] == pytest.approx(8.0)
    client.close()
    assert state["agc_max"] == pytest.approx(64.0)


def test_doa_lock_plugin_lifecycle_and_fail_open(monkeypatch):
    clock = FakeClock(10.0)
    # 1. No hardware -> fail-open.
    monkeypatch.setattr("ovs_agent.plugins.doa_lock.discover_xvf3800_usb", lambda: None)
    p_off = DoaLockPlugin(None, clock=clock)
    assert p_off.setup() is True
    assert p_off.available is False
    assert p_off.allows_onset()[0] is True

    # 2. With injected fake client: lock prefers speech_detected=True samples.
    fake_client = MagicMock(
        dev_path="mock",
        read_version=MagicMock(return_value=(2, 1, 2)),
        read_doa=MagicMock(return_value=None),
        set_agc_max_gain=MagicMock(return_value=True),
        read_agc_max_gain=MagicMock(return_value=8.0),
        restore_agc_max_gain=MagicMock(),
        close=MagicMock(),
    )
    plugin = DoaLockPlugin(
        None,
        tolerance_deg=25.0,
        lock_duration_s=15.0,
        wake_window_s=2.0,
        stale_sample_s=0.8,
        agc_max_gain="8.0",
        client=fake_client,
        clock=clock,
    )
    assert plugin.setup() is True
    try:
        fake_client.set_agc_max_gain.assert_called_once_with(8.0)
        fake_client.read_agc_max_gain.assert_called_once()
        assert plugin.status()["agc_max_gain"] == 8.0
        plugin.record_sample(DoaSample(ts=9.0, azimuth_deg=180.0, speech_detected=False, energy=0.0))
        plugin.record_sample(DoaSample(ts=9.5, azimuth_deg=355.0, speech_detected=True, energy=1.0))
        plugin.record_sample(DoaSample(ts=9.8, azimuth_deg=5.0, speech_detected=True, energy=1.0))
        locked = plugin.lock_from_recent()
        assert locked == pytest.approx(0.0, abs=1e-6)

        # Within ±25° -> allow.
        plugin.record_sample(DoaSample(ts=10.0, azimuth_deg=18.0, speech_detected=True, energy=1.0))
        assert plugin.allows_onset()[0] is True

        # Side speaker 41° away -> reject.
        plugin.record_sample(DoaSample(ts=10.2, azimuth_deg=41.0, speech_detected=True, energy=1.0))
        clock.advance(0.2)
        ok, info = plugin.allows_onset()
        assert ok is False
        assert info["diff_deg"] == pytest.approx(41.0, abs=0.2)

        # Stale sample -> fail-open.
        clock.advance(1.5)
        ok, info = plugin.allows_onset()
        assert ok is True and info["reason"] == "stale"

        # Expire lock after 15s -> fail-open and unlocked.
        clock.advance(15.0)
        ok, info = plugin.allows_onset()
        assert ok is True and info["reason"] == "expired"
        assert plugin.status()["locked"] is False

        # Unlock explicitly.
        plugin.record_sample(DoaSample(ts=clock(), azimuth_deg=10.0, speech_detected=True, energy=1.0))
        assert plugin.lock_from_recent() is not None
        plugin.unlock()
        assert plugin.status()["locked"] is False
    finally:
        plugin.teardown()
        fake_client.restore_agc_max_gain.assert_called_once()
        fake_client.close.assert_called_once()


def _mk_vad_doa_app(doa_plugin, *, max_speech_s: float = 0.0):
    app = BaseApp.__new__(BaseApp)
    app.config = SimpleNamespace(
        pipeline_mode="always_on",
        energy_gate_enabled=False,
        energy_gate_open_rms=0.055,
        energy_gate_close_rms=0.03,
        energy_gate_hangover_ms=250.0,
        mic_makeup_gain=1.0,
        mic_drop_while_speaking=False,
        audio_chunk_ms=100,
        client_vad_speech_min_ms=200,
        client_vad_silence_ms=500,
        client_vad_drive_eos=True,
        metadata={"client_vad_max_speech_s": max_speech_s},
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
    app.plugins = [doa_plugin] if doa_plugin is not None else []
    app._cancel_bargein_eos_fallback = MagicMock()
    app._cancel_asr_watchdog = MagicMock()
    app._cancel_wake_command_timeout = MagicMock()
    app._barge_in_enabled = MagicMock(return_value=False)
    app._set_state = lambda st: setattr(app, "_state", st)
    app.send_asr_eos_once = AsyncMock(return_value=True)
    app.slv = SimpleNamespace(is_reconnecting=MagicMock(return_value=False))
    app._send_audio_nonblocking = AsyncMock()
    app._broadcast = AsyncMock()
    return app


@pytest.mark.asyncio
async def test_base_app_doa_lock_gates_onset_and_max_speech_caps_utterance():
    clock = FakeClock(50.0)
    doa = DoaLockPlugin(None, tolerance_deg=25.0, lock_duration_s=15.0, stale_sample_s=1.0, clock=clock)
    doa.available = True
    doa.record_sample(DoaSample(ts=49.5, azimuth_deg=100.0, speech_detected=True, energy=1.0))
    doa.lock_from_recent()

    app = _mk_vad_doa_app(doa, max_speech_s=2.0)
    chunk = np.zeros(1600, dtype=np.int16).tobytes()

    # Side speaker (150°, diff=50° > 25°) blocked from opening LISTENING.
    doa.record_sample(DoaSample(ts=50.0, azimuth_deg=150.0, speech_detected=True, energy=1.0))
    await app._update_vad(chunk, 100, allow_onset_fn=doa.allows_onset)
    await app._update_vad(chunk, 100, allow_onset_fn=doa.allows_onset)
    assert app._vad_state == "idle"
    assert app._state == ConvState.IDLE

    # Locked speaker (105°, diff=5° <= 25°) opens LISTENING.
    doa.record_sample(DoaSample(ts=50.1, azimuth_deg=105.0, speech_detected=True, energy=1.0))
    await app._update_vad(chunk, 100, allow_onset_fn=doa.allows_onset)
    await app._update_vad(chunk, 100, allow_onset_fn=doa.allows_onset)
    assert app._vad_state == "speech"
    assert app._state == ConvState.LISTENING

    # Continuous speech hits client_vad_max_speech_s=2.0 and forces EOS.
    for _ in range(18):
        await app._update_vad(chunk, 100, allow_onset_fn=doa.allows_onset)
    app.send_asr_eos_once.assert_awaited_once()
    assert app._vad_state == "idle"
    assert app._state == ConvState.THINKING

def test_zero_energy_ambiguous_window_and_expiry(caplog):
    caplog.set_level("INFO")
    clock = FakeClock(14.0)
    plugin = DoaLockPlugin(None, clock=clock)
    plugin.available = True
    plugin.record_sample(DoaSample(10.0, 10, False))
    plugin.record_sample(DoaSample(10.1, 190, False))
    plugin.record_sample(DoaSample(13.9, 60, False))
    assert plugin.lock_from_recent(speech_window=(9.9, 10.2)) is None
    assert "ambiguous" in caplog.text
    assert plugin.lock_from_recent(speech_window=(11, 12)) is None
    assert "no samples" in caplog.text
    assert plugin.lock_from_recent(speech_window=(9.9, 10.0)) == pytest.approx(10)
    assert plugin.allows_onset()[0] is False
    clock.advance(15)
    assert plugin.allows_onset() == (True, {"reason": "expired"})
