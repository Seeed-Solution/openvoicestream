"""Tests for AudioIO software PCM gain, device pre-resolution/list, and `/api/audio/*`."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import numpy as np
import pytest

import ovs_agent.audio_io as audio_io_mod
from ovs_agent.audio_io import AudioIO
from ovs_agent.event_bus import EventBus
from ovs_agent.plugins.debug_dashboard import DebugDashboardPlugin


def _mk_app(port: int, *, state_path: Path | None = None, source_path: Path | None = None):
    meta: dict = {"dashboard_port": port}
    if state_path is not None:
        meta["audio_output_state_path"] = str(state_path)
    cfg = SimpleNamespace(
        metadata=meta,
        pipeline_mode="always_on",
        system_prompt="You are helpful.",
        audio_input_device="auto",
        audio_output_device="auto",
        audio_input_sample_rate=16000,
        audio_output_sample_rate=24000,
    )
    if source_path is not None:
        cfg._source_path = str(source_path)
    app = MagicMock()
    app.name = "test_audio_app"
    app.config = cfg
    app.events = EventBus()
    app.plugins = []
    app.audio = AudioIO(input_device="auto", output_device="auto", input_sr=16000, output_sr=24000)
    app.slv = SimpleNamespace(_ws=None, reconnect=AsyncMock(), abort=AsyncMock(), send_text=AsyncMock(), flush_tts=AsyncMock())
    app.modes = None
    app.has_tts = False
    app.session = SimpleNamespace(history=[])
    app.restart_mic_capture = AsyncMock()
    return app


def test_audio_io_pcm_gain_precision_and_clipping():
    audio = AudioIO(input_device="mock-in", output_device="mock-out")
    samples = np.array([-32768, -1000, 0, 1000, 32767], dtype=np.int16)
    raw = samples.tobytes()

    # 100% -> zero-copy fast path returns exact same bytes object.
    out_100 = audio._apply_output_gain(raw)
    assert out_100 is raw

    # 50% -> exact halving, no overflow.
    st = audio.set_output_volume(50)
    assert st["volume"] == 50
    assert st["muted"] is False
    out_50 = np.frombuffer(audio._apply_output_gain(raw), dtype=np.int16)
    assert out_50.tolist() == [-16384, -500, 0, 500, 16384]

    # 0% -> all zeros.
    audio.set_output_volume(0)
    out_0 = np.frombuffer(audio._apply_output_gain(raw), dtype=np.int16)
    assert np.all(out_0 == 0)

    # Muted overrides non-zero volume -> all zeros.
    audio.set_output_volume(80, muted=True)
    assert audio.output_muted is True
    assert audio.output_volume == pytest.approx(0.8)
    out_muted = np.frombuffer(audio._apply_output_gain(raw), dtype=np.int16)
    assert np.all(out_muted == 0)

    # Clamping bounds.
    audio.set_output_volume(150, muted=False)
    assert audio.output_volume == 1.0
    audio.set_output_volume(-10)
    assert audio.output_volume == 0.0

    # Invalid types raise ValueError.
    for bad in (True, "50", float("nan"), float("inf")):
        with pytest.raises(ValueError):
            audio.set_output_volume(bad)  # type: ignore[arg-type]


def test_audio_io_offline_and_mocked_device_preresolution(monkeypatch):
    # 1. Completely offline (sd=None) never crashes.
    monkeypatch.setattr(audio_io_mod, "sd", None)
    audio_off = AudioIO(input_device="auto", output_device="auto")
    assert audio_off.list_audio_devices() == {"inputs": [], "outputs": []}
    ds_off = audio_off.device_status()
    assert ds_off["output"]["volume"] == 100
    assert ds_off["output"]["muted"] is False
    assert ds_off["output"]["resolution_source"] == "fallback"

    # 2. Mocked sounddevice with prefix match & default resolution (no stream opened).
    fake_devs = [
        {"name": "Built-in Mic", "max_input_channels": 2, "max_output_channels": 0, "default_samplerate": 48000},
        {"name": "Built-in Speaker", "max_input_channels": 0, "max_output_channels": 2, "default_samplerate": 48000},
        {"name": "Reachy Mini Audio: USB Audio (hw:2,0)", "max_input_channels": 2, "max_output_channels": 2, "default_samplerate": 16000},
    ]
    fake_sd = SimpleNamespace(
        default=SimpleNamespace(device=(0, 1)),
        query_devices=lambda: fake_devs,
    )
    monkeypatch.setattr(audio_io_mod, "sd", fake_sd)

    audio = AudioIO(input_device="auto", output_device="auto")
    ds = audio.device_status()
    assert ds["input"]["resolved_name"] == "Built-in Mic"
    assert ds["input"]["resolution_source"] == "default"
    assert ds["output"]["resolved_name"] == "Built-in Speaker"
    assert ds["output"]["resolution_source"] == "default"
    assert ds["output"]["active"] is False

    # Prefix match on explicit selector.
    audio_pref = AudioIO(input_device="auto", output_device="Reachy Mini Audio:")
    ds_pref = audio_pref.device_status()
    assert ds_pref["output"]["resolved_name"] == "Reachy Mini Audio: USB Audio (hw:2,0)"
    assert ds_pref["output"]["resolution_source"] == "explicit"

    listed = audio_pref.list_audio_devices()
    assert len(listed["inputs"]) == 2
    assert len(listed["outputs"]) == 2
    assert any(d["selected"] and d["name"].startswith("Reachy Mini Audio:") for d in listed["outputs"])


@pytest.mark.asyncio
async def test_audio_output_rest_api_validation_auth_broadcast_and_ro_fallback(unused_tcp_port, tmp_path: Path, monkeypatch):
    # Make parent YAML read-only to verify graceful fallback to writable state JSON.
    ro_dir = tmp_path / "ro_cfg"
    ro_dir.mkdir()
    ro_yaml = ro_dir / "agent.yaml"
    ro_yaml.write_text("pipeline_mode: always_on\n", encoding="utf-8")
    state_json = tmp_path / "writable" / "audio_output.json"

    fake_devs = [
        {"name": "Mic-A", "max_input_channels": 1, "max_output_channels": 0, "default_samplerate": 16000},
        {"name": "Spk-A", "max_input_channels": 0, "max_output_channels": 2, "default_samplerate": 24000},
        {"name": "Spk-B", "max_input_channels": 0, "max_output_channels": 2, "default_samplerate": 48000},
    ]
    monkeypatch.setattr(
        audio_io_mod,
        "sd",
        SimpleNamespace(default=SimpleNamespace(device=(0, 1)), query_devices=lambda i=None, **kwargs: fake_devs if i is None else fake_devs[i]),
    )

    replacement = MagicMock(device=2)
    monkeypatch.setattr(audio_io_mod.sd, "RawOutputStream", lambda **kwargs: replacement, raising=False)
    app = _mk_app(unused_tcp_port, state_path=state_json, source_path=ro_yaml)
    plugin = DebugDashboardPlugin(app)
    assert plugin.setup() is True
    # Force YAML persist to fail (simulate read-only mount /opt/voice/config:ro).
    monkeypatch.setattr(plugin, "_persist_agent_settings_to_yaml", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("Read-only file system")))
    await plugin.start()
    try:
        # Simulate an open input & output stream to verify set_output_device only closes output.
        fake_in_stream = MagicMock()
        fake_out_stream = MagicMock()
        app.audio._input_stream = fake_in_stream
        app.audio._output_stream = fake_out_stream
        await app.audio.play(np.arange(240, dtype=np.int16).tobytes())

        base = f"http://127.0.0.1:{unused_tcp_port}"
        async with aiohttp.ClientSession() as s:
            # GET /api/audio/devices
            r_dev = await s.get(base + "/api/audio/devices")
            assert r_dev.status == 200
            dev_body = await r_dev.json()
            assert len(dev_body["outputs"]) == 2
            assert dev_body["status"]["output"]["resolved_name"] == "Spk-A"

            # GET /api/audio/output
            r_out = await s.get(base + "/api/audio/output")
            assert r_out.status == 200
            out_body = await r_out.json()
            assert out_body["volume"] == 100
            assert out_body["muted"] is False
            assert out_body["resolved_name"] == "Spk-A"

            # Invalid payloads -> 400
            for bad_payload in (
                {"volume": -1},
                {"volume": 101},
                {"volume": "abc"},
                {"volume": True},
                {"muted": "yes"},
                {"device": 123},
                {"device": "x" * 257},
            ):
                r_bad = await s.patch(base + "/api/audio/output", json=bad_payload)
                assert r_bad.status == 400, f"expected 400 for {bad_payload}"

            # Cross-origin PATCH -> 403
            r_cors = await s.patch(
                base + "/api/audio/output",
                json={"volume": 50},
                headers={"Origin": "http://evil.example"},
            )
            assert r_cors.status == 403

            # Connect WS and verify on_audio_output_change broadcast on valid PATCH.
            async with s.ws_connect(base + "/ws") as ws:
                # Drain initial snapshot
                await ws.receive_json(timeout=2.0)

                r_ok = await s.patch(
                    base + "/api/audio/output",
                    json={"volume": 42, "muted": True, "device": "Spk-B"},
                )
                assert r_ok.status == 200, await r_ok.text()
                body = await r_ok.json()
                assert body["ok"] is True
                assert body["volume"] == 42
                assert body["muted"] is True
                assert body["resolved_name"] == "Spk-B"
                assert body["persisted"] is True
                assert state_json.is_file()
                saved = state_json.read_bytes()

                # Output stream closed; input stream untouched!
                fake_out_stream.close.assert_called_once()
                replacement.start.assert_called_once()
                assert app.audio.output_sr == 48000
                assert len(app.audio._playback_buffer) == 480 * 2
                assert np.frombuffer(app.audio._playback_buffer, dtype=np.int16)[-1] == 239
                fake_in_stream.close.assert_not_called()

                got = None
                for _ in range(10):
                    msg = await ws.receive(timeout=2.0)
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        continue
                    data = json.loads(msg.data)
                    if data.get("event") == "on_audio_output_change":
                        got = data["data"]
                        break
                assert got is not None
                assert got["volume"] == 42
                assert got["muted"] is True
                assert got["resolved_name"] == "Spk-B"

                def broken_stream(**kwargs):
                    raise OSError("output unplugged")

                monkeypatch.setattr(audio_io_mod.sd, "RawOutputStream", broken_stream)
                before = bytes(app.audio._playback_buffer)
                failed = await s.patch(base + "/api/audio/output", json={"device": "Spk-A", "volume": 5})
                assert failed.status == 503
                assert app.audio._output_stream is replacement
                assert bytes(app.audio._playback_buffer) == before
                assert app.audio.output_volume == 0.42
                assert app.audio.output_device == "Spk-B"
                assert state_json.read_bytes() == saved
                assert replacement.start.call_count == 2

            # Optional OVS_CONTROL_API_KEY gates PATCH when configured.
            monkeypatch.setenv("OVS_CONTROL_API_KEY", "test-secret-key")
            r_unauth = await s.patch(base + "/api/audio/output", json={"volume": 60})
            assert r_unauth.status == 401
            r_auth = await s.patch(
                base + "/api/audio/output",
                json={"volume": 60},
                headers={"X-OVS-Control-Token": "test-secret-key"},
            )
            assert r_auth.status == 200
            assert (await r_auth.json())["volume"] == 60
    finally:
        await plugin.stop()

    # Restart restores persisted volume/muted/device from fallback JSON.
    app2 = _mk_app(unused_tcp_port, state_path=state_json)
    plugin2 = DebugDashboardPlugin(app2)
    assert plugin2.setup() is True
    await plugin2.start()
    try:
        st2 = app2.audio.device_status()["output"]
        assert st2["volume"] == 60
        assert st2["muted"] is True
        assert st2["configured"] == "Spk-B"
    finally:
        await plugin2.stop()


@pytest.mark.asyncio
async def test_audio_capabilities_include_volume_and_resolution(unused_tcp_port, tmp_path: Path):
    app = _mk_app(unused_tcp_port, state_path=tmp_path / "audio_output.json")
    app.audio.set_output_volume(73, muted=False)
    plugin = DebugDashboardPlugin(app)
    assert plugin.setup() is True
    await plugin.start()
    try:
        async with aiohttp.ClientSession() as s:
            caps = await (await s.get(f"http://127.0.0.1:{unused_tcp_port}/api/console/capabilities")).json()
        out = caps["audio"]["output"]
        assert out["volume"] == 73
        assert out["muted"] is False
        assert out["resolution_source"] in ("explicit", "default", "fallback")
    finally:
        await plugin.stop()


@pytest.mark.asyncio
async def test_restore_persisted_state_ignores_yaml_env_templates(unused_tcp_port, tmp_path: Path, monkeypatch):
    yaml_path = tmp_path / "mode-a.yaml"
    yaml_path.write_text(
        'audio_output_device: "${AUDIO_OUTPUT_DEVICE:-auto}"\n'
        'output_volume: "${OUTPUT_VOLUME:-80}"\n'
        'output_muted: "${OUTPUT_MUTED:-false}"\n',
        encoding="utf-8",
    )
    state_json = tmp_path / "audio_output.json"

    app = _mk_app(unused_tcp_port, state_path=state_json, source_path=yaml_path)
    # Simulate Config.from_yaml() having already expanded env var into AudioIO.
    app.audio = AudioIO(input_device="auto", output_device="Reachy Mini Audio:", input_sr=16000, output_sr=24000)
    plugin = DebugDashboardPlugin(app)
    assert plugin.setup() is True
    plugin.console.audio_api.restore_persisted_state()
    assert app.audio.output_device == "Reachy Mini Audio:"
    assert app.audio.output_volume == 1.0
    assert app.audio.output_muted is False

    # Also ignore unexpanded ${...} placeholder even if somehow present in state JSON.
    state_json.write_text(json.dumps({"device": "${AUDIO_OUTPUT_DEVICE:-auto}"}), encoding="utf-8")
    plugin.console.audio_api.restore_persisted_state()
    assert app.audio.output_device == "Reachy Mini Audio:"

    # When PATCH /api/audio/output persists a user-selected device to writable JSON
    # (YAML write fails simulating :ro mount), restart restores the new device.
    state_json.unlink()
    monkeypatch.setattr(
        plugin,
        "_persist_agent_settings_to_yaml",
        lambda *_a, **_kw: (_ for _ in ()).throw(OSError("Read-only file system")),
    )
    await plugin.start()
    try:
        async with aiohttp.ClientSession() as s:
            r = await s.patch(
                f"http://127.0.0.1:{unused_tcp_port}/api/audio/output",
                json={"device": "USB-Speaker-2", "volume": 55},
            )
            assert r.status == 200
            assert (await r.json())["persisted"] is True
    finally:
        await plugin.stop()

    app2 = _mk_app(unused_tcp_port, state_path=state_json, source_path=yaml_path)
    app2.audio = AudioIO(input_device="auto", output_device="Reachy Mini Audio:", input_sr=16000, output_sr=24000)
    plugin2 = DebugDashboardPlugin(app2)
    assert plugin2.setup() is True
    plugin2.console.audio_api.restore_persisted_state()
    assert app2.audio.output_device == "USB-Speaker-2"
    assert int(round(app2.audio.output_volume * 100)) == 55


@pytest.mark.asyncio
async def test_persist_skips_yaml_without_critical_log_when_dir_readonly(unused_tcp_port, tmp_path: Path, monkeypatch, caplog):
    import logging
    import os

    ro_dir = tmp_path / "ro_cfg"
    ro_dir.mkdir()
    ro_yaml = ro_dir / "mode-a.yaml"
    ro_yaml.write_text("pipeline_mode: always_on\n", encoding="utf-8")
    state_json = tmp_path / "writable" / "audio_output.json"

    app = _mk_app(unused_tcp_port, state_path=state_json, source_path=ro_yaml)
    plugin = DebugDashboardPlugin(app)
    assert plugin.setup() is True

    real_access = os.access
    monkeypatch.setattr(
        os,
        "access",
        lambda path, mode: False if Path(path) == ro_dir else real_access(path, mode),
    )

    called_yaml = False

    def _fail_if_called(*_a, **_kw):
        nonlocal called_yaml
        called_yaml = True
        raise AssertionError("_persist_agent_settings_to_yaml must not be called on read-only dir")

    monkeypatch.setattr(plugin, "_persist_agent_settings_to_yaml", _fail_if_called)

    await plugin.start()
    try:
        with caplog.at_level(logging.INFO):
            async with aiohttp.ClientSession() as s:
                r = await s.patch(
                    f"http://127.0.0.1:{unused_tcp_port}/api/audio/output",
                    json={"volume": 37, "muted": True},
                )
                assert r.status == 200
                body = await r.json()
                assert body["persisted"] is True

        assert not called_yaml
        assert not any(rec.levelno >= logging.CRITICAL for rec in caplog.records)
        assert json.loads(state_json.read_text(encoding="utf-8")) == {"volume": 37, "muted": True}
    finally:
        await plugin.stop()
