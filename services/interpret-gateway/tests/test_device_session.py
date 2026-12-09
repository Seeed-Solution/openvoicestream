"""Tests for device-mic session mode (v0.2), ALSA parsers, and /v1/captions fan-out."""
from __future__ import annotations

import asyncio
import json
import math
import struct
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
import websockets

from gateway import GatewayConfig
from interpret_gateway.audio_capture import (
    AudioConfigError,
    AudioDeviceLost,
    build_format_candidates,
    compute_rms_dbfs,
    downmix_and_resample_s16le,
    parse_arecord_list,
    parse_hw_params,
    parse_hw_params_with_card,
    resolve_mic_profile,
)
from interpret_gateway.device_session import (
    CaptionSubscriber,
    DeviceSessionManager,
    serve_caption_subscriber,
)
from interpret_gateway.session import InterpretPipeline, SessionConfig, _CommitJob
from tests.test_gateway import (
    FakeGatewayServer,
    FakeTranslatorServer,
    _free_port,
    fake_asr_server,
)


def _tone_frame_16k_mono(amplitude: int = 8000, samples: int = 1600) -> bytes:
    """100 ms 16 kHz mono S16_LE PCM frame."""
    return struct.pack(
        f"<{samples}h",
        *(int(amplitude * math.sin(2.0 * math.pi * 440.0 * i / 16000.0)) for i in range(samples)),
    )


async def _recv_until(
    ws,
    predicate,
    *,
    timeout_s: float = 5.0,
) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []

    async def _loop() -> None:
        while True:
            ev = json.loads(await ws.recv())
            collected.append(ev)
            if predicate(ev, collected):
                return

    await asyncio.wait_for(_loop(), timeout=timeout_s)
    return collected


def test_parse_arecord_list_with_es8311_and_usb() -> None:
    sample = """\
**** List of CAPTURE Hardware Devices ****
card 0: rockchipes8311 [rockchip-es8311], device 0: dailink-multicodecs ES8311 HiFi-0 [dailink-multicodecs ES8311 HiFi-0]
  Subdevices: 1/1
  Subdevice #0: subdevice #0
card 2: Array [reSpeaker XVF3800 4-Mic Array], device 0: USB Audio [USB Audio]
  Subdevices: 1/1
  Subdevice #0: subdevice #0
"""
    devices = parse_arecord_list(sample)
    assert len(devices) == 3
    assert devices[0] == {
        "id": "default",
        "name": "System Default",
        "channels": None,
        "default": True,
    }
    assert devices[1]["id"] == "hw:0,0"
    assert "rockchip-es8311" in devices[1]["name"]
    assert "ES8311 HiFi-0" in devices[1]["name"]
    assert devices[1]["channels"] is None
    assert devices[1]["default"] is False

    assert devices[2]["id"] == "hw:2,0"
    assert "reSpeaker XVF3800" in devices[2]["name"]
    assert devices[2]["default"] is False


def test_parse_hw_params_resample_and_rms() -> None:
    hw_out = """\
HW Params of device "hw:0,0":
--------------------
ACCESS:  MMAP_INTERLEAVED RW_INTERLEAVED
FORMAT:  S16_LE S32_LE
CHANNELS: 2
RATE: [8000 192000]
"""
    rates, channels = parse_hw_params(hw_out)
    assert rates[0] == 16000
    assert 48000 in rates
    assert channels == [2]
    cands = build_format_candidates(rates, channels)
    assert cands[0] == (16000, 2)
    assert (48000, 2) in cands

    # 48 kHz stereo 100 ms -> 16 kHz mono 100 ms (3200 bytes)
    n_48k = 4800
    stereo_48k = bytearray()
    for i in range(n_48k):
        v = int(16000 * math.sin(2.0 * math.pi * 440.0 * i / 48000.0))
        stereo_48k += struct.pack("<hh", v, v)
    mono_16k = downmix_and_resample_s16le(bytes(stereo_48k), src_rate=48000, channels=2)
    assert len(mono_16k) == 3200

    # 44.1 kHz stereo 100 ms -> 16 kHz mono 100 ms (3200 bytes)
    n_44k = 4410
    stereo_44k = struct.pack("<hh", 4000, 4000) * n_44k
    mono_from_44k = downmix_and_resample_s16le(stereo_44k, src_rate=44100, channels=2)
    assert len(mono_from_44k) == 3200

    # RMS dBFS: silence -> floor (-96.0), loud sine -> finite negative dBFS around -15..-10
    assert compute_rms_dbfs(b"\x00\x00" * 1600) == -96.0
    sine_db = compute_rms_dbfs(_tone_frame_16k_mono(amplitude=16384))
    assert -10.5 <= sine_db <= -8.0


async def test_device_session_fanout_late_snapshot_pause_resume_stop() -> None:
    """Two subscribers get identical source/caption; late subscriber gets snapshot; pause stops ASR frames; resume continues seg; stop -> idle."""
    asr_frame_count = 0
    seg0_gate = asyncio.Event()
    seg1_gate = asyncio.Event()
    asr_connections = 0
    sent_seg0 = False
    sent_seg1 = False

    async def asr_handler(ws):
        nonlocal asr_frame_count, asr_connections, sent_seg0, sent_seg1
        asr_connections += 1
        while True:
            try:
                msg = await ws.recv()
            except websockets.exceptions.ConnectionClosed:
                return
            assert isinstance(msg, bytes)
            if msg == b"":
                await ws.send(json.dumps({"type": "final", "text": "", "is_final": True, "is_stable": True}))
                return
            asr_frame_count += 1
            if not sent_seg0 and seg0_gate.is_set():
                sent_seg0 = True
                await ws.send(json.dumps({"text": "你好", "is_final": False, "language": "Chinese"}))
                await asyncio.sleep(0.02)
                await ws.send(
                    json.dumps(
                        {
                            "type": "final",
                            "text": "你好世界。",
                            "is_final": True,
                            "is_stable": True,
                            "endpoint": "vad",
                            "language": "Chinese",
                        }
                    )
                )
            elif sent_seg0 and not sent_seg1 and seg1_gate.is_set():
                sent_seg1 = True
                await ws.send(
                    json.dumps(
                        {
                            "type": "final",
                            "text": "Hello again.",
                            "is_final": True,
                            "is_stable": True,
                            "endpoint": "vad",
                            "language": "English",
                        }
                    )
                )

    frame_data = _tone_frame_16k_mono(amplitude=10000)

    def fake_audio_factory(device: str | None) -> AsyncIterator[bytes]:
        async def _gen() -> AsyncIterator[bytes]:
            while True:
                yield frame_data
                await asyncio.sleep(0.03)

        return _gen()

    async def fake_lister() -> list[dict[str, Any]]:
        return [{"id": "hw:0,0", "name": "Fake Mic", "channels": 2, "default": True}]

    async with fake_asr_server(asr_handler) as asr_url, FakeTranslatorServer() as tr:
        gw_cfg = GatewayConfig(
            asr_ws_url=asr_url,
            translator_url=tr.base_url,
            tail_debounce_ms=20.0,
            level_interval_s=0.05,
            port=_free_port(),
            audio_source_factory=fake_audio_factory,
            device_lister=fake_lister,
        )
        async with FakeGatewayServer(gw_cfg) as gw:
            captions_url = f"ws://127.0.0.1:{gw_cfg.port}/v1/captions"

            async with httpx.AsyncClient(base_url=gw.http_url) as client:
                # Devices endpoint
                dev_resp = await client.get("/v1/audio/devices")
                assert dev_resp.status_code == 200
                assert dev_resp.json()["devices"][0]["id"] == "hw:0,0"

                # Connect two subscribers before start
                async with (
                    websockets.connect(captions_url) as ws1,
                    websockets.connect(captions_url) as ws2,
                ):
                    init1 = json.loads(await asyncio.wait_for(ws1.recv(), timeout=3.0))
                    init2 = json.loads(await asyncio.wait_for(ws2.recv(), timeout=3.0))
                    assert init1["type"] == "session" and init1["state"] == "idle"
                    assert init2["type"] == "session" and init2["state"] == "idle"

                    # Start session
                    start_resp = await client.post(
                        "/v1/device-session/start",
                        json={"device": "hw:0,0", "src": "auto"},
                    )
                    assert start_resp.status_code == 200
                    st = start_resp.json()
                    assert st["state"] == "running"
                    assert st["device"] == "hw:0,0"
                    assert st["started_at"] is not None
                    assert st["error"] is None

                    health = (await client.get("/health")).json()
                    assert health["device_session"] == "running"

                    # Trigger seg 0
                    seg0_gate.set()
                    ev1_seg0, ev2_seg0 = await asyncio.gather(
                        _recv_until(ws1, lambda e, _: e["type"] == "caption" and e["seg"] == 0 and e["is_final"]),
                        _recv_until(ws2, lambda e, _: e["type"] == "caption" and e["seg"] == 0 and e["is_final"]),
                    )

                    sc1 = [e for e in ev1_seg0 if e["type"] in ("source", "caption")]
                    sc2 = [e for e in ev2_seg0 if e["type"] in ("source", "caption")]
                    # Normalize latency_ms if tiny jitter? No, identical event dict is broadcast to both!
                    assert sc1 == sc2
                    assert any(e["type"] == "level" and isinstance(e["rms_db"], float) for e in ev1_seg0)
                    # seg 0 was Chinese -> translated to English (tgt=other) once regardless of 2 subscribers
                    seg0_cap = [e for e in sc1 if e["type"] == "caption" and e["is_final"]][-1]
                    assert seg0_cap["lang"] == "en"
                    assert seg0_cap["committed"] == "[eng_Latn] 你好世界。"
                    assert len([c for c in tr.calls if c["text"] == "你好世界。"]) == 1

                    # Late subscriber connects and gets session + seg 0 snapshot
                    async with websockets.connect(captions_url) as ws_late:
                        snap = await _recv_until(
                            ws_late,
                            lambda e, _: e["type"] == "caption" and e["seg"] == 0 and e["is_final"],
                        )
                        assert snap[0]["type"] == "session"
                        assert snap[0]["state"] == "running"
                        snap_src = [e for e in snap if e["type"] == "source" and e["seg"] == 0]
                        snap_cap = [e for e in snap if e["type"] == "caption" and e["seg"] == 0]
                        assert len(snap_src) == 1 and snap_src[0]["committed"] == "你好世界。"
                        assert len(snap_cap) == 1 and snap_cap[0]["committed"] == "[eng_Latn] 你好世界。"

                    # Pause: verify zero new frames reach fake ASR while paused
                    pause_resp = await client.post("/v1/device-session/pause")
                    assert pause_resp.status_code == 200
                    assert pause_resp.json()["state"] == "paused"
                    assert (await client.get("/health")).json()["device_session"] == "paused"

                    # Wait briefly for any in-flight frame before pause to settle, then snapshot count
                    await asyncio.sleep(0.06)
                    frames_at_pause = asr_frame_count
                    await asyncio.sleep(0.18)
                    assert asr_frame_count == frames_at_pause

                    # Resume: seg numbering continues at seg 1 (English -> Chinese)
                    seg1_gate.set()
                    resume_resp = await client.post("/v1/device-session/resume")
                    assert resume_resp.status_code == 200
                    assert resume_resp.json()["state"] == "running"

                    ev1_seg1, ev2_seg1 = await asyncio.gather(
                        _recv_until(ws1, lambda e, _: e["type"] == "caption" and e["seg"] == 1 and e["is_final"]),
                        _recv_until(ws2, lambda e, _: e["type"] == "caption" and e["seg"] == 1 and e["is_final"]),
                    )
                    assert asr_frame_count > frames_at_pause
                    assert asr_connections == 2  # pause closed ASR WS; resume opened a new one
                    seg1_cap1 = [e for e in ev1_seg1 if e["type"] == "caption" and e["seg"] == 1 and e["is_final"]][-1]
                    seg1_cap2 = [e for e in ev2_seg1 if e["type"] == "caption" and e["seg"] == 1 and e["is_final"]][-1]
                    assert seg1_cap1 == seg1_cap2
                    assert seg1_cap1["lang"] == "zh"
                    assert seg1_cap1["committed"] == "[zho_Hans] Hello again."

                    # Stop -> idle
                    stop_resp = await client.post("/v1/device-session/stop")
                    assert stop_resp.status_code == 200
                    assert stop_resp.json()["state"] == "idle"
                    assert (await client.get("/v1/device-session")).json()["state"] == "idle"
                    assert (await client.get("/health")).json()["device_session"] == "idle"

                    idle_ev = await _recv_until(
                        ws1,
                        lambda e, _: e["type"] == "session" and e["state"] == "idle",
                    )
                    assert idle_ev[-1]["state"] == "idle"


async def test_pause_asr_idle_close_reconnects_on_resume_and_continues_seg() -> None:
    """If ASR server closes idle WS during pause, resume reconnects and continues seg numbering."""
    conn_count = 0
    close_first_conn = asyncio.Event()

    async def asr_handler(ws):
        nonlocal conn_count
        conn_count += 1
        my_conn = conn_count
        frame = await ws.recv()
        assert isinstance(frame, bytes) and len(frame) > 0
        if my_conn == 1:
            await ws.send(
                json.dumps(
                    {
                        "type": "final",
                        "text": "第一段。",
                        "is_final": True,
                        "is_stable": True,
                        "endpoint": "vad",
                        "language": "Chinese",
                    }
                )
            )
            while True:
                try:
                    msg = await ws.recv()
                except websockets.exceptions.ConnectionClosed:
                    return
                if msg == b"":
                    await ws.send(json.dumps({"type": "final", "text": "", "is_final": True}))
                    await ws.close(code=1000, reason="pause close")
                    return

        # Second connection after resume
        await ws.send(
            json.dumps(
                {
                    "type": "final",
                    "text": "Second segment.",
                    "is_final": True,
                    "is_stable": True,
                    "endpoint": "vad",
                    "language": "English",
                }
            )
        )
        while True:
            try:
                msg = await ws.recv()
            except websockets.exceptions.ConnectionClosed:
                return
            if msg == b"":
                await ws.send(json.dumps({"type": "final", "text": "", "is_final": True}))
                return

    frame_data = _tone_frame_16k_mono()

    def fake_audio_factory(device: str | None) -> AsyncIterator[bytes]:
        async def _gen() -> AsyncIterator[bytes]:
            while True:
                yield frame_data
                await asyncio.sleep(0.025)

        return _gen()

    async with fake_asr_server(asr_handler) as asr_url, FakeTranslatorServer() as tr:
        gw_cfg = GatewayConfig(
            asr_ws_url=asr_url,
            translator_url=tr.base_url,
            tail_debounce_ms=20.0,
            port=_free_port(),
            audio_source_factory=fake_audio_factory,
        )
        async with FakeGatewayServer(gw_cfg) as gw:
            async with httpx.AsyncClient(base_url=gw.http_url) as client:
                async with websockets.connect(f"ws://127.0.0.1:{gw_cfg.port}/v1/captions") as ws:
                    await ws.recv()  # initial idle session
                    assert (await client.post("/v1/device-session/start", json={})).status_code == 200
                    await _recv_until(ws, lambda e, _: e["type"] == "caption" and e["seg"] == 0 and e["is_final"])

                    assert (await client.post("/v1/device-session/pause")).status_code == 200
                    # Simulate ASR server closing the idle session while paused
                    close_first_conn.set()
                    await asyncio.sleep(0.1)
                    # Session must remain paused (NOT error!)
                    assert (await client.get("/v1/device-session")).json()["state"] == "paused"

                    # Resume -> pipeline reconnects to ASR and continues with seg=1
                    assert (await client.post("/v1/device-session/resume")).status_code == 200
                    events = await _recv_until(
                        ws,
                        lambda e, _: e["type"] == "caption" and e["seg"] == 1 and e["is_final"],
                    )
                    assert conn_count == 2
                    assert not [e for e in events if e["type"] == "error"]
                    assert events[-1]["seg"] == 1
                    assert events[-1]["committed"] == "[zho_Hans] Second segment."

                    await client.post("/v1/device-session/stop")


async def test_double_start_returns_409_and_control_token_enforced() -> None:
    """Double start returns 409 + current status; CONTROL_TOKEN guards control endpoints only."""

    async def asr_handler(ws):
        while True:
            try:
                msg = await ws.recv()
            except websockets.exceptions.ConnectionClosed:
                return
            if msg == b"":
                await ws.send(json.dumps({"type": "final", "text": "", "is_final": True}))
                return

    frame_data = _tone_frame_16k_mono()

    def fake_audio_factory(device: str | None) -> AsyncIterator[bytes]:
        async def _gen() -> AsyncIterator[bytes]:
            while True:
                yield frame_data
                await asyncio.sleep(0.05)

        return _gen()

    async with fake_asr_server(asr_handler) as asr_url:
        gw_cfg = GatewayConfig(
            asr_ws_url=asr_url,
            translator_url="",
            control_token="s3cr3t-token",
            port=_free_port(),
            audio_source_factory=fake_audio_factory,
        )
        async with FakeGatewayServer(gw_cfg) as gw:
            async with httpx.AsyncClient(base_url=gw.http_url) as client:
                # Read-only endpoints do NOT require token
                assert (await client.get("/health")).status_code == 200
                assert (await client.get("/v1/audio/devices")).status_code == 200
                assert (await client.get("/v1/device-session")).status_code == 200

                # WS /v1/captions does NOT require token
                async with websockets.connect(f"ws://127.0.0.1:{gw_cfg.port}/v1/captions") as ws:
                    ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
                    assert ev["type"] == "session"

                # Control endpoints reject missing or wrong token with 401
                for path in (
                    "/v1/device-session/start",
                    "/v1/device-session/pause",
                    "/v1/device-session/resume",
                    "/v1/device-session/stop",
                ):
                    assert (await client.post(path)).status_code == 401
                    assert (
                        await client.post(path, headers={"X-Control-Token": "wrong"})
                    ).status_code == 401

                headers = {"X-Control-Token": "s3cr3t-token"}
                # Pause/resume while idle returns 409
                assert (await client.post("/v1/device-session/pause", headers=headers)).status_code == 409
                assert (await client.post("/v1/device-session/resume", headers=headers)).status_code == 409

                # First start succeeds
                r1 = await client.post(
                    "/v1/device-session/start",
                    headers=headers,
                    json={"device": "hw:0,0", "src": "auto"},
                )
                assert r1.status_code == 200
                assert r1.json()["state"] == "running"

                # Double start returns 409 with current status object
                r2 = await client.post(
                    "/v1/device-session/start",
                    headers=headers,
                    json={"device": "hw:0,0", "src": "auto"},
                )
                assert r2.status_code == 409
                body = r2.json()
                assert body["state"] == "running"
                assert body["device"] == "hw:0,0"

                # Stop succeeds with valid token
                r_stop = await client.post("/v1/device-session/stop", headers=headers)
                assert r_stop.status_code == 200
                assert r_stop.json()["state"] == "idle"


async def test_slow_subscriber_drops_level_first_closes_1013_and_never_blocks_fast() -> None:
    """Slow subscriber drops oldest level first, closes with 1013 on overflow, and never delays a fast subscriber."""
    # 1. Unit check on CaptionSubscriber queue eviction order
    sub = CaptionSubscriber(maxsize=3)
    assert sub.enqueue({"type": "level", "rms_db": -40.0})
    assert sub.enqueue({"type": "source", "seg": 0, "committed": "a", "tail": "", "is_final": False, "lang": "en"})
    assert sub.enqueue({"type": "level", "rms_db": -20.0})
    # Queue is full [level(-40), source(0), level(-20)]. New caption should drop oldest level (-40), NOT overflow!
    assert sub.enqueue({"type": "caption", "seg": 0, "rev": 1, "committed": "A", "tail": "", "is_final": False, "lang": "zh", "latency_ms": 1})
    assert not sub.overflowed
    assert sub.enqueue({"type": "source", "seg": 1, "committed": "b", "tail": "", "is_final": True, "lang": "en"})
    assert not sub.overflowed  # dropped level(-20)
    # Now queue has 3 non-level items; next non-level overflows!
    assert not sub.enqueue({"type": "caption", "seg": 1, "rev": 1, "committed": "B", "tail": "", "is_final": True, "lang": "zh", "latency_ms": 1})
    assert sub.overflowed

    # 2. Fan-out isolation test: slow WS blocks in send_json while fast WS receives all events immediately
    class _FakeWS:
        def __init__(self, *, block_on_send: bool = False) -> None:
            self.sent: list[dict[str, Any]] = []
            self.closed_code: int | None = None
            self._block_gate = asyncio.Event() if block_on_send else None
            self._disconnect = asyncio.Event()

        async def send_json(self, data: dict[str, Any]) -> None:
            if self._block_gate is not None:
                await self._block_gate.wait()
            self.sent.append(data)

        async def receive(self) -> dict[str, Any]:
            await self._disconnect.wait()
            return {"type": "websocket.disconnect"}

        async def close(self, code: int = 1000, reason: str = "") -> None:
            self.closed_code = code
            self._disconnect.set()

        def disconnect(self) -> None:
            self._disconnect.set()

    manager = DeviceSessionManager(
        asr_ws_url="ws://127.0.0.1:1/asr/stream",
        translator_getter=lambda: None,
        subscriber_queue_size=4,
    )

    fast_ws = _FakeWS(block_on_send=False)
    slow_ws = _FakeWS(block_on_send=True)

    fast_task = asyncio.create_task(serve_caption_subscriber(fast_ws, manager))  # type: ignore[arg-type]
    slow_task = asyncio.create_task(serve_caption_subscriber(slow_ws, manager))  # type: ignore[arg-type]
    await asyncio.sleep(0.02)

    # Broadcast 10 caption events (exceeding slow subscriber maxsize=4);
    # yield to the event loop between events so the fast subscriber can drain while slow stays blocked.
    for seg in range(10):
        manager.broadcast(
            {
                "type": "caption",
                "seg": seg,
                "rev": 1,
                "committed": f"seg-{seg}",
                "tail": "",
                "is_final": True,
                "lang": "en",
                "latency_ms": 1,
            }
        )
        await asyncio.sleep(0)

    # Slow task must terminate quickly with code 1013 even though send_json is blocked forever
    await asyncio.wait_for(slow_task, timeout=2.0)
    assert slow_ws.closed_code == 1013

    # Fast subscriber must have received the initial session event + all 10 captions unblocked
    await asyncio.sleep(0.05)
    fast_captions = [e for e in fast_ws.sent if e["type"] == "caption"]
    assert [e["seg"] for e in fast_captions] == list(range(10))

    fast_ws.disconnect()
    await asyncio.wait_for(fast_task, timeout=2.0)


async def test_snapshot_capped_at_last_20_segments() -> None:
    """Late subscriber snapshot includes at most the last 20 segments (latest source + caption per seg)."""
    manager = DeviceSessionManager(
        asr_ws_url="ws://127.0.0.1:1/asr/stream",
        translator_getter=lambda: None,
    )
    for seg in range(25):
        manager._record_history({"type": "source", "seg": seg, "committed": f"src-{seg}-v1", "tail": "x", "is_final": False, "lang": "en"})
        manager._record_history({"type": "source", "seg": seg, "committed": f"src-{seg}-final", "tail": "", "is_final": True, "lang": "en"})
        manager._record_history({"type": "caption", "seg": seg, "rev": 1, "committed": f"cap-{seg}-v1", "tail": "", "is_final": False, "lang": "zh", "latency_ms": 1})
        manager._record_history({"type": "caption", "seg": seg, "rev": 2, "committed": f"cap-{seg}-final", "tail": "", "is_final": True, "lang": "zh", "latency_ms": 2})

    sub, initial = manager.subscribe()
    try:
        assert initial[0]["type"] == "session"
        sources = [e for e in initial if e["type"] == "source"]
        captions = [e for e in initial if e["type"] == "caption"]
        assert [e["seg"] for e in sources] == list(range(5, 25))
        assert [e["seg"] for e in captions] == list(range(5, 25))
        assert all(e["is_final"] for e in sources)
        assert all(e["rev"] == 2 for e in captions)
    finally:
        manager.unsubscribe(sub)


async def test_device_loss_transitions_to_recovering_and_auto_recovers() -> None:
    """When audio capture source raises, state enters 'recovering', emits audio_device_lost once, and auto-recovers."""
    fail_now = asyncio.Event()
    allow_recover = False

    async def asr_handler(ws):
        while True:
            try:
                msg = await ws.recv()
            except websockets.exceptions.ConnectionClosed:
                return
            if msg == b"":
                await ws.send(json.dumps({"type": "final", "text": "", "is_final": True}))
                return

    frame_data = _tone_frame_16k_mono()

    def failing_audio_factory(device: str | None) -> AsyncIterator[bytes]:
        async def _gen() -> AsyncIterator[bytes]:
            if not allow_recover:
                if fail_now.is_set():
                    raise AudioDeviceLost("USB microphone still absent")
                yield frame_data
                await fail_now.wait()
                raise AudioDeviceLost("USB microphone unplugged")
            while True:
                yield frame_data
                await asyncio.sleep(0.05)

        return _gen()

    async with fake_asr_server(asr_handler) as asr_url:
        gw_cfg = GatewayConfig(
            asr_ws_url=asr_url,
            translator_url="",
            device_poll_interval_s=0.04,
            port=_free_port(),
            audio_source_factory=failing_audio_factory,
        )
        async with FakeGatewayServer(gw_cfg) as gw:
            async with httpx.AsyncClient(base_url=gw.http_url) as client:
                async with websockets.connect(f"ws://127.0.0.1:{gw_cfg.port}/v1/captions") as ws:
                    await ws.recv()  # initial idle session

                    start_resp = await client.post("/v1/device-session/start", json={"device": "hw:1,0"})
                    assert start_resp.status_code == 200

                    # Trigger simulated device unplug -> enters recovering + emits audio_device_lost once
                    fail_now.set()
                    events = await _recv_until(
                        ws,
                        lambda e, _: e["type"] == "session" and e["state"] == "recovering",
                    )

                    err_events = [e for e in events if e["type"] == "error"]
                    assert len(err_events) == 1
                    assert err_events[0]["code"] == "audio_device_lost"
                    assert "unplugged" in err_events[0]["message"]

                    status = (await client.get("/v1/device-session")).json()
                    assert status["state"] == "recovering"
                    assert "unplugged" in (status["error"] or "")
                    assert (await client.get("/health")).json()["device_session"] == "recovering"

                    # Start during recovery must return 409 with current recovering state
                    conflict = await client.post("/v1/device-session/start", json={"device": "hw:1,0"})
                    assert conflict.status_code == 409
                    assert conflict.json()["state"] == "recovering"

                    # Re-plugged device recovers automatically back to running
                    allow_recover = True
                    rec_events = await _recv_until(
                        ws,
                        lambda e, _: e["type"] == "session" and e["state"] == "running",
                    )
                    assert rec_events[-1]["state"] == "running"
                    assert rec_events[-1]["error"] is None

                    await client.post("/v1/device-session/stop")


def test_xvf3800_mic_profiles_channel_select_and_gain_clipping() -> None:
    """Verify XVF3800 2ch/6ch profiles, channel extraction (no AEC bleed), gain, and int16 clipping."""
    p2 = resolve_mic_profile("reSpeaker XVF3800 4-Mic Array: USB Audio", 2)
    assert p2.channel == 0 and p2.gain == 2.0

    p6 = resolve_mic_profile("reSpeaker Flex XVF3800 C16K6Ch: USB Audio", 6)
    assert p6.channel == 0 and p6.gain == 12.0

    p_unk = resolve_mic_profile("rockchip-es8311: dailink-multicodecs ES8311 HiFi-0", 2)
    assert p_unk.channel == 0 and p_unk.gain == 1.0

    p_ovr = resolve_mic_profile("rockchip-es8311", 2, channel_override=1, gain_override=3.5)
    assert p_ovr.channel == 1 and p_ovr.gain == 3.5

    # Interleaved 2ch: ch0=1000 (voice), ch1=30000 (AEC ref). Must NOT average ch1 into ch0!
    raw_2ch = struct.pack("<hh", 1000, 30000) * 16
    out = downmix_and_resample_s16le(raw_2ch, src_rate=16000, channels=2, channel=0, gain=2.0)
    samples = struct.unpack(f"<{len(out) // 2}h", out)
    assert all(s == 2000 for s in samples)

    # Gain clipping protection: 5000 * 12.0 = 60000 -> clips at 32767; -5000 * 12.0 -> -32768
    raw_clip = struct.pack("<hhhh", 5000, 0, -5000, 0)
    out_clip = downmix_and_resample_s16le(raw_clip, src_rate=16000, channels=2, channel=0, gain=12.0)
    assert struct.unpack("<hh", out_clip) == (32767, -32768)


async def test_start_channel_gain_overrides_and_non_ascii_token() -> None:
    """Start forwards channel/gain overrides, validates bad values (400), and non-ASCII token returns 401."""
    received_opts: list[tuple[str | None, int | None, float | None]] = []

    async def asr_handler(ws):
        while True:
            try:
                msg = await ws.recv()
            except websockets.exceptions.ConnectionClosed:
                return
            if msg == b"":
                await ws.send(json.dumps({"type": "final", "text": "", "is_final": True}))
                return

    frame_data = _tone_frame_16k_mono()

    def factory(device: str | None, *, channel: int | None = None, gain: float | None = None) -> AsyncIterator[bytes]:
        received_opts.append((device, channel, gain))

        async def _gen() -> AsyncIterator[bytes]:
            while True:
                yield frame_data
                await asyncio.sleep(0.05)

        return _gen()

    async with fake_asr_server(asr_handler) as asr_url:
        gw_cfg = GatewayConfig(
            asr_ws_url=asr_url,
            translator_url="",
            control_token="ascii-secret",
            port=_free_port(),
            audio_source_factory=factory,
        )
        async with FakeGatewayServer(gw_cfg) as gw:
            async with httpx.AsyncClient(base_url=gw.http_url) as client:
                # Non-ASCII header bytes must cleanly return 401 (never 500 TypeError)
                resp_bad_tok = await client.post(
                    "/v1/device-session/start",
                    headers=httpx.Headers([(b"x-control-token", "非ASCII密钥".encode("utf-8"))]),
                )
                assert resp_bad_tok.status_code == 401

                headers = {"X-Control-Token": "ascii-secret"}
                assert (
                    await client.post("/v1/device-session/start", headers=headers, json={"channel": -1})
                ).status_code == 400
                assert (
                    await client.post("/v1/device-session/start", headers=headers, json={"gain": 0.0})
                ).status_code == 400

                r_ok = await client.post(
                    "/v1/device-session/start",
                    headers=headers,
                    json={"device": "hw:1,0", "src": "auto", "channel": 0, "gain": 12.0},
                )
                assert r_ok.status_code == 200
                await asyncio.sleep(0.05)
                assert received_opts == [("hw:1,0", 0, 12.0)]
                await client.post("/v1/device-session/stop", headers=headers)


async def test_audio_source_closed_cleanly_on_asr_disconnect() -> None:
    """When ASR drops, session enters recovering while draining capture, and stop() closes raw_source cleanly."""
    source_closed = asyncio.Event()
    drop_asr = asyncio.Event()

    async def asr_handler(ws):
        await ws.recv()
        await drop_asr.wait()
        await ws.close(code=1011, reason="boom")

    def blocking_factory(device: str | None) -> AsyncIterator[bytes]:
        async def _gen() -> AsyncIterator[bytes]:
            try:
                yield _tone_frame_16k_mono()
                # Block indefinitely inside __anext__ while ASR is recovering
                await asyncio.sleep(60)
            finally:
                source_closed.set()

        return _gen()

    async with fake_asr_server(asr_handler) as asr_url:
        mgr = DeviceSessionManager(
            asr_ws_url=asr_url,
            translator_getter=lambda: None,
            asr_reconnect_min_s=0.5,
            asr_reconnect_max_s=1.0,
            audio_source_factory=blocking_factory,
        )
        await mgr.start(device="hw:0,0")
        await asyncio.sleep(0.05)
        drop_asr.set()
        for _ in range(40):
            if mgr.state == "recovering":
                break
            await asyncio.sleep(0.025)
        assert mgr.state == "recovering"
        await mgr.aclose()
        await asyncio.wait_for(source_closed.wait(), timeout=2.0)
        assert mgr.state == "idle"


async def test_stop_cancellation_still_completes_teardown_to_idle() -> None:
    """Cancelling an initiating Stop caller must not strand manager state or break next Start."""
    allow_asr_eos = asyncio.Event()

    async def asr_handler(ws):
        while True:
            try:
                msg = await ws.recv()
            except websockets.exceptions.ConnectionClosed:
                return
            if msg == b"":
                await allow_asr_eos.wait()
                await ws.send(json.dumps({"type": "final", "text": "", "is_final": True}))
                return

    def fake_factory(device: str | None) -> AsyncIterator[bytes]:
        async def _gen() -> AsyncIterator[bytes]:
            while True:
                yield _tone_frame_16k_mono()
                await asyncio.sleep(0.05)

        return _gen()

    async with fake_asr_server(asr_handler) as asr_url:
        mgr = DeviceSessionManager(
            asr_ws_url=asr_url,
            translator_getter=lambda: None,
            stop_flush_timeout_s=2.0,
            audio_source_factory=fake_factory,
        )
        await mgr.start(device="hw:0,0")

        stop_task = asyncio.create_task(mgr.stop())
        await asyncio.sleep(0.05)
        # Simulate HTTP client disconnect cancelling the Stop request handler
        stop_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await stop_task

        # Release ASR EOS; shielded teardown must complete and publish idle
        allow_asr_eos.set()
        for _ in range(40):
            if mgr.state == "idle":
                break
            await asyncio.sleep(0.025)
        assert mgr.state == "idle"

        # Subsequent Start must succeed (not 409)
        st = await mgr.start(device="hw:0,0")
        assert st["state"] == "running"
        await mgr.stop()


async def test_pause_resume_immediate_race_and_long_running_pipeline_bounds() -> None:
    """Resume racing immediately with ASR idle close still reconnects; finalized caption states are retired."""
    conn_count = 0
    close_now = asyncio.Event()

    async def asr_handler(ws):
        nonlocal conn_count
        conn_count += 1
        my_conn = conn_count
        await ws.recv()
        if my_conn == 1:
            await ws.send(json.dumps({"type": "final", "text": "One.", "is_final": True, "endpoint": "vad", "language": "English"}))
            while True:
                try:
                    msg = await ws.recv()
                except websockets.exceptions.ConnectionClosed:
                    return
                if msg == b"":
                    await close_now.wait()
                    await ws.send(json.dumps({"type": "final", "text": "", "is_final": True}))
                    await ws.close(code=1000)
                    return
        await ws.send(json.dumps({"type": "final", "text": "Two.", "is_final": True, "endpoint": "vad", "language": "English"}))
        while True:
            try:
                msg = await ws.recv()
            except websockets.exceptions.ConnectionClosed:
                return
            if msg == b"":
                await ws.send(json.dumps({"type": "final", "text": "", "is_final": True}))
                return

    def fake_factory(device: str | None) -> AsyncIterator[bytes]:
        async def _gen() -> AsyncIterator[bytes]:
            while True:
                yield _tone_frame_16k_mono()
                await asyncio.sleep(0.02)

        return _gen()

    async with fake_asr_server(asr_handler) as asr_url:
        mgr = DeviceSessionManager(
            asr_ws_url=asr_url,
            translator_getter=lambda: None,
            audio_source_factory=fake_factory,
        )
        sub, _ = mgr.subscribe()
        await mgr.start()
        # Wait for seg 0 final
        while True:
            ev = await asyncio.wait_for(sub.get(), timeout=3.0)
            assert ev is not None
            if ev["type"] == "caption" and ev["seg"] == 0 and ev["is_final"]:
                break

        # Issue overlapping pause() and resume() while EOS on conn 1 is still gated
        pause_task = asyncio.create_task(mgr.pause())
        await asyncio.sleep(0.02)
        resume_task = asyncio.create_task(mgr.resume())
        await asyncio.sleep(0.02)
        close_now.set()
        await asyncio.gather(pause_task, resume_task)

        while True:
            ev = await asyncio.wait_for(sub.get(), timeout=3.0)
            assert ev is not None
            if ev["type"] == "caption" and ev["seg"] == 1 and ev["is_final"]:
                break
        assert conn_count == 2
        assert mgr.state == "running"
        # Finalized caption states must be retired (O(1) memory)
        assert mgr._pipeline is not None
        assert len(mgr._pipeline._caption_states) == 0
        mgr.unsubscribe(sub)
        await mgr.stop()

    # Verify bounded commit queue coalescing & cap
    async def _noop_sink(_: dict[str, Any]) -> None:
        return

    pipe = InterpretPipeline(
        config=SessionConfig(
            asr_ws_url="ws://127.0.0.1:1/asr/stream",
            src="auto",
            tgt="other",
            translator=None,
            translator_label="none",
            max_commit_queue=4,
        ),
        sink=_noop_sink,
    )
    for i in range(10):
        pipe._get_caption_state(i).committed_caption = f"c{i}"
        pipe._enqueue_commit(
            _CommitJob(seg=i, committed_source=f"s{i}", delta=f"s{i}", lang="en", is_final=True, submitted_at=0.0)
        )
    assert len(pipe._commit_queue) == 4
    assert [j.seg for j in pipe._commit_queue] == [6, 7, 8, 9]
    # Evicted segs 0..5 must have retired their caption states immediately
    assert sorted(pipe._caption_states.keys()) == [6, 7, 8, 9]


async def test_r2_regressions_stop_closes_raw_source_non_ascii_match_and_hw_card() -> None:
    """Verify R2 fixes: Stop synchronously closes yielded audio source, matching UTF-8 token succeeds, hw card/max_ch & channel bounds."""
    # 1. parse_hw_params_with_card extracts ALSA card name & uncapped max_channels
    hw_verbose = """\
Plug PCM: Hardware PCM card 1 'reSpeaker XVF3800 4-Mic Array' device 0 subdevice 0
HW Params of device "default":
CHANNELS: [1 32]
RATE: [16000 48000]
"""
    rates, channels, max_ch, card_name = parse_hw_params_with_card(hw_verbose)
    assert card_name == "reSpeaker XVF3800 4-Mic Array"
    assert max_ch == 32
    assert 16000 in rates and 1 in channels

    # 2. Out-of-range explicit channel override raises AudioConfigError (non-recoverable config error)
    with pytest.raises(AudioConfigError):
        resolve_mic_profile("reSpeaker Flex XVF3800 C16K6Ch", 6, channel_override=6)

    # 3. Stop while audio source is suspended at yield closes raw_source BEFORE stop() returns
    raw_closed = False

    async def asr_handler(ws):
        while True:
            try:
                msg = await ws.recv()
            except websockets.exceptions.ConnectionClosed:
                return
            if msg == b"":
                await ws.send(json.dumps({"type": "final", "text": "", "is_final": True}))
                return

    def fast_factory(device: str | None) -> AsyncIterator[bytes]:
        async def _gen() -> AsyncIterator[bytes]:
            nonlocal raw_closed
            try:
                while True:
                    yield _tone_frame_16k_mono()
                    await asyncio.sleep(0.01)
            finally:
                raw_closed = True

        return _gen()

    async with fake_asr_server(asr_handler) as asr_url:
        gw_cfg = GatewayConfig(
            asr_ws_url=asr_url,
            translator_url="",
            control_token="密钥-token",
            port=_free_port(),
            audio_source_factory=fast_factory,
        )
        async with FakeGatewayServer(gw_cfg) as gw:
            async with httpx.AsyncClient(base_url=gw.http_url) as client:
                utf8_headers = httpx.Headers([(b"x-control-token", "密钥-token".encode("utf-8"))])
                r_start = await client.post("/v1/device-session/start", headers=utf8_headers, json={})
                assert r_start.status_code == 200
                await asyncio.sleep(0.05)
                r_stop = await client.post("/v1/device-session/stop", headers=utf8_headers)
                assert r_stop.status_code == 200
                assert r_stop.json()["state"] == "idle"
                assert raw_closed is True
