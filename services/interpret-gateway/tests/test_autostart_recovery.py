"""Tests for interpret-gateway v0.3: boot AUTO_START and USB/ASR self-recovery."""
from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import httpx
import uvicorn
import websockets
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect

from gateway import GatewayConfig
from interpret_gateway.audio_capture import AudioConfigError, AudioDeviceLost
from interpret_gateway.device_session import DeviceSessionManager, SessionConflictError
from tests.test_device_session import _recv_until, _tone_frame_16k_mono
from tests.test_gateway import FakeGatewayServer, FakeTranslatorServer, _free_port, fake_asr_server


@dataclass
class FakeReadyzAsrServer:
    """Fake ASR server exposing both HTTP ``/readyz`` and WS ``/asr/stream`` on one port."""

    ready: bool = False
    ws_handler: Any = None
    _server: uvicorn.Server | None = None
    _task: asyncio.Task[None] | None = None
    port: int = 0
    readyz_hits: int = 0
    ws_connections: int = 0
    frames_by_conn: list[int] = field(default_factory=list)

    @property
    def ws_url(self) -> str:
        return f"ws://127.0.0.1:{self.port}/asr/stream"

    async def __aenter__(self) -> "FakeReadyzAsrServer":
        self.port = _free_port()
        app = FastAPI()

        @app.get("/readyz")
        async def _readyz():
            self.readyz_hits += 1
            if not self.ready:
                raise HTTPException(status_code=503, detail="loading")
            return {"status": "ready"}

        @app.websocket("/asr/stream")
        async def _asr_ws(ws: WebSocket):
            await ws.accept()
            self.ws_connections += 1
            conn_idx = self.ws_connections
            self.frames_by_conn.append(0)
            if self.ws_handler is not None:
                await self.ws_handler(ws, conn_idx)
                return
            try:
                while True:
                    msg = await ws.receive()
                    if msg.get("type") == "websocket.disconnect":
                        return
                    data = msg.get("bytes")
                    if data is None:
                        continue
                    if len(data) == 0:
                        await ws.send_json({"type": "final", "text": "", "is_final": True})
                        return
                    self.frames_by_conn[conn_idx - 1] += 1
            except WebSocketDisconnect:
                return

        cfg = uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="error")
        self._server = uvicorn.Server(cfg)
        self._task = asyncio.create_task(self._server.serve())
        while not self._server.started:
            await asyncio.sleep(0.01)
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._task is not None:
            await self._task


async def test_autostart_replug_new_card_index_recovery_and_stop_during_recovery() -> None:
    """AUTO_START waits for ASR /readyz + translator + matching card name;
    unplug -> recovering (finalizes interrupted seg, 409 on start) -> replug at new hw:N,0 -> running (seg continues);
    stop during recovery -> idle with zero further reopen attempts."""
    respeaker_name = "reSpeaker XVF3800 4-Mic Array: USB Audio"
    current_devices: list[dict[str, Any]] = [
        {"id": "default", "name": "System Default", "channels": None, "default": True},
        {"id": "hw:0,0", "name": "rockchip-es8311: dailink-multicodecs ES8311 HiFi-0", "channels": 2, "default": False},
    ]

    opened_devices: list[str | None] = []
    unplug_gate_1 = asyncio.Event()
    unplug_gate_2 = asyncio.Event()
    eos_received_on_conn1 = asyncio.Event()
    seg2_gate = asyncio.Event()
    open_counter = 0

    async def asr_ws_handler(ws: WebSocket, conn_idx: int) -> None:
        sent_seg0 = False
        sent_seg1_partial = False
        sent_seg2 = False
        try:
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    return
                data = msg.get("bytes")
                if data is None:
                    continue
                if len(data) == 0:
                    if conn_idx == 1:
                        eos_received_on_conn1.set()
                        await ws.send_json(
                            {
                                "type": "final",
                                "text": "被打断的第二句。",
                                "is_final": True,
                                "is_stable": True,
                                "language": "Chinese",
                            }
                        )
                    else:
                        await ws.send_json({"type": "final", "text": "", "is_final": True})
                    return

                if conn_idx == 1:
                    if not sent_seg0:
                        sent_seg0 = True
                        await ws.send_json(
                            {
                                "type": "final",
                                "text": "第一句。",
                                "is_final": True,
                                "is_stable": True,
                                "endpoint": "vad",
                                "language": "Chinese",
                            }
                        )
                    elif not sent_seg1_partial:
                        sent_seg1_partial = True
                        await ws.send_json(
                            {
                                "text": "被打断的",
                                "is_final": False,
                                "is_stable": False,
                                "language": "Chinese",
                            }
                        )
                elif conn_idx == 2 and not sent_seg2 and seg2_gate.is_set():
                    sent_seg2 = True
                    await ws.send_json(
                        {
                            "type": "final",
                            "text": "Recovered sentence.",
                            "is_final": True,
                            "is_stable": True,
                            "endpoint": "vad",
                            "language": "English",
                        }
                    )
        except WebSocketDisconnect:
            return

    frame = _tone_frame_16k_mono()

    async def fake_lister() -> list[dict[str, Any]]:
        return list(current_devices)

    def fake_audio_factory(device: str | None) -> AsyncIterator[bytes]:
        nonlocal open_counter
        open_counter += 1
        my_open = open_counter
        opened_devices.append(device)

        async def _gen() -> AsyncIterator[bytes]:
            if my_open == 1:
                while not unplug_gate_1.is_set():
                    yield frame
                    await asyncio.sleep(0.025)
                raise AudioDeviceLost("arecord exited: No such device")
            elif my_open == 2:
                while not unplug_gate_2.is_set():
                    yield frame
                    await asyncio.sleep(0.025)
                raise AudioDeviceLost("second unplug")
            else:
                raise AudioDeviceLost("still unplugged")

        return _gen()

    async with FakeReadyzAsrServer(ready=False, ws_handler=asr_ws_handler) as asr, FakeTranslatorServer(
        healthy=False
    ) as tr:
        gw_cfg = GatewayConfig(
            asr_ws_url=asr.ws_url,
            translator_url=tr.base_url,
            tail_debounce_ms=20.0,
            auto_start=True,
            auto_device_match="4-Mic Array|XVF3800",
            auto_src="auto",
            autostart_backoff_min_s=0.04,
            autostart_backoff_max_s=0.08,
            device_poll_interval_s=0.04,
            asr_reconnect_min_s=0.04,
            asr_reconnect_max_s=0.08,
            port=_free_port(),
            audio_source_factory=fake_audio_factory,
            device_lister=fake_lister,
        )
        async with FakeGatewayServer(gw_cfg) as gw:
            async with httpx.AsyncClient(base_url=gw.http_url) as client:
                # Connect subscriber early to verify exact session transition sequence
                async with websockets.connect(f"ws://127.0.0.1:{gw_cfg.port}/v1/captions") as ws:
                    init_ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
                    assert init_ev["type"] == "session" and init_ev["state"] == "idle"

                    # Health reports auto_start=True and idle while ASR/translator not ready
                    h0 = (await client.get("/health")).json()
                    assert h0["auto_start"] is True
                    assert h0["device_session"] == "idle"
                    await asyncio.sleep(0.08)
                    assert (await client.get("/v1/device-session")).json()["state"] == "idle"

                    # Flip ASR ready + translator healthy, but ReSpeaker not plugged in yet -> still idle
                    asr.ready = True
                    tr.healthy = True
                    await asyncio.sleep(0.1)
                    assert (await client.get("/v1/device-session")).json()["state"] == "idle"

                    # Plug in ReSpeaker as hw:1,0 -> AUTO_START triggers on hw:1,0!
                    current_devices.append(
                        {"id": "hw:1,0", "name": respeaker_name, "channels": 2, "default": False}
                    )

                    # Wait for running session + seg 0 final + seg 1 partial
                    evs_start = await _recv_until(
                        ws,
                        lambda e, _: e["type"] == "source" and e["seg"] == 1 and not e["is_final"],
                    )
                    sess_running_1 = [e for e in evs_start if e["type"] == "session"]
                    assert any(e["state"] == "running" and e["device"] == "hw:1,0" for e in sess_running_1)
                    assert opened_devices == ["hw:1,0"]

                    st_running = (await client.get("/v1/device-session")).json()
                    assert st_running["device"] == "hw:1,0"
                    assert st_running["device_name"] == respeaker_name

                    # Unplug ReSpeaker (remove from device list and raise AudioDeviceLost)
                    current_devices[:] = [d for d in current_devices if d["id"] != "hw:1,0"]
                    unplug_gate_1.set()

                    # Subscribers receive error{code:audio_device_lost} once + session(recovering) + seg 1 finalized!
                    evs_unplug = await _recv_until(
                        ws,
                        lambda e, acc: any(x["type"] == "session" and x["state"] == "recovering" for x in acc)
                        and any(x["type"] == "caption" and x["seg"] == 1 and x["is_final"] for x in acc),
                    )
                    assert eos_received_on_conn1.is_set()
                    audio_errs = [e for e in evs_unplug if e["type"] == "error" and e["code"] == "audio_device_lost"]
                    assert len(audio_errs) == 1

                    # Wait briefly so recover_attempts increments while polling
                    await asyncio.sleep(0.1)
                    st_rec = (await client.get("/v1/device-session")).json()
                    assert st_rec["state"] == "recovering"
                    assert st_rec["recover_attempts"] >= 1
                    assert (await client.get("/health")).json()["device_session"] == "recovering"

                    # POST /start during recovery -> 409 + current recovering state
                    r_conflict = await client.post("/v1/device-session/start", json={})
                    assert r_conflict.status_code == 409
                    assert r_conflict.json()["state"] == "recovering"

                    # Re-plug ReSpeaker at a DIFFERENT card index hw:3,0 (same card name)!
                    current_devices.append(
                        {"id": "hw:3,0", "name": respeaker_name, "channels": 2, "default": False}
                    )
                    seg2_gate.set()

                    evs_rec = await _recv_until(
                        ws,
                        lambda e, _: e["type"] == "caption" and e["seg"] == 2 and e["is_final"],
                    )
                    sess_recovered = [e for e in evs_rec if e["type"] == "session" and e["state"] == "running"]
                    assert len(sess_recovered) == 1
                    assert sess_recovered[0]["device"] == "hw:3,0"
                    assert sess_recovered[0]["device_name"] == respeaker_name
                    assert opened_devices[-1] == "hw:3,0"
                    # Seg numbering continued cleanly at seg=2!
                    assert evs_rec[-1]["seg"] == 2
                    assert evs_rec[-1]["committed"] == "[zho_Hans] Recovered sentence."

                    # Second unplug -> enter recovering, then explicit STOP -> idle with zero further reopen attempts
                    current_devices[:] = [d for d in current_devices if d["id"] != "hw:3,0"]
                    unplug_gate_2.set()
                    await _recv_until(
                        ws,
                        lambda e, _: e["type"] == "session" and e["state"] == "recovering",
                    )

                    r_stop = await client.post("/v1/device-session/stop")
                    assert r_stop.status_code == 200
                    assert r_stop.json()["state"] == "idle"
                    assert r_stop.json()["recover_attempts"] == 0

                    # Re-plug card AFTER stop; verify zero reopen attempts happen
                    opens_after_stop = len(opened_devices)
                    current_devices.append(
                        {"id": "hw:4,0", "name": respeaker_name, "channels": 2, "default": False}
                    )
                    await asyncio.sleep(0.18)
                    assert len(opened_devices) == opens_after_stop
                    assert (await client.get("/v1/device-session")).json()["state"] == "idle"


async def test_asr_ws_drop_recovers_with_backoff_drops_audio_and_continues_seg() -> None:
    """ASR WS unexpected close -> recovering (error asr_unavailable once, drops audio without replay) -> reconnect -> running."""
    conn_count = 0
    drop_conn1 = asyncio.Event()
    allow_conn2 = False
    outage_phase = False
    conn2_received_frames: list[bytes] = []

    async def asr_handler(ws):
        nonlocal conn_count
        conn_count += 1
        my_conn = conn_count
        if my_conn == 1:
            await ws.recv()
            await ws.send(
                json.dumps(
                    {
                        "type": "final",
                        "text": "Before drop.",
                        "is_final": True,
                        "is_stable": True,
                        "endpoint": "vad",
                        "language": "English",
                    }
                )
            )
            await drop_conn1.wait()
            await ws.close(code=1011, reason="asr restart")
            return

        if not allow_conn2:
            await ws.close(code=1013, reason="still booting")
            return

        sent_seg1 = False
        while True:
            try:
                msg = await ws.recv()
            except websockets.exceptions.ConnectionClosed:
                return
            if msg == b"":
                await ws.send(json.dumps({"type": "final", "text": "", "is_final": True}))
                return
            conn2_received_frames.append(msg)
            if not sent_seg1:
                sent_seg1 = True
                await ws.send(
                    json.dumps(
                        {
                            "type": "final",
                            "text": "After reconnect.",
                            "is_final": True,
                            "is_stable": True,
                            "endpoint": "vad",
                            "language": "English",
                        }
                    )
                )

    normal_frame = b"\x22\x00" * 1600
    outage_frame = b"\x55\x00" * 1600
    captured_outage_frames = 0

    def fake_audio(device: str | None) -> AsyncIterator[bytes]:
        async def _gen() -> AsyncIterator[bytes]:
            nonlocal captured_outage_frames
            while True:
                if outage_phase:
                    captured_outage_frames += 1
                    yield outage_frame
                else:
                    yield normal_frame
                await asyncio.sleep(0.02)

        return _gen()

    async with fake_asr_server(asr_handler) as asr_url, FakeTranslatorServer() as tr:
        gw_cfg = GatewayConfig(
            asr_ws_url=asr_url,
            translator_url=tr.base_url,
            tail_debounce_ms=20.0,
            asr_reconnect_min_s=0.04,
            asr_reconnect_max_s=0.1,
            port=_free_port(),
            audio_source_factory=fake_audio,
        )
        async with FakeGatewayServer(gw_cfg) as gw:
            async with httpx.AsyncClient(base_url=gw.http_url) as client:
                async with websockets.connect(f"ws://127.0.0.1:{gw_cfg.port}/v1/captions") as ws:
                    await ws.recv()  # idle
                    assert (await client.post("/v1/device-session/start", json={})).status_code == 200
                    await _recv_until(ws, lambda e, _: e["type"] == "caption" and e["seg"] == 0 and e["is_final"])

                    # Drop ASR WS -> enters recovering with error{code:asr_unavailable}
                    outage_phase = True
                    drop_conn1.set()
                    evs_drop = await _recv_until(
                        ws,
                        lambda e, _: e["type"] == "session" and e["state"] == "recovering",
                    )
                    asr_errs = [e for e in evs_drop if e["type"] == "error" and e["code"] == "asr_unavailable"]
                    assert len(asr_errs) == 1

                    # Let distinguishable outage frames be captured & dropped during ASR outage
                    await asyncio.sleep(0.15)
                    assert captured_outage_frames >= 4
                    assert (await client.get("/v1/device-session")).json()["state"] == "recovering"

                    # Switch back to normal frames and bring ASR back -> reconnects -> running -> seg=1!
                    outage_phase = False
                    allow_conn2 = True
                    evs_back = await _recv_until(
                        ws,
                        lambda e, _: e["type"] == "caption" and e["seg"] == 1 and e["is_final"],
                    )
                    assert any(e["type"] == "session" and e["state"] == "running" for e in evs_back)
                    # Should not have spammed duplicate asr_unavailable errors during backoff retries
                    assert not [e for e in evs_back if e["type"] == "error" and e["code"] == "asr_unavailable"]
                    assert evs_back[-1]["seg"] == 1
                    assert evs_back[-1]["committed"] == "[zho_Hans] After reconnect."
                    # Replacement ASR socket must receive live frames and ZERO replayed outage frames!
                    assert len(conn2_received_frames) >= 1
                    assert all(f != outage_frame for f in conn2_received_frames)

                    await client.post("/v1/device-session/stop")


async def test_paused_plus_device_lost_recovers_to_paused_with_no_asr_audio() -> None:
    """When paused and device is lost, recovery restores 'paused' (not 'running') and sends zero frames to ASR."""
    respeaker_name = "reSpeaker XVF3800 4-Mic Array: USB Audio"
    current_devices: list[dict[str, Any]] = [
        {"id": "hw:1,0", "name": respeaker_name, "channels": 2, "default": False},
    ]
    unplug_now = asyncio.Event()
    frames_after_pause = 0
    is_paused_flag = False
    conn_count = 0

    async def asr_handler(ws):
        nonlocal frames_after_pause, conn_count
        conn_count += 1
        my_conn = conn_count
        sent_seg0 = False
        sent_seg1 = False
        while True:
            try:
                msg = await ws.recv()
            except websockets.exceptions.ConnectionClosed:
                return
            if msg == b"":
                await ws.send(json.dumps({"type": "final", "text": "", "is_final": True}))
                return
            if is_paused_flag:
                frames_after_pause += 1
            if my_conn == 1 and not sent_seg0:
                sent_seg0 = True
                await ws.send(
                    json.dumps(
                        {
                            "type": "final",
                            "text": "Before pause.",
                            "is_final": True,
                            "is_stable": True,
                            "endpoint": "vad",
                            "language": "English",
                        }
                    )
                )
            elif my_conn == 2 and not sent_seg1:
                sent_seg1 = True
                await ws.send(
                    json.dumps(
                        {
                            "type": "final",
                            "text": "After resume.",
                            "is_final": True,
                            "is_stable": True,
                            "endpoint": "vad",
                            "language": "English",
                        }
                    )
                )

    frame = _tone_frame_16k_mono()
    open_idx = 0

    async def fake_lister() -> list[dict[str, Any]]:
        return list(current_devices)

    def fake_audio(device: str | None) -> AsyncIterator[bytes]:
        nonlocal open_idx
        open_idx += 1
        my_open = open_idx

        async def _gen() -> AsyncIterator[bytes]:
            if my_open == 1:
                while not unplug_now.is_set():
                    yield frame
                    await asyncio.sleep(0.025)
                raise AudioDeviceLost("unplugged while paused")
            while True:
                yield frame
                await asyncio.sleep(0.025)

        return _gen()

    async with fake_asr_server(asr_handler) as asr_url, FakeTranslatorServer() as tr:
        gw_cfg = GatewayConfig(
            asr_ws_url=asr_url,
            translator_url=tr.base_url,
            tail_debounce_ms=20.0,
            device_poll_interval_s=0.04,
            port=_free_port(),
            audio_source_factory=fake_audio,
            device_lister=fake_lister,
        )
        async with FakeGatewayServer(gw_cfg) as gw:
            async with httpx.AsyncClient(base_url=gw.http_url) as client:
                async with websockets.connect(f"ws://127.0.0.1:{gw_cfg.port}/v1/captions") as ws:
                    await ws.recv()  # idle
                    assert (
                        await client.post("/v1/device-session/start", json={"device": "hw:1,0"})
                    ).status_code == 200
                    await _recv_until(ws, lambda e, _: e["type"] == "caption" and e["seg"] == 0 and e["is_final"])

                    # Pause session
                    assert (await client.post("/v1/device-session/pause")).status_code == 200
                    await asyncio.sleep(0.05)
                    is_paused_flag = True

                    # Unplug mic while paused -> enters recovering
                    current_devices.clear()
                    unplug_now.set()
                    evs_rec = await _recv_until(
                        ws,
                        lambda e, _: e["type"] == "session" and e["state"] == "recovering",
                    )
                    assert any(e["type"] == "error" and e["code"] == "audio_device_lost" for e in evs_rec)

                    # Re-plug at hw:2,0 -> MUST recover back to 'paused' (NOT 'running')
                    current_devices.append(
                        {"id": "hw:2,0", "name": respeaker_name, "channels": 2, "default": False}
                    )
                    evs_paused = await _recv_until(
                        ws,
                        lambda e, _: e["type"] == "session" and e["state"] == "paused",
                    )
                    assert evs_paused[-1]["state"] == "paused"
                    assert evs_paused[-1]["device"] == "hw:2,0"

                    # Wait while still paused -> ZERO frames may reach ASR
                    await asyncio.sleep(0.12)
                    assert frames_after_pause == 0

                    # Resume -> seg=1 continues cleanly
                    is_paused_flag = False
                    assert (await client.post("/v1/device-session/resume")).status_code == 200
                    evs_seg1 = await _recv_until(
                        ws,
                        lambda e, _: e["type"] == "caption" and e["seg"] == 1 and e["is_final"],
                    )
                    assert evs_seg1[-1]["seg"] == 1
                    assert evs_seg1[-1]["committed"] == "[zho_Hans] After resume."

                    await client.post("/v1/device-session/stop")


async def test_v03_r1_fixes_audio_config_error_start_stop_race_and_paused_asr_crash() -> None:
    """Verify R1 fixes: AudioConfigError -> state=error; Start while Stop pending returns 409;
    abnormal ASR crash (1011) while paused recovers back to paused."""
    import pytest

    # 1. AudioConfigError must transition state to 'error' (never stranded in 'running')
    async def simple_asr(ws):
        while True:
            try:
                msg = await ws.recv()
            except websockets.exceptions.ConnectionClosed:
                return
            if msg == b"":
                await ws.send(json.dumps({"type": "final", "text": "", "is_final": True}))
                return

    def bad_channel_factory(device: str | None) -> AsyncIterator[bytes]:
        async def _gen() -> AsyncIterator[bytes]:
            raise AudioConfigError("Requested channel 6 out of range for 6-channel device")
            yield b""  # pragma: no cover

        return _gen()

    async with fake_asr_server(simple_asr) as asr_url:
        mgr = DeviceSessionManager(
            asr_ws_url=asr_url,
            translator_getter=lambda: None,
            audio_source_factory=bad_channel_factory,
        )
        await mgr.start(device="hw:0,0")
        for _ in range(40):
            if mgr.state == "error":
                break
            await asyncio.sleep(0.02)
        assert mgr.state == "error"
        assert "channel 6" in (mgr.status()["error"] or "")
        await mgr.aclose()

    # 2. Concurrent Start while Stop is pending must immediately raise SessionConflictError (409)
    eos_gate = asyncio.Event()

    async def gated_eos_asr(ws):
        while True:
            try:
                msg = await ws.recv()
            except websockets.exceptions.ConnectionClosed:
                return
            if msg == b"":
                await eos_gate.wait()
                await ws.send(json.dumps({"type": "final", "text": "", "is_final": True}))
                return

    def steady_audio(device: str | None) -> AsyncIterator[bytes]:
        async def _gen() -> AsyncIterator[bytes]:
            while True:
                yield _tone_frame_16k_mono()
                await asyncio.sleep(0.03)

        return _gen()

    async with fake_asr_server(gated_eos_asr) as asr_url:
        mgr = DeviceSessionManager(
            asr_ws_url=asr_url,
            translator_getter=lambda: None,
            audio_source_factory=steady_audio,
        )
        await mgr.start(device="hw:0,0")
        stop_task = asyncio.create_task(mgr.stop())
        await asyncio.sleep(0.03)
        with pytest.raises(SessionConflictError):
            await mgr.start(device="hw:0,0")
        eos_gate.set()
        await stop_task
        assert mgr.state == "idle"

    # 3. Abnormal ASR close (1011) during pause teardown keeps session paused with no ASR connection;
    #    resume opens a fresh ASR connection cleanly.
    conns = 0

    async def crash_on_pause_eos_asr(ws):
        nonlocal conns
        conns += 1
        my_conn = conns
        if my_conn == 1:
            while True:
                try:
                    msg = await ws.recv()
                except websockets.exceptions.ConnectionClosed:
                    return
                if msg == b"":
                    await ws.close(code=1011, reason="server crash during pause finalize")
                    return
        while True:
            try:
                msg = await ws.recv()
            except websockets.exceptions.ConnectionClosed:
                return
            if msg == b"":
                await ws.send(json.dumps({"type": "final", "text": "", "is_final": True}))
                return

    async with fake_asr_server(crash_on_pause_eos_asr) as asr_url:
        mgr = DeviceSessionManager(
            asr_ws_url=asr_url,
            translator_getter=lambda: None,
            asr_reconnect_min_s=0.04,
            asr_reconnect_max_s=0.08,
            audio_source_factory=steady_audio,
        )
        await mgr.start(device="hw:0,0")
        await asyncio.sleep(0.05)
        await mgr.pause()

        # Gateway must hold no ASR connection while paused and must not reconnect while paused.
        await asyncio.sleep(0.1)
        assert mgr.state == "paused"
        assert not mgr.has_asr_connection
        assert conns == 1

        st = await mgr.resume()
        assert st["state"] == "running"
        assert mgr.has_asr_connection
        assert conns == 2
        await mgr.stop()
