"""Tests for interpret-gateway v0.4: ASR slot hygiene on pause/stop and sessions_full recovery."""
from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest
import uvicorn
import websockets
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from gateway import GatewayConfig
from tests.test_device_session import _recv_until, _tone_frame_16k_mono
from tests.test_gateway import FakeGatewayServer, FakeTranslatorServer, _free_port


@dataclass
class FakeSlotAsrServer:
    """Fake ASR server modeling a 1-slot limiter on ``/readyz`` and ``/asr/stream``."""

    ws_handler: Any = None
    reject_http_503_count: int = 0
    force_sessions_full_until: float = 0.0
    wait_for_client_disconnect: bool = True
    _server: uvicorn.Server | None = None
    _task: asyncio.Task[None] | None = None
    port: int = 0
    ws_connections: int = 0
    active_ws: int = 0
    http_503_rejects: int = 0
    readyz_hits: int = 0
    readyz_timestamps: list[float] = field(default_factory=list)
    attempt_timestamps: list[float] = field(default_factory=list)
    closed_conns: list[int] = field(default_factory=list)

    @property
    def ws_url(self) -> str:
        return f"ws://127.0.0.1:{self.port}/asr/stream"

    async def __aenter__(self) -> "FakeSlotAsrServer":
        self.port = _free_port()
        app = FastAPI()

        @app.get("/readyz")
        async def _readyz():
            self.readyz_hits += 1
            self.readyz_timestamps.append(time.monotonic())
            if self.active_ws > 0 or time.monotonic() < self.force_sessions_full_until:
                return JSONResponse(
                    status_code=503,
                    content={"status": "not_ready", "reasons": ["sessions_full"]},
                )
            return {"status": "ready"}

        @app.websocket("/asr/stream")
        async def _asr_ws(ws: WebSocket):
            self.attempt_timestamps.append(time.monotonic())
            if self.reject_http_503_count > 0:
                self.reject_http_503_count -= 1
                self.http_503_rejects += 1
                await ws.send({"type": "websocket.http.response.start", "status": 503, "headers": []})
                await ws.send({"type": "websocket.http.response.body", "body": b"sessions_full", "more_body": False})
                return

            await ws.accept()
            self.ws_connections += 1
            conn_idx = self.ws_connections
            self.active_ws += 1
            try:
                if self.ws_handler is not None:
                    await self.ws_handler(ws, conn_idx)
                    return
                while True:
                    msg = await ws.receive()
                    if msg.get("type") == "websocket.disconnect":
                        return
                    data = msg.get("bytes")
                    if data is None:
                        continue
                    if len(data) == 0:
                        await ws.send_json({"type": "final", "text": "", "is_final": True})
                        if self.wait_for_client_disconnect:
                            await self._wait_client_close(ws)
                        return
            except WebSocketDisconnect:
                return
            finally:
                self.active_ws = max(0, self.active_ws - 1)
                self.closed_conns.append(conn_idx)

        cfg = uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="error")
        self._server = uvicorn.Server(cfg)
        self._task = asyncio.create_task(self._server.serve())
        while not self._server.started:
            await asyncio.sleep(0.01)
        return self

    async def _wait_client_close(self, ws: WebSocket, timeout_s: float = 3.0) -> None:
        async def _drain() -> None:
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    return

        try:
            await asyncio.wait_for(_drain(), timeout=timeout_s)
        except (WebSocketDisconnect, asyncio.TimeoutError):
            return

    async def __aexit__(self, *args: Any) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._task is not None:
            await self._task


def _steady_audio_factory(interval_s: float = 0.025):
    frame = _tone_frame_16k_mono()

    def _factory(device: str | None) -> AsyncIterator[bytes]:
        async def _gen() -> AsyncIterator[bytes]:
            while True:
                yield frame
                await asyncio.sleep(interval_s)

        return _gen()

    return _factory


async def test_pause_closes_asr_ws_health_ok_and_resume_opens_new_ws_in_order() -> None:
    """Pause finalizes current seg and gateway actively closes ASR WS (/health asr=ok); resume opens new WS and continues seg."""
    eos_on_conn1 = asyncio.Event()
    client_disconnected_conn1 = asyncio.Event()

    async def asr_ws_handler(ws: WebSocket, conn_idx: int) -> None:
        sent_partial = False
        sent_seg1 = False
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                if conn_idx == 1:
                    client_disconnected_conn1.set()
                return
            data = msg.get("bytes")
            if data is None:
                continue
            if len(data) == 0:
                if conn_idx == 1:
                    eos_on_conn1.set()
                    await ws.send_json(
                        {
                            "type": "final",
                            "text": "暂停前一句。",
                            "is_final": True,
                            "is_stable": True,
                            "language": "Chinese",
                        }
                    )
                    # Do NOT close server-side: prove the gateway itself closes the WS!
                    while True:
                        ev = await ws.receive()
                        if ev.get("type") == "websocket.disconnect":
                            client_disconnected_conn1.set()
                            return
                else:
                    await ws.send_json({"type": "final", "text": "", "is_final": True})
                    while True:
                        ev = await ws.receive()
                        if ev.get("type") == "websocket.disconnect":
                            return

            if conn_idx == 1 and not sent_partial:
                sent_partial = True
                await ws.send_json({"text": "暂停前", "is_final": False, "language": "Chinese"})
            elif conn_idx == 2 and not sent_seg1:
                sent_seg1 = True
                await ws.send_json(
                    {
                        "type": "final",
                        "text": "Resumed sentence.",
                        "is_final": True,
                        "is_stable": True,
                        "endpoint": "vad",
                        "language": "English",
                    }
                )

    async with FakeSlotAsrServer(ws_handler=asr_ws_handler) as asr, FakeTranslatorServer() as tr:
        gw_cfg = GatewayConfig(
            asr_ws_url=asr.ws_url,
            translator_url=tr.base_url,
            tail_debounce_ms=20.0,
            asr_reconnect_min_s=0.05,
            asr_reconnect_max_s=0.2,
            port=_free_port(),
            audio_source_factory=_steady_audio_factory(),
        )
        async with FakeGatewayServer(gw_cfg) as gw:
            async with httpx.AsyncClient(base_url=gw.http_url) as client:
                async with websockets.connect(f"ws://127.0.0.1:{gw_cfg.port}/v1/captions") as ws:
                    session_states: list[str] = []
                    init_ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
                    assert init_ev["type"] == "session"
                    session_states.append(init_ev["state"])

                    # Start -> running, ASR slot busy
                    r_start = await client.post("/v1/device-session/start", json={})
                    assert r_start.status_code == 200
                    assert r_start.json()["state"] == "running"

                    evs_partial = await _recv_until(
                        ws,
                        lambda e, _: e["type"] == "source" and e["seg"] == 0 and not e["is_final"],
                    )
                    session_states.extend(e["state"] for e in evs_partial if e["type"] == "session")

                    h_running = (await client.get("/health")).json()
                    assert h_running["asr"] == "busy"
                    assert h_running["device_session"] == "running"
                    assert h_running["asr_slot_stuck"] is False
                    assert asr.ws_connections == 1 and asr.active_ws == 1

                    # Pause -> finalizes seg 0, gateway closes ASR WS, /health asr == ok
                    r_pause = await client.post("/v1/device-session/pause")
                    assert r_pause.status_code == 200
                    assert r_pause.json()["state"] == "paused"
                    assert eos_on_conn1.is_set()
                    await asyncio.wait_for(client_disconnected_conn1.wait(), timeout=2.0)
                    assert 1 in asr.closed_conns
                    assert asr.active_ws == 0

                    evs_pause = await _recv_until(
                        ws,
                        lambda e, acc: any(x["type"] == "session" and x["state"] == "paused" for x in acc)
                        and any(x["type"] == "caption" and x["seg"] == 0 and x["is_final"] for x in acc),
                    )
                    session_states.extend(e["state"] for e in evs_pause if e["type"] == "session")
                    seg0_cap = [e for e in evs_pause if e["type"] == "caption" and e["seg"] == 0 and e["is_final"]][-1]
                    assert seg0_cap["committed"] == "[eng_Latn] 暂停前一句。"

                    h_paused = (await client.get("/health")).json()
                    assert h_paused["asr"] == "ok"
                    assert h_paused["device_session"] == "paused"
                    assert h_paused["asr_slot_stuck"] is False

                    # Resume -> opens new ASR WS (#2) and continues at seg == 1
                    r_resume = await client.post("/v1/device-session/resume")
                    assert r_resume.status_code == 200
                    assert r_resume.json()["state"] == "running"
                    assert asr.ws_connections == 2
                    assert asr.active_ws == 1

                    evs_resume = await _recv_until(
                        ws,
                        lambda e, acc: any(x["type"] == "session" and x["state"] == "running" for x in acc)
                        and any(x["type"] == "caption" and x["seg"] == 1 and x["is_final"] for x in acc),
                    )
                    session_states.extend(e["state"] for e in evs_resume if e["type"] == "session")
                    seg1_cap = [e for e in evs_resume if e["type"] == "caption" and e["seg"] == 1 and e["is_final"]][-1]
                    assert seg1_cap["seg"] == 1
                    assert seg1_cap["committed"] == "[zho_Hans] Resumed sentence."

                    # Stop -> idle, WS #2 closed
                    r_stop = await client.post("/v1/device-session/stop")
                    assert r_stop.status_code == 200
                    assert r_stop.json()["state"] == "idle"
                    evs_stop = await _recv_until(
                        ws,
                        lambda e, _: e["type"] == "session" and e["state"] == "idle",
                    )
                    session_states.extend(e["state"] for e in evs_stop if e["type"] == "session")

                    assert session_states == ["idle", "running", "paused", "running", "idle"]
                    assert asr.active_ws == 0
                    assert (await client.get("/health")).json()["asr"] == "ok"


async def test_pause_closes_asr_ws_before_slow_translation_drain() -> None:
    """ASR WS closes immediately after EOS final without waiting for slow translation drain."""
    ws_disconnected = asyncio.Event()

    async def asr_ws_handler(ws: WebSocket, conn_idx: int) -> None:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                ws_disconnected.set()
                return
            data = msg.get("bytes")
            if data == b"":
                await ws.send_json(
                    {
                        "type": "final",
                        "text": "翻译很慢的一句话。",
                        "is_final": True,
                        "is_stable": True,
                        "language": "Chinese",
                    }
                )
                while True:
                    ev = await ws.receive()
                    if ev.get("type") == "websocket.disconnect":
                        ws_disconnected.set()
                        return

    async with FakeSlotAsrServer(ws_handler=asr_ws_handler) as asr, FakeTranslatorServer(
        delay_s=0.8
    ) as tr:
        gw_cfg = GatewayConfig(
            asr_ws_url=asr.ws_url,
            translator_url=tr.base_url,
            port=_free_port(),
            audio_source_factory=_steady_audio_factory(),
        )
        async with FakeGatewayServer(gw_cfg) as gw:
            async with httpx.AsyncClient(base_url=gw.http_url) as client:
                assert (await client.post("/v1/device-session/start", json={})).status_code == 200
                asr.readyz_timestamps.clear()
                t0 = time.monotonic()
                pause_task = asyncio.create_task(client.post("/v1/device-session/pause"))
                # ASR WS must close AND /readyz release watch must start well before the 0.8s translator call finishes.
                await asyncio.wait_for(ws_disconnected.wait(), timeout=0.4)
                ws_close_elapsed = time.monotonic() - t0
                assert ws_close_elapsed < 0.4
                for _ in range(20):
                    if asr.readyz_timestamps:
                        break
                    await asyncio.sleep(0.02)
                assert asr.readyz_timestamps and (asr.readyz_timestamps[0] - t0) < 0.5
                resp = await pause_task
                assert resp.status_code == 200
                assert resp.json()["state"] == "paused"
                assert asr.active_ws == 0
                await client.post("/v1/device-session/stop")


async def test_stop_with_readyz_sessions_full_for_12s_sets_and_clears_asr_slot_stuck(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Stop while ASR /readyz stays sessions_full for 12 s polls at 0.5 s cadence, sets asr_slot_stuck=true after 10 s (WARNING once), then false when ready."""
    caplog.set_level(logging.WARNING, logger="interpret_gateway.device_session")

    async with FakeSlotAsrServer() as asr:
        gw_cfg = GatewayConfig(
            asr_ws_url=asr.ws_url,
            translator_url="",
            port=_free_port(),
            audio_source_factory=_steady_audio_factory(),
        )
        async with FakeGatewayServer(gw_cfg) as gw:
            async with httpx.AsyncClient(base_url=gw.http_url) as client:
                r_start = await client.post("/v1/device-session/start", json={})
                assert r_start.status_code == 200
                assert asr.active_ws == 1

                # Hold fake /readyz in sessions_full for 12 s after stop even though WS closes.
                asr.readyz_timestamps.clear()
                stuck_until = time.monotonic() + 12.0
                asr.force_sessions_full_until = stuck_until
                r_stop = await client.post("/v1/device-session/stop")
                assert r_stop.status_code == 200
                assert r_stop.json()["state"] == "idle"
                assert asr.active_ws == 0

                # Before 10 s: not marked stuck yet
                h_early = (await client.get("/health")).json()
                assert h_early["asr"] == "busy"
                assert h_early["asr_slot_stuck"] is False

                # Wait past the 10 s default threshold (while still within the 12 s sessions_full window)
                await asyncio.sleep(10.5)
                watch_probes = list(asr.readyz_timestamps)
                h_stuck = (await client.get("/health")).json()
                assert h_stuck["asr"] == "busy"
                assert h_stuck["asr_slot_stuck"] is True

                stuck_warnings = [
                    rec
                    for rec in caplog.records
                    if rec.levelno == logging.WARNING
                    and "asr slot not released after close" in rec.getMessage()
                ]
                assert len(stuck_warnings) == 1
                # Verify ~0.5 s cadence over 10 s (~20 watcher probes + 1 early /health probe)
                assert 18 <= len(watch_probes) <= 24
                span_s = watch_probes[-1] - watch_probes[0]
                assert 9.0 <= span_s <= 10.5

                # Wait until 12 s window expires -> /readyz becomes ready -> asr_slot_stuck clears to false
                remaining = stuck_until - time.monotonic()
                if remaining > 0:
                    await asyncio.sleep(remaining + 0.15)
                h_recovered = (await client.get("/health")).json()
                assert h_recovered["asr"] == "ok"
                assert h_recovered["asr_slot_stuck"] is False


async def test_pause_triggers_asr_slot_stuck_even_with_rejected_competing_requests(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Pause slot watch still sets asr_slot_stuck if a competing /v1/interpret handshake is rejected with 503."""
    caplog.set_level(logging.WARNING, logger="interpret_gateway.device_session")

    async with FakeSlotAsrServer() as asr:
        gw_cfg = GatewayConfig(
            asr_ws_url=asr.ws_url,
            translator_url="",
            asr_slot_poll_interval_s=0.05,
            asr_slot_stuck_timeout_s=0.25,
            port=_free_port(),
            audio_source_factory=_steady_audio_factory(),
        )
        async with FakeGatewayServer(gw_cfg) as gw:
            async with httpx.AsyncClient(base_url=gw.http_url) as client:
                assert (await client.post("/v1/device-session/start", json={})).status_code == 200
                asr.force_sessions_full_until = time.monotonic() + 5.0
                assert (await client.post("/v1/device-session/pause")).status_code == 200
                assert asr.active_ws == 0

                # Overlapping rejected /v1/interpret must NOT cancel or suppress the slot watch.
                asr.reject_http_503_count = 1
                async with websockets.connect(f"{gw.ws_url}?src=zh&tgt=en") as ws_interp:
                    err_ev = json.loads(await asyncio.wait_for(ws_interp.recv(), timeout=2.0))
                    assert err_ev["type"] == "error" and err_ev["code"] == "asr_unavailable"

                await asyncio.sleep(0.35)
                h_stuck = (await client.get("/health")).json()
                assert h_stuck["device_session"] == "paused"
                assert h_stuck["asr"] == "busy"
                assert h_stuck["asr_slot_stuck"] is True

                stuck_warnings = [
                    rec
                    for rec in caplog.records
                    if rec.levelno == logging.WARNING
                    and "asr slot not released after close" in rec.getMessage()
                ]
                assert len(stuck_warnings) == 1

                # Release fake readyz -> /health clears asr_slot_stuck
                asr.force_sessions_full_until = 0.0
                h_ok = (await client.get("/health")).json()
                assert h_ok["asr"] == "ok"
                assert h_ok["asr_slot_stuck"] is False

                await client.post("/v1/device-session/stop")


async def test_resume_asr_rejects_4429_twice_recovers_to_running(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Resume while ASR rejects 2x with WS close 4429 transitions paused -> recovering -> running with exponential backoff and distinct logs."""
    caplog.set_level(logging.WARNING, logger="interpret_gateway")

    async def asr_ws_handler(ws: WebSocket, conn_idx: int) -> None:
        if conn_idx in (2, 3):
            await ws.close(code=4429, reason='{"error":"sessions_full"}')
            return

        sent = False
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
            if conn_idx == 1 and not sent:
                sent = True
                await ws.send_json(
                    {
                        "type": "final",
                        "text": "Before pause.",
                        "is_final": True,
                        "is_stable": True,
                        "endpoint": "vad",
                        "language": "English",
                    }
                )
            elif conn_idx == 4 and not sent:
                sent = True
                await ws.send_json(
                    {
                        "type": "final",
                        "text": "After 4429 recovery.",
                        "is_final": True,
                        "is_stable": True,
                        "endpoint": "vad",
                        "language": "English",
                    }
                )

    async with FakeSlotAsrServer(ws_handler=asr_ws_handler) as asr, FakeTranslatorServer() as tr:
        gw_cfg = GatewayConfig(
            asr_ws_url=asr.ws_url,
            translator_url=tr.base_url,
            tail_debounce_ms=20.0,
            asr_reconnect_min_s=0.10,
            asr_reconnect_max_s=0.40,
            port=_free_port(),
            audio_source_factory=_steady_audio_factory(),
        )
        async with FakeGatewayServer(gw_cfg) as gw:
            async with httpx.AsyncClient(base_url=gw.http_url) as client:
                async with websockets.connect(f"ws://127.0.0.1:{gw_cfg.port}/v1/captions") as ws:
                    session_states: list[str] = []
                    init_ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
                    session_states.append(init_ev["state"])

                    assert (await client.post("/v1/device-session/start", json={})).status_code == 200
                    evs_seg0 = await _recv_until(
                        ws,
                        lambda e, _: e["type"] == "caption" and e["seg"] == 0 and e["is_final"],
                    )
                    session_states.extend(e["state"] for e in evs_seg0 if e["type"] == "session")

                    assert (await client.post("/v1/device-session/pause")).status_code == 200
                    evs_paused = await _recv_until(
                        ws,
                        lambda e, _: e["type"] == "session" and e["state"] == "paused",
                    )
                    session_states.extend(e["state"] for e in evs_paused if e["type"] == "session")

                    # Resume hits 4429 twice (conn 2 & 3), enters recovering, then succeeds on conn 4 -> running
                    r_resume = await client.post("/v1/device-session/resume")
                    assert r_resume.status_code == 200
                    assert r_resume.json()["state"] == "recovering"

                    evs_rec = await _recv_until(
                        ws,
                        lambda e, _: e["type"] == "caption" and e["seg"] == 1 and e["is_final"],
                    )
                    session_states.extend(e["state"] for e in evs_rec if e["type"] == "session")

                    assert asr.ws_connections == 4
                    assert evs_rec[-1]["seg"] == 1
                    assert evs_rec[-1]["committed"] == "[zho_Hans] After 4429 recovery."

                    # Verify exponential backoff between resume attempts (conn 2 -> conn 3 -> conn 4)
                    resume_ts = asr.attempt_timestamps[1:]  # [conn2, conn3, conn4]
                    assert len(resume_ts) == 3
                    gap1 = resume_ts[1] - resume_ts[0]
                    gap2 = resume_ts[2] - resume_ts[1]
                    assert gap1 >= 0.08
                    assert gap2 >= 0.16
                    assert gap2 > gap1 * 1.4

                    assert (await client.post("/v1/device-session/stop")).status_code == 200
                    evs_stop = await _recv_until(
                        ws,
                        lambda e, _: e["type"] == "session" and e["state"] == "idle",
                    )
                    session_states.extend(e["state"] for e in evs_stop if e["type"] == "session")

                    assert session_states == ["idle", "running", "paused", "recovering", "running", "idle"]
                    warn_msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
                    assert any("sessions_full" in m and "4429" in m for m in warn_msgs)


async def test_resume_asr_rejects_http_503_twice_recovers_to_running(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Resume while ASR rejects 2x with HTTP 503 transitions paused -> recovering -> running with exponential backoff and distinct logs."""
    caplog.set_level(logging.WARNING, logger="interpret_gateway")

    async with FakeSlotAsrServer() as asr:
        gw_cfg = GatewayConfig(
            asr_ws_url=asr.ws_url,
            translator_url="",
            asr_reconnect_min_s=0.08,
            asr_reconnect_max_s=0.32,
            port=_free_port(),
            audio_source_factory=_steady_audio_factory(),
        )
        async with FakeGatewayServer(gw_cfg) as gw:
            async with httpx.AsyncClient(base_url=gw.http_url) as client:
                async with websockets.connect(f"ws://127.0.0.1:{gw_cfg.port}/v1/captions") as ws:
                    await ws.recv()  # initial idle
                    assert (await client.post("/v1/device-session/start", json={})).status_code == 200
                    await _recv_until(ws, lambda e, _: e["type"] == "session" and e["state"] == "running")

                    assert (await client.post("/v1/device-session/pause")).status_code == 200
                    await _recv_until(ws, lambda e, _: e["type"] == "session" and e["state"] == "paused")

                    asr.reject_http_503_count = 2
                    r_resume = await client.post("/v1/device-session/resume")
                    assert r_resume.status_code == 200
                    assert r_resume.json()["state"] == "recovering"

                    evs = await _recv_until(
                        ws,
                        lambda e, acc: any(x["type"] == "session" and x["state"] == "recovering" for x in acc)
                        and e["type"] == "session"
                        and e["state"] == "running",
                    )
                    states = [e["state"] for e in evs if e["type"] == "session"]
                    assert states == ["recovering", "running"]
                    assert asr.http_503_rejects == 2
                    assert asr.ws_connections == 2

                    # Verify exponential backoff between resume attempts (503 #1 -> 503 #2 -> ok)
                    resume_ts = asr.attempt_timestamps[1:]
                    assert len(resume_ts) == 3
                    gap1 = resume_ts[1] - resume_ts[0]
                    gap2 = resume_ts[2] - resume_ts[1]
                    assert gap1 >= 0.06
                    assert gap2 >= 0.12
                    assert gap2 > gap1 * 1.4

                    warn_msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
                    assert any("sessions_full" in m and "HTTP 503" in m for m in warn_msgs)

                    await client.post("/v1/device-session/stop")
