"""End-to-end tests for interpret-gateway with fake ASR WS and fake NLLB HTTP translator."""
from __future__ import annotations

import asyncio
import contextlib
import json
import socket
import struct
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
import uvicorn
import websockets
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from gateway import GatewayConfig, create_app
from tools.stream_wav import stream_wav


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _FakeTranslateReq(BaseModel):
    text: str
    src_lang: str
    tgt_lang: str


@dataclass
class FakeTranslatorServer:
    calls: list[dict[str, str]] = field(default_factory=list)
    delay_s: float = 0.0
    fail_texts: set[str] = field(default_factory=set)
    timeout_once: bool = False
    healthy: bool = True
    custom_fn: Callable[[str, str, str], str] | None = None
    _server: uvicorn.Server | None = None
    _task: asyncio.Task | None = None
    port: int = 0

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    async def __aenter__(self) -> "FakeTranslatorServer":
        self.port = _free_port()
        app = FastAPI()

        @app.get("/health")
        async def _health():
            if not self.healthy:
                raise HTTPException(status_code=503, detail="down")
            return {"status": "ok", "model": "fake-nllb", "device": "cpu"}

        @app.post("/translate")
        async def _translate(req: _FakeTranslateReq):
            self.calls.append(
                {"text": req.text, "src_lang": req.src_lang, "tgt_lang": req.tgt_lang}
            )
            if self.timeout_once:
                self.timeout_once = False
                await asyncio.sleep(2.0)
            elif self.delay_s > 0:
                await asyncio.sleep(self.delay_s)
            if req.text in self.fail_texts:
                raise HTTPException(status_code=500, detail="forced failure")
            if self.custom_fn is not None:
                out = self.custom_fn(req.text, req.src_lang, req.tgt_lang)
            else:
                out = f"[{req.tgt_lang}] {req.text}"
            return {
                "translation": out,
                "src_lang": req.src_lang,
                "tgt_lang": req.tgt_lang,
                "model": "fake-nllb",
            }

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


@dataclass
class FakeGatewayServer:
    config: GatewayConfig
    _server: uvicorn.Server | None = None
    _task: asyncio.Task | None = None

    @property
    def http_url(self) -> str:
        return f"http://127.0.0.1:{self.config.port}"

    @property
    def ws_url(self) -> str:
        return f"ws://127.0.0.1:{self.config.port}/v1/interpret"

    async def __aenter__(self) -> "FakeGatewayServer":
        app = create_app(self.config)
        uv_cfg = uvicorn.Config(
            app, host="127.0.0.1", port=self.config.port, log_level="error"
        )
        self._server = uvicorn.Server(uv_cfg)
        self._task = asyncio.create_task(self._server.serve())
        while not self._server.started:
            await asyncio.sleep(0.01)
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._task is not None:
            await self._task


@contextlib.asynccontextmanager
async def fake_asr_server(handler):
    port = _free_port()
    server = await websockets.serve(handler, "127.0.0.1", port)
    try:
        yield f"ws://127.0.0.1:{port}/asr/stream"
    finally:
        server.close()
        await server.wait_closed()


async def _collect_events_until_close(ws, timeout_s: float = 5.0) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []

    async def _read():
        try:
            async for raw in ws:
                if isinstance(raw, str):
                    events.append(json.loads(raw))
        except websockets.exceptions.ConnectionClosed:
            pass

    await asyncio.wait_for(_read(), timeout=timeout_s)
    return events


async def test_event_sequence_rev_increments_committed_never_shrinks_and_seg_increments() -> None:
    """Verify: ready -> source -> caption (rev increments, committed never shrinks), final -> seg increments."""
    captured_query: dict[str, list[str]] = {}

    async def asr_handler(ws):
        captured_query.update(parse_qs(urlsplit(ws.request.path).query))
        # Wait for first audio frame
        frame = await ws.recv()
        assert isinstance(frame, bytes) and len(frame) > 0

        # Seg 0: partials with local agreement + tail + VAD auto-finalize
        await ws.send(json.dumps({"text": "今天", "is_final": False, "is_stable": False}))
        await asyncio.sleep(0.08)
        await ws.send(json.dumps({"text": "今天我们", "is_final": False, "is_stable": False}))
        await asyncio.sleep(0.08)
        await ws.send(json.dumps({"text": "今天我们介绍", "is_final": False, "is_stable": False}))
        await asyncio.sleep(0.08)
        await ws.send(json.dumps({"type": "vad_endpoint"}))
        await ws.send(
            json.dumps(
                {
                    "type": "final",
                    "text": "今天我们介绍新网关。",
                    "is_final": True,
                    "is_stable": True,
                    "endpoint": "vad",
                    "language": "Chinese",
                }
            )
        )

        # Seg 1: second utterance during continuous speech (auto-finalized via VAD)
        await asyncio.sleep(0.05)
        await ws.send(
            json.dumps(
                {
                    "text": "language Chinese<asr_text>第二句开始",
                    "is_final": False,
                    "is_stable": False,
                }
            )
        )
        await asyncio.sleep(0.08)
        await ws.send(
            json.dumps(
                {
                    "type": "final",
                    "text": "language Chinese<asr_text>第二句开始测试。",
                    "is_final": True,
                    "is_stable": True,
                    "endpoint": "vad",
                }
            )
        )

        # Wait for EOS empty frame from gateway on stop
        while True:
            msg = await ws.recv()
            if msg == b"":
                await ws.send(
                    json.dumps(
                        {"type": "final", "text": "", "is_final": True, "is_stable": True}
                    )
                )
                break

    async with fake_asr_server(asr_handler) as asr_url, FakeTranslatorServer() as tr:
        gw_cfg = GatewayConfig(
            asr_ws_url=asr_url,
            translator_url=tr.base_url,
            translate_timeout_s=2.0,
            tail_debounce_ms=40.0,
            port=_free_port(),
        )
        async with FakeGatewayServer(gw_cfg) as gw:
            async with websockets.connect(f"{gw.ws_url}?src=zh&tgt=en") as ws:
                ready = json.loads(await ws.recv())
                assert ready["type"] == "ready"
                assert ready["src"] == "zh"
                assert ready["tgt"] == "en"
                assert ready["translator"] == "mt-cpu"
                assert ready["session_id"]

                await ws.send(b"\x01\x00" * 1600)

                events: list[dict[str, Any]] = [ready]
                # Read until we see seg 1 caption final
                while True:
                    ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
                    events.append(ev)
                    if ev["type"] == "caption" and ev["seg"] == 1 and ev["is_final"]:
                        break

                await ws.send(json.dumps({"type": "stop"}))
                events.extend(await _collect_events_until_close(ws))

    # Server-side VAD must be used (language=Chinese, no vad=none)
    assert captured_query["language"] == ["Chinese"]
    assert "vad" not in captured_query

    sources = [e for e in events if e["type"] == "source"]
    captions = [e for e in events if e["type"] == "caption"]
    errors = [e for e in events if e["type"] == "error"]
    assert not errors
    assert len(sources) >= 4
    assert len(captions) >= 3

    # Verify per-seg rev strictly increments and committed never shrinks
    for seg in (0, 1):
        seg_caps = [c for c in captions if c["seg"] == seg]
        assert seg_caps, f"expected captions for seg {seg}"
        revs = [c["rev"] for c in seg_caps]
        assert revs == sorted(revs) and len(set(revs)) == len(revs)
        for prev, curr in zip(seg_caps, seg_caps[1:]):
            assert len(curr["committed"]) >= len(prev["committed"])
        assert seg_caps[-1]["is_final"] is True
        assert seg_caps[-1]["tail"] == ""
        assert all(isinstance(c["latency_ms"], int) and c["latency_ms"] >= 0 for c in seg_caps)

    # Verify cumulative translation of seg 0 committed source
    seg0_final_cap = [c for c in captions if c["seg"] == 0 and c["is_final"]][-1]
    assert seg0_final_cap["committed"] == "[eng_Latn] 今天我们介绍新网关。"
    seg1_final_cap = [c for c in captions if c["seg"] == 1 and c["is_final"]][-1]
    assert seg1_final_cap["committed"] == "[eng_Latn] 第二句开始测试。"
    assert all(c["src_lang"] == "zho_Hans" and c["tgt_lang"] == "eng_Latn" for c in tr.calls)


async def test_src_equals_tgt_passthrough_never_calls_translator() -> None:
    """When detected/configured src == tgt, translator is never called and caption == source."""

    async def asr_handler(ws):
        await ws.recv()
        await ws.send(json.dumps({"text": "Hello", "is_final": False, "is_stable": False}))
        await asyncio.sleep(0.02)
        await ws.send(json.dumps({"text": "Hello world", "is_final": False, "is_stable": False}))
        await asyncio.sleep(0.02)
        await ws.send(
            json.dumps(
                {
                    "type": "final",
                    "text": "Hello world!",
                    "is_final": True,
                    "is_stable": True,
                    "language": "English",
                }
            )
        )
        msg = await ws.recv()
        assert msg == b""
        await ws.send(json.dumps({"type": "final", "text": "", "is_final": True, "is_stable": True}))

    async with fake_asr_server(asr_handler) as asr_url, FakeTranslatorServer() as tr:
        gw_cfg = GatewayConfig(
            asr_ws_url=asr_url,
            translator_url=tr.base_url,
            tail_debounce_ms=250.0,
            port=_free_port(),
        )
        async with FakeGatewayServer(gw_cfg) as gw:
            # Test auto-detected English with tgt=en -> passthrough
            async with websockets.connect(f"{gw.ws_url}?src=auto&tgt=en") as ws:
                ready = json.loads(await ws.recv())
                assert ready["type"] == "ready"
                await ws.send(b"\x01\x00" * 1600)

                events: list[dict[str, Any]] = []
                while True:
                    ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
                    events.append(ev)
                    if ev["type"] == "caption" and ev["is_final"]:
                        break

                await ws.send(json.dumps({"type": "stop"}))
                events.extend(await _collect_events_until_close(ws))

    assert tr.calls == []
    final_cap = [e for e in events if e["type"] == "caption" and e["is_final"]][-1]
    assert final_cap["committed"] == "Hello world!"
    assert final_cap["tail"] == ""
    assert not [e for e in events if e["type"] == "error"]


async def test_translator_timeout_emits_error_falls_back_to_source_and_continues() -> None:
    """Translator timeout emits error{code:translator_unavailable}, falls back to source, session stays alive."""

    async def asr_handler(ws):
        await ws.recv()
        # Seg 0 triggers timeout_once in FakeTranslatorServer
        await ws.send(
            json.dumps(
                {
                    "type": "final",
                    "text": "第一句超时测试",
                    "is_final": True,
                    "is_stable": True,
                    "endpoint": "vad",
                }
            )
        )
        # Wait briefly, then send Seg 1 which should translate normally
        await asyncio.sleep(0.05)
        await ws.send(
            json.dumps(
                {
                    "type": "final",
                    "text": "第二句正常翻译",
                    "is_final": True,
                    "is_stable": True,
                    "endpoint": "vad",
                }
            )
        )
        while True:
            msg = await ws.recv()
            if msg == b"":
                await ws.send(json.dumps({"type": "final", "text": "", "is_final": True, "is_stable": True}))
                break

    async with fake_asr_server(asr_handler) as asr_url, FakeTranslatorServer(
        timeout_once=True
    ) as tr:
        gw_cfg = GatewayConfig(
            asr_ws_url=asr_url,
            translator_url=tr.base_url,
            translate_timeout_s=0.2,
            tail_debounce_ms=50.0,
            port=_free_port(),
        )
        async with FakeGatewayServer(gw_cfg) as gw:
            async with websockets.connect(f"{gw.ws_url}?src=zh&tgt=en") as ws:
                ready = json.loads(await ws.recv())
                assert ready["type"] == "ready"
                await ws.send(b"\x01\x00" * 1600)

                events: list[dict[str, Any]] = []
                while True:
                    ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
                    events.append(ev)
                    if ev["type"] == "caption" and ev["seg"] == 1 and ev["is_final"]:
                        break

                await ws.send(json.dumps({"type": "stop"}))
                events.extend(await _collect_events_until_close(ws))

    errors = [e for e in events if e["type"] == "error"]
    assert len(errors) == 1
    assert errors[0]["code"] == "translator_unavailable"

    captions = [e for e in events if e["type"] == "caption"]
    seg0_cap = [c for c in captions if c["seg"] == 0 and c["is_final"]][-1]
    seg1_cap = [c for c in captions if c["seg"] == 1 and c["is_final"]][-1]
    # Seg 0 fell back to source text
    assert seg0_cap["committed"] == "第一句超时测试"
    # Session continued and Seg 1 succeeded normally
    assert seg1_cap["committed"] == "[eng_Latn] 第二句正常翻译"


async def test_tail_debounce_five_rapid_partials() -> None:
    """5 rapid volatile tail partials trigger translator for tail at most 2 times (ideally 1)."""

    async def asr_handler(ws):
        await ws.recv()
        # 5 rapid partials that revise the volatile tail (no common prefix across consecutive revisions)
        rapid_partials = [
            "一",
            "二三",
            "四五六",
            "七八九十",
            "测试最终尾巴",
        ]
        for text in rapid_partials:
            await ws.send(json.dumps({"text": text, "is_final": False, "is_stable": False}))
            await asyncio.sleep(0.015)

        # Wait longer than debounce window so the latest tail translates
        await asyncio.sleep(0.35)
        while True:
            msg = await ws.recv()
            if msg == b"":
                await ws.send(
                    json.dumps(
                        {"type": "final", "text": "测试最终尾巴。", "is_final": True, "is_stable": True}
                    )
                )
                break

    async with fake_asr_server(asr_handler) as asr_url, FakeTranslatorServer() as tr:
        gw_cfg = GatewayConfig(
            asr_ws_url=asr_url,
            translator_url=tr.base_url,
            translate_timeout_s=2.0,
            tail_debounce_ms=150.0,
            port=_free_port(),
        )
        async with FakeGatewayServer(gw_cfg) as gw:
            async with websockets.connect(f"{gw.ws_url}?src=zh&tgt=en") as ws:
                ready = json.loads(await ws.recv())
                assert ready["type"] == "ready"
                await ws.send(b"\x01\x00" * 1600)

                # Wait until we receive the debounced tail caption before sending stop
                tail_captions: list[dict[str, Any]] = []
                while True:
                    ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
                    if ev["type"] == "caption" and not ev["is_final"]:
                        tail_captions.append(ev)
                        break

                tail_calls_before_final = list(tr.calls)
                await ws.send(json.dumps({"type": "stop"}))
                rest = await _collect_events_until_close(ws)

    assert 1 <= len(tail_calls_before_final) <= 2
    assert tail_calls_before_final[-1]["text"] == "测试最终尾巴"
    assert tail_captions[-1]["tail"] == "[eng_Latn] 测试最终尾巴"
    assert any(e["type"] == "caption" and e["is_final"] for e in rest)


async def test_stop_sends_empty_frame_flushes_final_and_closes_socket() -> None:
    """Client {'type':'stop'} sends b'' to ASR, flushes final caption, and closes socket."""
    asr_saw_empty_frame = asyncio.Event()
    asr_received_bytes: list[bytes] = []

    async def asr_handler(ws):
        while True:
            msg = await ws.recv()
            assert isinstance(msg, bytes)
            asr_received_bytes.append(msg)
            if len(msg) == 0:
                asr_saw_empty_frame.set()
                await ws.send(
                    json.dumps(
                        {
                            "type": "final",
                            "text": "结束前最后一句。",
                            "is_final": True,
                            "is_stable": True,
                        }
                    )
                )
                return
            else:
                await ws.send(
                    json.dumps({"text": "结束前", "is_final": False, "is_stable": False})
                )

    async with fake_asr_server(asr_handler) as asr_url, FakeTranslatorServer() as tr:
        gw_cfg = GatewayConfig(
            asr_ws_url=asr_url,
            translator_url=tr.base_url,
            tail_debounce_ms=250.0,
            port=_free_port(),
        )
        async with FakeGatewayServer(gw_cfg) as gw:
            async with websockets.connect(f"{gw.ws_url}?src=zh&tgt=en") as ws:
                ready = json.loads(await ws.recv())
                assert ready["type"] == "ready"

                await ws.send(b"\x02\x00" * 1600)
                # Wait for partial source event
                src_ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
                assert src_ev["type"] == "source"
                assert src_ev["tail"] == "结束前"

                await ws.send(json.dumps({"type": "stop"}))
                events = await _collect_events_until_close(ws)
                assert ws.state.name == "CLOSED"

    assert asr_saw_empty_frame.is_set()
    assert asr_received_bytes[-1] == b""

    final_sources = [e for e in events if e["type"] == "source" and e["is_final"]]
    final_captions = [e for e in events if e["type"] == "caption" and e["is_final"]]
    assert len(final_sources) == 1
    assert final_sources[0]["committed"] == "结束前最后一句。"
    assert len(final_captions) == 1
    assert final_captions[0]["committed"] == "[eng_Latn] 结束前最后一句。"
    assert final_captions[0]["tail"] == ""


async def test_already_committed_clause_still_emits_final_on_asr_final() -> None:
    """When clause punct commits full text in partial, ASR final still emits is_final and advances seg."""

    async def asr_handler(ws):
        await ws.recv()
        await ws.send(json.dumps({"text": "你好世界。", "is_final": False, "is_stable": False}))
        await asyncio.sleep(0.05)
        await ws.send(json.dumps({"text": "你好世界。", "is_final": True, "is_stable": True}))
        msg = await ws.recv()
        if msg == b"":
            await ws.send(json.dumps({"text": "", "is_final": True, "is_stable": True}))

    async with fake_asr_server(asr_handler) as asr_url, FakeTranslatorServer() as tr:
        gw_cfg = GatewayConfig(
            asr_ws_url=asr_url,
            translator_url=tr.base_url,
            tail_debounce_ms=50.0,
            port=_free_port(),
        )
        async with FakeGatewayServer(gw_cfg) as gw:
            async with websockets.connect(f"{gw.ws_url}?src=zh&tgt=en") as ws:
                await ws.recv()  # ready
                await ws.send(b"\x01\x00" * 1600)
                events: list[dict[str, Any]] = []
                while True:
                    ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
                    events.append(ev)
                    if ev["type"] == "caption" and ev["is_final"]:
                        break
                await ws.send(json.dumps({"type": "stop"}))
                events.extend(await _collect_events_until_close(ws))

    # Only translated once (final reuses cached cumulative committed caption)
    assert len(tr.calls) == 1
    final_caps = [e for e in events if e["type"] == "caption" and e["is_final"]]
    assert len(final_caps) == 1
    assert final_caps[0]["committed"] == "[eng_Latn] 你好世界。"


async def test_http_endpoints_and_bad_request_ws() -> None:
    """Verify GET /health, GET /v1/interpret/config, and invalid WS query params."""
    async with FakeTranslatorServer() as tr:
        gw_cfg = GatewayConfig(
            asr_ws_url="ws://127.0.0.1:1/asr/stream",
            translator_url=tr.base_url,
            port=_free_port(),
        )
        async with FakeGatewayServer(gw_cfg) as gw:
            async with httpx.AsyncClient(base_url=gw.http_url) as client:
                cfg_resp = await client.get("/v1/interpret/config")
                assert cfg_resp.status_code == 200
                assert cfg_resp.json() == {
                    "languages": ["zh", "en"],
                    "src_options": ["auto", "zh", "en"],
                    "tgt_options": ["zh", "en"],
                }

                health_resp = await client.get("/health")
                assert health_resp.status_code == 200
                assert health_resp.json() == {
                    "status": "ok",
                    "asr": "down",
                    "translator": "ok",
                    "device_session": "idle",
                    "auto_start": False,
                    "asr_slot_stuck": False,
                }

            async with websockets.connect(f"{gw.ws_url}?src=fr&tgt=en") as ws:
                ev = json.loads(await ws.recv())
                assert ev["type"] == "error"
                assert ev["code"] == "bad_request"

            # Unreachable ASR emits asr_unavailable
            async with websockets.connect(f"{gw.ws_url}?src=zh&tgt=en") as ws:
                ev = json.loads(await ws.recv())
                assert ev["type"] == "error"
                assert ev["code"] == "asr_unavailable"


async def test_no_translator_configured_and_auto_lang_per_seg() -> None:
    """Empty TRANSLATOR_URL reports translator='none' and passes through without errors."""

    async def asr_handler(ws):
        await ws.recv()
        await ws.send(json.dumps({"text": "中文测试。", "is_final": True, "is_stable": True, "endpoint": "vad"}))
        await asyncio.sleep(0.03)
        await ws.send(json.dumps({"text": "English sentence.", "is_final": True, "is_stable": True, "endpoint": "vad"}))
        msg = await ws.recv()
        if msg == b"":
            await ws.send(json.dumps({"text": "", "is_final": True, "is_stable": True}))

    async with fake_asr_server(asr_handler) as asr_url:
        gw_cfg = GatewayConfig(
            asr_ws_url=asr_url,
            translator_url="",
            port=_free_port(),
        )
        async with FakeGatewayServer(gw_cfg) as gw:
            async with httpx.AsyncClient(base_url=gw.http_url) as client:
                h = (await client.get("/health")).json()
                assert h["translator"] == "none"

            async with websockets.connect(f"{gw.ws_url}?src=auto&tgt=en") as ws:
                ready = json.loads(await ws.recv())
                assert ready["translator"] == "none"
                await ws.send(b"\x01\x00" * 1600)

                events: list[dict[str, Any]] = []
                while True:
                    ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
                    events.append(ev)
                    if ev["type"] == "caption" and ev["seg"] == 1 and ev["is_final"]:
                        break
                await ws.send(json.dumps({"type": "stop"}))
                events.extend(await _collect_events_until_close(ws))

    sources = [e for e in events if e["type"] == "source" and e["is_final"]]
    captions = [e for e in events if e["type"] == "caption" and e["is_final"]]
    assert [s["lang"] for s in sources] == ["zh", "en"]
    assert [c["committed"] for c in captions] == ["中文测试。", "English sentence."]
    assert not [e for e in events if e["type"] == "error"]


async def test_stream_wav_tool_end_to_end(tmp_path: Path) -> None:
    """Verify tools/stream_wav.py streams a local WAV to gateway and computes latency summary."""
    wav_path = tmp_path / "sample.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(struct.pack("<h", 100) * 3200)  # 200ms

    async def asr_handler(ws):
        chunks = 0
        while True:
            msg = await ws.recv()
            if msg == b"":
                await ws.send(
                    json.dumps({"type": "final", "text": "你好。", "is_final": True, "is_stable": True})
                )
                return
            chunks += 1
            if chunks == 1:
                await ws.send(json.dumps({"text": "你", "is_final": False, "is_stable": False}))

    async with fake_asr_server(asr_handler) as asr_url, FakeTranslatorServer() as tr:
        gw_cfg = GatewayConfig(
            asr_ws_url=asr_url,
            translator_url=tr.base_url,
            tail_debounce_ms=20.0,
            port=_free_port(),
        )
        async with FakeGatewayServer(gw_cfg) as gw:
            summary = await stream_wav(
                wav_path=wav_path,
                gateway_url=gw.ws_url,
                src="zh",
                tgt="en",
                chunk_ms=100,
                realtime=False,
                print_events=False,
            )

    assert summary.first_source_ms is not None and summary.first_source_ms >= 0
    assert summary.first_caption_ms is not None and summary.first_caption_ms >= 0
    assert 0 in summary.seg_source_final_ms
    assert 0 in summary.seg_caption_final_ms
    assert 0 in summary.seg_gateway_latency_ms


@pytest.mark.asyncio
async def test_tgt_other_flips_language_per_seg() -> None:
    """tgt=other: an English seg is translated to zh, a Chinese seg to en; caption carries lang."""

    async def asr_handler(ws):
        await ws.recv()
        await ws.send(json.dumps({"type": "final", "text": "Hello world.", "is_final": True,
                                  "is_stable": True, "language": "English"}))
        await asyncio.sleep(0.05)
        await ws.send(json.dumps({"type": "final", "text": "大家好。", "is_final": True,
                                  "is_stable": True, "language": "Chinese"}))
        msg = await ws.recv()
        assert msg == b""
        await ws.send(json.dumps({"type": "final", "text": "", "is_final": True, "is_stable": True}))

    async with fake_asr_server(asr_handler) as asr_url, FakeTranslatorServer() as tr:
        gw_cfg = GatewayConfig(asr_ws_url=asr_url, translator_url=tr.base_url,
                               tail_debounce_ms=50.0, port=_free_port())
        async with FakeGatewayServer(gw_cfg) as gw:
            async with websockets.connect(f"{gw.ws_url}?src=auto&tgt=other") as ws:
                ready = json.loads(await ws.recv())
                assert ready["tgt"] == "other"
                await ws.send(b"\x01\x00" * 1600)
                finals: list[dict[str, Any]] = []
                sources: dict[int, str] = {}
                while len(finals) < 2:
                    ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
                    if ev["type"] == "source":
                        sources[ev["seg"]] = ev["lang"]
                    if ev["type"] == "caption" and ev["is_final"]:
                        finals.append(ev)
                await ws.send(json.dumps({"type": "stop"}))
                await _collect_events_until_close(ws)

    by_seg = {e["seg"]: e for e in finals}
    assert sources[0] == "en" and by_seg[0]["lang"] == "zh"
    assert sources[1] == "zh" and by_seg[1]["lang"] == "en"
    pairs = {(c["src_lang"], c["tgt_lang"]) for c in tr.calls}
    assert ("eng_Latn", "zho_Hans") in pairs and ("zho_Hans", "eng_Latn") in pairs
