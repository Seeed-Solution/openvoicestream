"""Per-session vad_silence_ms: device-session start body and /v1/interpret query."""
from gateway import _clamp_vad_silence_ms


def test_clamp_vad_silence_ms():
    assert _clamp_vad_silence_ms(None) is None
    assert _clamp_vad_silence_ms(1600) == 1600
    assert _clamp_vad_silence_ms(50) == 200
    assert _clamp_vad_silence_ms(99999) == 5000


import asyncio
import json
from urllib.parse import parse_qs, urlsplit

import websockets

from gateway import GatewayConfig
from tests.test_gateway import (  # type: ignore
    FakeGatewayServer,
    FakeTranslatorServer,
    _free_port,
    fake_asr_server,
)


async def _run_interpret(query: str) -> dict[str, list[str]]:
    captured: dict[str, list[str]] = {}

    async def asr_handler(ws):
        captured.update(parse_qs(urlsplit(ws.request.path).query))
        try:
            while True:
                msg = await ws.recv()
                if msg == b"":
                    await ws.send(json.dumps({"type": "final", "text": "", "is_final": True}))
                    break
        except websockets.exceptions.ConnectionClosed:
            pass

    async with fake_asr_server(asr_handler) as asr_url, FakeTranslatorServer() as tr:
        cfg = GatewayConfig(asr_ws_url=asr_url, translator_url=tr.base_url, port=_free_port(),
                            asr_vad_silence_ms=1200)
        async with FakeGatewayServer(cfg) as gw:
            async with websockets.connect(f"{gw.ws_url}?src=zh&tgt=en{query}") as ws:
                await ws.recv()  # ready
                await ws.send(b"\x01\x00" * 1600)
                await asyncio.sleep(0.3)
                await ws.send(json.dumps({"type": "stop"}))
                try:
                    while True:
                        await asyncio.wait_for(ws.recv(), timeout=3)
                except (websockets.exceptions.ConnectionClosed, asyncio.TimeoutError):
                    pass
    return captured


async def test_interpret_ws_forwards_client_vad_silence_ms() -> None:
    q = await _run_interpret("&vad_silence_ms=1600")
    assert q["vad_silence_ms"] == ["1600"]


async def test_interpret_ws_uses_default_vad_without_param() -> None:
    q = await _run_interpret("")
    assert q["vad_silence_ms"] == ["1200"]
