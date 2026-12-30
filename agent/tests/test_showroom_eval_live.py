"""Deterministic offline unit tests for deploy/showroom/eval_voice_live.py."""
from __future__ import annotations

import importlib.util
import json
import sys
import threading
import wave
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import web
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_SCRIPT = REPO_ROOT / "deploy" / "showroom" / "eval_voice_live.py"


def _load_eval_module():
    spec = importlib.util.spec_from_file_location("eval_voice_live", EVAL_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["eval_voice_live"] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_test_wav(path: Path, duration_s: float = 0.25, sr: int = 16000) -> Path:
    samples = (np.sin(np.linspace(0, 20.0, int(sr * duration_s))) * 8000).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())
    return path


def _start_mock_server(
    *,
    index_html: str = "<html><body><div id='wakeTagBox'></div><div id='asrConflict'></div></body></html>",
    doa_available: bool = True,
    doa_age_s: float = 0.3,
    asr_text_by_lang: dict[str, str] | None = None,
):
    import asyncio

    texts = asr_text_by_lang or {"en": "Hey, Jarvis.", "zh": "你好小智"}
    ready = threading.Event()
    info: dict[str, Any] = {}
    stop_holder: dict[str, asyncio.Event] = {}
    loop_holder: dict[str, asyncio.AbstractEventLoop] = {}

    async def _run() -> None:
        async def _caps(_r: web.Request) -> web.Response:
            return web.json_response(
                {
                    "asr_language": "en",
                    "effective_asr_language": "auto",
                    "wakeword": {"running": True},
                    "audio": {"input": {"active": True}, "output": {"volume": 80}},
                    "doa_lock": {"available": doa_available, "sample_age_s": doa_age_s},
                }
            )

        async def _index(_r: web.Request) -> web.Response:
            return web.Response(text=index_html, content_type="text/html")

        async def _console_js(_r: web.Request) -> web.Response:
            return web.Response(text="// mock console.js", content_type="application/javascript")

        async def _ws_stream(req: web.Request) -> web.WebSocketResponse:
            ws = web.WebSocketResponse()
            await ws.prepare(req)
            lang = "auto"
            async for msg in ws:
                if msg.type != aiohttp.WSMsgType.TEXT:
                    continue
                payload = json.loads(msg.data)
                mtype = payload.get("type")
                if mtype == "config":
                    lang = str(payload.get("asr_language") or "auto")
                elif mtype == "asr_eos":
                    await ws.send_json({"type": "asr_final", "text": texts.get(lang, texts["en"])})
                elif mtype == "tts_flush":
                    await ws.send_bytes(b"\x01\x00" * 800)  # 1600 bytes > 1000
                    await ws.send_json({"type": "tts_done"})
            return ws

        app = web.Application()
        app.router.add_get("/api/console/capabilities", _caps)
        app.router.add_get("/", _index)
        app.router.add_get("/static/console/console.js", _console_js)
        app.router.add_get("/v2v/stream", _ws_stream)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        info["http_url"] = f"http://127.0.0.1:{port}"
        info["ws_url"] = f"ws://127.0.0.1:{port}/v2v/stream"
        evt = asyncio.Event()
        stop_holder["evt"] = evt
        ready.set()
        await evt.wait()
        await runner.cleanup()

    def _thread() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop_holder["loop"] = loop
        loop.run_until_complete(_run())
        loop.close()

    t = threading.Thread(target=_thread, daemon=True)
    t.start()
    assert ready.wait(timeout=10.0)

    def _stop() -> None:
        loop_holder["loop"].call_soon_threadsafe(stop_holder["evt"].set)
        t.join(timeout=10.0)

    return info, _stop


def test_eval_voice_live_all_pass_and_json_report(tmp_path: Path) -> None:
    mod = _load_eval_module()
    wav = _write_test_wav(tmp_path / "golden.wav")
    out_json = tmp_path / "report.json"
    info, stop = _start_mock_server()
    try:
        rc = mod.main(
            [
                "--director-url", info["http_url"],
                "--expect-doa",
                "--speech-url", info["ws_url"],
                "--wav", str(wav),
                "--clip", r"hey_jarvis_en:0:0:en:hey.*jarvis:[\u4e00-\u9fff]",
                "--check-tts",
                "--json-out", str(out_json),
            ]
        )
        assert rc == 0
        report = json.loads(out_json.read_text(encoding="utf-8"))
        assert report["ok"] is True
        assert report["passed"] == report["total"] == 7
    finally:
        stop()


def test_eval_voice_live_fails_on_forbid_regex_cjk_leak(tmp_path: Path) -> None:
    mod = _load_eval_module()
    wav = _write_test_wav(tmp_path / "golden.wav")
    info, stop = _start_mock_server(asr_text_by_lang={"en": "誒，James。"})
    try:
        rc = mod.main(
            [
                "--speech-url", info["ws_url"],
                "--wav", str(wav),
                "--clip", r"en_leak:0:0:en:jarvis:[\u4e00-\u9fff]",
            ]
        )
        assert rc == 1
    finally:
        stop()


def test_eval_voice_live_fails_on_missing_dom_or_doa(tmp_path: Path) -> None:
    mod = _load_eval_module()
    info, stop = _start_mock_server(
        index_html="<html><body>missing widgets</body></html>",
        doa_available=False,
        doa_age_s=9.9,
    )
    try:
        rc = mod.main(["--director-url", info["http_url"], "--expect-doa"])
        assert rc == 1
    finally:
        stop()
