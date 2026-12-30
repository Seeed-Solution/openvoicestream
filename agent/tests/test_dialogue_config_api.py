"""Tests for hot-configurable AI dialogue API, dual-track routing, and /console UI."""
from __future__ import annotations

import asyncio
import json
import socket
import stat
import threading
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import web
import pytest

from ovs_agent.app_mode import ModeContext
from ovs_agent.apps.showroom_director.app import ShowroomDirectorApp
from ovs_agent.llm.noop import NoopLLM
from ovs_agent.llm.openai_compat import OpenAICompatBackend
from ovs_agent.plugins.debug_dashboard import DebugDashboardPlugin

from ._browser_helpers import sync_launch_chromium


class _StubOpenAIServer:
    """Minimal local OpenAI-compatible server for /models and streaming /chat/completions."""

    def __init__(self) -> None:
        self.models_status = 200
        self.chat_status = 200
        self.reply_text = "Mock AI reply."
        self.seen_auth: list[str | None] = []
        self.chat_calls: list[dict[str, Any]] = []
        self._runner: web.AppRunner | None = None
        self._site: web.TCPSite | None = None
        self.base_url = ""

    async def start(self) -> None:
        app = web.Application()
        app.router.add_get("/v1/models", self._handle_models)
        app.router.add_post("/v1/chat/completions", self._handle_chat)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        self._site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await self._site.start()
        port = self._site._server.sockets[0].getsockname()[1]
        self.base_url = f"http://127.0.0.1:{port}/v1"

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()

    async def _handle_models(self, request: web.Request) -> web.Response:
        self.seen_auth.append(request.headers.get("Authorization"))
        if self.models_status != 200:
            return web.json_response({"error": "upstream err"}, status=self.models_status)
        return web.json_response({"data": [{"id": "mock-gpt"}]})

    async def _handle_chat(self, request: web.Request) -> web.StreamResponse:
        self.seen_auth.append(request.headers.get("Authorization"))
        body = await request.json()
        self.chat_calls.append(body)
        if self.chat_status != 200:
            return web.json_response({"error": "boom"}, status=self.chat_status)
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        chunk = {
            "id": "chatcmpl-mock",
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {"content": self.reply_text}, "finish_reason": None}],
        }
        end_chunk = {
            "id": "chatcmpl-mock",
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
        await resp.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
        await resp.write(f"data: {json.dumps(end_chunk)}\n\n".encode("utf-8"))
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _make_config(tmp_path: Path, port: int, *, state_path: Path | None = None):
    from ovs_agent.config import Config

    cfg = Config()
    cfg.slv_url = "ws://127.0.0.1:9/v2v/stream"
    cfg.slv_config = {"asr_language": "auto", "tts_language": "auto"}
    cfg.pipeline_mode = "always_on"
    cfg.llm_backend = "noop"
    cfg.llm_base_url = ""
    cfg.llm_model = ""
    cfg.llm_api_key = ""
    cfg.tools_enabled = False
    cfg.metadata = {
        "dashboard_port": port,
        "agent_settings_state_path": str(tmp_path / "agent_settings.json"),
        "dialogue_config_state_path": str(state_path or (tmp_path / "dialogue_config.json")),
        "showroom": {
            "dialogue_enabled": False,
            "arm": {
                "base_url": "",
                "state_path": str(tmp_path / "arm_target.json"),
                "catalog_sync": False,
            },
            "actions": {
                "dance": {
                    "phrases": ["跳舞", "dance"],
                    "objects": [],
                    "start": "好的，马上开始表演。",
                }
            },
            "stop_phrases": ["停", "停止"],
            "replies": {
                "ARM_BUSY": "The arm is busy.",
                "ARM_IN_TELEOP": "The arm is in teleop.",
                "ARM_OFFLINE": "The arm is offline.",
                "ARM_ESTOP": "The arm is locked.",
                "action_only_hint": "Action-only mode. Try the sign phrases.",
                "unknown": "Action did not start.",
                "llm_unavailable": "Chat is temporarily unavailable.",
            },
            "replies_zh": {
                "ARM_BUSY": "机械臂正在忙。",
                "ARM_IN_TELEOP": "机械臂正在遥操作模式中。",
                "ARM_OFFLINE": "机械臂目前离线。",
                "ARM_ESTOP": "机械臂已锁定。",
                "action_only_hint": "现在是纯动作模式，请看提示牌。",
                "unknown": "机械臂暂时没有开始动作。",
                "llm_unavailable": "对话服务暂时不可用。",
            },
        },
    }
    return cfg


def _make_mode_ctx(app: ShowroomDirectorApp, spoken: list[str]) -> Any:
    class _Ctx:
        def __init__(self) -> None:
            self.config = app.config
            self.llm = app.llm
            self.slv = None
            self.audio = None
            self.session = None
            self.events = app.events

        async def speak(self, text: str) -> None:
            spoken.append(text)

        async def run_default_dialogue_turn(self, text: str) -> None:
            chunks: list[str] = []
            async for piece in app.llm.stream(
                [{"role": "user", "content": text}],
                max_tokens=32,
            ):
                chunks.append(piece)
            spoken.append("".join(chunks))

    return _Ctx()


async def test_dialogue_hot_config_lifecycle_dual_track_and_degradation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    monkeypatch.setenv("OVS_DEBUG_DASHBOARD_BIND", "127.0.0.1")
    monkeypatch.delenv("OVS_CONTROL_API_KEY", raising=False)
    llm_srv = _StubOpenAIServer()
    await llm_srv.start()
    state_path = tmp_path / "dialogue_config.json"
    port = _free_port()
    app = ShowroomDirectorApp(_make_config(tmp_path, port, state_path=state_path))
    app2: ShowroomDirectorApp | None = None
    dash = DebugDashboardPlugin(app)
    assert dash.setup() is True
    await dash.start()
    base = f"http://127.0.0.1:{port}"
    secret = "sk-super-secret-value-42"

    try:
        async with aiohttp.ClientSession() as session:
            # 1. Initial pure action mode: 0 LLM calls.
            assert isinstance(app.llm, NoopLLM)
            r = await session.get(f"{base}/api/dialogue/config")
            assert r.status == 200
            initial = await r.json()
            assert initial["enabled"] is False
            assert initial["has_api_key"] is False
            assert initial["supported"] is True

            routes = []
            app.events.subscribe("on_showroom_route", lambda data: routes.append(data["route_kind"]))
            spoken: list[str] = []
            await app.showroom_mode.on_user_utterance(_make_mode_ctx(app, spoken), "你好世界")
            assert spoken == ["现在是纯动作模式，请看提示牌。"]
            assert llm_srv.chat_calls == []

            # Action route in pure action mode.
            await app.showroom_mode.on_user_utterance(_make_mode_ctx(app, spoken), "跳舞")
            assert app.showroom_service.last_route_kind == "action"
            assert llm_srv.chat_calls == []

            # 2. Cross-origin CSRF 403 guard.
            r_csrf = await session.patch(
                f"{base}/api/dialogue/config",
                json={"enabled": True, "base_url": llm_srv.base_url},
                headers={"Origin": "https://evil.example"},
            )
            assert r_csrf.status == 403

            # 3. Rollback on OpenAICompatBackend construction failure (secret sanitized).
            def _boom(**_kw: Any) -> Any:
                raise RuntimeError(f"bad init {secret}")

            with pytest.MonkeyPatch.context() as mp:
                mp.setattr("ovs_agent.apps.showroom_director.app.OpenAICompatBackend", _boom)
                r_fail = await session.patch(
                    f"{base}/api/dialogue/config",
                    json={"enabled": True, "base_url": llm_srv.base_url, "api_key": secret},
                )
                assert r_fail.status == 400
                fail_txt = await r_fail.text()
                assert secret not in fail_txt
            assert isinstance(app.llm, NoopLLM)
            assert app.showroom_config.dialogue_enabled is False
            assert not state_path.exists()

            # 4. Hot-enable dialogue -> OpenAICompatBackend, 0600 file, key never echoed.
            r_on = await session.patch(
                f"{base}/api/dialogue/config",
                json={
                    "enabled": True,
                    "base_url": llm_srv.base_url,
                    "model": "mock-gpt",
                    "api_key": secret,
                    "system_prompt": "Be concise.",
                },
            )
            assert r_on.status == 200
            on_txt = await r_on.text()
            assert secret not in on_txt
            on_data = json.loads(on_txt)
            assert on_data["enabled"] is True
            assert on_data["has_api_key"] is True
            assert on_data["persisted"] is True
            assert isinstance(app.llm, OpenAICompatBackend)
            assert stat.S_IMODE(state_path.stat().st_mode) == 0o600

            caps = await (await session.get(f"{base}/api/console/capabilities")).json()
            assert secret not in json.dumps(caps)
            assert caps["dialogue"] == {
                "enabled": True,
                "configured": True,
                "model": "mock-gpt",
                "base_url": llm_srv.base_url,
            }

            # 5. /api/dialogue/test uses saved key without leaking it.
            r_test = await session.post(f"{base}/api/dialogue/test", json={"base_url": llm_srv.base_url})
            assert r_test.status == 200
            test_txt = await r_test.text()
            assert secret not in test_txt
            test_data = json.loads(test_txt)
            assert test_data["ok"] is True
            assert test_data["http_status"] == 200
            assert f"Bearer {secret}" in llm_srv.seen_auth

            # 6. Dual-track routing: chat hits mock OpenAI; action hits 0 LLM calls.
            spoken.clear()
            await app.showroom_mode.on_user_utterance(_make_mode_ctx(app, spoken), "今天天气怎么样")
            assert app.showroom_service.last_route_kind == "chat"
            assert spoken == ["Mock AI reply."]
            assert len(llm_srv.chat_calls) == 1

            status_data = await (await session.get(f"{base}/api/showroom/status")).json()
            assert status_data["dialogue_enabled"] is True
            assert status_data["last_route_kind"] == "chat"

            await app.showroom_mode.on_user_utterance(_make_mode_ctx(app, spoken), "跳舞")
            assert app.showroom_service.last_route_kind == "action"
            assert len(llm_srv.chat_calls) == 1

            # 7. LLM 500 auto-degrades to fallback without blocking actions.
            llm_srv.chat_status = 500
            spoken.clear()
            await app.showroom_mode.on_user_utterance(_make_mode_ctx(app, spoken), "给我讲个笑话")
            assert app.showroom_service.last_route_kind == "chat"
            assert spoken == ["对话服务暂时不可用。"]
            await app.showroom_mode.on_user_utterance(_make_mode_ctx(app, spoken), "跳舞")
            assert app.showroom_service.last_route_kind == "action"

            assert routes == ["action", "action", "chat", "action", "chat", "action"]
            ctx = _make_mode_ctx(app, spoken)

            async def timed_out(_text):
                raise asyncio.TimeoutError(secret)

            ctx.run_default_dialogue_turn = timed_out
            await app.showroom_mode.on_user_utterance(ctx, "Tell me something interesting")
            assert routes[-1] == app.showroom_service.last_route_kind == "chat"
            assert spoken[-1] == "Chat is temporarily unavailable."
            assert secret not in caplog.text

            # 8. Blank api_key preserves saved key; clear_api_key clears it.
            r_keep = await session.patch(f"{base}/api/dialogue/config", json={"api_key": "", "model": "mock-gpt-2"})
            assert (await r_keep.json())["has_api_key"] is True
            r_clr = await session.patch(f"{base}/api/dialogue/config", json={"clear_api_key": True})
            assert (await r_clr.json())["has_api_key"] is False

            # 9. Re-save with key and verify fresh plugin setup() restores from 0600 JSON.
            await session.patch(f"{base}/api/dialogue/config", json={"enabled": True, "api_key": secret})
            app2 = ShowroomDirectorApp(_make_config(tmp_path, _free_port(), state_path=state_path))
            # No second dashboard.setup() should be necessary after construction.
            assert isinstance(app2.llm, OpenAICompatBackend)
            assert app2.showroom_mode.config.dialogue_enabled
            assert app2.showroom_service.config.dialogue_enabled
            dash2 = DebugDashboardPlugin(app2)
            assert dash2.setup() is True
            assert app2.showroom_config.dialogue_enabled is True
            assert app2.config.llm_api_key == secret
    finally:
        await dash.stop()
        if hasattr(app.llm, "aclose"):
            await app.llm.aclose()
        if app2 is not None and hasattr(app2.llm, "aclose"):
            await app2.llm.aclose()
        await llm_srv.stop()


def test_dialogue_config_browser_console_e2e(tmp_path: Path) -> None:
    pw = pytest.importorskip("playwright.sync_api", reason="playwright not installed")
    state: dict[str, Any] = {}
    ready = threading.Event()

    def _run_server() -> None:
        async def _main() -> None:
            llm_srv = _StubOpenAIServer()
            await llm_srv.start()
            port = _free_port()
            app = ShowroomDirectorApp(_make_config(tmp_path, port))
            app.has_tts = False
            dash = DebugDashboardPlugin(app)
            dash.setup()
            await dash.start()
            state["service"] = app.showroom_service
            state.update({"url": f"http://127.0.0.1:{port}", "llm_url": llm_srv.base_url, "stop": asyncio.Event()})
            ready.set()
            try:
                await state["stop"].wait()
            finally:
                await dash.stop()
                if hasattr(app.llm, "aclose"):
                    await app.llm.aclose()
                await llm_srv.stop()

        loop = asyncio.new_event_loop()
        state["loop"] = loop
        asyncio.set_event_loop(loop)
        loop.run_until_complete(_main())

    thread = threading.Thread(target=_run_server, daemon=True)
    thread.start()
    assert ready.wait(timeout=10)
    secret = "sk-browser-secret-999"
    page_errors: list[str] = []
    console_errors: list[str] = []
    try:
        with pw.sync_playwright() as p:
            browser = sync_launch_chromium(p)
            try:
                page = browser.new_page(viewport={"width": 1280, "height": 840})
                page.on("pageerror", lambda err: page_errors.append(str(err)))
                page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)

                page.goto(state["url"] + "/console", wait_until="networkidle")
                page.wait_for_selector('[data-testid="dialogue-mode-badge"]', timeout=5000)
                assert "纯动作模式" in page.locator('[data-testid="dialogue-mode-badge"]').inner_text()

                page.click("#btnSettings")
                page.wait_for_selector("#dialogueConfigCard", timeout=5000)
                page.check('[data-testid="dialogue-enabled-toggle"]')
                page.fill("#dialogueBaseUrlInput", state["llm_url"])
                page.fill("#dialogueModelInput", "mock-gpt")
                page.fill("#dialogueApiKeyInput", secret)
                page.fill("#dialogueSystemPromptInput", "Keep it short.")

                page.click("#btnDialogueTest")
                page.wait_for_function("() => (document.getElementById('dialogueStatusText')?.textContent || '').includes('OK')", timeout=5000)

                page.click("#btnDialogueSave")
                page.wait_for_function(
                    "() => (document.querySelector('[data-testid=\"dialogue-mode-badge\"]')?.textContent || '').includes('AI 对话')",
                    timeout=5000,
                )
                # Plaintext secret must never linger in DOM input or localStorage.
                assert page.input_value("#dialogueApiKeyInput") == ""
                assert page.locator("#dialogueKeyHint").is_visible()
                assert secret not in page.evaluate("() => JSON.stringify(Object.entries(localStorage))")

                # Close drawer, then switch language to EN and verify badges update.
                page.click("#btnDrawerClose")
                page.click("#btnLang")
                page.wait_for_function("() => document.documentElement.lang === 'en'", timeout=3000)
                assert "Action + AI Chat" in page.locator('[data-testid="dialogue-mode-badge"]').inner_text()

                badge = page.locator("#routeSourceBadge")
                for kind, label in (("action", "Action"), ("chat", "AI Chat")):
                    state["loop"].call_soon_threadsafe(state["service"].record_route_kind, kind)
                    page.wait_for_function(
                        "(label) => document.getElementById('routeSourceBadge').textContent === label",
                        arg=label, timeout=5000,
                    )
                    page.reload(wait_until="networkidle")
                    badge.wait_for(state="visible", timeout=5000)
                    assert badge.inner_text() == label
                page.click("#btnLang")
                assert badge.inner_text() == "AI 对话"
                assert secret not in page.content()

                assert page_errors == [], f"pageerrors: {page_errors}"
                assert console_errors == [], f"console.errors: {console_errors}"
            finally:
                browser.close()
    finally:
        state["loop"].call_soon_threadsafe(state["stop"].set)
        thread.join(timeout=10)

@pytest.mark.parametrize("key", ["", "  ", "EMPTY", " empty ", "${LLM_API_KEY:-EMPTY}"])
async def test_local_dialogue_without_authentication(tmp_path, monkeypatch, key):
    monkeypatch.delenv("OVS_CONTROL_API_KEY", raising=False)
    monkeypatch.setenv("OVS_DEBUG_DASHBOARD_BIND", "127.0.0.1")
    server = _StubOpenAIServer()
    await server.start()
    cfg = _make_config(tmp_path, _free_port())
    cfg.metadata["showroom"]["dialogue_enabled"] = True
    cfg.llm_backend = "openai"
    cfg.llm_base_url = server.base_url.removesuffix("/v1") + "/"
    cfg.llm_model = "Qwen/Qwen3.5-4B"
    cfg.llm_api_key = key
    app = ShowroomDirectorApp(cfg)
    dash = DebugDashboardPlugin(app)
    dash.setup()
    await dash.start()
    try:
        assert isinstance(app.llm, OpenAICompatBackend)
        assert app.llm.api_key == ""
        async with aiohttp.ClientSession(f"http://127.0.0.1:{cfg.metadata['dashboard_port']}") as client:
            view = await (await client.get("/api/dialogue/config")).json()
            caps = await (await client.get("/api/console/capabilities")).json()
            assert view["enabled"] and view["configured"]
            assert view["has_api_key"] is False
            assert all(caps["dialogue"][k] == view[k] for k in caps["dialogue"])
            legacy = await (await client.get("/api/llm/config")).json()
            assert legacy["has_api_key"] is False
            probe = await client.post("/api/dialogue/test", json={"base_url": server.base_url + "/"})
            assert (await probe.json())["ok"]
            spoken = []
            await app.showroom_mode.on_user_utterance(_make_mode_ctx(app, spoken), "How are you?")
            assert spoken == [server.reply_text]
            assert server.seen_auth == [None, None]
            assert not (tmp_path / "dialogue_config.json").exists()
    finally:
        await dash.stop()
        await app.llm.aclose()
        await server.stop()


async def test_dialogue_probe_isolation_and_readonly_state(tmp_path, monkeypatch, caplog):
    from ovs_agent.plugins import dialogue_config_api as api

    monkeypatch.delenv("OVS_CONTROL_API_KEY", raising=False)
    monkeypatch.setenv("OVS_DEBUG_DASHBOARD_BIND", "127.0.0.1")
    upstream = _StubOpenAIServer()
    await upstream.start()
    path = tmp_path / "dialogue_config.json"
    path.write_text('{"enabled": false}')
    cfg = _make_config(tmp_path, _free_port(), state_path=path)
    cfg.llm_backend = "openai"
    cfg.llm_base_url = "http://127.0.0.1:8622/v1"
    cfg.metadata["showroom"]["dialogue_enabled"] = True
    secret = "sk-dialogue-secret-test"
    cfg.llm_api_key = secret
    app = ShowroomDirectorApp(cfg)
    assert isinstance(app.llm, OpenAICompatBackend)
    dash = DebugDashboardPlugin(app)
    dash.setup()
    await dash.start()

    def readonly(*args):
        raise PermissionError(secret)

    monkeypatch.setattr(api, "_write_state_0600", readonly)
    try:
        async with aiohttp.ClientSession(f"http://127.0.0.1:{cfg.metadata['dashboard_port']}") as client:
            for url in ("ftp://host", "file:///secret", "http://bad:99999", "http://user@host",
                        "http://[", "http://host/?key=" + secret, "https://host/#fragment"):
                resp = await client.post("/api/dialogue/test", json={"base_url": url})
                assert resp.status == 400
                assert secret not in await resp.text()
            for suffix in ("", "/", "/v1", "/v1/"):
                url = upstream.base_url.removesuffix("/v1") + suffix
                resp = await client.post("/api/dialogue/test", json={"base_url": url})
                assert (await resp.json())["ok"]
            assert upstream.seen_auth == [None] * 4

            async def stalled(*args, **kwargs):
                await asyncio.Event().wait()

            assert api._PROBE_TIMEOUT_S == 5
            with monkeypatch.context() as mp:
                mp.setattr(api, "_PROBE_TIMEOUT_S", 0.05)
                mp.setattr(api.httpx.AsyncClient, "send", stalled)
                response = await client.post("/api/dialogue/test", json={"api_key": secret})
                assert (await response.json())["error"] == "timeout"
            resp = await client.patch("/api/dialogue/config", json={"base_url": upstream.base_url})
            data = await resp.json()
            assert data["ok"] and not data["persisted"] and not data["has_api_key"]
            assert (await (await client.get("/api/dialogue/config")).json())["base_url"] == upstream.base_url

            def fail(*args, **kwargs):
                raise RuntimeError(secret)

            monkeypatch.setattr(api.httpx.AsyncClient, "stream", fail)
            resp = await client.post("/api/dialogue/test", json={"api_key": secret})
            assert not (await resp.json())["ok"]
            assert secret not in await resp.text()
            assert secret not in caplog.text
    finally:
        await dash.stop()
        await app.llm.aclose()
        await upstream.stop()


async def test_retired_client_waits_for_cancelled_turn(tmp_path):
    app = ShowroomDirectorApp(_make_config(tmp_path, _free_port()))
    app.apply_dialogue_runtime_config(enabled=True, base_url="http://localhost:8622")
    old = app.llm
    started = asyncio.Event()
    ctx = _make_mode_ctx(app, [])

    async def blocked(text):
        started.set()
        await asyncio.Event().wait()

    ctx.run_default_dialogue_turn = blocked
    task = asyncio.create_task(app.showroom_mode.on_user_utterance(ctx, "How are you?"))
    await asyncio.wait_for(started.wait(), 2)
    app.apply_dialogue_runtime_config(enabled=False)
    await asyncio.sleep(0)
    assert isinstance(app.llm, NoopLLM)
    assert not old.client.is_closed()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.gather(*app._llm_closers)
    assert old.client.is_closed()
