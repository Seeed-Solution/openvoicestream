"""Real Headless Chromium E2E test for the generic `action_bridge` console extension.

Lives under agent/tests/ (not tests/e2e/) so offline CI/local runs execute full
browser verification against ShowroomDirectorApp + a mock external action service.
"""
from __future__ import annotations

import asyncio
import json
import threading
import uuid
from pathlib import Path
from typing import Any

from aiohttp import web
import pytest

from ._browser_helpers import sync_launch_chromium

from ovs_agent.apps.showroom_director.app import ShowroomDirectorApp
from ovs_agent.config import Config
from ovs_agent.plugins.debug_dashboard import DebugDashboardPlugin
from ovs_agent.state import ConvState
from ovs_agent.slv_client import ASRFinal, CLIENT_ASR_EOS, CLIENT_TEXT, CLIENT_TTS_FLUSH

_MOCK_ARM_TOKEN = "mock-action-bridge-secret-9876"


class _FakeAudio:
    def __init__(self) -> None:
        self._in_queue = None
        self.is_playing = False

    def arm_for_next_turn(self) -> None:
        pass

    async def stop_playback(self) -> None:
        self.is_playing = False

    def device_status(self) -> dict[str, Any]:
        return {
            "input": {
                "configured": "auto",
                "resolved_name": "mock-mic",
                "sample_rate": 16000,
                "active": True,
            },
            "output": {
                "configured": "auto",
                "resolved_name": "mock-spk",
                "sample_rate": 24000,
                "active": True,
            },
        }


def _make_showroom_config(tmp_path: Path) -> Config:
    return Config(
        server_loop=False,
        tools_enabled=False,
        pipeline_mode="always_on",
        default_mode="showroom",
        metadata={
            "dashboard_port": 0,
            "showroom": {
                "primary_language": "zh",
                "dialogue_enabled": False,
                "arm": {
                    "base_url": "",
                    "catalog_sync": True,
                    "state_path": str(tmp_path / "arm_target.json"),
                },
                "actions": {
                    "dance": {"phrases": ["跳舞", "dance"], "start": "好的，开始演示。"},
                },
                "stop_phrases": ["别跳了", "停止"],
                "replies": {
                    "ARM_BUSY": "The action service is busy right now.",
                    "ARM_IN_TELEOP": "The service is in teleoperation mode.",
                    "ARM_OFFLINE": "The action service is offline right now.",
                    "ARM_ESTOP": "The service is locked.",
                    "unknown": "The action did not start.",
                },
                "replies_zh": {
                    "ARM_BUSY": "外部服务正在忙，请稍候。",
                    "ARM_IN_TELEOP": "外部服务正在遥操作模式中。",
                    "ARM_OFFLINE": "外部服务目前离线。",
                    "ARM_ESTOP": "外部服务已锁定。",
                    "unknown": "外部服务暂时没有开始动作。",
                },
                "reachy": {"enabled": False},
            },
        },
    )


def _start_stack(tmp_path: Path):
    """Run mock external action service + stub SLV + ShowroomDirectorApp on a background loop."""
    ready = threading.Event()
    state: dict[str, Any] = {
        "triggers": [],
        "stops": [],
        "catalog_auth": [],
        "run_status": "running",
    }
    stop_holder: dict[str, asyncio.Event] = {}
    loop_holder: dict[str, asyncio.AbstractEventLoop] = {}

    async def _run_stack() -> None:
        # 1. Mock external action service (Bearer token protected)
        def _check_auth(req: web.Request) -> bool:
            auth = req.headers.get("Authorization", "")
            return auth == f"Bearer {_MOCK_ARM_TOKEN}"

        async def _catalog(req: web.Request) -> web.Response:
            state["catalog_auth"].append(req.headers.get("Authorization"))
            if not _check_auth(req):
                return web.json_response({"ok": False, "code": "UNAUTHORIZED"}, status=401)
            return web.json_response(
                {
                    "schema_version": "1",
                    "revision": "rev-e2e-1",
                    "actions": [
                        {
                            "key": "dance",
                            "invocation": {
                                "phrases": ["跳舞", "dance"],
                                "objects": [],
                                "start": "好的，开始演示。",
                            },
                        },
                        {
                            "key": "lift",
                            "invocation": {
                                "phrases": ["抬起", "lift"],
                                "objects": [],
                                "start": "正在执行第一项。",
                            },
                        },
                        {
                            "key": "tap",
                            "invocation": {
                                "phrases": ["轻拍", "tap"],
                                "objects": [],
                                "start": "正在执行第二项。",
                            },
                        },
                        *[
                            {
                                "key": f"preset_{n:02}",
                                "invocation": {"phrases": [f"sequence number {n:02}"],
                                               "objects": [], "start": "Ready"},
                            }
                            for n in range(15)
                        ],
                        {
                            "key": "bad_short",
                            "invocation": {
                                "phrases": ["x"],
                                "objects": [],
                                "start": "",
                            },
                        },
                    ],
                },
                status=200,
            )

        async def _trigger(req: web.Request) -> web.Response:
            if not _check_auth(req):
                return web.json_response({"ok": False, "code": "UNAUTHORIZED"}, status=401)
            body = await req.json()
            state["triggers"].append(body)
            run_id = f"run-{uuid.uuid4().hex[:8]}"
            return web.json_response(
                {"ok": True, "status": "running", "run_id": run_id, "action": body.get("action")},
                status=202,
            )

        async def _runs(req: web.Request) -> web.Response:
            if not _check_auth(req):
                return web.json_response({"ok": False, "code": "UNAUTHORIZED"}, status=401)
            return web.json_response(
                {"ok": True, "run_id": req.match_info["run_id"], "status": state["run_status"]},
                status=200,
            )

        async def _stop(req: web.Request) -> web.Response:
            if not _check_auth(req):
                return web.json_response({"ok": False, "code": "UNAUTHORIZED"}, status=401)
            state["stops"].append({"path": req.path})
            return web.json_response({"ok": True, "stopped": True}, status=200)

        arm_app = web.Application()
        arm_app.router.add_get("/api/catalog", _catalog)
        arm_app.router.add_post("/api/trigger", _trigger)
        arm_app.router.add_get("/api/runs/{run_id}", _runs)
        arm_app.router.add_post("/api/actions/stop", _stop)
        arm_runner = web.AppRunner(arm_app)
        await arm_runner.setup()
        arm_site = web.TCPSite(arm_runner, "127.0.0.1", 0)
        await arm_site.start()
        arm_port = arm_site._server.sockets[0].getsockname()[1]
        state["arm_url"] = f"http://127.0.0.1:{arm_port}"

        # 2. Stub SLV for TTS endpoints
        async def _speakers(_r: web.Request) -> web.Response:
            return web.json_response({"speakers": [], "model": "stub"})

        async def _tts_runtime(_r: web.Request) -> web.Response:
            return web.json_response({"speaker_id": None, "model": "stub"})

        tts_flushed = asyncio.Event()
        spoken = []
        inbound_pcm = bytearray()

        async def speech_ws(req):
            socket = web.WebSocketResponse()
            await socket.prepare(req)
            async for message in socket:
                if message.type == web.WSMsgType.BINARY:
                    inbound_pcm.extend(message.data)
                    continue
                frame = json.loads(message.data)
                if frame["type"] == "config":
                    state["speech_config"] = frame
                elif frame["type"] == CLIENT_ASR_EOS:
                    await socket.send_json({
                        "type": "asr_final", "text": "你好，小哥，抬起", "session_complete": False,
                    })
                elif frame["type"] == CLIENT_TEXT:
                    spoken.append(frame["text"])
                elif frame["type"] == CLIENT_TTS_FLUSH:
                    tts_flushed.set()
            return socket

        slv_app = web.Application()
        slv_app.router.add_get("/v2v/stream", speech_ws)
        slv_app.router.add_get("/tts/speakers", _speakers)
        slv_app.router.add_get("/admin/tts/runtime", _tts_runtime)
        slv_runner = web.AppRunner(slv_app)
        await slv_runner.setup()
        slv_site = web.TCPSite(slv_runner, "127.0.0.1", 0)
        await slv_site.start()
        slv_port = slv_site._server.sockets[0].getsockname()[1]

        # 3. ShowroomDirectorApp + DebugDashboardPlugin (Console default view)
        cfg = _make_showroom_config(tmp_path)
        cfg.pipeline_mode = "wake_word"
        cfg.client_vad_backend = "energy"
        cfg.realtime_protocol_version = 1
        cfg.metadata["wake_tone"] = {"hz": 0}
        cfg.slv_config["asr_language"] = "en"
        cfg.metadata["wakeword"] = {
            "backend": "asr", "phrases": ["你好小哥", "Hey Jarvis"],
            "state_path": str(tmp_path / "wake.json"),
        }
        cfg.slv_url = f"ws://127.0.0.1:{slv_port}/v2v/stream"
        app = ShowroomDirectorApp(cfg)
        assert app.slv.config["asr_language"] == "auto"

        app.audio = _FakeAudio()
        app._state = ConvState.IDLE
        await app.modes.start("showroom")

        dashboard = next((p for p in app.plugins if isinstance(p, DebugDashboardPlugin)), None)
        if dashboard is None:
            dashboard = DebugDashboardPlugin(app)
            dashboard.setup()
        dashboard._port = 0
        await dashboard.start()
        port = dashboard._site._server.sockets[0].getsockname()[1]
        state["base_url"] = f"http://127.0.0.1:{port}"

        loop = asyncio.get_running_loop()
        state["connect"] = lambda: asyncio.run_coroutine_threadsafe(app.slv.connect(), loop)

        async def voice_turn() -> list[str]:
            app._state = ConvState.SLEEPING
            chunk_size = 3200
            voice = (5000).to_bytes(2, "little") * 1600
            tail = bytes(chunk_size)
            frames = [voice, voice, voice] + [tail] * 5

            async def capture():
                for frame in frames:
                    yield frame

            app.audio.chunk_ms = 100
            app.audio.start_capture = capture
            await app._mic_pump()
            async for event in app.slv.events():
                if isinstance(event, ASRFinal):
                    await app._dispatch_one(event)
                    break
            if app._llm_turn_task is not None:
                await app._llm_turn_task
            await asyncio.wait_for(tts_flushed.wait(), 3)
            assert inbound_pcm == b"".join(frames)
            cfg = state["speech_config"]
            assert cfg["asr_language"] == "auto"
            hints = cfg["asr_context"].split(", ")
            assert {"抬起", "轻拍", "你好小哥"} <= set(hints)
            assert "x" not in hints
            return spoken

        state["voice_turn"] = lambda: asyncio.run_coroutine_threadsafe(voice_turn(), loop)
        evt = asyncio.Event()
        stop_holder["evt"] = evt
        ready.set()
        await evt.wait()

        await dashboard.stop()
        await app.slv.close()
        await app.catalog_sync.stop()
        await app.showroom_service.close()
        await slv_runner.cleanup()
        await arm_runner.cleanup()

    def _thread_main() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop_holder["loop"] = loop
        try:
            loop.run_until_complete(_run_stack())
        except BaseException as exc:
            state["error"] = exc
            ready.set()
        finally:
            loop.close()

    t = threading.Thread(target=_thread_main, daemon=True)
    t.start()
    assert ready.wait(timeout=15.0), "E2E stack failed to start within 15s"
    if "error" in state:
        raise state["error"]

    def _shutdown() -> None:
        loop_holder["loop"].call_soon_threadsafe(stop_holder["evt"].set)
        t.join(timeout=10.0)

    return state, _shutdown


@pytest.mark.parametrize("input_path", ["button", "voice"])
def test_action_bridge_full_browser_e2e(
    input_path: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    pw_mod = pytest.importorskip("playwright.sync_api", reason="playwright not installed")
    monkeypatch.setenv("OVS_AGENT_SERVER_LOOP", "0")
    monkeypatch.delenv("OVS_CONTROL_API_KEY", raising=False)
    monkeypatch.delenv("REBOT_TRIGGER_TOKEN", raising=False)
    monkeypatch.setenv("OVS_DEBUG_DASHBOARD_BIND", "127.0.0.1")

    state, shutdown = _start_stack(tmp_path)
    try:
        base_url = state["base_url"]
        arm_url = state["arm_url"]
        with pw_mod.sync_playwright() as p:
            browser = sync_launch_chromium(p, args=["--no-sandbox"])
            try:
                page = browser.new_page(viewport={"width": 1280, "height": 860})
                page_errors: list[str] = []
                console_errors: list[str] = []
                page.on("pageerror", lambda err: page_errors.append(str(err)))
                page.on(
                    "console",
                    lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
                )

                # Slow responses must not allow bursty WS refreshes to overlap.
                page.add_init_script("""
                  const nativeFetch = window.fetch;
                  window.statusPeak = 0;
                  let active = 0;
                  window.fetch = async (...args) => {
                    if (args[0] !== "/api/showroom/status") return nativeFetch(...args);
                    window.statusPeak = Math.max(++active, window.statusPeak);
                    try {
                      await new Promise(resolve => setTimeout(resolve, 300));
                      return await nativeFetch(...args);
                    } finally {
                      active--;
                    }
                  };
                """)
                # 1. Open `/` — defaults to /console with unpaired header badge & 3-step onboarding.
                page.goto(base_url + "/", wait_until="networkidle")
                page.wait_for_selector('[data-testid="ab-header-badge"]', timeout=5000)
                page.wait_for_selector('[data-testid="ab-onboarding"]', timeout=5000)
                assert "未配对" in page.locator('[data-testid="ab-header-badge"]').inner_text()
                assert page.locator('[data-testid="ab-onboarding"] .ab-step').count() == 3
                assert page.locator("#abServiceUrl").is_hidden()

                # 2. Click badge -> pairing tab -> test connection -> save pairing.
                page.click('[data-testid="ab-header-badge"]')
                page.wait_for_selector("#pane-ext-action_bridge.active", timeout=5000)
                page.fill("#abServiceUrl", arm_url)
                page.fill("#abServiceToken", _MOCK_ARM_TOKEN)
                page.click('[data-testid="ab-btn-test"]')
                page.wait_for_selector(".ab-feedback.is-ok", timeout=5000)
                assert "19" in page.locator(".ab-feedback").inner_text()

                page.click('[data-testid="ab-btn-save"]')
                page.wait_for_selector('[data-testid="ab-actions-grid"]', timeout=5000)
                # Rejected action must be surfaced in the sync status box.
                page.wait_for_selector(".ab-rejected-item", timeout=5000)
                assert "bad_short" in page.locator(".ab-rejected-list").inner_text()

                # No plaintext access token leaked anywhere in DOM or Web Storage.
                assert _MOCK_ARM_TOKEN not in page.content()
                ls_dump = page.evaluate("JSON.stringify(localStorage)")
                ss_dump = page.evaluate("JSON.stringify(sessionStorage)")
                assert _MOCK_ARM_TOKEN not in ls_dump
                assert _MOCK_ARM_TOKEN not in ss_dump
                assert page.locator("#abServiceToken").input_value() == ""
                assert page.locator("#abClearToken").is_visible()

                # Close drawer, verify top badge & scalable catalog rows (dance / lift / tap).
                page.click("#btnDrawerClose")
                badge_text = page.locator('[data-testid="ab-header-badge"]').inner_text()
                assert "已连接" in badge_text and "18" in badge_text
                page.wait_for_selector("#pipeExtRow:not(.hidden)", timeout=5000)
                for action_key in ("dance", "lift", "tap"):
                    loc = page.locator(f'.ab-action-card[data-action-key="{action_key}"]')
                    assert loc.is_visible()
                    assert loc.is_disabled()

                # Search filter narrows visible rows and resets cleanly.
                page.fill('[data-testid="ab-search-input"]', "lift")
                assert page.locator('.ab-action-card[data-action-key="lift"]').is_visible()
                assert page.locator('.ab-action-card[data-action-key="dance"]').count() == 0
                page.fill('[data-testid="ab-search-input"]', "")
                assert page.locator('.ab-action-card[data-action-key="dance"]').is_visible()

                assert page.locator(".ab-action-card:disabled").count() == 18
                page.locator('[data-action-key="dance"]').dispatch_event("click")
                page.fill("#abSearchInput", "NUMBER 14")
                assert page.locator(".ab-action-card").count() == 1
                assert page.locator('[data-action-key="preset_14"]').is_disabled()
                page.check("#abUnlockManual")
                page.click("#btnLang")
                assert page.input_value("#abSearchInput") == "NUMBER 14"
                assert page.is_checked("#abUnlockManual")
                assert page.locator('[data-action-key="preset_14"]').is_enabled()
                assert "Connected" in page.inner_text("#pipeExtBadge")
                page.focus("#abSearchInput")
                page.evaluate("window.originalSearch = document.activeElement")
                with page.expect_response("**/api/showroom/status", timeout=7000):
                    pass
                page.wait_for_function("document.activeElement === window.originalSearch")
                assert page.is_checked("#abUnlockManual")
                page.click("#btnLang")
                page.uncheck("#abUnlockManual")
                page.fill("#abSearchInput", "")

                # 3. Exercise both entry points independently against a loopback catalog.
                assert state["triggers"] == []
                # Pair first so the handshake includes the validated dynamic catalog.
                state["connect"]().result(timeout=5)
                if input_path == "voice":
                    assert state["voice_turn"]().result(timeout=5) == ["正在执行第一项。"]
                    expected = "lift"
                else:
                    page.check('[data-testid="ab-manual-unlock"]')
                    assert page.locator('.ab-action-card[data-action-key="dance"]').is_enabled()
                    page.click('.ab-action-card[data-action-key="dance"]')
                    expected = "dance"
                page.wait_for_function(
                    "(key) => document.getElementById('outcomeTag')?.textContent.includes(key)",
                    arg=expected, timeout=5000,
                )
                assert [t["action"] for t in state["triggers"]] == [expected]

                page.wait_for_selector("#routeSourceBadge.route-action", timeout=5000)
                bar = page.locator('[data-testid="ab-exec-bar"]')
                page.wait_for_selector(".ab-exec-bar.is-running")
                assert expected in bar.inner_text()
                assert page.evaluate("window.statusPeak") == 1
                page.reload(wait_until="networkidle")
                page.wait_for_selector("#routeSourceBadge.route-action", timeout=5000)
                assert len(state["triggers"]) == 1
                page.wait_for_selector(".ab-exec-bar.is-running")
                assert not page.is_checked("#abUnlockManual")
                if input_path == "voice":
                    state["run_status"] = "completed"
                    page.wait_for_selector(".ab-exec-bar:not(.is-running)", timeout=7000)
                    assert "空闲" in bar.inner_text()

                # 4. Click red stop button -> mock receives POST /api/actions/stop.
                with page.expect_response(
                    lambda r: r.url.endswith("/api/showroom/stop") and r.request.method == "POST"
                ) as response:
                    page.click('[data-testid="ab-stop-btn"]')
                assert response.value.status == 200
                assert response.value.json()["ok"] is True
                page.wait_for_function(
                    "() => (document.getElementById('outcomeTag')?.textContent || '').includes('停止')",
                    timeout=5000,
                )
                assert "空闲" in bar.inner_text()
                assert state["stops"] == [{"path": "/api/actions/stop"}]

                # 5. Toggle dark theme & EN language -> verify both apply with zero errors.
                page.click("#btnTheme")
                assert page.evaluate("document.documentElement.dataset.theme") == "dark"
                page.click("#btnLang")
                page.wait_for_function("() => document.documentElement.lang === 'en'", timeout=3000)
                assert "Stop Action" in page.locator('[data-testid="ab-stop-btn"]').inner_text()
                assert "Connected" in page.locator('[data-testid="ab-header-badge"]').inner_text()

                # 6. Disconnect -> restores unpaired 3-step onboarding card.
                page.click('[data-testid="ab-header-badge"]')
                page.wait_for_selector("#pane-ext-action_bridge.active", timeout=5000)
                page.click('[data-testid="ab-btn-disconnect"]')
                page.wait_for_selector('[data-testid="ab-onboarding"]', timeout=5000)
                assert "Unpaired" in page.locator('[data-testid="ab-header-badge"]').inner_text()

                # 7. Visit `/debug` -> clean legacy dashboard.html loads with zero errors.
                page.goto(base_url + "/debug", wait_until="networkidle")
                page.wait_for_selector("#toolbar", timeout=5000)
                assert page.locator("#showroomSection").count() == 0

                assert page_errors == [], f"pageerrors: {page_errors}"
                assert console_errors == [], f"console.errors: {console_errors}"
            finally:
                browser.close()
    finally:
        shutdown()
