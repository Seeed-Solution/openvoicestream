"""Offline Headless Chromium smoke gate for the :18000 debug dashboard.

Verifies zero page errors and zero console errors on both:
  1. Generic app (non-showroom)
  2. ShowroomDirectorApp (unpaired, passwordless default)

Lives under agent/tests/ (not tests/e2e/) so offline test runs exercise real
browser execution whenever Chromium is installed.
"""
from __future__ import annotations

import asyncio
import shutil
import threading
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import web
import pytest

from ovs_agent.apps.showroom_director.app import ShowroomDirectorApp
from ovs_agent.config import Config
from ovs_agent.event_bus import EventBus
from ovs_agent.plugins.debug_dashboard import DebugDashboardPlugin
from ovs_agent.state import ConvState


class _FakeSLV:
    def __init__(self) -> None:
        self._ws = None
        self.spoken: list[str] = []

    async def speak(self, text: str, *, conversation: str = "none") -> None:
        self.spoken.append(text)

    async def send_text(self, text: str) -> None:
        self.spoken.append(text)

    async def flush_tts(self) -> None:
        pass

    async def abort(self, **kwargs: Any) -> bool:
        return True

    def is_healthy(self) -> bool:
        return True


class _FakeAudio:
    def __init__(self) -> None:
        self._in_queue = None
        self.is_playing = False

    def arm_for_next_turn(self) -> None:
        pass

    async def stop_playback(self) -> None:
        self.is_playing = False


class _FakeModes:
    def __init__(self) -> None:
        self.current_name = "chat"

    def list_all(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "chat",
                "display_name": "Chat",
                "icon": "💬",
                "description": "Default mode",
                "current": True,
            }
        ]

    def overrides_for(self, name: str) -> dict[str, Any] | None:
        return None


class _GenericStubApp:
    def __init__(self) -> None:
        self.config = Config(
            server_loop=False,
            tools_enabled=False,
            pipeline_mode="always_on",
            metadata={"dashboard_port": 0},
        )
        self.events = EventBus()
        self.audio = _FakeAudio()
        self.slv = _FakeSLV()
        self.modes = _FakeModes()
        self._state = ConvState.LISTENING
        self._slv_reconnect_count = 0


def _make_showroom_config(tmp_path: Path) -> Config:
    return Config(
        server_loop=False,
        tools_enabled=False,
        pipeline_mode="always_on",
        default_mode="showroom",
        metadata={
            "dashboard_port": 0,
            "showroom": {
                "primary_language": "en",
                "dialogue_enabled": False,
                "arm": {
                    "base_url": "",
                    "catalog_sync": False,
                    "state_path": str(tmp_path / "arm_target.json"),
                },
                "actions": {
                    "dance": {"phrases": ["跳舞", "dance"], "start": "Watch me go."},
                },
                "stop_phrases": ["别跳了"],
                "replies": {
                    "ARM_BUSY": "The arm is busy right now.",
                    "ARM_IN_TELEOP": "The arm is in teleoperation mode.",
                    "ARM_OFFLINE": "The arm is offline right now.",
                    "ARM_ESTOP": "The arm is locked.",
                    "unknown": "The arm did not begin that motion.",
                },
                "replies_zh": {
                    "ARM_BUSY": "机械臂正在忙，请稍等一下。",
                    "ARM_IN_TELEOP": "机械臂正在遥操作模式中。",
                    "ARM_OFFLINE": "机械臂目前离线。",
                    "ARM_ESTOP": "机械臂已锁定。",
                    "unknown": "机械臂暂时没有开始动作。",
                },
                "reachy": {"enabled": False},
            },
        },
    )


def _find_chromium_executable() -> str | None:
    for candidate in ("/usr/bin/chromium", "/usr/bin/chromium-browser", "/usr/bin/google-chrome"):
        if Path(candidate).is_file():
            return candidate
    for name in ("chromium", "chromium-browser", "google-chrome"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _start_server_in_thread(factory):
    """Run an aiohttp stub SLV + DebugDashboardPlugin on a dedicated background event loop."""
    ready = threading.Event()
    result: dict[str, Any] = {}
    stop_evt_holder: dict[str, asyncio.Event] = {}
    loop_holder: dict[str, asyncio.AbstractEventLoop] = {}

    async def _start_stub_slv() -> tuple[web.AppRunner, str]:
        async def _speakers(_r: web.Request) -> web.Response:
            return web.json_response({"speakers": [], "model": "stub"})

        async def _tts_runtime(_r: web.Request) -> web.Response:
            return web.json_response({"speaker_id": None, "model": "stub"})

        slv_app = web.Application()
        slv_app.router.add_get("/tts/speakers", _speakers)
        slv_app.router.add_get("/admin/tts/runtime", _tts_runtime)
        runner = web.AppRunner(slv_app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        slv_port = site._server.sockets[0].getsockname()[1]
        return runner, f"http://127.0.0.1:{slv_port}"

    async def _runner() -> None:
        slv_runner, slv_base = await _start_stub_slv()
        app, dashboard = await factory(slv_base)
        port = dashboard._site._server.sockets[0].getsockname()[1]
        stop_evt = asyncio.Event()
        stop_evt_holder["evt"] = stop_evt
        result["base_url"] = f"http://127.0.0.1:{port}"
        ready.set()
        await stop_evt.wait()
        await dashboard.stop()
        service = getattr(app, "showroom_service", None)
        if service is not None:
            await service.close()
        await slv_runner.cleanup()

    def _thread_main() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop_holder["loop"] = loop
        try:
            loop.run_until_complete(_runner())
        except BaseException as exc:
            result["error"] = exc
            ready.set()
        finally:
            loop.close()

    t = threading.Thread(target=_thread_main, daemon=True)
    t.start()
    assert ready.wait(timeout=15.0), "dashboard server thread timed out starting"
    if "error" in result:
        raise result["error"]

    def _shutdown() -> None:
        loop = loop_holder["loop"]
        evt = stop_evt_holder["evt"]
        loop.call_soon_threadsafe(evt.set)
        t.join(timeout=10.0)

    return result["base_url"], _shutdown


def _launch_chromium(playwright_obj):
    exe = _find_chromium_executable()
    launch_kwargs: dict[str, Any] = {"headless": True, "args": ["--no-sandbox"]}
    if exe:
        launch_kwargs["executable_path"] = exe
    return playwright_obj.chromium.launch(**launch_kwargs)


def _run_browser_checks(base_url: str, *, expect_showroom: bool) -> None:
    pw_mod = pytest.importorskip("playwright.sync_api", reason="playwright not installed")
    with pw_mod.sync_playwright() as p:
        try:
            browser = _launch_chromium(p)
        except Exception as exc:
            pytest.skip(f"Chromium unavailable in this environment: {exc}")
        try:
            context = browser.new_context()
            page = context.new_page()
            page_errors: list[str] = []
            console_errors: list[str] = []
            http_errors: list[str] = []
            http_401s: list[str] = []

            page.on("pageerror", lambda err: page_errors.append(str(err)))
            page.on(
                "console",
                lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
            )
            page.on(
                "response",
                lambda resp: (
                    http_errors.append(f"{resp.status} {resp.url}")
                    if resp.status >= 400
                    else None,
                    http_401s.append(f"{resp.status} {resp.url}")
                    if resp.status == 401
                    else None,
                ),
            )

            if expect_showroom:
                # ShowroomDirectorApp defaults `/` to generic `/console` with `action_bridge` extension.
                page.goto(base_url + "/", wait_until="networkidle")
                assert page.locator("#authOverlay").count() == 0
                assert page.locator("#changePwModal").count() == 0
                assert page.locator("#statePill").is_visible()
                page.wait_for_selector('[data-testid="ab-header-badge"]', timeout=5000)
                page.wait_for_selector('[data-testid="ab-side-panel"]', timeout=5000)
                assert page.locator('[data-testid="ab-onboarding"]').is_visible()

                # Open settings drawer and verify the Action Bridge tab is mounted alongside core tabs.
                page.locator("#btnSettings").click()
                page.wait_for_selector("#settingsDrawer:not(.hidden)", timeout=5000)
                assert page.locator("#tabBtn-ext-action_bridge").is_visible()

                # `/debug` still serves the pure legacy dashboard without showroom hardcoding.
                page.goto(base_url + "/debug", wait_until="networkidle")
                assert page.locator("#toolbar").is_visible()
                assert page.locator("#showroomSection").count() == 0
                assert page.locator("#statePill").is_visible()
            else:
                page.goto(base_url + "/", wait_until="networkidle")

                # No login overlay
                assert page.locator("#authOverlay").count() == 0
                assert page.locator("#changePwModal").count() == 0
                assert page.locator("#statePill").is_visible()
                assert page.locator("#showroomSection").count() == 0

                # Wait for WS snapshot to replace static HTML default "IDLE"
                page.wait_for_function(
                    "() => (document.getElementById('stateText')?.textContent || '').trim().toUpperCase() !== 'IDLE'",
                    timeout=5000,
                )
                state_label = page.locator("#stateText").inner_text().strip()
                assert state_label.upper() != "IDLE"
                assert state_label in ("LISTENING", "聆听中"), f"unexpected #stateText: {state_label!r}"

            assert page_errors == [], f"pageerror(s): {page_errors}"
            assert console_errors == [], f"console.error(s): {console_errors} http_errors={http_errors}"
            assert http_401s == [], f"unexpected 401 response(s): {http_401s}"
        finally:
            browser.close()


def test_generic_app_dashboard_browser_smoke(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OVS_CONTROL_API_KEY", raising=False)
    monkeypatch.setenv("OVS_DEBUG_DASHBOARD_BIND", "127.0.0.1")

    async def _factory(slv_base: str):
        app = _GenericStubApp()
        app.config.slv_url = slv_base.replace("http://", "ws://", 1) + "/v2v/stream"
        dashboard = DebugDashboardPlugin(app)
        assert dashboard.setup() is True
        dashboard._port = 0
        await dashboard.start()
        return app, dashboard

    base_url, shutdown = _start_server_in_thread(_factory)
    try:
        _run_browser_checks(base_url, expect_showroom=False)
    finally:
        shutdown()


def test_showroom_app_dashboard_browser_smoke(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("OVS_AGENT_SERVER_LOOP", "0")
    monkeypatch.delenv("OVS_CONTROL_API_KEY", raising=False)
    monkeypatch.delenv("REBOT_TRIGGER_TOKEN", raising=False)
    monkeypatch.setenv("OVS_DEBUG_DASHBOARD_BIND", "127.0.0.1")

    async def _factory(slv_base: str):
        cfg = _make_showroom_config(tmp_path)
        cfg.slv_url = slv_base.replace("http://", "ws://", 1) + "/v2v/stream"
        app = ShowroomDirectorApp(cfg)
        app.slv = _FakeSLV()
        app.audio = _FakeAudio()
        app._state = ConvState.LISTENING
        await app.modes.start("showroom")
        dashboard = next(
            (p for p in app.plugins if isinstance(p, DebugDashboardPlugin)),
            None,
        )
        if dashboard is None:
            dashboard = DebugDashboardPlugin(app)
            dashboard.setup()
        dashboard._port = 0
        await dashboard.start()
        return app, dashboard

    base_url, shutdown = _start_server_in_thread(_factory)
    try:
        _run_browser_checks(base_url, expect_showroom=True)
    finally:
        shutdown()
