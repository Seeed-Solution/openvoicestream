"""Tests for generic 3-tier acoustic profile presets, hot-apply, persistence, API, and console UI."""
from __future__ import annotations

import json
import stat
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import aiohttp
import pytest

from ovs_agent.event_bus import EventBus
from ovs_agent.plugins.acoustic_profile import (
    ACOUSTIC_PROFILES,
    apply_acoustic_profile,
    infer_acoustic_profile,
    restore_acoustic_profile,
)
from ovs_agent.plugins.debug_dashboard import DebugDashboardPlugin
from ovs_agent.plugins.doa_lock import DoaLockPlugin
from ovs_agent.wake_sources.asr_wake import AsrWakeSource


class _FakeXvfClient:
    def __init__(self, *, fail_write: bool = False) -> None:
        self.fail_write = fail_write
        self.writes: list[float] = []
        self.gain: float = 16.0

    def set_agc_max_gain(self, max_gain: float) -> bool:
        if self.fail_write:
            raise OSError("usb disconnected")
        self.writes.append(max_gain)
        self.gain = max_gain
        return True

    def read_agc_max_gain(self) -> float:
        return self.gain


def _mk_app(port: int, state_path: Path, *, client=None, pipeline_mode: str = "wake_word"):  # noqa: ANN001
    cfg = SimpleNamespace(
        pipeline_mode=pipeline_mode,
        energy_gate_open_rms=0.038,
        sleep_timeout_s=20.0,
        slv_config={"asr_language": "auto"},
        metadata={
            "dashboard_port": port,
            "dashboard_default_view": "console",
            "acoustic_profile_state_path": str(state_path),
            "wakeword": {"min_rms": 0.038},
        },
        _source_path=None,
    )
    app = MagicMock()
    app.name = "AcousticTestApp"
    app.config = cfg
    app.events = EventBus()
    app.audio = SimpleNamespace(_in_queue=None, _out_queue=None)
    app.slv = SimpleNamespace(_ws=None, ws_url=None)
    app.modes = None
    app.has_llm = False
    app.has_modes = False
    app.has_tts = False
    app.dashboard_default_view = "console"
    app.dashboard_auth_all_routes = False
    asr_wake = AsrWakeSource(app, phrases=("Hey Jarvis",), min_rms=0.038)
    doa = DoaLockPlugin(app, enabled=True, tolerance_deg=25.0, agc_max_gain=12.0, client=client)
    if client is not None:
        doa.available = True
    app.plugins = [asr_wake, doa]
    return app, asr_wake, doa


def test_apply_acoustic_profiles_and_usb_fail_open(tmp_path: Path, monkeypatch):
    client = _FakeXvfClient()
    app, asr_wake, doa = _mk_app(18901, tmp_path / "ap.json", client=client)

    for name in ("quiet", "normal", "noisy"):
        snap = apply_acoustic_profile(app, name)
        preset = ACOUSTIC_PROFILES[name]
        assert snap["profile"] == name
        assert app.config.energy_gate_open_rms == preset["energy_gate_open_rms"]
        assert app.config.sleep_timeout_s == preset["sleep_timeout_s"]
        assert app.config.metadata["wakeword"]["min_rms"] == preset["min_rms"]
        assert asr_wake.min_rms == preset["min_rms"]
        assert doa.tolerance_deg == preset["doa_tolerance_deg"]
        assert doa.agc_max_gain == preset["agc_max_gain"]
        assert client.writes[-1] == preset["agc_max_gain"]
        assert snap["active"]["agc_max_gain"] == preset["agc_max_gain"]

    # USB write error degrades cleanly without raising.
    client.fail_write = True
    snap_err = apply_acoustic_profile(app, "quiet")
    assert snap_err["profile"] == "quiet"
    assert asr_wake.min_rms == ACOUSTIC_PROFILES["quiet"]["min_rms"]
    assert doa.tolerance_deg == ACOUSTIC_PROFILES["quiet"]["doa_tolerance_deg"]

    # No-hardware DOA plugin also fail-opens cleanly.
    app_hwless, asr_hwless, doa_hwless = _mk_app(18902, tmp_path / "ap2.json", client=None)
    snap_hwless = apply_acoustic_profile(app_hwless, "noisy")
    assert snap_hwless["profile"] == "noisy"
    assert asr_hwless.min_rms == 0.065
    assert doa_hwless.tolerance_deg == 18.0
    assert doa_hwless.agc_max_gain == 6.0

    # Invalid name raises ValueError.
    with pytest.raises(ValueError):
        apply_acoustic_profile(app_hwless, "extreme")

    # Env fallback + numeric inference fallback.
    monkeypatch.setenv("ACOUSTIC_PROFILE", "quiet")
    app_env, asr_env, _ = _mk_app(18903, tmp_path / "missing.json", client=None)
    assert restore_acoustic_profile(app_env) == "quiet"
    assert asr_env.min_rms == 0.020

    monkeypatch.delenv("ACOUSTIC_PROFILE", raising=False)
    app_inf, asr_inf, doa_inf = _mk_app(18904, tmp_path / "missing2.json", client=None)
    app_inf.config.energy_gate_open_rms = 0.064
    asr_inf.min_rms = 0.064
    doa_inf.tolerance_deg = 19.0
    doa_inf.agc_max_gain = 6.5
    assert infer_acoustic_profile(app_inf) == "noisy"
    monkeypatch.setenv("ACOUSTIC_PROFILE", "${ACOUSTIC_PROFILE:-normal}")
    assert restore_acoustic_profile(app_inf) == "noisy"
    assert app_inf.config.energy_gate_open_rms == 0.064
    assert asr_inf.min_rms == 0.064
    assert doa_inf.tolerance_deg == 19.0
    assert doa_inf.agc_max_gain == 6.5
    assert not (tmp_path / "missing2.json").exists()


@pytest.mark.asyncio
async def test_acoustic_profile_rest_api_auth_persist_and_broadcast(unused_tcp_port, tmp_path: Path, monkeypatch):
    state_path = tmp_path / "state" / "acoustic_profile.json"
    client = _FakeXvfClient()
    app, asr_wake, doa = _mk_app(unused_tcp_port, state_path, client=client)
    plugin = DebugDashboardPlugin(app)
    assert plugin.setup() is True
    await plugin.start()
    base = f"http://127.0.0.1:{unused_tcp_port}"
    try:
        async with aiohttp.ClientSession() as s:
            r_get = await s.get(base + "/api/audio/acoustic-profile")
            assert r_get.status == 200
            body = await r_get.json()
            assert body["profile"] == "normal"
            assert set(body["presets"]) == {"quiet", "normal", "noisy"}

            r_caps = await s.get(base + "/api/console/capabilities")
            assert r_caps.status == 200
            assert (await r_caps.json())["acoustic_profile"]["profile"] == "normal"

            for bad in ({}, {"profile": "loud"}, {"profile": 123}, ["noisy"]):
                r_bad = await s.patch(base + "/api/audio/acoustic-profile", json=bad)
                assert r_bad.status == 400

            r_cors = await s.patch(
                base + "/api/audio/acoustic-profile",
                json={"profile": "noisy"},
                headers={"Origin": "http://evil.example"},
            )
            assert r_cors.status == 403

            async with s.ws_connect(base + "/ws") as ws:
                await ws.receive_json(timeout=2.0)
                r_ok = await s.patch(base + "/api/audio/acoustic-profile", json={"profile": "noisy"})
                assert r_ok.status == 200
                ok_body = await r_ok.json()
                assert ok_body["profile"] == "noisy"
                assert ok_body["persisted"] is True
                assert asr_wake.min_rms == 0.065
                assert doa.tolerance_deg == 18.0
                assert client.writes[-1] == 6.0

                assert state_path.is_file()
                assert stat.S_IMODE(state_path.stat().st_mode) == 0o600
                assert json.loads(state_path.read_text(encoding="utf-8")) == {"profile": "noisy"}

                got = None
                for _ in range(10):
                    msg = await ws.receive(timeout=2.0)
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        continue
                    payload = json.loads(msg.data)
                    if payload.get("event") == "on_acoustic_profile_change":
                        got = payload["data"]
                        break
                assert got is not None and got["profile"] == "noisy"

            # Optional OVS_CONTROL_API_KEY gates PATCH.
            monkeypatch.setenv("OVS_CONTROL_API_KEY", "test-acoustic-key")
            r_unauth = await s.patch(base + "/api/audio/acoustic-profile", json={"profile": "quiet"})
            assert r_unauth.status == 401
            r_auth = await s.patch(
                base + "/api/audio/acoustic-profile",
                json={"profile": "quiet"},
                headers={"X-OVS-Control-Token": "test-acoustic-key"},
            )
            assert r_auth.status == 200
            assert (await r_auth.json())["profile"] == "quiet"
    finally:
        await plugin.stop()

    # Restart simulation restores persisted preset ("quiet").
    app2, asr_wake2, doa2 = _mk_app(unused_tcp_port, state_path, client=_FakeXvfClient())
    plugin2 = DebugDashboardPlugin(app2)
    assert plugin2.setup() is True
    assert asr_wake2.min_rms == 0.020
    assert doa2.tolerance_deg == 40.0
    assert app2.config.sleep_timeout_s == 30.0


@pytest.mark.asyncio
async def test_console_browser_acoustic_profile_switch_and_reload(unused_tcp_port, tmp_path: Path):
    pw = pytest.importorskip("playwright.async_api", reason="playwright not installed")
    from tests._browser_helpers import async_launch_chromium

    state_path = tmp_path / "acoustic_browser.json"
    app, asr_wake, doa = _mk_app(unused_tcp_port, state_path, client=_FakeXvfClient())
    plugin = DebugDashboardPlugin(app)
    assert plugin.setup() is True
    await plugin.start()
    base = f"http://127.0.0.1:{unused_tcp_port}"
    try:
        async with pw.async_playwright() as p:
            browser = await async_launch_chromium(p)
            page = await browser.new_page()
            pageerrors: list[str] = []
            console_errors: list[str] = []
            page.on("pageerror", lambda e: pageerrors.append(str(e)))
            page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)

            await page.goto(base + "/console", wait_until="networkidle")
            await page.click("#btnSettings")
            await page.wait_for_selector("#acousticProfileGroup", state="visible")

            assert await page.get_attribute('.seg-btn[data-acoustic-profile="normal"]', "aria-checked") == "true"
            summary_normal = await page.inner_text("#acousticProfileSummary")
            assert "0.038" in summary_normal and "12x" in summary_normal and "25" in summary_normal

            async with page.expect_response(lambda r: r.url.endswith("/api/audio/acoustic-profile") and r.request.method == "PATCH") as resp_info:
                await page.click('.seg-btn[data-acoustic-profile="noisy"]')
            resp = await resp_info.value
            assert resp.status == 200
            assert asr_wake.min_rms == 0.065
            assert doa.tolerance_deg == 18.0

            await page.wait_for_function('document.querySelector(\'.seg-btn[data-acoustic-profile="noisy"]\').getAttribute("aria-checked") === "true"')
            summary_noisy = await page.inner_text("#acousticProfileSummary")
            assert "0.065" in summary_noisy and "6x" in summary_noisy and "18" in summary_noisy

            # Reload and verify persistence.
            await page.reload(wait_until="networkidle")
            await page.click("#btnSettings")
            await page.wait_for_selector("#acousticProfileGroup", state="visible")
            assert await page.get_attribute('.seg-btn[data-acoustic-profile="noisy"]', "aria-checked") == "true"

            # Toggle EN and verify translated summary.
            await page.click("#btnDrawerClose")
            await page.click("#btnLang")
            await page.click("#btnSettings")
            await page.wait_for_selector("#acousticProfileGroup", state="visible")
            summary_en = await page.inner_text("#acousticProfileSummary")
            assert "Gate 0.065" in summary_en

            assert pageerrors == []
            assert console_errors == []
            await browser.close()
    finally:
        await plugin.stop()
