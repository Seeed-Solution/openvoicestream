"""Real Headless Chromium smoke tests for the generic `/console` view."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from ._browser_helpers import async_launch_chromium
from ovs_agent.audio_io import AudioIO
from ovs_agent.event_bus import EventBus
from ovs_agent.plugins.console_host import ConsoleExtensionSpec
from ovs_agent.plugins.debug_dashboard import DebugDashboardPlugin
from ovs_agent.wake_sources.runtime_kws import RuntimeKwsSource


def _mk_app(port: int, *, with_kws: bool = False):
    app = MagicMock()
    app.name = "GenericVoiceAgent"
    app.config = SimpleNamespace(
        metadata={"dashboard_port": port},
        pipeline_mode="wake_word" if with_kws else "always_on",
        sleep_timeout_s=30.0,
        wake_reply_text="我在，请讲",
        system_prompt="You are a concise voice assistant.",
        audio_input_sample_rate=16000,
        audio_output_sample_rate=24000,
    )
    app.dashboard_default_view = "console"
    app.events = EventBus()
    app.audio = AudioIO(input_device="mock-array", output_device="mock-speaker", input_sr=16000, output_sr=24000)
    app.slv = SimpleNamespace(
        _ws=None,
        reconnect=AsyncMock(),
        abort=AsyncMock(),
        send_text=AsyncMock(),
        flush_tts=AsyncMock(),
    )
    app.has_tts = False
    app.modes = None
    app.session = SimpleNamespace(history=[])
    app.restart_mic_capture = AsyncMock()
    if with_kws:
        kws = RuntimeKwsSource(
            app,
            phrases=["你好小智"],
            model_config={"encoder": "/models/kws-zh-en/encoder.onnx", "tokens": "/models/kws-zh-en/tokens.txt"},
            compiler_config={"tokens_type": "phone+ppinyin", "lexicon": "/models/kws-zh-en/lexicon.txt"},
            backend=SimpleNamespace(config={"encoder": "/models/kws-zh-en/encoder.onnx"}),
        )
        app.plugins = [kws]
    else:
        app.plugins = []
    return app


async def _open_console_page(browser, url: str):
    page = await browser.new_page(viewport={"width": 1280, "height": 860})
    page_errors: list[str] = []
    console_errors: list[str] = []
    page.on("pageerror", lambda err: page_errors.append(str(err)))
    page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
    await page.goto(url, wait_until="networkidle")
    await page.wait_for_selector("#waveCanvas", timeout=8000)
    return page, page_errors, console_errors


@pytest.mark.asyncio
async def test_console_pure_base_state(unused_tcp_port):
    pw = pytest.importorskip("playwright.async_api", reason="playwright not installed")

    app = _mk_app(unused_tcp_port, with_kws=False)
    plugin = DebugDashboardPlugin(app)
    assert plugin.setup() is True
    await plugin.start()
    try:
        async with pw.async_playwright() as p:
            browser = await async_launch_chromium(p)
            try:
                page, page_errors, console_errors = await _open_console_page(
                    browser, f"http://127.0.0.1:{unused_tcp_port}/console"
                )
                body_text = await page.inner_text("body")
                assert "机械臂" not in body_text
                assert "Arm" not in body_text
                assert "停止机械臂" not in body_text

                # No extension slots rendered when zero extensions registered.
                assert await page.locator("#slotSidePanel").is_hidden()
                assert await page.locator("#slotHeaderBadge").is_hidden()

                # Open settings drawer — no extension tabs injected.
                await page.click("#btnSettings")
                await page.wait_for_selector("#settingsDrawer:not(.hidden)")
                ext_tabs = await page.locator('.drawer-tab[data-tab^="ext-"]').count()
                assert ext_tabs == 0

                # Close drawer & test manual abort control works.
                await page.click("#btnDrawerClose")
                await page.click("#btnAbort")
                await page.wait_for_timeout(100)
                app.slv.abort.assert_awaited()

                assert page_errors == []
                assert console_errors == []
            finally:
                await browser.close()
    finally:
        await plugin.stop()


@pytest.mark.asyncio
async def test_console_broken_extension_isolation(unused_tcp_port, tmp_path: Path):
    pw = pytest.importorskip("playwright.async_api", reason="playwright not installed")

    ext_dir = tmp_path / "broken_ext"
    ext_dir.mkdir()
    (ext_dir / "broken.js").write_text(
        'export function mount() { throw new Error("boom"); }\n',
        encoding="utf-8",
    )

    app = _mk_app(unused_tcp_port, with_kws=False)
    plugin = DebugDashboardPlugin(app)
    plugin.console.register_extension(
        ConsoleExtensionSpec(
            id="broken_ext",
            title="Broken Ext",
            entry_js="broken.js",
            slots=("header_badge", "side_panel", "settings_tab"),
            static_dir=ext_dir,
        )
    )
    assert plugin.setup() is True
    await plugin.start()
    try:
        async with pw.async_playwright() as p:
            browser = await async_launch_chromium(p)
            try:
                page, page_errors, console_errors = await _open_console_page(
                    browser, f"http://127.0.0.1:{unused_tcp_port}/console"
                )
                # Extension degraded notice is visible, zero uncaught pageerror.
                degraded_text = await page.inner_text("#slotSidePanel")
                assert "boom" in degraded_text
                assert await page.is_visible("#pipeExtBadge.sc-status-danger")

                # Core voice stage and settings drawer remain 100% interactive.
                await page.click("#btnToggleSim")
                await page.click("#tabInjectTts")
                await page.fill("#simInput", "hello")
                await page.click("#btnSimSend")
                await page.wait_for_timeout(120)
                app.slv.send_text.assert_awaited_with("hello")

                await page.click("#btnSettings")
                await page.wait_for_selector("#settingsDrawer:not(.hidden)")
                await page.click("#tabBtn-device")
                assert await page.locator("#pane-device.active").is_visible()

                assert page_errors == []
                assert console_errors == []
            finally:
                await browser.close()
    finally:
        await plugin.stop()


@pytest.mark.asyncio
async def test_console_dual_theme_and_kws_english_warning(unused_tcp_port):
    pw = pytest.importorskip("playwright.async_api", reason="playwright not installed")

    app = _mk_app(unused_tcp_port, with_kws=True)
    plugin = DebugDashboardPlugin(app)
    assert plugin.setup() is True
    await plugin.start()
    try:
        async with pw.async_playwright() as p:
            browser = await async_launch_chromium(p)
            try:
                page, page_errors, console_errors = await _open_console_page(
                    browser, f"http://127.0.0.1:{unused_tcp_port}/console"
                )

                # Empty assistant reply row is hidden; waveform strip is compact (56-64px).
                assert await page.locator("#captionAssistantRow").is_hidden()
                wave_box = await page.locator(".wave-wrap").bounding_box()
                assert wave_box is not None and 56 <= round(wave_box["height"]) <= 64

                # Self-check & settings must not expose raw internal enums.
                sc_text = await page.inner_text("#selfCheckCard")
                assert "zh_en_zh_primary" not in sc_text
                assert "中英混合（中文优先）" in sc_text
                token_meta = await page.evaluate(
                    "document.querySelector('meta[name=\"ovs-admin-token\"]')?.getAttribute('content') || ''"
                )
                assert token_meta != ""

                # zh_en_zh_primary model + English-only wake phrase shows yellow warning without raw enum.
                await page.click("#btnSettings")
                await page.wait_for_selector("#settingsDrawer:not(.hidden)")
                drawer_text = await page.inner_text("#settingsDrawer")
                assert "(wake_word)" not in drawer_text
                assert "(always_on)" not in drawer_text
                assert "(push_to_talk)" not in drawer_text
                assert "zh_en_zh_primary" not in drawer_text
                await page.fill("#wakePhraseInput", "HELLO ROBOT")
                assert await page.locator("#wakeLangWarn").is_visible()
                warn_text = await page.inner_text("#wakeLangWarn")
                assert "zh_en_zh_primary" not in warn_text

                # Close drawer, toggle dark theme, verify persistence across reload.
                await page.click("#btnDrawerClose")
                await page.click("#btnTheme")
                stored = await page.evaluate("localStorage.getItem('ovs.console.theme')")
                attr = await page.evaluate("document.documentElement.dataset.theme")
                assert stored == "dark"
                assert attr == "dark"

                await page.reload(wait_until="networkidle")
                await page.wait_for_selector("#waveCanvas", timeout=8000)
                stored_after = await page.evaluate("localStorage.getItem('ovs.console.theme')")
                attr_after = await page.evaluate("document.documentElement.dataset.theme")
                assert stored_after == "dark"
                assert attr_after == "dark"

                assert page_errors == []
                assert console_errors == []
            finally:
                await browser.close()
    finally:
        await plugin.stop()


@pytest.mark.asyncio
async def test_console_audio_volume_slider_and_ws_sync(unused_tcp_port, tmp_path: Path):
    import aiohttp

    pw = pytest.importorskip("playwright.async_api", reason="playwright not installed")

    app = _mk_app(unused_tcp_port, with_kws=False)
    app.config.metadata["audio_output_state_path"] = str(tmp_path / "audio_output.json")
    plugin = DebugDashboardPlugin(app)
    assert plugin.setup() is True
    await plugin.start()
    try:
        async with pw.async_playwright() as p:
            browser = await async_launch_chromium(p)
            try:
                base = f"http://127.0.0.1:{unused_tcp_port}"
                page, page_errors, console_errors = await _open_console_page(
                    browser, base + "/console"
                )

                # User changes slider -> triggers PATCH /api/audio/output.
                await page.locator("#volumeSlider").evaluate(
                    """(el) => {
                        el.value = '65';
                        el.dispatchEvent(new Event('input', { bubbles: true }));
                        el.dispatchEvent(new Event('change', { bubbles: true }));
                    }"""
                )
                await page.wait_for_timeout(150)
                assert int(round(app.audio.output_volume * 100)) == 65
                assert (await page.inner_text("#volumeValue")).strip() == "65%"

                # Simulate external service calling PATCH /api/audio/output directly.
                async with aiohttp.ClientSession() as s:
                    r = await s.patch(
                        base + "/api/audio/output",
                        json={"volume": 42, "muted": True},
                    )
                    assert r.status == 200

                # Console UI updates in real time via WS on_audio_output_change.
                await page.wait_for_function(
                    "() => document.getElementById('volumeSlider').value === '42' && document.getElementById('btnMuteToggle').getAttribute('aria-pressed') === 'true'",
                    timeout=5000,
                )
                assert (await page.inner_text("#volumeValue")).strip() == "42%"

                assert page_errors == []
                assert console_errors == []
            finally:
                await browser.close()
    finally:
        await plugin.stop()


@pytest.mark.asyncio
async def test_console_asr_language_segmented_control(unused_tcp_port, tmp_path: Path):
    pw = pytest.importorskip("playwright.async_api", reason="playwright not installed")

    app = _mk_app(unused_tcp_port, with_kws=False)
    app.config.slv_config = {"asr_language": "auto"}
    app.config.metadata["agent_settings_state_path"] = str(tmp_path / "agent_settings.json")
    from ovs_agent.wake_sources.asr_wake import AsrWakeSource

    app.slv.config = {"asr_language": "auto"}
    app.config.pipeline_mode = "wake_word"
    app.config.wake_phrases = []
    source = AsrWakeSource(app, phrases=["你好小哥", "Hey Jarvis"])
    assert source.setup()
    app.plugins = [source]
    plugin = DebugDashboardPlugin(app)
    assert plugin.setup() is True
    await plugin.start()
    try:
        async with pw.async_playwright() as p:
            browser = await async_launch_chromium(p)
            try:
                page, page_errors, console_errors = await _open_console_page(
                    browser, f"http://127.0.0.1:{unused_tcp_port}/console"
                )
                assert (await page.inner_text("#scAsrLang")).strip() == "自动"

                await page.click("#btnSettings")
                await page.wait_for_selector("#asrLangGroupBtns")
                await page.click('.seg-btn[data-asr-lang="en"]')
                await page.wait_for_selector("#asrConflict:visible", timeout=5000)
                assert app.config.slv_config["asr_language"] == "en"
                assert app.slv.config["asr_language"] == "auto"
                assert "你好小哥" in app.slv.config["asr_context"]
                app.slv.reconnect.assert_awaited_once()
                assert "自动" in await page.inner_text("#asrConflict")
                await page.reload(wait_until="networkidle")
                await page.click("#btnSettings")
                await page.wait_for_selector("#asrConflict:visible")
                assert await page.get_attribute('.seg-btn[data-asr-lang="en"]', "aria-checked") == "true"
                await page.click('.seg-btn[data-asr-lang="auto"]')
                await page.wait_for_selector("#asrConflict", state="hidden")
                assert app.config.slv_config["asr_language"] == "auto"
                assert page_errors == []
                assert console_errors == []
            finally:
                await browser.close()
    finally:
        await plugin.stop()


@pytest.mark.asyncio
async def test_console_wake_phrase_tag_chips_crud(unused_tcp_port, tmp_path: Path):
    from ovs_agent.wake_sources.asr_wake import AsrWakeSource

    pw = pytest.importorskip("playwright.async_api", reason="playwright not installed")

    app = _mk_app(unused_tcp_port, with_kws=False)
    app.config.pipeline_mode = "wake_word"
    app.broadcast = AsyncMock()
    app.config.metadata["agent_settings_state_path"] = str(tmp_path / "agent_settings.json")
    app.config.metadata["wakeword"] = {"state_path": str(tmp_path / "wakeword.json")}
    app.config.slv_config = {"asr_language": "en"}
    app.slv.config = {}
    app.config.wake_phrases = []
    asr_wake = AsrWakeSource(app, phrases=["Hey Jarvis"])
    assert asr_wake.setup() is True
    app.plugins = [asr_wake]

    plugin = DebugDashboardPlugin(app)
    assert plugin.setup() is True
    await plugin.start()
    try:
        async with pw.async_playwright() as p:
            browser = await async_launch_chromium(p)
            try:
                page, page_errors, console_errors = await _open_console_page(
                    browser, f"http://127.0.0.1:{unused_tcp_port}/console"
                )
                await page.click("#btnSettings")
                await page.wait_for_selector("#wakeTagBox")

                # Redundant wakeword/TTS submit buttons are removed in favor of a single Save Settings CTA.
                assert await page.locator("#btnWakeValidate").count() == 0
                assert await page.locator("#btnWakeApply").count() == 0
                assert await page.locator("#btnWakeTone").count() == 0
                assert await page.locator("#btnApplySpeaker").count() == 0
                assert await page.locator("#btnSaveVoiceSettings").is_disabled()

                # Initial chip rendered with quota counter 1/8.
                assert await page.locator(".wake-chip").count() == 1
                assert (await page.inner_text("#wakePhraseCount")).strip() == "1/8"

                # Enter turns phrase into a pill chip and enables the unified Save Settings button.
                await page.fill("#wakePhraseInput", "Hello Robot")
                await page.keyboard.press("Enter")
                assert await page.locator(".wake-chip").count() == 2
                assert (await page.inner_text("#wakePhraseCount")).strip() == "2/8"
                assert await page.locator("#btnSaveVoiceSettings").is_enabled()

                # Require both backend writes, including on-disk restart state.
                await page.fill("#wakePhraseInput", "你好小智")
                await page.fill("#wakeReplyInput", "我在听")
                await page.click("#btnSaveVoiceSettings")
                await page.wait_for_function(
                    "() => document.querySelectorAll('.stage-wake-chip').length === 3 && document.getElementById('btnSaveVoiceSettings').disabled",
                    timeout=5000,
                )
                assert asr_wake.phrases == ("Hey Jarvis", "Hello Robot", "你好小智")
                assert app.config.wake_reply_text == "我在听"
                assert json.loads((tmp_path / "agent_settings.json").read_text())["wake_reply_text"] == "我在听"
                assert json.loads((tmp_path / "wakeword.json").read_text())["phrases"] == list(asr_wake.phrases)
                assert app.slv.config["asr_language"] == "auto"
                assert "你好小智" in app.slv.config["asr_context"]
                assert await page.is_visible("#asrConflict")
                assert (await page.inner_text("#wakePhraseCount")).strip() == "3/8"

                # Clicking × removes the chip, updates count, and re-enables Save Settings.
                await page.locator(".wake-chip-remove").first.click()
                assert await page.locator(".wake-chip").count() == 2
                assert (await page.inner_text("#wakePhraseCount")).strip() == "2/8"
                assert await page.locator("#btnSaveVoiceSettings").is_enabled()

                assert page_errors == []
                assert console_errors == []
            finally:
                await browser.close()
    finally:
        await plugin.stop()


@pytest.mark.asyncio
async def test_console_signal_pipeline_fsm_and_inject_modes(unused_tcp_port):
    pw = pytest.importorskip("playwright.async_api", reason="playwright not installed")

    app = _mk_app(unused_tcp_port, with_kws=False)
    app._dispatch_one = AsyncMock()
    app.slv._ws = object()
    modes = [{"name": name, "display_name": name, "icon": "*", "current": name == "one"}
             for name in ("one", "two")]
    app.modes = SimpleNamespace(
        list_all=lambda: modes, current_name="one",
        get=lambda name: SimpleNamespace(name=name, display_name=name, icon="*", system_prompt=name),
    )
    plugin = DebugDashboardPlugin(app)
    assert plugin.setup() is True
    await plugin.start()
    try:
        async with pw.async_playwright() as p:
            browser = await async_launch_chromium(p)
            try:
                page, page_errors, console_errors = await _open_console_page(
                    browser, f"http://127.0.0.1:{unused_tcp_port}/console?lang=en"
                )
                assert await page.evaluate("document.documentElement.lang") == "en"
                assert await page.locator("#signalPipeline").is_visible()
                assert await page.locator("#pipeExtRow").is_hidden()

                # FSM & RTT 4-state thresholds via WS events
                await plugin._broadcast("stats", {"slv_ws_state": "open"})
                await plugin._broadcast("on_state_change", {"state": "idle"})
                await page.wait_for_selector('#fsmFlow .is-current .fsm-step-name:has-text("Idle")')
                await plugin._broadcast("on_mic_rms", {"rms": 0.1})
                await page.wait_for_selector('#pipeVuDb:has-text("-20 dBFS")')
                await plugin._broadcast("latency", {"kind": "ttft", "ms": 1234})
                await plugin._broadcast("on_state_change", {"state": "listening"})
                await page.wait_for_selector('#fsmFlow .fsm-step[data-fsm="listening"].is-current')
                await page.wait_for_selector("#nodeEar.is-active")
                assert "1234" not in await page.inner_text("#pipeRttVal")

                await plugin._broadcast("latency", {"kind": "rtt", "ms": 920})
                await page.wait_for_selector("#pipeRttBadge.sc-status-warning")
                await plugin._broadcast("latency", {"kind": "rtt", "ms": 1450})
                await page.wait_for_selector("#pipeRttBadge.sc-status-danger")

                await plugin.on_slv_reconnect({"count": 2})
                await plugin.on_mode_change({"name": "two", "prev": "one", "display_name": "two", "icon": "*"})
                await page.wait_for_selector('#modeLabel:has-text("two")')
                assert await page.text_content("#diagReconnects") == "2"
                assert "1450" not in await page.inner_text("#pipeRttVal")
                await page.wait_for_function("document.querySelector('#systemPromptInput').value === 'two'")

                # Dev Inject defaults to ASR injection when server_loop is False
                await page.click("#btnToggleSim")
                assert "inject_user_text" in await page.inner_text("#injectEndpointHint")
                await page.fill("#simInput", "simulate phrase")
                app._llm_turn_task = SimpleNamespace(done=lambda: False)
                await page.click("#btnSimSend")
                await page.wait_for_selector('.toast.error:has-text("HTTP 409")')
                assert "previous turn" in await page.inner_text(".toast.error")
                assert await page.input_value("#simInput") == "simulate phrase"
                app._dispatch_one.assert_not_called()
                app._llm_turn_task = None
                await page.route(
                    "**/api/control/inject_user_text",
                    lambda route: route.continue_(post_data=json.dumps({"text": ""})),
                    times=1,
                )
                await page.click("#btnSimSend")
                await page.wait_for_selector('.toast.error:has-text("HTTP 422 · missing text")')
                assert await page.input_value("#simInput") == "simulate phrase"
                async with page.expect_response("**/api/control/inject_user_text") as sent:
                    await page.click("#btnSimSend")
                response = await sent.value
                assert response.request.method == "POST"
                assert response.request.post_data_json == {"text": "simulate phrase"}
                assert await response.json() == {
                    "ok": True, "status": "dispatched", "text": "simulate phrase"
                }
                await page.wait_for_function("document.querySelector('#simInput').value === ''")
                app._dispatch_one.assert_awaited_once()
                await plugin._broadcast("on_user_utterance", "sample")
                await plugin._broadcast("on_assistant_token", "answer")
                await plugin._broadcast("on_assistant_done", None)
                await page.wait_for_selector("#timeline .timeline-item:nth-child(2)")
                await page.click('[data-tl-filter="user"]')
                assert await page.locator(".timeline-text").all_inner_texts() == ["sample"]
                await page.click('[data-tl-filter="assistant"]')
                assert await page.locator(".timeline-text").all_inner_texts() == ["answer"]

                # Switching to TTS-only hits /api/control/send_text
                await page.click("#tabInjectTts")
                assert "send_text" in await page.inner_text("#injectEndpointHint")
                await page.fill("#simInput", "tts direct")
                await page.click("#btnSimSend")
                await page.wait_for_timeout(120)
                app.slv.send_text.assert_awaited_with("tts direct")

                # Zero robot-specific leakage on generic console
                body_text = await page.inner_text("body")
                assert "Reachy" not in body_text
                assert "机械臂" not in body_text

                assert page_errors == []
                # Chromium also logs the two intentional HTTP failures.
                assert all("409" in msg or "422" in msg for msg in console_errors)
            finally:
                await browser.close()
    finally:
        await plugin.stop()


@pytest.mark.asyncio
async def test_console_server_loop_only_allows_tts(unused_tcp_port):
    pw = pytest.importorskip("playwright.async_api")
    app = _mk_app(unused_tcp_port)
    app.config.server_loop = False
    app.config.server_loop_enabled = lambda: True
    app._dispatch_one = AsyncMock()
    plugin = DebugDashboardPlugin(app)
    assert plugin.setup()
    await plugin.start()
    try:
        async with pw.async_playwright() as p:
            browser = await async_launch_chromium(p)
            try:
                page, errors, console_errors = await _open_console_page(
                    browser, f"http://127.0.0.1:{unused_tcp_port}/console?lang=zh"
                )
                caps = await page.request.get(
                    f"http://127.0.0.1:{unused_tcp_port}/api/console/capabilities"
                )
                assert (await caps.json())["server_loop"] is True
                await page.click("#btnToggleSim")
                assert "server_loop" in await page.inner_text("#injectNotice")
                await page.click("#btnLang")
                assert "Server-loop" in await page.inner_text("#injectNotice")
                assert await page.is_disabled("#tabInjectAsr")
                await page.dispatch_event("#tabInjectAsr", "click")
                assert await page.is_visible("#tabInjectTts.active")
                assert await page.inner_text("#injectEndpointHint") == "POST /api/control/send_text"
                await page.fill("#simInput", "speaker only")
                async with page.expect_response("**/api/control/send_text") as sent:
                    await page.press("#simInput", "Enter")
                assert (await sent.value).request.post_data_json == {"text": "speaker only"}
                app.slv.send_text.assert_awaited_once_with("speaker only")
                app.slv.flush_tts.assert_awaited_once()
                app._dispatch_one.assert_not_called()
                assert errors == console_errors == []
            finally:
                await browser.close()
    finally:
        await plugin.stop()
