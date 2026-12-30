"""Tests for ConsoleHost, dual-route / & /debug & /console, security, and self-check fields."""
from __future__ import annotations

import asyncio
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import pytest

from ovs_agent.audio_io import AudioIO
from ovs_agent.event_bus import EventBus
from ovs_agent.plugins.console_host import ConsoleExtensionSpec
from ovs_agent.plugins.debug_dashboard import DebugDashboardPlugin
from ovs_agent.wake_sources.runtime_kws import RuntimeKwsSource

_DASHBOARD_HTML = (
    Path(__file__).resolve().parents[1] / "ovs_agent" / "plugins" / "static" / "dashboard.html"
)


def _extract_ids(html: str) -> list[str]:
    return re.findall(r'\bid="([^"]+)"', html)


def _mk_app(port: int, *, default_view: str | None = None, kws=None):
    meta = {"dashboard_port": port}
    app = MagicMock()
    app.name = "test_voice_app"
    app.config = SimpleNamespace(
        metadata=meta,
        pipeline_mode="wake_word",
        system_prompt="You are a helpful assistant.",
        audio_input_sample_rate=16000,
        audio_output_sample_rate=24000,
    )
    if default_view is not None:
        app.dashboard_default_view = default_view
    else:
        del app.dashboard_default_view
    app.events = EventBus()
    app.plugins = [kws] if kws is not None else []
    app.audio = AudioIO(input_device="mock-mic", output_device="mock-spk", input_sr=16000, output_sr=24000)
    app.slv = SimpleNamespace(_ws=None, reconnect=AsyncMock(), abort=AsyncMock(), send_text=AsyncMock(), flush_tts=AsyncMock())
    app.modes = None
    app.has_tts = False
    app.session = SimpleNamespace(history=[])
    app.restart_mic_capture = AsyncMock()
    return app


def _make_ext_dir(tmp_path: Path, name: str = "ext") -> Path:
    d = tmp_path / name
    d.mkdir()
    (d / "main.js").write_text("export function mount(ctx) {}\n", encoding="utf-8")
    (d / "main.css").write_text(".demo { color: inherit; }\n", encoding="utf-8")
    return d


def test_extension_spec_validation(tmp_path: Path):
    ext_dir = _make_ext_dir(tmp_path)

    # Valid spec deduplicates slots and resolves static_dir.
    spec = ConsoleExtensionSpec(
        id="demo_ext-1",
        title="Demo",
        entry_js="main.js",
        style_css="main.css",
        slots=("header_badge", "side_panel", "side_panel"),
        static_dir=ext_dir,
        client_config={"mode": "demo"},
    )
    assert spec.slots == ("header_badge", "side_panel")
    assert spec.static_dir == ext_dir.resolve()

    # Invalid extension IDs.
    for bad_id in ("", "../etc", "a/b", "BadCap", "-start", "a" * 33, "foo bar"):
        with pytest.raises(ValueError):
            ConsoleExtensionSpec(id=bad_id, title="X", entry_js="main.js", slots=("side_panel",), static_dir=ext_dir)

    # Missing directory.
    with pytest.raises(ValueError):
        ConsoleExtensionSpec(id="ok_id", title="X", entry_js="main.js", slots=("side_panel",), static_dir=tmp_path / "missing")

    # Traversal / missing entry_js.
    for bad_js in ("../main.js", "sub/main.js", "a\\b.js", "nope.js", ""):
        with pytest.raises(ValueError):
            ConsoleExtensionSpec(id="ok_id", title="X", entry_js=bad_js, slots=("side_panel",), static_dir=ext_dir)

    # Symlink escape rejected.
    outside = tmp_path / "outside.js"
    outside.write_text("export function mount() {}\n", encoding="utf-8")
    link = ext_dir / "link.js"
    link.symlink_to(outside)
    with pytest.raises(ValueError):
        ConsoleExtensionSpec(id="ok_id", title="X", entry_js="link.js", slots=("side_panel",), static_dir=ext_dir)

    # Invalid slot name.
    with pytest.raises(ValueError):
        ConsoleExtensionSpec(id="ok_id", title="X", entry_js="main.js", slots=("unknown_slot",), static_dir=ext_dir)  # type: ignore[arg-type]

    # Secret key rejected in client_config.
    with pytest.raises(ValueError):
        ConsoleExtensionSpec(
            id="ok_id", title="X", entry_js="main.js", slots=("side_panel",),
            static_dir=ext_dir, client_config={"api_key": "secret-123"},
        )


async def _raw_http_get_status(host: str, port: int, raw_path: str) -> int:
    reader, writer = await asyncio.open_connection(host, port)
    try:
        req = f"GET {raw_path} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\n\r\n"
        writer.write(req.encode("ascii"))
        await writer.drain()
        line = await asyncio.wait_for(reader.readline(), timeout=3.0)
        parts = line.decode("ascii", errors="replace").split()
        return int(parts[1]) if len(parts) >= 2 else 0
    finally:
        writer.close()
        await writer.wait_closed()


@pytest.mark.asyncio
async def test_security_traversal_and_cross_origin(unused_tcp_port, tmp_path: Path):
    ext_dir = _make_ext_dir(tmp_path)
    app = _mk_app(unused_tcp_port)
    plugin = DebugDashboardPlugin(app)
    plugin.console.register_extension(
        ConsoleExtensionSpec(
            id="demo", title="Demo", entry_js="main.js",
            slots=("side_panel",), static_dir=ext_dir,
        )
    )
    assert plugin.setup() is True
    await plugin.start()
    try:
        # Registration after mount must fail loudly.
        with pytest.raises(RuntimeError):
            plugin.console.register_extension(
                ConsoleExtensionSpec(
                    id="late", title="Late", entry_js="main.js",
                    slots=("side_panel",), static_dir=ext_dir,
                )
            )

        # Path traversal with raw HTTP (bypasses aiohttp client URL normalization).
        st1 = await _raw_http_get_status("127.0.0.1", unused_tcp_port, "/static/extensions/demo/../../debug_dashboard.py")
        st2 = await _raw_http_get_status("127.0.0.1", unused_tcp_port, "/static/extensions/demo/%2e%2e/%2e%2e/debug_dashboard.py")
        assert st1 in (400, 403, 404)
        assert st2 in (400, 403, 404)

        base = f"http://127.0.0.1:{unused_tcp_port}"
        async with aiohttp.ClientSession() as s:
            # Valid extension file is served.
            r = await s.get(base + "/static/extensions/demo/main.js")
            assert r.status == 200

            # Cross-origin write is rejected with 403.
            r = await s.post(
                base + "/api/control/abort",
                headers={"Origin": "http://evil.example"},
            )
            assert r.status == 403

            # Same-origin write succeeds (including case-insensitive host per RFC 6454).
            r = await s.post(
                base + "/api/control/abort",
                headers={"Host": f"localhost:{unused_tcp_port}", "Origin": f"http://LOCALHOST:{unused_tcp_port}"},
            )
            assert r.status == 200
    finally:
        await plugin.stop()


@pytest.mark.asyncio
async def test_console_injects_admin_token_for_restart(unused_tcp_port):
    app = _mk_app(unused_tcp_port)
    plugin = DebugDashboardPlugin(app)
    assert plugin.setup() is True
    await plugin.start()
    try:
        mock_watchdog = SimpleNamespace(
            trigger_restart=AsyncMock(),
            is_restarting=False,
            shutdown=AsyncMock(),
        )
        plugin._restart_watchdog = mock_watchdog

        base = f"http://127.0.0.1:{unused_tcp_port}"
        async with aiohttp.ClientSession() as s:
            console_html = await (await s.get(base + "/console")).text()
            m = re.search(r'<meta\s+name="ovs-admin-token"\s+content="([^"]+)"', console_html)
            assert m is not None, "missing ovs-admin-token meta tag in /console"
            token = m.group(1)

            # Without token -> 401.
            r_no_tok = await s.post(
                base + "/api/control/restart_agent",
                headers={"Origin": base},
            )
            assert r_no_tok.status == 401

            # With token parsed from /console -> 200 and watchdog invoked.
            r_ok = await s.post(
                base + "/api/control/restart_agent",
                headers={"Origin": base, "X-Admin-Token": token},
            )
            assert r_ok.status == 200
            mock_watchdog.trigger_restart.assert_awaited_once()
    finally:
        await plugin.stop()


@pytest.mark.asyncio
async def test_routes_and_protected_dom_ids(unused_tcp_port):
    expected_ids = _extract_ids(_DASHBOARD_HTML.read_text(encoding="utf-8"))
    assert len(expected_ids) == len(set(expected_ids))
    assert len(expected_ids) >= 169

    # Default app -> / and /debug return dashboard.html, /console returns console.html
    app_default = _mk_app(unused_tcp_port)
    plugin = DebugDashboardPlugin(app_default)
    assert plugin.setup() is True
    await plugin.start()
    try:
        base = f"http://127.0.0.1:{unused_tcp_port}"
        async with aiohttp.ClientSession() as s:
            root_html = await (await s.get(base + "/")).text()
            debug_html = await (await s.get(base + "/debug")).text()
            console_html = await (await s.get(base + "/console")).text()
            caps = await (await s.get(base + "/api/console/capabilities")).json()

        assert _extract_ids(root_html) == expected_ids
        assert _extract_ids(debug_html) == expected_ids
        assert "waveCanvas" in console_html
        assert caps["default_view"] == "debug"
        assert caps["server_loop"] is False
        assert caps["extensions"] == []
        assert caps["audio"]["input"]["configured"] == "mock-mic"
    finally:
        await plugin.stop()

    # Opt-in console default view -> / returns console.html, /debug stays dashboard.html
    app_console = _mk_app(unused_tcp_port, default_view="console")
    plugin2 = DebugDashboardPlugin(app_console)
    assert plugin2.setup() is True
    await plugin2.start()
    try:
        base = f"http://127.0.0.1:{unused_tcp_port}"
        async with aiohttp.ClientSession() as s:
            root_html = await (await s.get(base + "/")).text()
            debug_html = await (await s.get(base + "/debug")).text()
            caps = await (await s.get(base + "/api/console/capabilities")).json()

        assert "waveCanvas" in root_html
        assert _extract_ids(debug_html) == expected_ids
        assert caps["default_view"] == "console"
    finally:
        await plugin2.stop()

    # Invalid view falls back to debug.
    app_bad = _mk_app(unused_tcp_port, default_view="bogus")
    plugin3 = DebugDashboardPlugin(app_bad)
    assert plugin3.console.default_view() == "debug"


def test_runtime_kws_status_language_profiles_and_audio_offline():
    fake_app = SimpleNamespace(config=SimpleNamespace(audio_input_sample_rate=16000))

    cases = [
        (
            "phone+ppinyin",
            "/opt/models/kws-zh-en-v1/lexicon.txt",
            "/opt/models/kws-zh-en-v1/encoder.onnx",
            "zh_en_zh_primary",
            "kws-zh-en-v1",
        ),
        (
            "phone+ppinyin",
            "",
            "/opt/models/kws-zh-only/encoder.onnx",
            "zh_only",
            "kws-zh-only",
        ),
        (
            "bpe",
            "",
            "/opt/models/kws-en-bpe/encoder.onnx",
            "en_only",
            "kws-en-bpe",
        ),
    ]
    for tokens_type, lexicon, encoder, expected_lang, expected_name in cases:
        kws = RuntimeKwsSource(
            fake_app,
            phrases=["你好"],
            model_config={"encoder": encoder, "tokens": "/opt/models/tok/tokens.txt"},
            compiler_config={"tokens_type": tokens_type, "lexicon": lexicon},
            backend=SimpleNamespace(config={"encoder": encoder}),
        )
        st = kws.status()
        assert st["language_profile"] == expected_lang
        assert st["tokens_type"] == tokens_type
        assert st["model_name"] == expected_name
        assert "/" not in st["model_name"]
        assert "\\" not in st["model_name"]

    # AudioIO.device_status() works completely offline without opening streams.
    from unittest.mock import patch

    with patch("ovs_agent.audio_io.sd", None):
        audio = AudioIO(input_device="USB-Mic-Test", output_device="USB-Spk-Test", input_sr=16000, output_sr=24000)
        ds = audio.device_status()
    assert ds == {
        "input": {"configured": "USB-Mic-Test", "resolved_name": "USB-Mic-Test", "resolution_source": "explicit", "sample_rate": 16000, "active": False},
        "output": {"configured": "USB-Spk-Test", "resolved_name": "USB-Spk-Test", "resolution_source": "explicit", "sample_rate": 24000, "active": False, "volume": 100, "muted": False},
    }


def test_console_generic_assets_and_sensecraft_contract():
    directory = _DASHBOARD_HTML.parent / "console"
    html = (directory / "console.html").read_text()
    css = (directory / "console.css").read_text()
    js = (directory / "console.js").read_text()
    host = (directory.parents[1] / "console_host.py").read_text()
    for source in (html, css, js, host):
        assert not re.search(r"reachy|机械臂|arm|showroom|action_bridge", source, re.I)
    for theme in ("light", "dark"):
        block = re.search(rf'html\[data-theme="{theme}"\]\s*\{{([^}}]+)\}}', css)
        assert block and "--sc-color-primary:" in block[1]
    assert "var(--sc-color-primary)" in css
    for level in ("normal", "warning", "danger", "disabled"):
        assert f".sc-status-badge.sc-status-{level}" in css
    ids = _extract_ids(html)
    for name in ("signalPipeline", "nodeEar", "nodeRouter", "nodeMouth", "nodeOut",
                 "pipeExtRow", "slotSidePanel", "slotHeaderBadge", "fsmFlow",
                 "tlFilterTabs", "tabInjectAsr", "tabInjectTts"):
        assert ids.count(name) == 1
