"""Tests for the DebugDashboardPlugin: a browser WS client should receive
broadcasted hook events as JSON."""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import aiohttp
import pytest
from aiohttp import web

from ovs_agent.event_bus import EventBus
from ovs_agent.plugins.debug_dashboard import DebugDashboardPlugin


@pytest.mark.asyncio
async def test_browser_receives_hook_broadcast(unused_tcp_port):
    app_mock = MagicMock()
    app_mock.config = SimpleNamespace(metadata={"dashboard_port": unused_tcp_port})
    app_mock.events = EventBus()
    app_mock.audio = SimpleNamespace(_in_queue=None)
    app_mock.slv = SimpleNamespace(_ws=None)

    plugin = DebugDashboardPlugin(app_mock)
    assert plugin.setup() is True
    await plugin.start()

    try:
        async with aiohttp.ClientSession() as session:
            async with session.ws_connect(f"http://127.0.0.1:{unused_tcp_port}/ws") as ws:
                # Wait until the server registers the client.
                for _ in range(50):
                    if plugin._browser_clients:
                        break
                    import asyncio
                    await asyncio.sleep(0.01)

                await plugin.on_user_utterance("你好")

                msg = await ws.receive(timeout=2.0)
                assert msg.type == aiohttp.WSMsgType.TEXT
                payload = json.loads(msg.data)
                assert payload["event"] == "on_user_utterance"
                assert payload["data"] == "你好"
                assert isinstance(payload["ts"], int)
    finally:
        await plugin.stop()


@pytest.mark.asyncio
async def test_non_loopback_bind_log_reflects_auth_all_routes(
    unused_tcp_port, monkeypatch, caplog
):
    """Non-loopback bind logs auth enforced when dashboard_auth_all_routes + key are active,
    and preserves the UNAUTHENTICATED warning for apps without full-route auth."""
    import logging

    monkeypatch.setenv("OVS_DEBUG_DASHBOARD_BIND", "0.0.0.0")

    # Case 1: dashboard_auth_all_routes=True with key -> INFO, no UNAUTHENTICATED warning
    monkeypatch.setenv("OVS_CONTROL_API_KEY", "test-ctrl-key-123")
    app_authed = MagicMock()
    app_authed.dashboard_auth_all_routes = True
    app_authed.dashboard_auth_exempt_paths = ("/health",)
    app_authed.config = SimpleNamespace(metadata={"dashboard_port": unused_tcp_port})
    app_authed.events = EventBus()
    app_authed.audio = SimpleNamespace(_in_queue=None)
    app_authed.slv = SimpleNamespace(_ws=None)

    plugin_authed = DebugDashboardPlugin(app_authed)
    assert plugin_authed.setup() is True
    with caplog.at_level(logging.INFO, logger="ovs_agent.plugins.debug_dashboard"):
        await plugin_authed.start()
    try:
        assert not any("UNAUTHENTICATED" in r.message for r in caplog.records)
        assert any(
            "authentication enforced" in r.message and r.levelno == logging.INFO
            for r in caplog.records
        )
    finally:
        await plugin_authed.stop()

    # Case 2: app without dashboard_auth_all_routes -> keeps UNAUTHENTICATED warning
    caplog.clear()
    monkeypatch.delenv("OVS_CONTROL_API_KEY", raising=False)
    app_plain = MagicMock()
    app_plain.dashboard_auth_all_routes = False
    app_plain.config = SimpleNamespace(metadata={"dashboard_port": unused_tcp_port})
    app_plain.events = EventBus()
    app_plain.audio = SimpleNamespace(_in_queue=None)
    app_plain.slv = SimpleNamespace(_ws=None)

    plugin_plain = DebugDashboardPlugin(app_plain)
    assert plugin_plain.setup() is True
    with caplog.at_level(logging.WARNING, logger="ovs_agent.plugins.debug_dashboard"):
        await plugin_plain.start()
    try:
        assert any("UNAUTHENTICATED" in r.message for r in caplog.records)
    finally:
        await plugin_plain.stop()
