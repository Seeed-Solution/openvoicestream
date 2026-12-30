"""Contract v1.6 §10: arm action catalog sync tests (showroom_director)."""
from __future__ import annotations

import asyncio
import logging
import socket
import threading
import time
from pathlib import Path
from typing import Any, Callable

import aiohttp
from aiohttp import web
import pytest

from ovs_agent.app_base import BaseApp
from ovs_agent.apps.showroom_director import catalog as catalog_module
from ovs_agent.apps.showroom_director.app import ShowroomDirectorApp
from ovs_agent.apps.showroom_director.config import parse_showroom_config
from ovs_agent.config import Config, load_config
from ovs_agent.plugins.debug_dashboard import DebugDashboardPlugin
from ovs_agent.apps.showroom_director.router import RouteKind as ShowroomRouteKind
from tests.test_showroom_service import FakeAudio, FakeSLV

REPO_ROOT = Path(__file__).resolve().parents[2]
DEPLOY_DIR = REPO_ROOT / "deploy" / "showroom"
DEFAULT_APP_CONFIG = (
    REPO_ROOT / "agent" / "ovs_agent" / "apps" / "showroom_director" / "config.yaml"
)

TEST_TOKEN = "catalog-test-trigger-token"
CONTROL_KEY = "catalog-test-control-key"


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OVS_CONTROL_API_KEY", CONTROL_KEY)
    monkeypatch.setenv("REBOT_TRIGGER_TOKEN", TEST_TOKEN)
    monkeypatch.setenv("OVS_AGENT_SERVER_LOOP", "0")
    monkeypatch.setenv("OVS_DEBUG_DASHBOARD_BIND", "127.0.0.1")


class FakeCatalogArmServer:
    """Loopback fake arm with /api/catalog + trigger/stop endpoints."""

    def __init__(self, port: int = 0) -> None:
        self.port = port
        self.triggers: list[dict[str, Any]] = []
        self.trigger_headers: list[dict[str, str]] = []
        self.stops: list[dict[str, str]] = []
        self.catalog_hits = 0
        self.catalog_headers: list[dict[str, str]] = []
        self.catalog_payload: dict[str, Any] = {"revision": "r0", "actions": []}
        self.catalog_handler: Callable[[web.Request], Any] | None = None
        self.trigger_handler: Callable[[web.Request, dict[str, Any]], Any] | None = None
        self._runner: web.AppRunner | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    async def start(self) -> "FakeCatalogArmServer":
        app = web.Application()
        app.router.add_get("/api/catalog", self._on_catalog)
        app.router.add_post("/api/trigger", self._on_trigger)
        app.router.add_post("/api/actions/stop", self._on_stop)
        app.router.add_get("/api/state", self._on_state)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", self.port)
        await site.start()
        self.port = site._server.sockets[0].getsockname()[1]
        return self

    async def close(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None

    async def __aenter__(self) -> "FakeCatalogArmServer":
        return await self.start()

    async def __aexit__(self, *args: Any) -> None:
        await self.close()

    async def _on_catalog(self, request: web.Request) -> web.StreamResponse:
        self.catalog_hits += 1
        self.catalog_headers.append(dict(request.headers))
        if self.catalog_handler is not None:
            result = self.catalog_handler(request)
            if asyncio.iscoroutine(result):
                result = await result
            return result
        return web.json_response(self.catalog_payload)

    async def _on_trigger(self, request: web.Request) -> web.Response:
        body = await request.json()
        self.triggers.append(body)
        self.trigger_headers.append(dict(request.headers))
        if self.trigger_handler is not None:
            return await self.trigger_handler(request, body)
        return web.json_response(
            {
                "run_id": f"run-{len(self.triggers)}",
                "status": "running",
                "expected_duration_s": 5.0,
                "deduplicated": False,
            },
            status=202,
        )

    async def _on_stop(self, request: web.Request) -> web.Response:
        self.stops.append(dict(request.headers))
        return web.json_response({"ok": True}, status=200)

    async def _on_state(self, request: web.Request) -> web.Response:
        return web.json_response({"state": "standby"}, status=200)


def _invocation(
    phrases: list[str],
    start: str = "好的，请欣赏。",
    *,
    objects: list[str] | None = None,
) -> dict[str, Any]:
    return {"phrases": phrases, "objects": list(objects) if objects is not None else [], "start": start}


def _catalog(revision: str, *entries: tuple[str, Any]) -> dict[str, Any]:
    actions: list[dict[str, Any]] = []
    for key, invocation in entries:
        item: dict[str, Any] = {"key": key, "name": key, "duration_s": 1.0}
        if invocation is not _MISSING:
            item["invocation"] = invocation
        actions.append(item)
    return {"revision": revision, "actions": actions}


_MISSING = object()


def _make_app_config(
    base_url: str,
    *,
    catalog_sync: bool = True,
    catalog_poll_s: float = 10.0,
    request_timeout_s: float = 2.0,
    connect_timeout_s: float = 1.0,
    dashboard_port: int = 0,
) -> Config:
    return Config(
        server_loop=False,
        tools_enabled=False,
        pipeline_mode="always_on",
        client_vad_drive_eos=True,
        default_mode="showroom",
        wake_phrases=["你好小智"],
        llm_backend="noop",
        llm_base_url="",
        metadata={
            "dashboard_port": dashboard_port,
            "showroom": {
                "dialogue_enabled": False,
                "arm": {
                    "base_url": base_url,
                    "token_env": "REBOT_TRIGGER_TOKEN",
                    "connect_timeout_s": connect_timeout_s,
                    "request_timeout_s": request_timeout_s,
                    "azimuth_deg": 0,
                    "catalog_sync": catalog_sync,
                    "catalog_poll_s": catalog_poll_s,
                },
                "actions": {
                    "dance": {"phrases": ["跳个舞", "跳舞"], "start": "好，看我跳。"},
                    "lift": {
                        "phrases": ["举起来", "抬起来"],
                        "objects": ["把机械臂", "把手臂", "把它", "把盒子", "把箱子", "把东西"],
                        "start": "好，看我的。",
                    },
                },
                "stop_phrases": ["别跳了", "不要动了"],
                "replies": {
                    "ARM_BUSY": "机械臂正忙，请稍等。",
                    "ARM_IN_TELEOP": "机械臂正在遥操作中。",
                    "ARM_OFFLINE": "机械臂目前离线。",
                    "ARM_ESTOP": "机械臂已锁定。",
                    "action_only_hint": "想看表演，请照着提示牌上的话跟我说。",
                    "unknown": "机械臂暂时没有开始动作。",
                },
                "reachy": {
                    "enabled": False,
                    "base_url": "http://127.0.0.1:8000",
                    "transport": "wired",
                    "allow_daemon_restart": False,
                },
            },
        },
    )


async def _make_app(
    monkeypatch: pytest.MonkeyPatch,
    base_url: str,
    *,
    keep_auto_poller: bool = False,
    mutate_showroom: Callable[[dict[str, Any]], None] | None = None,
    **kwargs: Any,
) -> ShowroomDirectorApp:
    cfg = _make_app_config(base_url, **kwargs)
    if mutate_showroom is not None:
        mutate_showroom(cfg.metadata["showroom"])
    app = ShowroomDirectorApp(cfg)
    if not keep_auto_poller:
        # Construction inside a running loop auto-starts the poller; stop it
        # so tests drive sync_once() deterministically.
        await app.catalog_sync.stop()
    app.slv = FakeSLV()
    app.audio = FakeAudio()
    await app.modes.start("showroom")
    return app


async def _wait_for(predicate: Callable[[], bool], *, timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition not reached in time")


# ── Config / deploy defaults ─────────────────────────────────────────────


def test_catalog_config_defaults_validation_and_deploy_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = {
        "arm": {
            "base_url": "http://127.0.0.1:5000",
            "token_env": "REBOT_TRIGGER_TOKEN",
        },
        "actions": {"dance": {"phrases": ["跳个舞"], "start": "好，看我跳。"}},
        "stop_phrases": ["别跳了"],
        "replies": {
            "ARM_BUSY": "机械臂正忙。",
            "ARM_IN_TELEOP": "机械臂正在遥操作。",
            "ARM_OFFLINE": "机械臂离线。",
            "ARM_ESTOP": "机械臂已锁定。",
            "unknown": "机械臂暂时没有开始。",
        },
        "reachy": {"enabled": False},
    }
    parsed = parse_showroom_config(raw, env={"REBOT_TRIGGER_TOKEN": "tok"})
    assert parsed.arm.catalog_sync is False
    assert parsed.arm.catalog_poll_s == pytest.approx(10.0)

    def expect_err(mutator: Callable[[dict[str, Any]], None], match: str) -> None:
        raw_copy = json_clone(raw)
        mutator(raw_copy)
        with pytest.raises(ValueError, match=match):
            parse_showroom_config(raw_copy, env={"REBOT_TRIGGER_TOKEN": "tok"})

    expect_err(lambda r: r["arm"].__setitem__("catalog_sync", "maybe"), "catalog_sync")
    expect_err(lambda r: r["arm"].__setitem__("catalog_poll_s", 4.9), "catalog_poll_s")
    expect_err(lambda r: r["arm"].__setitem__("catalog_poll_s", 301), "catalog_poll_s")
    expect_err(lambda r: r["arm"].__setitem__("catalog_poll_s", "abc"), "catalog_poll_s")
    raw_ok = json_clone(raw)
    raw_ok["arm"]["catalog_sync"] = True
    raw_ok["arm"]["catalog_poll_s"] = 5
    assert parse_showroom_config(raw_ok, env={"REBOT_TRIGGER_TOKEN": "tok"}).arm.catalog_sync is True

    monkeypatch.setenv("REBOT_TRIGGER_TOKEN", "tok")
    monkeypatch.setenv("WAKEWORD_BACKEND", "disabled")
    monkeypatch.setenv("AUDIO_INPUT_DEVICE", "test-in")
    monkeypatch.setenv("AUDIO_OUTPUT_DEVICE", "test-out")
    default_cfg = load_config(DEFAULT_APP_CONFIG)
    parsed_default = parse_showroom_config(
        default_cfg.metadata["showroom"],
        env={"REBOT_TRIGGER_TOKEN": "tok"},
    )
    assert parsed_default.arm.catalog_sync is False

    for name in ("mode-a.yaml", "mode-b1.yaml", "mode-b2.yaml"):
        cfg = load_config(DEPLOY_DIR / name)
        showroom = parse_showroom_config(
            cfg.metadata["showroom"], env={"REBOT_TRIGGER_TOKEN": "tok"}
        )
        assert showroom.arm.catalog_sync is True, name
        assert showroom.arm.catalog_poll_s == pytest.approx(10.0)
        assert "dance" in showroom.actions and "lift" in showroom.actions


def json_clone(value: Any) -> Any:
    import json

    return json.loads(json.dumps(value))


# ── Disabled: no catalog request, identical YAML behavior ─────────────────


@pytest.mark.asyncio
async def test_catalog_sync_disabled_makes_no_catalog_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with FakeCatalogArmServer() as arm:
        arm.catalog_payload = _catalog(
            "r1", ("wave", _invocation(["挥挥手"]))
        )
        app = await _make_app(monkeypatch, arm.base_url, catalog_sync=False)
        try:
            app.catalog_sync.start()  # no-op when disabled
            assert await app.catalog_sync.sync_once() is False
            await asyncio.sleep(0.05)
            assert arm.catalog_hits == 0

            await app.on_user_utterance("跳个舞")
            assert len(arm.triggers) == 1
            assert arm.triggers[0]["action"] == "dance"
            await app.on_user_utterance("挥挥手")
            assert len(arm.triggers) == 1

            status = app.catalog_sync.status()
            assert status["source"] == "yaml"
            assert status["revision"] is None
            assert status["last_sync_ok"] is None
            assert status["last_sync_age_s"] is None
            assert [a["key"] for a in status["active"]] == ["dance", "lift"]
            assert status["rejected"] == []
        finally:
            await app.catalog_sync.stop()
            await app.showroom_service.close()


# ── Add / change / remove / re-record / merge ────────────────────────────


@pytest.mark.asyncio
async def test_catalog_sync_add_change_remove_rerecord_and_merge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with FakeCatalogArmServer() as arm:
        app = await _make_app(monkeypatch, arm.base_url, catalog_sync=True)
        try:
            # Before first sync: YAML actions active, wave not present.
            assert app.showroom_router.route("挥挥手").kind != ShowroomRouteKind.ACTION
            await app.on_user_utterance("跳个舞")
            assert arm.triggers[-1]["action"] == "dance"

            # First catalog: dance falls back to YAML invocation (null), lift is
            # overridden by catalog invocation, wave is new, ghost is button-only.
            arm.catalog_payload = _catalog(
                "rev-1",
                ("dance", None),
                ("lift", _invocation(["举高高"], "好，看我的。")),
                ("wave", _invocation(["挥挥手"], "好的，请欣赏。")),
                ("ghost", None),
            )
            assert await app.catalog_sync.sync_once() is True
            status = app.catalog_sync.status()
            assert status["source"] == "catalog"
            assert status["revision"] == "rev-1"
            assert status["last_sync_ok"] is True
            assert isinstance(status["last_sync_age_s"], float)
            assert [a["key"] for a in status["active"]] == ["dance", "ghost", "lift", "wave"]
            ghost = next(a for a in status["active"] if a["key"] == "ghost")
            assert ghost["phrases"] == [] and ghost["start"] == ""
            assert status["rejected"] == []
            # Catalog request uses Bearer auth and never leaks token into status.
            assert arm.catalog_headers[-1]["Authorization"] == f"Bearer {TEST_TOKEN}"
            assert TEST_TOKEN not in repr(status)

            # New wave phrase triggers exactly once per utterance.
            await app.on_user_utterance("挥挥手")
            assert len(arm.triggers) == 2
            assert arm.triggers[-1]["action"] == "wave"
            assert app.slv.spoken[-1] == "好的，请欣赏。"
            assert sum(1 for t in arm.triggers if t["action"] == "wave") == 1

            # Dance falls back to YAML phrases; lift uses catalog override.
            await app.on_user_utterance("跳个舞")
            assert arm.triggers[-1]["action"] == "dance"
            await app.on_user_utterance("举高高")
            assert arm.triggers[-1]["action"] == "lift"
            before = len(arm.triggers)
            await app.on_user_utterance("举起来")  # old YAML phrase overridden away
            assert len(arm.triggers) == before

            # Button-only ghost triggers via button snapshot; no voice phrase.
            res = await app.showroom_service.trigger(
                "ghost", snapshot=app.catalog_sync.current(), speak=False
            )
            assert res.started is True
            assert arm.triggers[-1]["action"] == "ghost"

            # Change phrase: old phrase stops working, new phrase works.
            arm.catalog_payload = _catalog(
                "rev-2",
                ("dance", None),
                ("lift", _invocation(["举高高"], "好，看我的。")),
                ("wave", _invocation(["招招手"], "好的，请欣赏。")),
            )
            assert await app.catalog_sync.sync_once() is True
            before = len(arm.triggers)
            await app.on_user_utterance("挥挥手")
            assert len(arm.triggers) == before
            await app.on_user_utterance("招招手")
            assert len(arm.triggers) == before + 1
            assert arm.triggers[-1]["action"] == "wave"

            # Re-record same key (new start line) without any config change.
            arm.catalog_payload = _catalog(
                "rev-3",
                ("dance", None),
                ("lift", _invocation(["举高高"], "好，看我的。")),
                ("wave", _invocation(["招招手"], "新的开场。")),
            )
            assert await app.catalog_sync.sync_once() is True
            await app.on_user_utterance("招招手")
            assert arm.triggers[-1]["action"] == "wave"
            assert app.slv.spoken[-1] == "新的开场。"

            # Delete wave: cannot trigger; keys missing from catalog (dance/lift)
            # also become untriggerable even though YAML has them.
            arm.catalog_payload = _catalog("rev-4")
            assert await app.catalog_sync.sync_once() is True
            status = app.catalog_sync.status()
            assert status["active"] == []
            before = len(arm.triggers)
            await app.on_user_utterance("招招手")
            await app.on_user_utterance("跳个舞")
            await app.on_user_utterance("举高高")
            assert len(arm.triggers) == before
        finally:
            await app.catalog_sync.stop()
            await app.showroom_service.close()


# ── Per-action rejection, reasons, order independence ────────────────────


def test_catalog_rejected_actions_reasons_and_order_independence() -> None:
    base_raw = {
        "arm": {
            "base_url": "http://127.0.0.1:5000",
            "token_env": "REBOT_TRIGGER_TOKEN",
            "catalog_sync": True,
        },
        "actions": {"dance": {"phrases": ["跳个舞"], "start": "好，看我跳。"}},
        "stop_phrases": ["别跳了", "不要动了"],
        "replies": {
            "ARM_BUSY": "机械臂正忙。",
            "ARM_IN_TELEOP": "机械臂正在遥操作。",
            "ARM_OFFLINE": "机械臂离线。",
            "ARM_ESTOP": "机械臂已锁定。",
            "unknown": "机械臂暂时没有开始。",
        },
        "reachy": {"enabled": False},
    }
    config = parse_showroom_config(base_raw, env={"REBOT_TRIGGER_TOKEN": "tok"})

    good_wave = ("wave", _invocation(["挥挥手"], "好的，请欣赏。"))
    bad_entries = [
        ("bad_stop", _invocation(["停下"], "好的。")),
        ("bad_neg", _invocation(["不要跳舞"], "好的。")),
        ("bad_short", _invocation(["挥"], "好的。")),
        ("dup_a", _invocation(["转个圈"], "好的。")),
        ("dup_b", _invocation(["转个圈"], "好的。")),
        ("bad_start_other", _invocation(["点点头"], "好，看它挥挥手。")),
        ("bad_start_self", _invocation(["摇摇头"], "好的，摇摇头。")),
        ("bad_reply", _invocation(["故障"], "好的。")),
        ("bad_stop_phrase", _invocation(["别跳了"], "好的。")),
        ("overlap_a", _invocation(["拍拍手"], "好的。")),
        ("overlap_b", _invocation(["拍拍手吧"], "好的。")),
    ]

    from ovs_agent.apps.showroom_director.catalog import build_catalog_snapshot

    results = []
    for entries in ([good_wave, *bad_entries], [*reversed(bad_entries), good_wave]):
        payload = {"revision": "r-reject", "actions": [
            {"key": k, "invocation": inv} for k, inv in entries
        ]}
        snap = build_catalog_snapshot(config, payload)
        results.append(snap)

    baseline = results[0]
    for snap in results:
        # Spanning phrase overlap does not kill the action whose own phrase is
        # valid: overlap_a ("拍拍手") stays active, overlap_b ("拍拍手吧") is
        # rejected because its phrase routes to BLOCKED due to overlap_a.
        assert list(snap.actions) == ["overlap_a", "wave"]
        rejected = dict(snap.rejected)
        assert "wave" not in rejected
        assert "overlap_a" not in rejected
        for bad_key, _ in bad_entries:
            if bad_key == "overlap_a":
                continue
            assert bad_key in rejected, bad_key
            assert rejected[bad_key].strip()
        assert "STOP" in rejected["bad_stop"]
        assert "STOP" in rejected["bad_neg"]
        assert "STOP" in rejected["bad_stop_phrase"]
        assert "shorter than 2" in rejected["bad_short"]
        assert "duplicate phrase" in rejected["dup_a"]
        assert "duplicate phrase" in rejected["dup_b"]
        assert "start" in rejected["bad_start_other"]
        assert "start" in rejected["bad_start_self"]
        assert "fixed reply" in rejected["bad_reply"]
        assert "conflict" in rejected["overlap_b"]
        assert "overlap_a" in rejected["overlap_b"]
        assert "拍拍手" in rejected["overlap_b"]
        assert set(rejected) == set(dict(baseline.rejected))
    assert dict(results[0].rejected) == dict(results[1].rejected)

    # A rejected catalog action must NOT fall back to the same-key YAML entry.
    bad_dance = build_catalog_snapshot(
        config,
        {
            "revision": "r-no-fallback",
            "actions": [
                {"key": "dance", "invocation": _invocation(["停下"], "好的。")},
                {"key": "wave", "invocation": _invocation(["挥挥手"], "好的，请欣赏。")},
            ],
        },
    )
    assert list(bad_dance.actions) == ["wave"]
    assert "dance" in dict(bad_dance.rejected)

    # Successful sync to an empty catalog means no active voice actions.
    empty = build_catalog_snapshot(config, {"revision": "r-empty", "actions": []})
    assert dict(empty.actions) == {}
    assert empty.rejected == ()


# ── Bad arm data: keep last valid set, stop works, logs quiet ────────────


@pytest.mark.asyncio
async def test_catalog_bad_data_keeps_last_valid_stop_immediate_and_logs_quiet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with FakeCatalogArmServer() as arm:
        app = await _make_app(
            monkeypatch,
            arm.base_url,
            catalog_sync=True,
            request_timeout_s=0.2,
        )
        try:
            arm.catalog_payload = _catalog(
                "rev-good", ("wave", _invocation(["挥挥手"], "好的，请欣赏。"))
            )
            assert await app.catalog_sync.sync_once() is True
            assert await app.catalog_sync.sync_once() is True  # same revision -> no rebuild
            assert app.catalog_sync.status()["source"] == "catalog"

            records: list[logging.LogRecord] = []

            class _Collect(logging.Handler):
                def emit(self, record: logging.LogRecord) -> None:
                    records.append(record)

            pkg_logger = logging.getLogger("ovs_agent.apps.showroom_director")
            handler = _Collect()
            old_level = pkg_logger.level
            pkg_logger.addHandler(handler)
            pkg_logger.setLevel(logging.INFO)

            timeout_release = asyncio.Event()

            async def _timeout_handler(request: web.Request) -> web.Response:
                await timeout_release.wait()
                return web.json_response({"revision": "late", "actions": []})

            async def _disconnect_handler(request: web.Request) -> web.StreamResponse:
                request.transport.abort()  # type: ignore[union-attr]
                await asyncio.sleep(0.01)
                return web.Response(status=200, text="{}")

            bad_cases: list[tuple[str, Callable[[web.Request], Any]]] = [
                ("non_json", lambda r: web.Response(status=200, text="not json")),
                ("structure", lambda r: web.json_response({"revision": "x", "actions": "nope"})),
                (
                    "too_large",
                    lambda r: web.Response(
                        status=200,
                        body=b"{" + b" " * (256 * 1024 + 10) + b"}",
                        content_type="application/json",
                    ),
                ),
                (
                    "too_many",
                    lambda r: web.json_response(
                        {
                            "revision": "many",
                            "actions": [
                                {"key": f"a{i}", "invocation": None} for i in range(101)
                            ],
                        }
                    ),
                ),
                (
                    "401",
                    lambda r: web.json_response(
                        {"code": "UNAUTHORIZED", "message": "no"}, status=401
                    ),
                ),
                (
                    "deep_json",
                    lambda r: web.Response(
                        status=200,
                        text="[" * 5000 + "]" * 5000,
                        content_type="application/json",
                    ),
                ),
                ("timeout", _timeout_handler),
                ("disconnect", _disconnect_handler),
            ]
            try:
                for name, handler_fn in bad_cases:
                    arm.catalog_handler = handler_fn
                    ok = await app.catalog_sync.sync_once()
                    assert ok is False, name
                    timeout_release.set()
                    await asyncio.sleep(0.05)
                    timeout_release.clear()

                    status = app.catalog_sync.status()
                    assert status["source"] == "catalog", name
                    assert status["revision"] == "rev-good", name
                    assert status["last_sync_ok"] is False, name
                    assert "wave" in app.catalog_sync.current().actions, name

                    # Voice still uses last valid actions.
                    before = len(arm.triggers)
                    await app.on_user_utterance("挥挥手")
                    assert len(arm.triggers) == before + 1, name
                    assert arm.triggers[-1]["action"] == "wave", name

                    # Stop still delivered immediately in every bad-data state.
                    stops_before = len(arm.stops)
                    t0 = time.monotonic()
                    stop_res = await asyncio.wait_for(
                        app.showroom_service.stop(source=name, cancel_dialogue=False),
                        timeout=0.5,
                    )
                    elapsed = time.monotonic() - t0
                    assert stop_res.ok is True, name
                    assert len(arm.stops) == stops_before + 1, name
                    assert elapsed < 0.5, (name, elapsed)

                # Same failure repeated must not spam logs.
                arm.catalog_handler = bad_cases[0][1]
                records.clear()
                for _ in range(10):
                    assert await app.catalog_sync.sync_once() is False
                warning_records = [r for r in records if r.levelno >= logging.WARNING]
                assert len(warning_records) == 1
                all_text = "\n".join(r.getMessage() for r in records)
                assert TEST_TOKEN not in all_text
            finally:
                pkg_logger.removeHandler(handler)
                pkg_logger.setLevel(old_level)

            # Recovery with same revision keeps last valid set and marks ok.
            arm.catalog_handler = None
            arm.catalog_payload = _catalog(
                "rev-good", ("wave", _invocation(["挥挥手"], "好的，请欣赏。"))
            )
            assert await app.catalog_sync.sync_once() is True
            assert app.catalog_sync.status()["last_sync_ok"] is True
            # Stale revision unchanged -> router object not rebuilt.
            snap = app.catalog_sync.current()
            assert await app.catalog_sync.sync_once() is True
            assert app.catalog_sync.current() is snap
        finally:
            await app.catalog_sync.stop()
            await app.showroom_service.close()


@pytest.mark.asyncio
async def test_catalog_inflight_bad_fetch_does_not_block_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with FakeCatalogArmServer() as arm:
        app = await _make_app(
            monkeypatch, arm.base_url, catalog_sync=True, request_timeout_s=5.0
        )
        try:
            started = asyncio.Event()
            release = asyncio.Event()

            async def _slow_bad_handler(request: web.Request) -> web.Response:
                started.set()
                await release.wait()
                return web.Response(status=200, text="not json")

            arm.catalog_handler = _slow_bad_handler
            fetch_task = asyncio.create_task(app.catalog_sync.sync_once())
            await asyncio.wait_for(started.wait(), timeout=1.0)

            stops_before = len(arm.stops)
            t0 = time.monotonic()
            stop_res = await asyncio.wait_for(
                app.showroom_service.stop(source="inflight", cancel_dialogue=False),
                timeout=0.5,
            )
            assert stop_res.ok is True
            assert len(arm.stops) == stops_before + 1
            assert time.monotonic() - t0 < 0.5
            assert not fetch_task.done()

            release.set()
            assert await asyncio.wait_for(fetch_task, timeout=2.0) is False
        finally:
            await app.catalog_sync.stop()
            await app.showroom_service.close()


# ── Auto-start when constructed inside a running loop ────────────────────


@pytest.mark.asyncio
async def test_catalog_sync_autostarts_when_app_constructed_in_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with FakeCatalogArmServer() as arm:
        arm.catalog_payload = _catalog(
            "rev-auto", ("wave", _invocation(["挥挥手"], "好的，请欣赏。"))
        )
        app = await _make_app(
            monkeypatch, arm.base_url, catalog_sync=True, keep_auto_poller=True
        )
        try:
            await _wait_for(
                lambda: app.catalog_sync.status()["source"] == "catalog"
                and app.catalog_sync.status()["revision"] == "rev-auto"
            )
            assert "wave" in app.catalog_sync.current().actions
            await app.on_user_utterance("挥挥手")
            assert arm.triggers[-1]["action"] == "wave"
        finally:
            await app.showroom_service.close()


# ── Startup with arm offline, auto-recover via polling ───────────────────


def _free_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


@pytest.mark.asyncio
async def test_catalog_startup_arm_offline_uses_yaml_then_recovers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    port = _free_port()
    app = await _make_app(
        monkeypatch,
        f"http://127.0.0.1:{port}",
        catalog_sync=True,
        request_timeout_s=0.5,
        connect_timeout_s=0.2,
    )
    app.catalog_sync._poll_interval_s = 0.05
    arm = FakeCatalogArmServer(port=port)
    try:
        app.catalog_sync.start()
        await _wait_for(lambda: app.catalog_sync.status()["last_sync_ok"] is False)
        status = app.catalog_sync.status()
        assert status["source"] == "yaml"
        # Voice routing still works with YAML actions (arm offline -> honest error,
        # but the action is recognized as configured).
        decision = app.showroom_router.route("跳个舞")
        assert decision.kind == ShowroomRouteKind.ACTION
        assert decision.action_key == "dance"

        arm.catalog_payload = _catalog(
            "rev-online", ("wave", _invocation(["挥挥手"], "好的，请欣赏。"))
        )
        await arm.start()
        try:
            await _wait_for(
                lambda: app.catalog_sync.status()["source"] == "catalog"
                and app.catalog_sync.status()["revision"] == "rev-online"
            )
            assert "wave" in app.catalog_sync.current().actions
            await app.on_user_utterance("挥挥手")
            assert arm.triggers[-1]["action"] == "wave"
        finally:
            await arm.close()
    finally:
        await app.catalog_sync.stop()
        await app.showroom_service.close()


# ── Snapshot atomicity: route -> speak same snapshot; switch mid-execution ─


@pytest.mark.asyncio
async def test_catalog_snapshot_atomic_route_to_speak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with FakeCatalogArmServer() as arm:
        app = await _make_app(monkeypatch, arm.base_url, catalog_sync=True)
        try:
            arm.catalog_payload = _catalog(
                "old", ("wave", _invocation(["挥挥手"], "旧开场。"))
            )
            assert await app.catalog_sync.sync_once() is True

            arm.catalog_payload = _catalog(
                "new", ("wave", _invocation(["招招手"], "新开场。"))
            )
            orig_trigger = app.showroom_service.trigger
            seen_snapshots: list[Any] = []

            async def _wrapped_trigger(action_key: str, **kwargs: Any) -> Any:
                seen_snapshots.append(kwargs.get("snapshot"))
                if len(seen_snapshots) == 1:
                    # Switch snapshot AFTER routing, BEFORE trigger/speak.
                    assert await app.catalog_sync.sync_once() is True
                return await orig_trigger(action_key, **kwargs)

            app.showroom_service.trigger = _wrapped_trigger  # type: ignore[method-assign]
            await app.on_user_utterance("挥挥手")
            assert len(arm.triggers) == 1
            assert arm.triggers[0]["action"] == "wave"
            assert app.slv.spoken[-1] == "旧开场。"
            assert seen_snapshots[0].revision == "old"

            # Old phrase is gone in the new snapshot; new phrase uses new start.
            await app.on_user_utterance("挥挥手")
            assert len(arm.triggers) == 1
            await app.on_user_utterance("招招手")
            assert len(arm.triggers) == 2
            assert app.slv.spoken[-1] == "新开场。"
            assert seen_snapshots[-1].revision == "new"
        finally:
            await app.catalog_sync.stop()
            await app.showroom_service.close()


@pytest.mark.asyncio
async def test_catalog_snapshot_switch_mid_execution_20x(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with FakeCatalogArmServer() as arm:
        app = await _make_app(monkeypatch, arm.base_url, catalog_sync=True)
        try:
            gate: dict[str, Any] = {"wait": False, "started": None, "release": None}

            async def _trigger_handler(request: web.Request, body: dict[str, Any]) -> web.Response:
                if gate["wait"]:
                    gate["started"].set()
                    await gate["release"].wait()
                return web.json_response(
                    {
                        "run_id": f"run-{len(arm.triggers)}",
                        "status": "running",
                        "expected_duration_s": 5.0,
                        "deduplicated": False,
                    },
                    status=202,
                )

            arm.trigger_handler = _trigger_handler

            for i in range(20):
                arm.catalog_payload = _catalog(
                    f"old-{i}", ("wave", _invocation(["挥挥手"], f"旧开场{i}。"))
                )
                assert await app.catalog_sync.sync_once() is True
                old_snapshot = app.catalog_sync.current()

                arm.catalog_payload = _catalog(
                    f"new-{i}", ("wave", _invocation(["挥挥手"], f"新开场{i}。"))
                )
                gate["wait"] = True
                gate["started"] = asyncio.Event()
                gate["release"] = asyncio.Event()

                task = asyncio.create_task(
                    app.showroom_service.trigger("wave", snapshot=old_snapshot)
                )
                await asyncio.wait_for(gate["started"].wait(), timeout=1.0)
                # Swap snapshot while the trigger HTTP request is in flight.
                assert await app.catalog_sync.sync_once() is True
                new_snapshot = app.catalog_sync.current()
                assert new_snapshot.revision == f"new-{i}"
                assert new_snapshot.actions["wave"].start == f"新开场{i}。"

                gate["release"].set()
                res = await asyncio.wait_for(task, timeout=2.0)
                assert res.started is True
                assert res.spoken_text == f"旧开场{i}。"
                assert app.slv.spoken[-1] == f"旧开场{i}。"
                assert arm.triggers[-1]["action"] == "wave"

                # Stop after the snapshot switch still reaches the arm immediately.
                stops_before = len(arm.stops)
                stop_res = await asyncio.wait_for(
                    app.showroom_service.stop(source=f"loop-{i}", cancel_dialogue=False),
                    timeout=1.0,
                )
                assert stop_res.ok is True
                assert len(arm.stops) == stops_before + 1
                gate["wait"] = False
        finally:
            await app.catalog_sync.stop()
            await app.showroom_service.close()


# ── Status endpoint auth/fields ──────────────────────────────────────────


@pytest.mark.asyncio
async def test_catalog_status_endpoint_auth_and_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with FakeCatalogArmServer() as arm:
        app = await _make_app(monkeypatch, arm.base_url, catalog_sync=True)
        dashboard = next(p for p in app.plugins if isinstance(p, DebugDashboardPlugin))
        dashboard._port = 0
        await dashboard.start()
        dash_port = dashboard._site._server.sockets[0].getsockname()[1]
        base = f"http://127.0.0.1:{dash_port}"
        try:
            async with aiohttp.ClientSession() as http:
                async with http.get(f"{base}/api/showroom/actions") as r:
                    assert r.status == 401
                headers = {"Authorization": f"Bearer {CONTROL_KEY}"}
                async with http.get(f"{base}/api/showroom/actions", headers=headers) as r:
                    assert r.status == 200
                    body = await r.json()
                    assert body["source"] == "yaml"
                    assert body["revision"] is None
                    assert body["last_sync_ok"] is None
                    assert body["last_sync_age_s"] is None
                    assert [a["key"] for a in body["active"]] == ["dance", "lift"]
                    assert body["rejected"] == []
                    assert body["warnings"] == []

                arm.catalog_payload = _catalog(
                    "rev-http",
                    ("wave", _invocation(["挥挥手"], "好的，请欣赏。")),
                    ("bad", _invocation(["停下"], "好的。")),
                )
                assert await app.catalog_sync.sync_once() is True
                async with http.get(f"{base}/api/showroom/actions", headers=headers) as r:
                    assert r.status == 200
                    body = await r.json()
                    assert body["source"] == "catalog"
                    assert body["revision"] == "rev-http"
                    assert body["last_sync_ok"] is True
                    assert body["last_sync_age_s"] >= 0.0
                    assert [a["key"] for a in body["active"]] == ["wave"]
                    assert body["active"][0]["phrases"] == ["挥挥手"]
                    assert body["active"][0]["start"] == "好的，请欣赏。"
                    rejected = {item["key"]: item["reason"] for item in body["rejected"]}
                    assert "bad" in rejected and "STOP" in rejected["bad"]
                    assert body["warnings"] == []
        finally:
            await dashboard.stop()
            await app.catalog_sync.stop()
            await app.showroom_service.close()


# ── Clean poller shutdown ────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_catalog_poller_shutdown_is_clean(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with FakeCatalogArmServer() as arm:
        app = await _make_app(monkeypatch, arm.base_url, catalog_sync=True)
        try:
            started = asyncio.Event()
            release = asyncio.Event()

            async def _hang_handler(request: web.Request) -> web.Response:
                started.set()
                await release.wait()
                return web.json_response({"revision": "r", "actions": []})

            arm.catalog_handler = _hang_handler
            app.catalog_sync._poll_interval_s = 0.05
            app.catalog_sync.start()
            task = app.catalog_sync._task
            assert task is not None
            await asyncio.wait_for(started.wait(), timeout=1.0)

            await asyncio.wait_for(app.catalog_sync.stop(), timeout=1.0)
            assert task.done()
            assert app.catalog_sync._task is None
            release.set()
            await asyncio.sleep(0.02)

            # App shutdown also stops the poller cleanly.
            arm.catalog_handler = None
            arm.catalog_payload = _catalog(
                "r-sd", ("wave", _invocation(["挥挥手"], "好的，请欣赏。"))
            )

            async def _noop_shutdown(self: Any) -> None:
                return None

            monkeypatch.setattr(BaseApp, "shutdown", _noop_shutdown)
            app.catalog_sync.start()
            task2 = app.catalog_sync._task
            assert task2 is not None
            await app.shutdown()
            assert task2.done()
        finally:
            await app.catalog_sync.stop()
            await app.showroom_service.close()

# ── Fix 1: deleted/rejected actions keep negated STOP phrases ────────────


@pytest.mark.asyncio
async def test_catalog_deleted_action_negated_stop_final_and_partial_while_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with FakeCatalogArmServer() as arm:
        app = await _make_app(monkeypatch, arm.base_url, catalog_sync=True)
        try:
            wave_inv = _invocation(["挥挥手", "挥手"], "好的，请欣赏。")
            arm.catalog_payload = _catalog("r1", ("wave", wave_inv))
            assert await app.catalog_sync.sync_once() is True
            for neg in ("不要挥手", "别挥手了", "不要再挥手了", "别挥挥手"):
                assert app.showroom_router.route(neg).kind == ShowroomRouteKind.STOP, neg
            assert app.showroom_router.route("挥挥手").kind == ShowroomRouteKind.ACTION

            # Action is executing.
            await app.on_user_utterance("挥挥手")
            assert len(arm.triggers) == 1
            assert arm.triggers[-1]["action"] == "wave"

            # Delete wave from catalog while it is running.
            arm.catalog_payload = _catalog("r2")
            assert await app.catalog_sync.sync_once() is True
            assert app.catalog_sync.status()["active"] == []
            assert app.showroom_router.route("挥挥手").kind != ShowroomRouteKind.ACTION
            for neg in ("不要挥手", "别挥手了", "不要再挥手了", "别挥挥手"):
                assert app.showroom_router.route(neg).kind == ShowroomRouteKind.STOP, neg

            # Final utterance path: STOP reaches the arm, old phrase triggers nothing.
            triggers_before = len(arm.triggers)
            stops_before = len(arm.stops)
            await app.on_user_utterance("不要挥手")
            assert len(arm.stops) == stops_before + 1
            assert len(arm.triggers) == triggers_before

            # Partial ASR path: re-add wave, start it, delete again, then partial.
            arm.catalog_payload = _catalog("r3", ("wave", wave_inv))
            assert await app.catalog_sync.sync_once() is True
            await app.on_user_utterance("挥挥手")
            assert len(arm.triggers) == triggers_before + 1
            arm.catalog_payload = _catalog("r4")
            assert await app.catalog_sync.sync_once() is True
            triggers_before = len(arm.triggers)
            stops_before = len(arm.stops)
            handled = await app._on_raw_asr_partial("不要挥手")
            assert handled is True
            await _wait_for(lambda: len(arm.stops) >= stops_before + 1)
            await asyncio.sleep(0.02)
            assert len(arm.stops) == stops_before + 1
            assert len(arm.triggers) == triggers_before

            await app.on_user_utterance("挥挥手")
            assert len(arm.triggers) == triggers_before
        finally:
            await app.showroom_service.close()


@pytest.mark.asyncio
async def test_catalog_stop_history_includes_rejected_and_excludes_single_char(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with FakeCatalogArmServer() as arm:
        app = await _make_app(monkeypatch, arm.base_url, catalog_sync=True)
        try:
            arm.catalog_payload = _catalog(
                "h1",
                ("wave", _invocation(["挥挥手"], "好的，请欣赏。")),
                # rejected (start self-triggers via wave), but phrase still seen
                ("rejected_wave", _invocation(["摆摆手"], "好，看它挥挥手。")),
                # rejected single-char phrase must NOT enter the stop history
                ("single_char", _invocation(["摆"], "好的。")),
            )
            assert await app.catalog_sync.sync_once() is True
            assert list(app.catalog_sync.current().actions) == ["wave"]

            arm.catalog_payload = _catalog("h2")
            assert await app.catalog_sync.sync_once() is True
            assert app.showroom_router.route("不要摆摆手").kind == ShowroomRouteKind.STOP
            assert app.showroom_router.route("摆摆手").kind != ShowroomRouteKind.ACTION
            assert app.showroom_router.route("不要摆").kind != ShowroomRouteKind.STOP
            # YAML phrases stay in the stop history too.
            assert app.showroom_router.route("不要跳舞").kind == ShowroomRouteKind.STOP
        finally:
            await app.showroom_service.close()


@pytest.mark.asyncio
async def test_catalog_stop_history_cap_keeps_yaml_and_current(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = await _make_app(monkeypatch, "http://127.0.0.1:1", catalog_sync=True)
    try:
        sync = app.catalog_sync
        initial = list(sync._seen_phrases)
        assert "跳个舞" in initial and "举起来" in initial
        # Fill to the 2000 cap, then add a protected current-catalog phrase.
        filler = [f"历史口令{i}" for i in range(2000 - len(initial))]
        merged = sync._merge_seen_phrases(filler, protected=[])
        assert len(merged) == catalog_module.MAX_NEGATED_STOP_PHRASES
        sync._seen_phrases = merged
        merged2 = sync._merge_seen_phrases(["当前口令"], protected=["当前口令"])
        assert len(merged2) <= catalog_module.MAX_NEGATED_STOP_PHRASES
        assert "当前口令" in merged2
        assert "跳个舞" in merged2 and "举起来" in merged2
        assert filler[0] not in merged2  # oldest unprotected evicted
        assert filler[-1] in merged2
    finally:
        await app.showroom_service.close()


# ── Fix 2: route conflict rejects only the offending action ──────────────


def test_catalog_route_conflict_rejects_only_conflicting_action() -> None:
    raw = {
        "arm": {
            "base_url": "http://127.0.0.1:5000",
            "token_env": "REBOT_TRIGGER_TOKEN",
            "catalog_sync": True,
        },
        "actions": {"dance": {"phrases": ["跳个舞", "跳舞"], "start": "好，看我跳。"}},
        "stop_phrases": ["别跳了", "不要动了"],
        "replies": {
            "ARM_BUSY": "机械臂正忙。",
            "ARM_IN_TELEOP": "机械臂正在遥操作。",
            "ARM_OFFLINE": "机械臂离线。",
            "ARM_ESTOP": "机械臂已锁定。",
            "unknown": "机械臂暂时没有开始。",
        },
        "reachy": {"enabled": False},
    }
    config = parse_showroom_config(raw, env={"REBOT_TRIGGER_TOKEN": "tok"})
    entries = [
        {"key": "dance", "invocation": None},
        {"key": "spin", "invocation": _invocation(["跳舞转圈"], "好的。")},
    ]
    results = []
    for ordered in (entries, list(reversed(entries))):
        snap = catalog_module.build_catalog_snapshot(
            config, {"revision": "r-spin", "actions": ordered}
        )
        results.append(snap)
        assert list(snap.actions) == ["dance"]
        rejected = dict(snap.rejected)
        assert set(rejected) == {"spin"}
        reason = rejected["spin"]
        assert "conflict" in reason
        assert "dance" in reason
        assert "跳舞" in reason
        assert snap.router.route("跳个舞").kind == ShowroomRouteKind.ACTION
        assert snap.router.route("跳舞").kind == ShowroomRouteKind.ACTION
        assert snap.router.route("跳舞转圈").kind != ShowroomRouteKind.ACTION
    assert dict(results[0].rejected) == dict(results[1].rejected)


# ── Fix 3: validation off the event loop + cancellation ──────────────────


@pytest.mark.asyncio
async def test_catalog_slow_build_stop_latency_20x(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with FakeCatalogArmServer() as arm:
        app = await _make_app(monkeypatch, arm.base_url, catalog_sync=True)
        try:
            orig_build = catalog_module.build_catalog_snapshot
            gate_info: dict[str, dict[str, threading.Event]] = {}

            def slow_build(*args: Any, **kwargs: Any) -> Any:
                info = gate_info["current"]
                info["started"].set()
                info["gate"].wait(5.0)
                try:
                    return orig_build(*args, **kwargs)
                finally:
                    info["finished"].set()

            monkeypatch.setattr(catalog_module, "build_catalog_snapshot", slow_build)
            for i in range(20):
                arm.catalog_payload = _catalog(
                    f"slow-{i}",
                    ("wave", _invocation(["挥挥手"], f"开场{i}。")),
                )
                info = {
                    "started": threading.Event(),
                    "gate": threading.Event(),
                    "finished": threading.Event(),
                }
                gate_info["current"] = info
                task = asyncio.create_task(app.catalog_sync.sync_once())
                await _wait_for(lambda: info["started"].is_set())
                # While the build thread is blocked, routing/stop keep working.
                assert app.showroom_router.route("停下").kind == ShowroomRouteKind.STOP
                if i == 0:
                    assert app.showroom_router.route("跳个舞").kind == ShowroomRouteKind.ACTION
                else:
                    assert app.showroom_router.route("挥挥手").kind == ShowroomRouteKind.ACTION
                stops_before = len(arm.stops)
                t0 = time.monotonic()
                stop_res = await asyncio.wait_for(
                    app.showroom_service.stop(source=f"slow-{i}", cancel_dialogue=False),
                    timeout=1.0,
                )
                elapsed = time.monotonic() - t0
                assert stop_res.ok is True
                assert len(arm.stops) == stops_before + 1
                assert elapsed < 0.2, elapsed

                info["gate"].set()
                assert await asyncio.wait_for(task, timeout=2.0) is True
                assert info["finished"].is_set()
                assert app.catalog_sync.status()["revision"] == f"slow-{i}"
                assert "wave" in app.catalog_sync.current().actions
        finally:
            await app.showroom_service.close()


@pytest.mark.asyncio
async def test_catalog_cancelled_slow_build_never_applies_and_shutdown_clean(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with FakeCatalogArmServer() as arm:
        app = await _make_app(monkeypatch, arm.base_url, catalog_sync=True)
        try:
            arm.catalog_payload = _catalog(
                "base", ("wave", _invocation(["挥挥手"], "旧开场。"))
            )
            assert await app.catalog_sync.sync_once() is True
            old_snapshot = app.catalog_sync.current()
            assert old_snapshot.actions["wave"].start == "旧开场。"

            orig_build = catalog_module.build_catalog_snapshot

            def make_slow(gate_info: dict[str, Any]) -> Any:
                def slow_build(*args: Any, **kwargs: Any) -> Any:
                    info = gate_info["current"]
                    info["started"].set()
                    info["gate"].wait(5.0)
                    try:
                        return orig_build(*args, **kwargs)
                    finally:
                        info["finished"].set()

                return slow_build

            gate_info: dict[str, Any] = {}
            monkeypatch.setattr(
                catalog_module, "build_catalog_snapshot", make_slow(gate_info)
            )

            # 1) stop() during a slow build cancels cleanly; result never applies.
            info = {
                "started": threading.Event(),
                "gate": threading.Event(),
                "finished": threading.Event(),
            }
            gate_info["current"] = info
            arm.catalog_payload = _catalog(
                "cancel-me", ("wave", _invocation(["挥挥手"], "不该生效。"))
            )
            app.catalog_sync._poll_interval_s = 0.05
            app.catalog_sync.start()
            await _wait_for(lambda: info["started"].is_set())
            await asyncio.wait_for(app.catalog_sync.stop(), timeout=1.0)
            assert app.catalog_sync._task is None
            info["gate"].set()
            await _wait_for(lambda: info["finished"].is_set())
            await asyncio.sleep(0.05)
            assert app.catalog_sync.current() is old_snapshot
            assert app.catalog_sync.status()["revision"] == "base"
            assert app.catalog_sync.current().actions["wave"].start == "旧开场。"

            # 2) app.shutdown() during a slow build stops the poller cleanly too.
            info2 = {
                "started": threading.Event(),
                "gate": threading.Event(),
                "finished": threading.Event(),
            }
            gate_info["current"] = info2
            arm.catalog_payload = _catalog(
                "shutdown-me", ("wave", _invocation(["挥挥手"], "也不该生效。"))
            )

            async def _noop_shutdown(self: Any) -> None:
                return None

            monkeypatch.setattr(BaseApp, "shutdown", _noop_shutdown)
            app.catalog_sync.start()
            task2 = app.catalog_sync._task
            assert task2 is not None
            await _wait_for(lambda: info2["started"].is_set())
            await asyncio.wait_for(app.shutdown(), timeout=1.0)
            assert task2.done()
            info2["gate"].set()
            await _wait_for(lambda: info2["finished"].is_set())
            await asyncio.sleep(0.05)
            assert app.catalog_sync.current() is old_snapshot
            assert app.catalog_sync.status()["revision"] == "base"
        finally:
            await app.showroom_service.close()


@pytest.mark.asyncio
async def test_catalog_validation_budget_failure_keeps_previous_and_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # First sync fails budget: keep YAML snapshot (no revision applied).
    async with FakeCatalogArmServer() as arm:
        app = await _make_app(monkeypatch, arm.base_url, catalog_sync=True)
        records: list[logging.LogRecord] = []

        class _Collect(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                records.append(record)

        pkg_logger = logging.getLogger("ovs_agent.apps.showroom_director")
        handler = _Collect()
        old_level = pkg_logger.level
        pkg_logger.addHandler(handler)
        pkg_logger.setLevel(logging.INFO)
        try:
            arm.catalog_payload = _catalog(
                "r-budget-1", ("wave", _invocation(["挥挥手"], "好的，请欣赏。"))
            )
            monkeypatch.setattr(catalog_module, "MAX_VALIDATION_SECONDS", -1.0)
            records.clear()
            assert await app.catalog_sync.sync_once() is False
            status = app.catalog_sync.status()
            assert status["source"] == "yaml"
            assert status["revision"] is None
            assert status["last_sync_ok"] is False
            assert [a["key"] for a in status["active"]] == ["dance", "lift"]
            assert app.showroom_router.route("跳个舞").kind == ShowroomRouteKind.ACTION
            # Same failure repeated only logs once.
            assert await app.catalog_sync.sync_once() is False
            assert await app.catalog_sync.sync_once() is False
            budget_warnings = [
                r
                for r in records
                if r.levelno >= logging.WARNING and "validation_budget" in r.getMessage()
            ]
            assert len(budget_warnings) == 1

            # Restore budget: next poll retries and applies.
            monkeypatch.setattr(catalog_module, "MAX_VALIDATION_SECONDS", 4.0)
            assert await app.catalog_sync.sync_once() is True
            status = app.catalog_sync.status()
            assert status["source"] == "catalog"
            assert status["revision"] == "r-budget-1"
            assert [a["key"] for a in status["active"]] == ["wave"]

            # Existing valid catalog survives a later budget failure unchanged.
            old_snapshot = app.catalog_sync.current()
            arm.catalog_payload = _catalog(
                "r-budget-2",
                ("wave", _invocation(["挥挥手"], "新的开场。")),
                ("other", _invocation(["招招手"], "好的。")),
            )
            monkeypatch.setattr(catalog_module, "MAX_VALIDATION_SECONDS", -1.0)
            records.clear()
            assert await app.catalog_sync.sync_once() is False
            assert app.catalog_sync.current() is old_snapshot
            status = app.catalog_sync.status()
            assert status["revision"] == "r-budget-1"
            assert status["last_sync_ok"] is False
            assert app.catalog_sync.current().actions["wave"].start == "好的，请欣赏。"
            assert len(
                [
                    r
                    for r in records
                    if r.levelno >= logging.WARNING and "validation_budget" in r.getMessage()
                ]
            ) == 1

            # Retry with restored budget applies the pending new revision.
            monkeypatch.setattr(catalog_module, "MAX_VALIDATION_SECONDS", 4.0)
            assert await app.catalog_sync.sync_once() is True
            assert app.catalog_sync.status()["revision"] == "r-budget-2"
            assert app.catalog_sync.current().actions["wave"].start == "新的开场。"
        finally:
            pkg_logger.removeHandler(handler)
            pkg_logger.setLevel(old_level)
            await app.showroom_service.close()


@pytest.mark.asyncio
async def test_catalog_validation_round_limit_also_fails_without_clearing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with FakeCatalogArmServer() as arm:
        app = await _make_app(monkeypatch, arm.base_url, catalog_sync=True)
        try:
            arm.catalog_payload = _catalog(
                "r-rounds", ("wave", _invocation(["挥挥手"], "好的，请欣赏。"))
            )
            monkeypatch.setattr(catalog_module, "MAX_VALIDATION_ROUNDS", 0)
            assert await app.catalog_sync.sync_once() is False
            assert app.catalog_sync.status()["source"] == "yaml"
            assert app.catalog_sync.status()["revision"] is None
            assert app.catalog_sync.status()["last_sync_ok"] is False
            monkeypatch.setattr(catalog_module, "MAX_VALIDATION_ROUNDS", 64)
            assert await app.catalog_sync.sync_once() is True
            assert app.catalog_sync.status()["revision"] == "r-rounds"
        finally:
            await app.showroom_service.close()


def test_catalog_history_warns_without_rejecting_and_own_phrase_stop_exception() -> None:
    base_raw = {
        "arm": {
            "base_url": "http://127.0.0.1:5000",
            "token_env": "REBOT_TRIGGER_TOKEN",
            "catalog_sync": True,
        },
        "actions": {"dance": {"phrases": ["跳个舞"], "start": "好，看我跳。"}},
        "stop_phrases": ["别跳了"],
        "replies": {
            "ARM_BUSY": "机械臂正忙。",
            "ARM_IN_TELEOP": "机械臂正在遥操作。",
            "ARM_OFFLINE": "机械臂离线。",
            "ARM_ESTOP": "机械臂已锁定。",
            "unknown": "机械臂暂时没有开始。",
        },
        "reachy": {"enabled": False},
    }

    # Pure historical phrase in a start line: action is KEPT, warning recorded.
    config = parse_showroom_config(base_raw, env={"REBOT_TRIGGER_TOKEN": "tok"})
    snap = catalog_module.build_catalog_snapshot(
        config,
        {
            "revision": "r-hist-start",
            "actions": [
                {
                    "key": "hello",
                    "invocation": _invocation(["点点头"], "不要挥手。"),
                }
            ],
        },
        seen_phrases=["挥手"],
    )
    assert "hello" in snap.actions
    assert dict(snap.rejected) == {}
    assert snap.warnings and "不要挥手" in snap.warnings[0]
    assert snap.router.route("不要挥手").kind == ShowroomRouteKind.STOP
    assert snap.router.route("点点头").kind == ShowroomRouteKind.ACTION

    # Pure historical phrase in a fixed reply: actions are KEPT + warning.
    raw_reply = json_clone(base_raw)
    raw_reply["replies"]["ARM_BUSY"] = "不要挥手。"
    config_reply = parse_showroom_config(raw_reply, env={"REBOT_TRIGGER_TOKEN": "tok"})
    snap_reply = catalog_module.build_catalog_snapshot(
        config_reply,
        {
            "revision": "r-hist-reply",
            "actions": [
                {
                    "key": "hello",
                    "invocation": _invocation(["点点头"], "好的，请欣赏。"),
                }
            ],
        },
        seen_phrases=["挥手"],
    )
    assert "hello" in snap_reply.actions
    assert dict(snap_reply.rejected) == {}
    assert snap_reply.warnings and "fixed reply" in snap_reply.warnings[0]
    assert "不要挥手" in snap_reply.warnings[0]

    # Exception: the action's OWN phrase routes to STOP only because of a
    # historical phrase -> reject just that action, other actions stay active.
    snap_own = catalog_module.build_catalog_snapshot(
        config,
        {
            "revision": "r-hist-own",
            "actions": [
                {
                    "key": "bad_blink",
                    "invocation": _invocation(["别眨眼"], "好的。"),
                },
                {
                    "key": "wave",
                    "invocation": _invocation(["挥挥手"], "好的，请欣赏。"),
                },
            ],
        },
        seen_phrases=["眨眼"],
    )
    assert list(snap_own.actions) == ["wave"]
    reason = dict(snap_own.rejected)["bad_blink"]
    assert "historical" in reason and "STOP" in reason
    assert snap_own.router.route("别眨眼").kind == ShowroomRouteKind.STOP
    assert snap_own.router.route("挥挥手").kind == ShowroomRouteKind.ACTION


# ── Follow-up: historical phrases never reject live actions (B / C) ──────


@pytest.mark.asyncio
async def test_catalog_history_fixed_reply_scenario_B_keeps_dance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with FakeCatalogArmServer() as arm:
        def _mutate(showroom: dict[str, Any]) -> None:
            showroom["replies"]["action_only_hint"] = (
                "请不要靠近机械臂，照着提示牌说。"
            )

        app = await _make_app(
            monkeypatch, arm.base_url, catalog_sync=True, mutate_showroom=_mutate
        )
        records: list[logging.LogRecord] = []

        class _Collect(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                records.append(record)

        pkg_logger = logging.getLogger("ovs_agent.apps.showroom_director")
        handler = _Collect()
        old_level = pkg_logger.level
        pkg_logger.addHandler(handler)
        pkg_logger.setLevel(logging.INFO)
        try:
            dance = ("dance", None)
            bad = ("bad", _invocation(["靠近机械臂"], "好的。"))

            arm.catalog_payload = _catalog("b1", dance)
            assert await app.catalog_sync.sync_once() is True
            assert list(app.catalog_sync.current().actions) == ["dance"]
            assert app.showroom_router.route("跳个舞").kind == ShowroomRouteKind.ACTION
            assert app.showroom_router.route("不要靠近机械臂").kind != ShowroomRouteKind.STOP

            records.clear()
            arm.catalog_payload = _catalog("b2", dance, bad)
            assert await app.catalog_sync.sync_once() is True
            snap = app.catalog_sync.current()
            assert list(snap.actions) == ["dance"]
            assert set(dict(snap.rejected)) == {"bad"}
            assert "fixed reply" in dict(snap.rejected)["bad"]
            assert app.showroom_router.route("跳个舞").kind == ShowroomRouteKind.ACTION
            assert app.showroom_router.route("不要靠近机械臂").kind == ShowroomRouteKind.STOP
            assert app.showroom_router.route("靠近机械臂").kind != ShowroomRouteKind.ACTION
            spoken_warnings = [
                r for r in records
                if r.levelno >= logging.WARNING and "may self-trigger STOP" in r.getMessage()
            ]
            assert len(spoken_warnings) == 1
            assert "请不要靠近机械臂" in spoken_warnings[0].getMessage()
            assert "不要靠近机械臂" in spoken_warnings[0].getMessage()
            status_warnings = app.catalog_sync.status()["warnings"]
            assert len(status_warnings) == 1
            assert "请不要靠近机械臂" in status_warnings[0]

            records.clear()
            arm.catalog_payload = _catalog("b3", dance)
            assert await app.catalog_sync.sync_once() is True
            assert list(app.catalog_sync.current().actions) == ["dance"]
            assert dict(app.catalog_sync.current().rejected) == {}
            assert app.showroom_router.route("跳个舞").kind == ShowroomRouteKind.ACTION
            assert app.showroom_router.route("不要靠近机械臂").kind == ShowroomRouteKind.STOP
            spoken_warnings = [
                r for r in records
                if r.levelno >= logging.WARNING and "may self-trigger STOP" in r.getMessage()
            ]
            assert len(spoken_warnings) == 1

            # Order independence of the exact same merge/validation decision.
            cfg = _make_app_config("http://127.0.0.1:5000")
            cfg.metadata["showroom"]["replies"]["action_only_hint"] = (
                "请不要靠近机械臂，照着提示牌说。"
            )
            config = parse_showroom_config(
                cfg.metadata["showroom"], env={"REBOT_TRIGGER_TOKEN": TEST_TOKEN}
            )
            pair = [
                ("dance", None),
                ("bad", _invocation(["靠近机械臂"], "好的。")),
            ]
            results = []
            for ordered in (pair, list(reversed(pair))):
                results.append(
                    catalog_module.build_catalog_snapshot(
                        config,
                        {
                            "revision": "b-order",
                            "actions": [
                                {"key": k, "invocation": inv} for k, inv in ordered
                            ],
                        },
                    )
                )
            assert [list(r.actions) for r in results] == [["dance"], ["dance"]]
            assert dict(results[0].rejected) == dict(results[1].rejected)
            assert results[0].warnings == results[1].warnings
        finally:
            pkg_logger.removeHandler(handler)
            pkg_logger.setLevel(old_level)
            await app.showroom_service.close()


@pytest.mark.asyncio
async def test_catalog_history_start_scenario_C_recovers_after_blink_removed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with FakeCatalogArmServer() as arm:
        def _mutate(showroom: dict[str, Any]) -> None:
            showroom["actions"]["dance"]["start"] = "别眨眼，看我的。"

        app = await _make_app(
            monkeypatch, arm.base_url, catalog_sync=True, mutate_showroom=_mutate
        )
        records: list[logging.LogRecord] = []

        class _Collect(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                records.append(record)

        pkg_logger = logging.getLogger("ovs_agent.apps.showroom_director")
        handler = _Collect()
        old_level = pkg_logger.level
        pkg_logger.addHandler(handler)
        pkg_logger.setLevel(logging.INFO)
        try:
            dance = ("dance", None)
            blink = ("blink", _invocation(["眨眼"], "好的。"))

            arm.catalog_payload = _catalog("c1", dance)
            assert await app.catalog_sync.sync_once() is True
            assert list(app.catalog_sync.current().actions) == ["dance"]
            assert app.showroom_router.route("跳个舞").kind == ShowroomRouteKind.ACTION

            # Adding blink conflicts with current dance start -> dance rejected,
            # blink usable (accepted two-current-action conflict).
            arm.catalog_payload = _catalog("c2", dance, blink)
            assert await app.catalog_sync.sync_once() is True
            assert list(app.catalog_sync.current().actions) == ["blink"]
            rejected = dict(app.catalog_sync.current().rejected)
            assert "dance" in rejected and "start" in rejected["dance"]
            assert app.showroom_router.route("眨眼").kind == ShowroomRouteKind.ACTION
            assert app.showroom_router.route("跳个舞").kind != ShowroomRouteKind.ACTION

            # Removing blink restores dance; 别眨眼 remains STOP via history.
            records.clear()
            arm.catalog_payload = _catalog("c3", dance)
            assert await app.catalog_sync.sync_once() is True
            assert list(app.catalog_sync.current().actions) == ["dance"]
            assert dict(app.catalog_sync.current().rejected) == {}
            assert app.showroom_router.route("跳个舞").kind == ShowroomRouteKind.ACTION
            assert app.showroom_router.route("别眨眼").kind == ShowroomRouteKind.STOP
            assert app.showroom_router.route("眨眼").kind != ShowroomRouteKind.ACTION
            spoken_warnings = [
                r for r in records
                if r.levelno >= logging.WARNING and "may self-trigger STOP" in r.getMessage()
            ]
            assert len(spoken_warnings) == 1
            assert "别眨眼" in spoken_warnings[0].getMessage()

            # Order independence while blink is a current candidate.
            cfg = _make_app_config("http://127.0.0.1:5000")
            cfg.metadata["showroom"]["actions"]["dance"]["start"] = "别眨眼，看我的。"
            config = parse_showroom_config(
                cfg.metadata["showroom"], env={"REBOT_TRIGGER_TOKEN": TEST_TOKEN}
            )
            pair = [
                ("dance", None),
                ("blink", _invocation(["眨眼"], "好的。")),
            ]
            results = []
            for ordered in (pair, list(reversed(pair))):
                results.append(
                    catalog_module.build_catalog_snapshot(
                        config,
                        {
                            "revision": "c-order",
                            "actions": [
                                {"key": k, "invocation": inv} for k, inv in ordered
                            ],
                        },
                    )
                )
            assert [list(r.actions) for r in results] == [["blink"], ["blink"]]
            assert dict(results[0].rejected) == dict(results[1].rejected)
        finally:
            pkg_logger.removeHandler(handler)
            pkg_logger.setLevel(old_level)
            await app.showroom_service.close()


@pytest.mark.asyncio
async def test_catalog_own_phrase_stop_via_history_rejects_only_itself(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with FakeCatalogArmServer() as arm:
        app = await _make_app(monkeypatch, arm.base_url, catalog_sync=True)
        try:
            # Seed history with 眨眼 through a real CatalogSync apply.
            arm.catalog_payload = _catalog(
                "e1", ("blink", _invocation(["眨眼"], "好的。"))
            )
            assert await app.catalog_sync.sync_once() is True
            assert list(app.catalog_sync.current().actions) == ["blink"]

            # 别眨眼 is its own phrase but routes to STOP due to history 眨眼.
            arm.catalog_payload = _catalog(
                "e2",
                ("bad_blink", _invocation(["别眨眼"], "好的。")),
                ("wave", _invocation(["挥挥手"], "好的，请欣赏。")),
            )
            assert await app.catalog_sync.sync_once() is True
            snap = app.catalog_sync.current()
            assert list(snap.actions) == ["wave"]
            reason = dict(snap.rejected)["bad_blink"]
            assert "historical" in reason and "STOP" in reason
            assert app.showroom_router.route("别眨眼").kind == ShowroomRouteKind.STOP
            assert app.showroom_router.route("挥挥手").kind == ShowroomRouteKind.ACTION
            assert app.showroom_router.route("眨眼").kind != ShowroomRouteKind.ACTION

            # Reversed order yields the same result and reason.
            cfg = _make_app_config("http://127.0.0.1:5000")
            config = parse_showroom_config(
                cfg.metadata["showroom"], env={"REBOT_TRIGGER_TOKEN": TEST_TOKEN}
            )
            pair = [
                ("bad_blink", _invocation(["别眨眼"], "好的。")),
                ("wave", _invocation(["挥挥手"], "好的，请欣赏。")),
            ]
            results = []
            for ordered in (pair, list(reversed(pair))):
                results.append(
                    catalog_module.build_catalog_snapshot(
                        config,
                        {
                            "revision": "e-order",
                            "actions": [
                                {"key": k, "invocation": inv} for k, inv in ordered
                            ],
                        },
                        seen_phrases=["眨眼"],
                    )
                )
            assert [list(r.actions) for r in results] == [["wave"], ["wave"]]
            assert dict(results[0].rejected) == dict(results[1].rejected)
        finally:
            await app.showroom_service.close()

# ── Review fixes: button-only router, contract limits, warnings field ────


@pytest.mark.asyncio
async def test_catalog_button_only_actions_do_not_slow_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with FakeCatalogArmServer() as arm:
        app = await _make_app(monkeypatch, arm.base_url, catalog_sync=True)
        dashboard = next(p for p in app.plugins if isinstance(p, DebugDashboardPlugin))
        dashboard._port = 0
        await dashboard.start()
        dash_port = dashboard._site._server.sockets[0].getsockname()[1]
        base = f"http://127.0.0.1:{dash_port}"
        try:
            arm.catalog_payload = _catalog(
                "btn",
                ("dance", None),
                ("lift", None),
                ("ghost_a", None),
                ("ghost_b", None),
                ("ghost_c", None),
            )
            assert await app.catalog_sync.sync_once() is True
            assert list(app.catalog_sync.current().actions) == [
                "dance",
                "ghost_a",
                "ghost_b",
                "ghost_c",
                "lift",
            ]
            active_by_key = {
                a["key"]: a for a in app.catalog_sync.status()["active"]
            }
            for ghost in ("ghost_a", "ghost_b", "ghost_c"):
                assert active_by_key[ghost]["phrases"] == []

            router = app.showroom_router
            for word in ("来", "嗯", "请", "给我"):
                text = word * 60 + "跳舞举起来不"
                t0 = time.perf_counter()
                decision = router.route(text)
                elapsed = time.perf_counter() - t0
                assert elapsed < 0.05, (word, elapsed)
                assert decision.kind != ShowroomRouteKind.ACTION

            # Button endpoint still triggers the phrase-less action.
            async with aiohttp.ClientSession() as http:
                async with http.post(
                    f"{base}/api/showroom/action",
                    json={"action": "ghost_a"},
                    headers={"Authorization": f"Bearer {CONTROL_KEY}"},
                ) as r:
                    assert r.status == 202
                    body = await r.json()
                    assert body["started"] is True
                    assert body["action"] == "ghost_a"
            assert arm.triggers[-1]["action"] == "ghost_a"
        finally:
            await dashboard.stop()
            await app.showroom_service.close()


def test_router_skips_empty_normalized_phrases_and_objects() -> None:
    from ovs_agent.apps.showroom_director.config import ActionConfig
    from ovs_agent.apps.showroom_director.router import ShowroomRouter

    router = ShowroomRouter(
        {
            "dance": ActionConfig(key="dance", phrases=("跳个舞", "跳舞"), start="好。"),
            "lift": ActionConfig(key="lift", phrases=("举起来", "抬起来"), start="好。"),
            "ghost": ActionConfig(key="ghost", phrases=(), start="", objects=()),
            "emptyish": ActionConfig(
                key="emptyish",
                phrases=("", "。", "  "),
                start="",
                objects=("", " ", "！"),
            ),
        }
    )
    for word in ("来", "嗯", "请", "给我"):
        text = word * 60 + "跳舞举起来不"
        t0 = time.perf_counter()
        decision = router.route(text)
        elapsed = time.perf_counter() - t0
        assert elapsed < 0.05, (word, elapsed)
        assert decision.kind != ShowroomRouteKind.ACTION
    assert router.route("跳个舞").action_key == "dance"
    assert router.route("举起来").action_key == "lift"
    assert router.route("").kind == ShowroomRouteKind.EMPTY


@pytest.mark.asyncio
async def test_catalog_bad_revision_rejected_then_server_recovers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with FakeCatalogArmServer() as arm:
        app = await _make_app(monkeypatch, arm.base_url, catalog_sync=True)
        try:
            # First sync with a malformed revision: keep YAML snapshot.
            arm.catalog_payload = _catalog(
                "bad\nrev", ("wave", _invocation(["挥挥手"], "好的，请欣赏。"))
            )
            assert await app.catalog_sync.sync_once() is False
            assert app.catalog_sync.status()["source"] == "yaml"
            assert app.catalog_sync.status()["revision"] is None

            # Good revision applies.
            arm.catalog_payload = _catalog(
                "good-1", ("wave", _invocation(["挥挥手"], "好的，请欣赏。"))
            )
            assert await app.catalog_sync.sync_once() is True
            assert app.catalog_sync.status()["revision"] == "good-1"
            old_snapshot = app.catalog_sync.current()

            for bad_revision in ('bad"rev', "r" * 129, "rev\x00x", "rev\tx"):
                arm.catalog_payload = _catalog(
                    bad_revision,
                    ("wave", _invocation(["挥挥手"], "不应生效。")),
                )
                assert await app.catalog_sync.sync_once() is False, bad_revision
                assert app.catalog_sync.current() is old_snapshot
                assert app.catalog_sync.status()["revision"] == "good-1"
                assert app.catalog_sync.status()["last_sync_ok"] is False

            # Server recovers -> automatic sync succeeds with safe ETag usage.
            arm.catalog_payload = _catalog(
                "good-2", ("wave", _invocation(["挥挥手"], "新开场。"))
            )
            assert await app.catalog_sync.sync_once() is True
            assert app.catalog_sync.status()["revision"] == "good-2"
            assert app.catalog_sync.status()["last_sync_ok"] is True
            assert app.catalog_sync.current().actions["wave"].start == "新开场。"
            assert arm.catalog_headers[-1].get("If-None-Match") == '"good-1"'
        finally:
            await app.showroom_service.close()


def test_catalog_field_limits_reject_only_bad_actions_and_keep_yaml() -> None:
    from ovs_agent.apps.showroom_director.config import parse_showroom_config

    def _base() -> dict[str, Any]:
        return {
            "arm": {
                "base_url": "http://127.0.0.1:5000",
                "token_env": "REBOT_TRIGGER_TOKEN",
                "catalog_sync": True,
            },
            "actions": {"dance": {"phrases": ["跳个舞"], "start": "好，看我跳。"}},
            "stop_phrases": ["别跳了"],
            "replies": {
                "ARM_BUSY": "机械臂正忙。",
                "ARM_IN_TELEOP": "机械臂正在遥操作。",
                "ARM_OFFLINE": "机械臂离线。",
                "ARM_ESTOP": "机械臂已锁定。",
                "unknown": "机械臂暂时没有开始。",
            },
            "reachy": {"enabled": False},
        }

    config = parse_showroom_config(_base(), env={"REBOT_TRIGGER_TOKEN": "tok"})
    good = ("wave", _invocation(["挥挥手"], "好的，请欣赏。"))
    bad_entries = [
        (
            "too_many_phrases",
            _invocation([f"动作{i}号" for i in range(11)], "好的。"),
        ),
        ("phrase_too_long", _invocation(["长" * 33], "好的。")),
        ("phrase_control", _invocation(["挥\n手"], "好的。")),
        (
            "too_many_objects",
            _invocation(["点点头"], "好的。", objects=[f"对象{i}" for i in range(21)]),
        ),
        (
            "object_too_long",
            _invocation(["点点头"], "好的。", objects=["物" * 33]),
        ),
        (
            "object_control",
            _invocation(["点点头"], "好的。", objects=["物\t件"]),
        ),
        ("start_too_long", _invocation(["点点脚"], "好" * 61)),
        ("start_control", _invocation(["点点脚"], "好的\n。")),
        ("huge_start", _invocation(["点点手"], "好" * 5000)),
    ]
    payload = {
        "revision": "r-limits",
        "actions": [
            {"key": k, "invocation": inv}
            for k, inv in [good, *bad_entries]
        ],
    }
    t0 = time.perf_counter()
    snap = catalog_module.build_catalog_snapshot(config, payload)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5
    assert list(snap.actions) == ["wave"]
    rejected = dict(snap.rejected)
    assert "too many items" in rejected["too_many_phrases"]
    assert "1..32" in rejected["phrase_too_long"]
    assert "control" in rejected["phrase_control"]
    assert "too many items" in rejected["too_many_objects"]
    assert "1..32" in rejected["object_too_long"]
    assert "control" in rejected["object_control"]
    assert "0..60" in rejected["start_too_long"]
    assert "control" in rejected["start_control"]
    assert "0..60" in rejected["huge_start"]
    assert set(rejected) == {key for key, _ in bad_entries}

    # Optional / empty invocation.start (0..60 chars) is accepted and normalized to "".
    opt_payload = {
        "revision": "r-optional-start",
        "actions": [
            {"key": "start_omitted", "invocation": {"phrases": ["举起手"], "objects": []}},
            {"key": "start_none", "invocation": _invocation(["招招手"], None)},
            {"key": "start_empty", "invocation": _invocation(["点点头"], "")},
            {"key": "start_spaces", "invocation": _invocation(["摇摇头"], "   ")},
            {"key": "start_max", "invocation": _invocation(["转一圈"], "好" * 60)},
        ],
    }
    opt_snap = catalog_module.build_catalog_snapshot(config, opt_payload)
    assert opt_snap.rejected == ()
    assert opt_snap.actions["start_omitted"].start == ""
    assert opt_snap.actions["start_none"].start == ""
    assert opt_snap.actions["start_empty"].start == ""
    assert opt_snap.actions["start_spaces"].start == ""
    assert opt_snap.actions["start_max"].start == "好" * 60

    # Non-string start is still rejected.
    bad_type_snap = catalog_module.build_catalog_snapshot(
        config,
        {
            "revision": "r-bad-start-type",
            "actions": [{"key": "bad_type", "invocation": _invocation(["拍拍手"], 123)}],
        },
    )
    assert "bad_type" in dict(bad_type_snap.rejected)
    assert "string" in dict(bad_type_snap.rejected)["bad_type"]

    # YAML behavior is unchanged: no catalog-only length/count limits.
    yaml_raw = _base()
    yaml_raw["actions"]["longyaml"] = {
        "phrases": ["长" * 33],
        "start": "好" * 61,
    }
    parsed_yaml = parse_showroom_config(
        yaml_raw, env={"REBOT_TRIGGER_TOKEN": "tok"}
    )
    assert parsed_yaml.actions["longyaml"].start == "好" * 61


@pytest.mark.asyncio
async def test_catalog_history_only_compliant_max_10_per_action_and_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from collections import OrderedDict as _OrderedDict

    async with FakeCatalogArmServer() as arm:
        app = await _make_app(monkeypatch, arm.base_url, catalog_sync=True)
        try:
            sync = app.catalog_sync
            # Pre-fill history to the 2000 cap (keeping the YAML phrases), then
            # ingest a rejected action carrying 2600 compliant phrases.
            initial = list(sync._seen_phrases)
            filler = [f"历史{i:04d}" for i in range(2000 - len(initial))]
            sync._seen_phrases = _OrderedDict(
                (p, None) for p in [*initial, *filler]
            )
            huge_phrases = [f"口令{i:04d}" for i in range(2600)]
            arm.catalog_payload = _catalog(
                "huge",
                ("wave", _invocation(["挥挥手"], "好的，请欣赏。")),
                ("too_many", _invocation(huge_phrases, "好的。")),
            )
            assert await sync.sync_once() is True
            snap = sync.current()
            assert list(snap.actions) == ["wave"]
            assert "too_many" in dict(snap.rejected)

            history = sync._seen_phrases
            assert len(history) <= catalog_module.MAX_NEGATED_STOP_PHRASES
            assert len(history) == catalog_module.MAX_NEGATED_STOP_PHRASES
            # Only the first 10 compliant phrases enter history.
            assert "口令0000" in history
            assert "口令0009" in history
            assert "口令0010" not in history
            assert "口令2599" not in history
            assert app.showroom_router.route("不要口令0000").kind == ShowroomRouteKind.STOP
            assert app.showroom_router.route("不要口令0010").kind != ShowroomRouteKind.STOP
            # Oldest unprotected history evicted; YAML preserved.
            assert "历史0000" not in history
            assert "跳个舞" in history
        finally:
            await app.showroom_service.close()


def test_iter_spoken_fragments_is_generator_and_router_compat_helper() -> None:
    import types

    from ovs_agent.apps.showroom_director.config import iter_spoken_fragments

    gen = iter_spoken_fragments("ab")
    assert isinstance(gen, types.GeneratorType)
    assert list(gen) == [
        ("prefix", "a"),
        ("prefix", "ab"),
        ("suffix", "b"),
    ]

    class _LegacyTask:
        _must_cancel = True

    assert catalog_module._task_is_cancelling(_LegacyTask()) is True

@pytest.mark.asyncio
@pytest.mark.parametrize("depth", [129, 5000])
async def test_catalog_deep_json_recursion_classified_invalid_json(
    depth: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with FakeCatalogArmServer() as arm:
        app = await _make_app(monkeypatch, arm.base_url, catalog_sync=True)
        records: list[logging.LogRecord] = []

        class _Collect(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                records.append(record)

        pkg_logger = logging.getLogger("ovs_agent.apps.showroom_director")
        handler = _Collect()
        old_level = pkg_logger.level
        pkg_logger.addHandler(handler)
        pkg_logger.setLevel(logging.INFO)
        try:
            arm.catalog_handler = lambda r: web.Response(
                status=200,
                text="[" * depth + "]" * depth,
                content_type="application/json",
            )
            records.clear()
            assert await app.catalog_sync.sync_once() is False
            messages = [r.getMessage() for r in records]
            assert any("invalid_json" in m for m in messages)
            assert not any("internal_error" in m for m in messages)
            assert app.catalog_sync.status()["source"] == "yaml"
            assert app.catalog_sync.status()["revision"] is None

            # Brackets in quoted strings are data, not structural nesting.
            arm.catalog_handler = None
            arm.catalog_payload = _catalog(
                "after-deep", ("wave", _invocation(["挥挥手"], "[" * 150))
            )
            assert await app.catalog_sync.sync_once() is True
            assert app.catalog_sync.status()["revision"] == "after-deep"
        finally:
            pkg_logger.removeHandler(handler)
            pkg_logger.setLevel(old_level)
            await app.showroom_service.close()
