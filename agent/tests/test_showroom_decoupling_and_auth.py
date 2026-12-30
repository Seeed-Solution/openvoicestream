"""Tests for showroom_director arm decoupling, runtime pairing, observability,
passwordless default :18000 access, optional OVS_CONTROL_API_KEY, and cross-origin CSRF guard.
"""
from __future__ import annotations

import asyncio
import json
import stat
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import web
import pytest

from ovs_agent.apps.showroom_director.app import ShowroomDirectorApp
from ovs_agent.apps.showroom_director.config import (
    parse_showroom_config,
    validate_dashboard_bind_security,
)
from ovs_agent.config import Config
from ovs_agent.plugins.debug_dashboard import DebugDashboardPlugin
from ovs_agent.state import ConvState


class _FakeSLV:
    def __init__(self) -> None:
        self.spoken: list[str] = []
        self.aborted = 0

    async def speak(self, text: str, *, conversation: str = "none") -> None:
        self.spoken.append(text)

    async def send_text(self, text: str) -> None:
        self.spoken.append(text)

    async def flush_tts(self) -> None:
        pass

    async def abort(self, **kwargs: Any) -> bool:
        self.aborted += 1
        return True

    def is_healthy(self) -> bool:
        return True


class _FakeAudio:
    def __init__(self) -> None:
        self.is_playing = False
        self.armed = 0
        self.stopped = 0

    def arm_for_next_turn(self) -> None:
        self.armed += 1

    async def stop_playback(self) -> None:
        self.stopped += 1
        self.is_playing = False


class _StubArmServer:
    """Configurable local aiohttp arm stub supporting auth-free or Bearer-protected mode."""

    def __init__(self, *, required_token: str | None = None, actions: list[dict[str, Any]] | None = None) -> None:
        self.required_token = required_token
        self.actions = actions or [
            {
                "key": "wave",
                "invocation": {
                    "phrases": ["挥挥手", "wave hello"],
                    "objects": [],
                    "start": "Watch closely.",
                },
            },
            {
                "key": "dance",
                "invocation": {
                    "phrases": ["跳个舞", "dance"],
                    "objects": [],
                    "start": "Watch me go.",
                },
            },
        ]
        self.seen_auth_headers: list[str | None] = []
        self.triggers: list[dict[str, Any]] = []
        self.stops: int = 0
        self._runner: web.AppRunner | None = None
        self._site: web.TCPSite | None = None
        self.base_url: str = ""

    def _check_auth(self, request: web.Request) -> bool:
        hdr = request.headers.get("Authorization")
        self.seen_auth_headers.append(hdr)
        if not self.required_token:
            return True
        return hdr == f"Bearer {self.required_token}"

    async def _handle_catalog(self, request: web.Request) -> web.Response:
        if not self._check_auth(request):
            return web.json_response({"code": "UNAUTHORIZED"}, status=401)
        return web.json_response({"revision": "rev-1", "actions": self.actions})

    async def _handle_trigger(self, request: web.Request) -> web.Response:
        if not self._check_auth(request):
            return web.json_response({"code": "UNAUTHORIZED"}, status=401)
        body = await request.json()
        self.triggers.append(body)
        return web.json_response(
            {
                "run_id": f"run-{len(self.triggers)}",
                "status": "running",
                "expected_duration_s": 5.0,
                "deduplicated": False,
            },
            status=202,
        )

    async def _handle_stop(self, request: web.Request) -> web.Response:
        if not self._check_auth(request):
            return web.json_response({"code": "UNAUTHORIZED"}, status=401)
        self.stops += 1
        return web.json_response({"ok": True})

    async def __aenter__(self) -> "_StubArmServer":
        app = web.Application()
        app.router.add_get("/api/catalog", self._handle_catalog)
        app.router.add_post("/api/trigger", self._handle_trigger)
        app.router.add_post("/api/actions/stop", self._handle_stop)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        self._site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await self._site.start()
        port = self._site._server.sockets[0].getsockname()[1]
        self.base_url = f"http://127.0.0.1:{port}"
        return self

    async def __aexit__(self, *exc: Any) -> None:
        if self._runner is not None:
            await self._runner.cleanup()


def _base_showroom_meta(
    tmp_path: Path,
    *,
    arm: dict[str, Any] | None = None,
    omit_arm: bool = False,
) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "primary_language": "en",
        "dialogue_enabled": False,
        "auth_state_path": str(tmp_path / "auth.json"),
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
    }
    if not omit_arm:
        arm_cfg = dict(arm or {})
        arm_cfg.setdefault("state_path", str(tmp_path / "arm_target.json"))
        raw["arm"] = arm_cfg
    return raw


def _make_config(
    tmp_path: Path,
    *,
    arm: dict[str, Any] | None = None,
    omit_arm: bool = False,
) -> Config:
    return Config(
        server_loop=False,
        tools_enabled=False,
        pipeline_mode="always_on",
        default_mode="showroom",
        slv_config={"asr_language": "auto", "tts_language": "auto"},
        metadata={
            "dashboard_port": 0,
            "showroom": _base_showroom_meta(tmp_path, arm=arm, omit_arm=omit_arm),
        },
    )


async def _start_dashboard(app: ShowroomDirectorApp) -> tuple[DebugDashboardPlugin, str]:
    app.slv = _FakeSLV()
    app.audio = _FakeAudio()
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
    port = dashboard._site._server.sockets[0].getsockname()[1]
    return dashboard, f"http://127.0.0.1:{port}"


# ── 1. Config decoupling & unpaired startup ─────────────────────────────────


def test_config_allows_omitted_arm_empty_url_and_empty_token_but_rejects_placeholders(
    tmp_path: Path,
) -> None:
    # 1) Omitting `arm` entirely boots unpaired without error
    cfg_omitted = parse_showroom_config(
        _base_showroom_meta(tmp_path, omit_arm=True),
        env={"OVS_ARM_STATE_PATH": str(tmp_path / "arm.json")},
    )
    assert cfg_omitted.arm.base_url is None
    assert cfg_omitted.arm.is_paired is False
    assert cfg_omitted.arm.token is None

    # 2) Empty base_url + unset token boots unpaired
    cfg_empty = parse_showroom_config(
        _base_showroom_meta(tmp_path, arm={"base_url": "", "token_env": "REBOT_TRIGGER_TOKEN"}),
        env={},
    )
    assert cfg_empty.arm.base_url is None
    assert cfg_empty.arm.is_paired is False
    assert cfg_empty.arm.token is None

    # 3) Valid base_url + unset token boots paired with token=None (auth-free arm)
    cfg_no_tok = parse_showroom_config(
        _base_showroom_meta(
            tmp_path, arm={"base_url": "http://127.0.0.1:5000", "token_env": "REBOT_TRIGGER_TOKEN"}
        ),
        env={},
    )
    assert cfg_no_tok.arm.is_paired is True
    assert cfg_no_tok.arm.token is None

    # 4) Both replace-with-* and REPLACE_ME_* placeholders are still strictly rejected
    for bad in ("replace-with-arm-token", "REPLACE_ME_TRIGGER_TOKEN", "REPLACE_ME"):
        with pytest.raises(ValueError, match="placeholder") as exc:
            parse_showroom_config(
                _base_showroom_meta(
                    tmp_path, arm={"base_url": "http://127.0.0.1:5000", "token_env": "REBOT_TRIGGER_TOKEN"}
                ),
                env={"REBOT_TRIGGER_TOKEN": bad},
            )
        assert bad not in str(exc.value)

    # 5) OVS_CONTROL_API_KEY unset on 0.0.0.0 is allowed (first-run password setup);
    #    explicit REPLACE_ME_* / replace-with-* / comma-only still rejected.
    validate_dashboard_bind_security(env={"OVS_DEBUG_DASHBOARD_BIND": "0.0.0.0"})
    for bad_key in ("replace-with-key", "REPLACE_ME_API_KEY", ", ,"):
        with pytest.raises(ValueError) as exc:
            validate_dashboard_bind_security(
                env={"OVS_DEBUG_DASHBOARD_BIND": "0.0.0.0", "OVS_CONTROL_API_KEY": bad_key}
            )
        assert bad_key not in str(exc.value)


# ── 2. Unpaired runtime voice/button behavior + observability ───────────────


@pytest.mark.asyncio
async def test_unpaired_voice_button_prompts_and_observability(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("OVS_AGENT_SERVER_LOOP", "0")
    monkeypatch.setenv("OVS_CONTROL_API_KEY", "test-key")
    monkeypatch.delenv("REBOT_TRIGGER_TOKEN", raising=False)
    monkeypatch.setenv("OVS_DEBUG_DASHBOARD_BIND", "127.0.0.1")

    app = ShowroomDirectorApp(_make_config(tmp_path, arm={"base_url": "", "catalog_sync": True}))
    assert app.arm_client.is_paired is False
    dashboard, base = await _start_dashboard(app)
    headers = {"Authorization": "Bearer test-key"}
    try:
        # Voice trigger in Chinese while unpaired -> bilingual ZH prompt, no crash
        await app.on_user_utterance("跳舞", detected_language="zh")
        assert app.slv.spoken[-1] == "尚未连接机械臂，请在控制台完成配对。"

        # Voice trigger in English while unpaired -> bilingual EN prompt
        await app.on_user_utterance("dance", detected_language="en")
        assert app.slv.spoken[-1] == "Arm is not connected yet. Please pair it in the dashboard."

        # Stop while unpaired must NOT trigger physical emergency button alert
        spoken_before_stop = len(app.slv.spoken)
        stop_res = await app.showroom_service.stop(source="voice", cancel_dialogue=False)
        assert stop_res.ok is True
        assert stop_res.error_kind == "unpaired"
        assert len(app.slv.spoken) == spoken_before_stop

        # GET /api/showroom/status exposes paired=False and end-to-end observability
        async with aiohttp.ClientSession() as http:
            async with http.get(f"{base}/api/showroom/status", headers=headers) as r:
                assert r.status == 200
                st = await r.json()
                assert st["paired"] is False
                assert st["base_url"] is None
                assert st["has_token"] is False
                assert st["last_asr"]["text"] == "dance"
                assert st["last_asr"]["language"] == "en"
                assert st["last_route"]["kind"] == "ACTION"
                assert st["last_route"]["action"] == "dance"
                assert st["last_arm_result"]["code"] == "ARM_UNPAIRED"
                assert st["last_arm_result"]["started"] is False

            # Button trigger while unpaired -> 503 ARM_UNPAIRED + spoken prompt
            async with http.post(
                f"{base}/api/showroom/action",
                json={"action": "dance"},
                headers=headers,
            ) as r:
                assert r.status == 503
                body = await r.json()
                assert body["ok"] is False
                assert body["code"] == "ARM_UNPAIRED"
                assert "not connected" in body["spoken_text"].lower() or "尚未连接" in body["spoken_text"]
    finally:
        await dashboard.stop()
        await app.showroom_service.close()


# ── 3. Auth-free arm + runtime pairing test / save / token preserve / unpair / restart persistence


@pytest.mark.asyncio
async def test_runtime_arm_pairing_auth_free_and_persistence(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("OVS_AGENT_SERVER_LOOP", "0")
    monkeypatch.setenv("OVS_CONTROL_API_KEY", "ctrl-secret")
    monkeypatch.delenv("REBOT_TRIGGER_TOKEN", raising=False)
    monkeypatch.setenv("OVS_DEBUG_DASHBOARD_BIND", "127.0.0.1")

    state_file = tmp_path / "arm_target.json"
    headers = {"X-API-Key": "ctrl-secret"}

    async with _StubArmServer(required_token=None) as arm_open, _StubArmServer(
        required_token="arm-secret-99"
    ) as arm_authed:
        app = ShowroomDirectorApp(
            _make_config(tmp_path, arm={"base_url": "", "catalog_sync": True, "state_path": str(state_file)})
        )
        dashboard, base = await _start_dashboard(app)
        try:
            async with aiohttp.ClientSession() as http:
                # 1) POST /api/showroom/arm/test rejects non-http URL and placeholder token
                async with http.post(
                    f"{base}/api/showroom/arm/test",
                    json={"base_url": "ftp://127.0.0.1:5000"},
                    headers=headers,
                ) as r:
                    assert r.status == 422
                async with http.post(
                    f"{base}/api/showroom/arm/test",
                    json={"base_url": arm_open.base_url, "token": "REPLACE_ME_TOK"},
                    headers=headers,
                ) as r:
                    assert r.status == 422

                # 2) Test auth-free arm (read-only, does NOT mutate unpaired state)
                async with http.post(
                    f"{base}/api/showroom/arm/test",
                    json={"base_url": arm_open.base_url, "token": ""},
                    headers=headers,
                ) as r:
                    assert r.status == 200
                    t = await r.json()
                    assert t["ok"] is True
                    assert t["reachable"] is True
                    assert t["auth_required"] is False
                    assert t["action_count"] == 2
                assert arm_open.seen_auth_headers[-1] is None  # NO Authorization header!
                assert app.arm_client.is_paired is False  # Still unpaired!

                # 3) Test auth-protected arm without token -> auth_required=True
                async with http.post(
                    f"{base}/api/showroom/arm/test",
                    json={"base_url": arm_authed.base_url},
                    headers=headers,
                ) as r:
                    assert r.status == 200
                    t = await r.json()
                    assert t["ok"] is False
                    assert t["reachable"] is True
                    assert t["auth_required"] is True
                    assert t["http_status"] == 401
                    assert "外部接入码" in t["error"]

                # 4) PUT /api/showroom/arm with auth-protected arm WITHOUT token -> status shows auth_required
                async with http.put(
                    f"{base}/api/showroom/arm",
                    json={"base_url": arm_authed.base_url, "token": ""},
                    headers=headers,
                ) as r:
                    assert r.status == 200
                    st = await r.json()
                    assert st["paired"] is True
                    assert st["has_token"] is False
                    assert st["auth_required"] is True
                    assert "外部接入码" in (st["auth_hint"] or "")

                # 5) PUT /api/showroom/arm with valid token -> syncs catalog, persists 0600, never echoes token
                async with http.put(
                    f"{base}/api/showroom/arm",
                    json={"base_url": arm_authed.base_url, "token": "arm-secret-99"},
                    headers=headers,
                ) as r:
                    assert r.status == 200
                    raw_text = await r.text()
                    assert "arm-secret-99" not in raw_text
                    st = json.loads(raw_text)
                    assert st["paired"] is True
                    assert st["has_token"] is True
                    assert st["auth_required"] is False
                    assert st["catalog"]["source"] == "catalog"
                    assert any(a["key"] == "wave" for a in st["catalog"]["active"])
                assert stat.S_IMODE(state_file.stat().st_mode) == 0o600

                # 6) PUT same base_url WITHOUT token field preserves existing stored token
                async with http.put(
                    f"{base}/api/showroom/arm",
                    json={"base_url": arm_authed.base_url},
                    headers=headers,
                ) as r:
                    assert r.status == 200
                    st = await r.json()
                    assert st["has_token"] is True
                    assert st["auth_required"] is False

                # 7) PUT different base_url WITHOUT token field does NOT leak old token to new arm
                async with http.put(
                    f"{base}/api/showroom/arm",
                    json={"base_url": arm_open.base_url},
                    headers=headers,
                ) as r:
                    assert r.status == 200
                    st = await r.json()
                    assert st["has_token"] is False
                assert arm_open.seen_auth_headers[-1] is None

                # Trigger synced action "wave" on auth-free arm -> succeeds without Authorization header
                async with http.post(
                    f"{base}/api/showroom/action",
                    json={"action": "wave"},
                    headers=headers,
                ) as r:
                    assert r.status == 202
                assert arm_open.seen_auth_headers[-1] is None
                assert arm_open.triggers[-1]["action"] == "wave"

                # 8) DELETE /api/showroom/arm -> unpairs and persists {"unpaired": true}
                async with http.delete(f"{base}/api/showroom/arm", headers=headers) as r:
                    assert r.status == 200
                    st = await r.json()
                    assert st["paired"] is False
                assert json.loads(state_file.read_text(encoding="utf-8")) == {"unpaired": True}
        finally:
            await dashboard.stop()
            await app.showroom_service.close()

        # 9) Persisted {"unpaired": true} overrides YAML base_url on restart!
        app2 = ShowroomDirectorApp(
            _make_config(
                tmp_path,
                arm={"base_url": arm_open.base_url, "catalog_sync": False, "state_path": str(state_file)},
            )
        )
        assert app2.arm_client.is_paired is False
        await app2.showroom_service.close()


# ── 4. :18000 passwordless default, cross-origin Origin 403, optional OVS_CONTROL_API_KEY ──


@pytest.mark.asyncio
async def test_dashboard_passwordless_default_cross_origin_guard_and_optional_api_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("OVS_AGENT_SERVER_LOOP", "0")
    monkeypatch.delenv("OVS_CONTROL_API_KEY", raising=False)
    monkeypatch.delenv("REBOT_TRIGGER_TOKEN", raising=False)
    monkeypatch.setenv("OVS_DEBUG_DASHBOARD_BIND", "127.0.0.1")

    app = ShowroomDirectorApp(_make_config(tmp_path, arm={"base_url": ""}))
    dashboard, base = await _start_dashboard(app)
    evil_origin = {"Origin": "http://evil.example"}

    try:
        async with aiohttp.ClientSession() as http:
            # 1) Passwordless by default: / serves Console, /debug serves legacy dashboard,
            #    /api/auth/* removed (404), core endpoints open (200)
            async with http.get(f"{base}/") as r:
                assert r.status == 200
                console_html = await r.text()
                assert "authOverlay" not in console_html
                assert "changePwModal" not in console_html
                assert "btnChangePw" not in console_html
                assert "btnLogout" not in console_html
                assert "/static/console/console.js" in console_html
                assert "slotHeaderBadge" in console_html
                assert "slotSidePanel" in console_html
            async with http.get(f"{base}/console") as r:
                assert r.status == 200
                assert "/static/console/console.js" in await r.text()
            async with http.get(f"{base}/debug") as r:
                assert r.status == 200
                debug_html = await r.text()
                assert "showroomSection" not in debug_html
                assert 'name="ovs-showroom"' not in debug_html
                assert "/static/dashboard.js" in debug_html
            async with http.get(f"{base}/api/console/capabilities") as r:
                assert r.status == 200
                caps = await r.json()
                assert caps["default_view"] == "console"
                assert caps["has_modes"] is False
                ext_ids = [ext["id"] for ext in caps["extensions"]]
                assert "action_bridge" in ext_ids
            async with http.get(f"{base}/static/dashboard.js") as r:
                assert r.status == 200
            async with http.get(f"{base}/health") as r:
                assert r.status == 200
            async with http.get(f"{base}/api/auth/status") as r:
                assert r.status == 404

            for method, path, kwargs in (
                ("GET", "/api/showroom/status", {}),
                ("POST", "/api/showroom/wake", {}),
                ("POST", "/api/agent/settings", {"json": {"sleep_timeout_s": 90}}),
                ("POST", "/api/showroom/stop", {}),
            ):
                async with http.request(method, f"{base}{path}", **kwargs) as r:
                    assert r.status == 200, f"{method} {path} expected 200 got {r.status}"

            # WebSocket connects directly without cookies or tokens
            same_origin = {"Origin": base}
            async with http.ws_connect(f"{base}/ws", headers=same_origin) as ws:
                msg = await asyncio.wait_for(ws.receive_json(), timeout=2.0)
                assert msg["event"] == "snapshot"

            # 2) Cross-origin Origin header on ANY write request -> 403
            for method, path, payload in (
                ("POST", "/api/agent/settings", {"sleep_timeout_s": 60}),
                ("POST", "/api/showroom/action", {"action": "dance"}),
                ("PUT", "/api/showroom/arm", {"base_url": "http://127.0.0.1:5000", "token": ""}),
                ("DELETE", "/api/showroom/arm", None),
                ("POST", "/api/showroom/stop", None),
            ):
                req_kwargs: dict[str, Any] = {"headers": evil_origin}
                if payload is not None:
                    req_kwargs["json"] = payload
                async with http.request(method, f"{base}{path}", **req_kwargs) as r:
                    assert r.status == 403, f"cross-origin {method} {path} expected 403 got {r.status}"

            async with http.post(
                f"{base}/api/agent/settings",
                headers={"Origin": base.replace("http://", "https://")},
                json={"sleep_timeout_s": 60},
            ) as r:
                assert r.status == 403

            # Origin: null (sandboxed iframe / file://) on write request -> 403
            async with http.post(
                f"{base}/api/agent/settings",
                headers={"Origin": "null"},
                json={"sleep_timeout_s": 60},
            ) as r:
                assert r.status == 403

            # Same-origin Origin header on write request -> allowed (200)
            async with http.post(
                f"{base}/api/agent/settings",
                headers=same_origin,
                json={"sleep_timeout_s": 90},
            ) as r:
                assert r.status == 200

            # 3) Optional OVS_CONTROL_API_KEY: when explicitly set, enforces 401/200
            monkeypatch.setenv("OVS_CONTROL_API_KEY", "optional-ops-key")
            async with http.post(f"{base}/api/showroom/wake") as r:
                assert r.status == 401
            async with http.post(
                f"{base}/api/showroom/action", json={"action": "dance"}
            ) as r:
                assert r.status == 401
            async with http.put(
                f"{base}/api/showroom/arm",
                json={"base_url": "http://127.0.0.1:5000", "token": ""},
            ) as r:
                assert r.status == 401
            async with http.post(
                f"{base}/api/showroom/wake",
                headers={"Authorization": "Bearer optional-ops-key"},
            ) as r:
                assert r.status == 200
            async with http.post(
                f"{base}/api/showroom/wake",
                headers={"X-OVS-Control-Token": "optional-ops-key"},
            ) as r:
                assert r.status == 200
    finally:
        await dashboard.stop()
        await app.showroom_service.close()


@pytest.mark.asyncio
async def test_arm_token_write_only_never_echoed_and_auth_free_pairing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Saving arm token persists 0600 and status only returns has_token=true; empty token pairs auth-free."""
    monkeypatch.setenv("OVS_AGENT_SERVER_LOOP", "0")
    monkeypatch.delenv("OVS_CONTROL_API_KEY", raising=False)
    monkeypatch.delenv("REBOT_TRIGGER_TOKEN", raising=False)
    monkeypatch.setenv("OVS_DEBUG_DASHBOARD_BIND", "127.0.0.1")

    state_file = tmp_path / "arm_target.json"
    async with _StubArmServer(required_token=None) as arm_open, _StubArmServer(
        required_token="super-secret-arm-token"
    ) as arm_authed:
        app = ShowroomDirectorApp(
            _make_config(
                tmp_path,
                arm={"base_url": "", "catalog_sync": True, "state_path": str(state_file)},
            )
        )
        dashboard, base = await _start_dashboard(app)
        try:
            async with aiohttp.ClientSession() as http:
                # 1) Save token -> never echoed in PUT or GET /api/showroom/status
                async with http.put(
                    f"{base}/api/showroom/arm",
                    json={"base_url": arm_authed.base_url, "token": "super-secret-arm-token"},
                ) as r:
                    assert r.status == 200
                    put_text = await r.text()
                    assert "super-secret-arm-token" not in put_text
                    assert json.loads(put_text)["has_token"] is True
                assert stat.S_IMODE(state_file.stat().st_mode) == 0o600

                async with http.get(f"{base}/api/showroom/status") as r:
                    assert r.status == 200
                    st_text = await r.text()
                    assert "super-secret-arm-token" not in st_text
                    st = json.loads(st_text)
                    assert st["has_token"] is True
                    assert "token" not in st

                # 2) Pair auth-free arm without token -> works cleanly
                async with http.put(
                    f"{base}/api/showroom/arm",
                    json={"base_url": arm_open.base_url, "token": ""},
                ) as r:
                    assert r.status == 200
                    st2 = await r.json()
                    assert st2["paired"] is True
                    assert st2["has_token"] is False
                    assert st2["catalog"]["source"] == "catalog"
                assert arm_open.seen_auth_headers[-1] is None
        finally:
            await dashboard.stop()
            await app.showroom_service.close()


# ── 6. Read-only config fallback & startup override load ─────────────────────


@pytest.mark.asyncio
async def test_agent_settings_readonly_fallback_and_showroom_restart_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import errno
    import logging
    from unittest.mock import patch

    ro_dir = tmp_path / "ro_config"
    ro_dir.mkdir()
    yaml_path = ro_dir / "mode-a.yaml"
    original_yaml = (
        "pipeline_mode: always_on\n"
        "sleep_timeout_s: 30.0\n"
        "stop_words:\n"
        "  - 停\n"
        "wake_reply_text: 在呢\n"
        "exit_reply_text: 拜拜\n"
    )
    yaml_path.write_text(original_yaml, encoding="utf-8")

    state_file = tmp_path / "state" / "agent_settings.json"
    monkeypatch.setenv("OVS_AGENT_SETTINGS_STATE_PATH", str(state_file))
    monkeypatch.setenv("OVS_CONTROL_API_KEY", "ro-settings-test-key")

    cfg = _make_config(tmp_path)
    cfg._source_path = yaml_path
    app = ShowroomDirectorApp(cfg)
    dashboard, base = await _start_dashboard(app)
    headers = {"Authorization": "Bearer ro-settings-test-key"}
    try:
        # Simulate read-only mount (works identically even when pytest runs as root).
        with patch("ovs_agent.plugins.debug_dashboard._is_readonly_dir", return_value=True):
            with caplog.at_level(logging.WARNING):
                async with aiohttp.ClientSession() as http:
                    # 1) Save pipeline_mode + sleep_timeout_s -> falls back to state_file
                    async with http.post(
                        f"{base}/api/agent/settings",
                        headers=headers,
                        json={
                            "pipeline_mode": "push_to_talk",
                            "sleep_timeout_s": 75.5,
                        },
                    ) as r:
                        assert r.status == 200
                        data = await r.json()
                    assert data["ok"] is True
                    assert data["persisted"] is True
                    assert data["persisted_to"] == str(state_file)
                    assert "persist_error" not in data
                    assert state_file.is_file()
                    assert stat.S_IMODE(state_file.stat().st_mode) == 0o600
                    saved = json.loads(state_file.read_text(encoding="utf-8"))
                    assert saved["pipeline_mode"] == "push_to_talk"
                    assert saved["sleep_timeout_s"] == 75.5
                    # Original read-only YAML is untouched.
                    assert yaml_path.read_text(encoding="utf-8") == original_yaml

                    # 2) Saving a second field merges without clobbering prior overrides
                    async with http.post(
                        f"{base}/api/agent/settings",
                        headers=headers,
                        json={
                            "stop_words": ["别动", "停下"],
                            "exit_words": ["再见"],
                            "wake_reply_text": "你好我在",
                            "exit_reply_text": "我先休息了",
                        },
                    ) as r:
                        assert r.status == 200
                        data2 = await r.json()
                    assert data2["persisted"] is True
                    assert data2["persisted_to"] == str(state_file)
                    saved2 = json.loads(state_file.read_text(encoding="utf-8"))
                    assert saved2["pipeline_mode"] == "push_to_talk"
                    assert saved2["sleep_timeout_s"] == 75.5
                    assert saved2["stop_words"] == ["别动", "停下"]
                    assert saved2["wake_reply_text"] == "你好我在"
                    assert saved2["exit_reply_text"] == "我先休息了"

                    # 3) No-op re-save in read-only mode does not report spurious change
                    async with http.post(
                        f"{base}/api/agent/settings",
                        headers=headers,
                        json={"sleep_timeout_s": 75.5},
                    ) as r:
                        assert r.status == 200
                        noop_data = await r.json()
                    assert noop_data["ok"] is True
                    assert noop_data["changed"] == []
                    assert noop_data["persisted"] is False

        # No CRITICAL logs from tmp unlink or RO write failure
        assert not any(rec.levelno >= logging.CRITICAL for rec in caplog.records)

        # 4) TOCTOU race: even if _is_readonly_dir returned False, EROFS from
        #    _persist_agent_settings_to_yaml (including ConfigPersistenceError) falls back cleanly.
        from ovs_agent.plugins.mcp_manager import ConfigPersistenceError

        with patch(
            "ovs_agent.plugins.debug_dashboard._is_readonly_dir", return_value=False
        ), patch.object(
            dashboard,
            "_persist_agent_settings_to_yaml",
            side_effect=ConfigPersistenceError(
                "TMP_CLEANUP_FAILED", "Read-only file system", errno.EROFS
            ),
        ):
            async with aiohttp.ClientSession() as http:
                async with http.post(
                    f"{base}/api/agent/settings",
                    headers=headers,
                    json={"sleep_timeout_s": 120.0},
                ) as r:
                    assert r.status == 200
                    race_data = await r.json()
            assert race_data["ok"] is True
            assert race_data["persisted"] is True
            assert race_data["persisted_to"] == str(state_file)
            saved3 = json.loads(state_file.read_text(encoding="utf-8"))
            assert saved3["sleep_timeout_s"] == 120.0
    finally:
        await dashboard.stop()
        await app.showroom_service.close()

    # 5) Simulate container restart: new ShowroomDirectorApp loads persisted overrides
    restarted_cfg = _make_config(tmp_path)
    restarted_cfg._source_path = yaml_path
    restarted_app = ShowroomDirectorApp(restarted_cfg)
    try:
        assert restarted_cfg.pipeline_mode == "push_to_talk"
        assert restarted_cfg.sleep_timeout_s == 120.0
        assert restarted_cfg.stop_words == ["别动", "停下"]
        assert restarted_cfg.wake_reply_text == "你好我在"
        assert restarted_cfg.exit_reply_text == "我先休息了"
        # Showroom P0 #2 safety invariant: exit_words must stay empty even if present in state file.
        assert restarted_cfg.exit_words == []
    finally:
        await restarted_app.showroom_service.close()


# ── 7. Manual wake endpoint & dashboard showroom UI contract ─────────────────


@pytest.mark.asyncio
async def test_showroom_wake_endpoint_auth_and_behavior(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OVS_CONTROL_API_KEY", "wake-test-key")
    cfg = _make_config(tmp_path)
    app = ShowroomDirectorApp(cfg)
    dashboard, base = await _start_dashboard(app)
    app._state = ConvState.SLEEPING

    wake_calls: list[str] = []

    async def _fake_wake(source: str = "external") -> None:
        wake_calls.append(source)
        app._state = ConvState.IDLE

    app.wake = _fake_wake  # type: ignore[method-assign]
    try:
        async with aiohttp.ClientSession() as http:
            # Unauthenticated request must be rejected with 401
            async with http.post(f"{base}/api/showroom/wake") as r:
                assert r.status == 401
            assert wake_calls == []

            # Authenticated request wakes with source="button" and arms audio
            async with http.post(
                f"{base}/api/showroom/wake",
                headers={"Authorization": "Bearer wake-test-key"},
            ) as r:
                assert r.status == 200
                body = await r.json()
            assert body["ok"] is True
            assert body["source"] == "button"
            assert body["conv_state"] == "idle"
            assert wake_calls == ["button"]
            assert app.audio.armed >= 1
    finally:
        await dashboard.stop()
        await app.showroom_service.close()


def test_showroom_dashboard_static_cleanup_and_guidance() -> None:
    import re
    import subprocess

    static_dir = Path(__file__).resolve().parents[1] / "ovs_agent" / "plugins" / "static"
    html = (static_dir / "dashboard.html").read_text(encoding="utf-8")
    css = (static_dir / "dashboard.css").read_text(encoding="utf-8")
    js = (static_dir / "dashboard.js").read_text(encoding="utf-8")

    # G3: legacy dashboard.{html,css,js} must be 100% purged of showroom hardcoding
    for name, content in (("dashboard.html", html), ("dashboard.css", css), ("dashboard.js", js)):
        for forbidden in (
            "showroomSection",
            "mode-showroom-director",
            "srArmUrl",
            "srActionBtns",
            "ovs-showroom",
        ):
            assert forbidden not in content, f"{forbidden!r} leaked back into {name}"

    # All original DOM IDs in dashboard.html remain intact and globally unique
    id_pat = re.compile(r'\bid="([^"]+)"')
    cur_ids = id_pat.findall(html)
    assert len(cur_ids) == len(set(cur_ids)), "duplicate DOM IDs detected in dashboard.html"
    assert len(cur_ids) >= 169
    try:
        orig_html = subprocess.check_output(
            ["git", "show", "origin/main:agent/ovs_agent/plugins/static/dashboard.html"],
            stderr=subprocess.DEVNULL,
        ).decode("utf-8")
    except Exception:
        orig_html = ""
    if orig_html:
        missing = set(id_pat.findall(orig_html)) - set(cur_ids)
        assert not missing, f"missing protected DOM IDs relative to origin/main: {sorted(missing)}"

    # Generic action_bridge extension hosts guidance, bounds, stop, and 3-slot contract
    ext_dir = static_dir / "extensions" / "action_bridge"
    ext_js = (ext_dir / "index.js").read_text(encoding="utf-8")
    ext_css = (ext_dir / "style.css").read_text(encoding="utf-8")

    assert "export async function mount(" in ext_js
    assert "export function unmount(" in ext_js
    assert "ctx.apiFetch" in ext_js
    assert "ctx.setStageOutcome" in ext_js
    assert "ctx.openSettingsTab" in ext_js
    assert "ctx.getLang" in ext_js
    assert "ctx.onLangChange" in ext_js
    assert "localStorage" not in ext_js
    assert "maxLength = 256" in ext_js
    assert "■ 停止动作" in ext_js
    assert "■ Stop Action" in ext_js
    assert "外部动作服务" in ext_js
    assert "Action Bridge" in ext_js
    assert "本语音端 (:18000)" in ext_js
    assert "rejected" in ext_js
    assert "var(--surface" in ext_css
    assert "var(--border" in ext_css
    assert "var(--text" in ext_css
    assert "var(--accent" in ext_css
    assert "var(--err" in ext_css


@pytest.mark.asyncio
async def test_showroom_console_capabilities_exposes_asr_wakeword(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("OVS_AGENT_SERVER_LOOP", "0")
    monkeypatch.delenv("OVS_CONTROL_API_KEY", raising=False)
    monkeypatch.setenv("OVS_DEBUG_DASHBOARD_BIND", "127.0.0.1")

    cfg = _make_config(tmp_path)
    cfg.pipeline_mode = "wake_word"
    cfg.metadata["wakeword"] = {
        "backend": "asr",
        "model_name": "Qwen3-ASR-0.6B",
        "state_path": str(tmp_path / "absent-wakeword.json"),
        "phrases": ["HELLO ROBOT", "你好小智"],
    }
    app = ShowroomDirectorApp(cfg)
    for plugin in app.plugins:
        if getattr(plugin, "name", "") == "asr_wake":
            assert plugin.setup() is True
    dashboard, base = await _start_dashboard(app)
    try:
        async with aiohttp.ClientSession() as http:
            async with http.get(f"{base}/api/console/capabilities") as r:
                assert r.status == 200
                caps = await r.json()
        assert caps["has_modes"] is False
        assert caps["has_kws"] is True
        assert any(getattr(p, "name", "") == "doa_lock" for p in app.plugins)
        assert isinstance(caps.get("doa_lock"), dict)
        assert caps["doa_lock"]["enabled"] is True
        ww = caps["wakeword"]
        assert ww["backend"] == "asr"
        assert ww["model_name"] == "Qwen3-ASR-0.6B"
        assert ww["language_profile"] == "multilingual"
        assert ww["phrases"] == ["HELLO ROBOT", "你好小智"]
    finally:
        await dashboard.stop()
        await app.showroom_service.close()
