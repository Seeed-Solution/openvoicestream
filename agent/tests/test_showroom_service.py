"""Trigger, stop cascade, concurrency race, button HTTP, and ASR segment tests (B06, B07, B10–B16).

All network calls target loopback-bound aiohttp test servers only.
All concurrency race tests (B12, B13) use deterministic asyncio.Event barriers, never sleep luck.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any

import aiohttp
from aiohttp import web
import pytest

from ovs_agent.app_mode import ModeContext
from ovs_agent.apps.showroom_director.app import ShowroomDirectorApp
from ovs_agent.apps.showroom_director.arm_client import ArmClient
from ovs_agent.apps.showroom_director.config import (
    ActionConfig,
    ArmConfig,
    ReachyConfig,
    RepliesConfig,
    ShowroomConfig,
)
from ovs_agent.apps.showroom_director.mode import ShowroomMode
from ovs_agent.apps.showroom_director.router import ShowroomRouter
from ovs_agent.apps.showroom_director.service import ShowroomService
from ovs_agent.config import Config
from ovs_agent.event_bus import EventBus
from ovs_agent.plugins.debug_dashboard import DebugDashboardPlugin
from ovs_agent.plugins.llm_availability import AvailabilityState, LLMUnavailable
from ovs_agent.slv_client import ASRFinal
from ovs_agent.session import Session
from ovs_agent.state import ConvState


TEST_TOKEN = "unit-test-secret-trigger-token"


@pytest.fixture(autouse=True)
def _default_control_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OVS_CONTROL_API_KEY", "unit-test-control-api-key")


class FakeSLV:
    def __init__(self, *, abort_hook=None, speak_hook=None) -> None:
        self.spoken: list[str] = []
        self.aborted: int = 0
        self._abort_hook = abort_hook
        self._speak_hook = speak_hook

    async def speak(self, text: str, conversation: str = "none") -> None:
        if self._speak_hook is not None:
            await self._speak_hook(text)
        self.spoken.append(text)

    async def send_text(self, text: str) -> None:
        self.spoken.append(text)

    async def flush_tts(self) -> None:
        pass

    async def abort(self) -> None:
        self.aborted += 1
        if self._abort_hook is not None:
            await self._abort_hook()


class FakeAudio:
    def __init__(self, *, stop_hook=None) -> None:
        self.stopped: int = 0
        self.armed: int = 0
        self.is_playing: bool = False
        self._stop_hook = stop_hook

    async def stop_playback(self) -> None:
        self.stopped += 1
        if self._stop_hook is not None:
            await self._stop_hook()

    def arm_for_next_turn(self) -> None:
        self.armed += 1


class FakeArmServer:
    """Loopback fake arm HTTP server with programmable handlers."""

    def __init__(self) -> None:
        self.triggers: list[dict[str, Any]] = []
        self.trigger_headers: list[dict[str, str]] = []
        self.stops: list[dict[str, str]] = []
        self.states: int = 0
        self.trigger_handler = None
        self.stop_handler = None
        self.state_handler = None
        self._runner: web.AppRunner | None = None
        self.port: int = 0

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    async def __aenter__(self) -> "FakeArmServer":
        app = web.Application()
        app.router.add_post("/api/trigger", self._on_trigger)
        app.router.add_post("/api/actions/stop", self._on_stop)
        app.router.add_get("/api/state", self._on_state)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        self.port = site._server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None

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
        if self.stop_handler is not None:
            return await self.stop_handler(request)
        return web.json_response({"ok": True}, status=200)

    async def _on_state(self, request: web.Request) -> web.Response:
        self.states += 1
        if self.state_handler is not None:
            return await self.state_handler(request)
        return web.json_response({"state": "standby"}, status=200)


def _make_showroom_config(
    base_url: str,
    *,
    request_timeout_s: float = 2.0,
    connect_timeout_s: float = 1.0,
    stop_timeout_s: float = 1.5,
) -> ShowroomConfig:
    return ShowroomConfig(
        arm=ArmConfig(
            base_url=base_url,
            token_env="REBOT_TRIGGER_TOKEN",
            token=TEST_TOKEN,
            connect_timeout_s=connect_timeout_s,
            request_timeout_s=request_timeout_s,
            stop_timeout_s=stop_timeout_s,
            azimuth_deg=0.0,
        ),
        actions={
            "dance": ActionConfig(key="dance", phrases=("跳个舞", "跳舞"), start="好，看我跳。"),
            "lift": ActionConfig(key="lift", phrases=("举起来", "抬起来"), start="好，看我的。"),
        },
        stop_phrases=("别跳了", "不要动了"),
        replies=RepliesConfig(
            ARM_BUSY="机械臂正忙，请稍等。",
            ARM_IN_TELEOP="机械臂正在遥操作中。",
            ARM_OFFLINE="机械臂目前离线。",
            ARM_ESTOP="机械臂已锁定。",
            unknown="机械臂暂时没有开始动作。",
        ),
        reachy=ReachyConfig(enabled=False),
    )


def _make_app_config(
    base_url: str,
    *,
    dashboard_port: int = 0,
    dialogue_enabled: bool = False,
    llm_backend: str = "openai_compat",
    llm_base_url: str = "http://127.0.0.1:1828/v1",
) -> Config:
    return Config(
        server_loop=False,
        tools_enabled=False,
        pipeline_mode="always_on",
        client_vad_drive_eos=True,
        default_mode="showroom",
        wake_phrases=["你好小智"],
        llm_backend=llm_backend,
        llm_base_url=llm_base_url,
        metadata={
            "dashboard_port": dashboard_port,
            "showroom": {
                "dialogue_enabled": dialogue_enabled,
                "arm": {
                    "base_url": base_url,
                    "token_env": "REBOT_TRIGGER_TOKEN",
                    "connect_timeout_s": 1.0,
                    "request_timeout_s": 2.0,
                    "azimuth_deg": 0,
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


# ── B06: ASR 分段广播加终稿只触发一次 ─────────────────────────────────────

@pytest.mark.asyncio
async def test_B06_asr_segments_plus_final_triggers_exactly_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B06: 累积 ASR 分段都会广播 on_user_utterance，但物理动作仅在终稿触发一次。"""
    async with FakeArmServer() as arm:
        monkeypatch.setenv("REBOT_TRIGGER_TOKEN", TEST_TOKEN)
        monkeypatch.setenv("OVS_AGENT_SERVER_LOOP", "0")
        monkeypatch.delenv("OVS_DEBUG_DASHBOARD_BIND", raising=False)

        app = ShowroomDirectorApp(_make_app_config(arm.base_url))
        app.slv = FakeSLV()
        app.audio = FakeAudio()
        await app.modes.start("showroom")

        # Observe plugin on_user_utterance broadcasts to prove segments DID broadcast.
        seen_broadcasts: list[str] = []
        orig_broadcast = app._broadcast

        async def _spy_broadcast(hook_name: str, *args: Any) -> None:
            if hook_name == "on_user_utterance" and args:
                seen_broadcasts.append(str(args[0]))
            await orig_broadcast(hook_name, *args)

        app._broadcast = _spy_broadcast

        # Simulate LISTENING with client_vad_drive_eos=True: two mid-utterance segments
        # (no EOS yet; segment 1 literally contains the valid action phrase "跳个舞"
        # to prove plugin `on_user_utterance` broadcasts NEVER trigger!) followed by
        # the post-EOS final assembling "跳个舞一下".
        try:
            app._state = ConvState.LISTENING
            app._eos_sent_this_turn = False
            await app._dispatch_one(ASRFinal(text="跳个舞"))
            await app._dispatch_one(ASRFinal(text="一下"))
            # Neither segment should have triggered the arm!
            assert len(arm.triggers) == 0

            # Now client VAD sends EOS and server returns post-EOS final.
            app._eos_sent_this_turn = True
            await app._dispatch_one(ASRFinal(text=""))
            if app._llm_turn_task is not None:
                await app._llm_turn_task

            assert len(seen_broadcasts) == 3  # 2 segment broadcasts + 1 final broadcast
            assert len(arm.triggers) == 1
            assert arm.triggers[0]["action"] == "dance"
            assert app.slv.spoken == ["好，看我跳。"]
        finally:
            await app.showroom_service.close()


# ── B07: dialogue_enabled=True 且 LLM 不可用时动作仍可触发，闲聊给固定回答 ────

@pytest.mark.asyncio
async def test_B07_llm_unavailable_action_works_chat_gets_fixed_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B07 (v1.3): dialogue_enabled=True 且 LLM 不可用时，动作仍可正常触发，闲聊与被拦截句回固定兜底话术。"""
    async with FakeArmServer() as arm:
        monkeypatch.setenv("REBOT_TRIGGER_TOKEN", TEST_TOKEN)
        monkeypatch.setenv("OVS_AGENT_SERVER_LOOP", "0")
        monkeypatch.delenv("OVS_DEBUG_DASHBOARD_BIND", raising=False)

        app = ShowroomDirectorApp(_make_app_config(arm.base_url, dialogue_enabled=True))
        app.slv = FakeSLV()
        app.audio = FakeAudio()
        await app.modes.start("showroom")

        # Mark LLM availability breaker as DOWN (triggers LLMUnavailable).
        class _DownBreaker:
            state = AvailabilityState.DOWN
            consecutive_failures = 3

        app.llm_availability = _DownBreaker()

        # 1. Chat utterance -> fixed fallback reply, 0 arm calls.
        await app.on_user_utterance("今天天气怎么样")
        assert len(arm.triggers) == 0
        assert app.slv.spoken[-1] == app.showroom_config.replies.llm_unavailable

        # 2. Negated/question utterance (B02 + B07 combined) -> fixed fallback reply, 0 arm calls.
        await app.on_user_utterance("你会跳舞吗？")
        assert len(arm.triggers) == 0
        assert app.slv.spoken[-1] == app.showroom_config.replies.llm_unavailable

        # 3. Real command -> triggers arm normally despite LLM DOWN!
        await app.on_user_utterance("跳个舞")
        assert len(arm.triggers) == 1
        assert arm.triggers[0]["action"] == "dance"
        assert app.slv.spoken[-1] == "好，看我跳。"

        # 4. Also verify raw LLM exception (without breaker) degrades to fixed reply.
        app.llm_availability = None

        async def _broken_stream(*args: Any, **kwargs: Any):
            raise ConnectionError("llm refused")
            yield  # pragma: no cover

        app.llm.stream = _broken_stream
        await app.on_user_utterance("介绍一下展厅")
        assert len(arm.triggers) == 1
        assert app.slv.spoken[-1] == app.showroom_config.replies.llm_unavailable

        await app.showroom_service.close()

        # 5. dialogue_enabled=True but empty LLM_BASE_URL (unconfigured external LLM):
        #    starts cleanly, chat immediately speaks fixed fallback, arm still triggers!
        cfg_no_llm = _make_app_config(
            arm.base_url,
            dialogue_enabled=True,
            llm_base_url="",
        )
        cfg_no_llm.llm_api_key = ""
        app2 = ShowroomDirectorApp(cfg_no_llm)
        app2.slv = FakeSLV()
        app2.audio = FakeAudio()
        await app2.modes.start("showroom")
        try:
            await app2.on_user_utterance("你是谁")
            assert len(arm.triggers) == 1
            assert app2.slv.spoken[-1] == app2.showroom_config.replies.llm_unavailable

            await app2.on_user_utterance("举起来")
            assert len(arm.triggers) == 2
            assert arm.triggers[-1]["action"] == "lift"
            assert app2.slv.spoken[-1] == "好，看我的。"
        finally:
            await app2.showroom_service.close()


# ── B09: 仅动作模式（dialogue_enabled=false）零 LLM 请求、每唤醒最多提示一次、true 恢复对话 ──

@pytest.mark.asyncio
async def test_B09_action_only_mode_zero_llm_requests_hint_once_per_wake_and_opt_in_dialogue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B09 (v1.3): 仅动作模式全程 0 次 LLM 请求，无 LLM 正常启动；动作/停止/否定不变；每次唤醒最多提示一次；true 恢复对话。"""
    from ovs_agent.llm.base import LLMEvent
    from ovs_agent.llm.noop import NoopLLM
    from ovs_agent.plugins.llm_availability import LLMAvailabilityPlugin

    llm_http_hits: list[str] = []

    async def _any_llm_req(req: web.Request) -> web.Response:
        llm_http_hits.append(f"{req.method} {req.path}")
        return web.json_response({"error": "should never be called in action-only mode"}, status=500)

    llm_web = web.Application()
    llm_web.router.add_route("*", "/{tail:.*}", _any_llm_req)
    llm_runner = web.AppRunner(llm_web)
    await llm_runner.setup()
    llm_site = web.TCPSite(llm_runner, "127.0.0.1", 0)
    await llm_site.start()
    llm_port = llm_site._server.sockets[0].getsockname()[1]

    try:
        async with FakeArmServer() as arm:
            monkeypatch.setenv("REBOT_TRIGGER_TOKEN", TEST_TOKEN)
            monkeypatch.setenv("OVS_AGENT_SERVER_LOOP", "0")
            monkeypatch.delenv("OVS_DEBUG_DASHBOARD_BIND", raising=False)

            # Even if llm_base_url points to a live server AND llm_availability_enabled=True
            # in raw config, dialogue_enabled=False MUST force NoopLLM and disable
            # LLMAvailabilityPlugin so warmup/probes/turns make 0 requests (B09 & Review B.4)!
            cfg_action_only = _make_app_config(
                arm.base_url,
                dialogue_enabled=False,
                llm_backend="openai_compat",
                llm_base_url=f"http://127.0.0.1:{llm_port}/v1",
            )
            cfg_action_only.llm_availability_enabled = True
            app = ShowroomDirectorApp(cfg_action_only)
            app.slv = FakeSLV()
            app.audio = FakeAudio()
            await app.modes.start("showroom")

            try:
                assert app.showroom_config.dialogue_enabled is False
                assert isinstance(app.llm, NoopLLM)
                assert app.config.llm_availability_enabled is False
                assert not any(isinstance(p, LLMAvailabilityPlugin) for p in app.plugins)

                # Startup warmup makes 0 HTTP requests.
                await app._maybe_run_llm_warmup()
                assert llm_http_hits == []

                # Wake #1: 1st unmatched utterance speaks fixed hint ONCE; 2nd & 3rd stay silent!
                await app.broadcast("on_wake", {"source": "test"})
                app._state = ConvState.THINKING
                await app.on_user_utterance("今天天气怎么样")
                assert app.slv.spoken == [app.showroom_config.replies.action_only_hint]
                assert len(arm.triggers) == 0

                # 2nd non-command (narration false positive) in same wake -> SILENT & restores IDLE, 0 arm triggers!
                app.slv.spoken.clear()
                app._state = ConvState.THINKING
                await app.on_user_utterance("她在跳舞")
                assert app.slv.spoken == []
                assert app._state == ConvState.IDLE
                assert len(arm.triggers) == 0

                # 3rd non-command (question) in same wake -> STILL SILENT, 0 arm triggers!
                app._state = ConvState.THINKING
                await app.on_user_utterance("你会跳舞吗？")
                assert app.slv.spoken == []
                assert app._state == ConvState.IDLE
                assert len(arm.triggers) == 0

                # Negation + action ("不要跳舞") -> permissive idempotent STOP, 0 triggers!
                await app.on_user_utterance("不要跳舞")
                assert len(arm.triggers) == 0
                assert len(arm.stops) == 1

                # Real action & stop still work unchanged!
                await app.on_user_utterance("跳个舞")
                assert len(arm.triggers) == 1
                assert arm.triggers[0]["action"] == "dance"
                assert app.slv.spoken == ["好，看我跳。"]

                await app.on_user_utterance("小智停下")
                assert len(arm.stops) == 2

                # Sleep + Wake #2 resets per-wake hint budget -> next unmatched speaks hint ONCE again!
                await app.broadcast("on_sleep", None)
                await app.broadcast("on_wake", {"source": "test"})
                app.slv.spoken.clear()
                await app.on_user_utterance("你叫什么名字")
                assert app.slv.spoken == [app.showroom_config.replies.action_only_hint]

                app.slv.spoken.clear()
                app._state = ConvState.THINKING
                await app.on_user_utterance("给我讲个笑话")
                assert app.slv.spoken == []
                assert app._state == ConvState.IDLE

                # ZERO HTTP requests reached the LLM server across the entire action-only session!
                assert llm_http_hits == []
            finally:
                await app.showroom_service.close()

            # Also verify clean startup with NO LLM configured at all (llm_backend=noop, empty URL).
            cfg_no_llm = _make_app_config(
                arm.base_url,
                dialogue_enabled=False,
                llm_backend="noop",
                llm_base_url="",
            )
            app_bare = ShowroomDirectorApp(cfg_no_llm)
            assert isinstance(app_bare.llm, NoopLLM)
            await app_bare.showroom_service.close()

            # Now verify dialogue_enabled=True restores LLM dialogue turns!
            cfg_dialogue = _make_app_config(
                arm.base_url,
                dialogue_enabled=True,
                llm_backend="openai_compat",
                llm_base_url=f"http://127.0.0.1:{llm_port}/v1",
            )
            app_chat = ShowroomDirectorApp(cfg_dialogue)
            app_chat.slv = FakeSLV()
            app_chat.audio = FakeAudio()
            await app_chat.modes.start("showroom")

            llm_calls: list[str] = []

            async def _mock_stream_events(messages: list[dict[str, Any]], **kwargs: Any):
                llm_calls.append(messages[-1]["content"])
                yield LLMEvent(kind="text", text="你好，我是展厅助手。")
                yield LLMEvent(kind="finish", finish_reason="stop")

            app_chat.llm.stream_events = _mock_stream_events
            try:
                await app_chat.on_user_utterance("今天天气怎么样")
                assert llm_calls == ["今天天气怎么样"]
                assert "你好，我是展厅助手。" in "".join(app_chat.slv.spoken)
            finally:
                await app_chat.showroom_service.close()
    finally:
        await llm_runner.cleanup()


# ── B10: 每个错误码、401/403、未知码、非 JSON、超时、连接拒绝的播报；非 running 绝不说开始 ──

@pytest.mark.asyncio
async def test_B10_all_error_codes_and_non_running_never_announce_started(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """B10: 全量错误码、401/403、未知码、非 JSON、非 running 202、超时、连接拒绝均如实播报，绝不说开始。"""
    caplog.set_level(logging.INFO)
    async with FakeArmServer() as arm:
        cfg = _make_showroom_config(arm.base_url, request_timeout_s=0.35, connect_timeout_s=0.3)
        client = ArmClient(cfg.arm)
        slv = FakeSLV()
        ctx = ModeContext(
            config=Config(),
            slv=slv,
            llm=None,
            session=Session(),
            audio=FakeAudio(),
            events=EventBus(),
            broadcast=lambda *a, **k: asyncio.sleep(0),
        )
        service = ShowroomService(cfg, client)

        cases: list[tuple[str, int, Any, str]] = [
            ("ARM_BUSY", 409, {"code": "ARM_BUSY", "message": "busy"}, cfg.replies.ARM_BUSY),
            ("ARM_IN_TELEOP", 409, {"code": "ARM_IN_TELEOP", "message": "teleop"}, cfg.replies.ARM_IN_TELEOP),
            ("ARM_OFFLINE", 409, {"code": "ARM_OFFLINE", "message": "offline"}, cfg.replies.ARM_OFFLINE),
            ("ARM_ESTOP", 409, {"code": "ARM_ESTOP", "message": "estop"}, cfg.replies.ARM_ESTOP),
            ("ARM_FAULT", 503, {"code": "ARM_FAULT", "message": "fault"}, cfg.replies.ARM_FAULT),
            ("UNKNOWN_ACTION", 404, {"code": "UNKNOWN_ACTION", "message": "unknown"}, cfg.replies.UNKNOWN_ACTION),
            ("REQUEST_ID_CONFLICT", 409, {"code": "REQUEST_ID_CONFLICT", "message": "conflict"}, cfg.replies.REQUEST_ID_CONFLICT),
            ("401_unauth", 401, {"code": "UNAUTHORIZED", "message": "bad token"}, "机械臂暂时用不了。"),
            ("403_forbid", 403, {"code": "FORBIDDEN", "message": "forbidden"}, "机械臂暂时用不了。"),
            ("unknown_code", 409, {"code": "SOME_FUTURE_CODE", "message": "weird"}, cfg.replies.unknown),
            ("non_json_500", 500, "<html>error</html>", cfg.replies.unknown),
            ("non_json_202", 202, "not-json", cfg.replies.unknown),
            ("202_stopped", 202, {"run_id": "r1", "status": "stopped"}, cfg.replies.stopped),
            ("202_completed", 202, {"run_id": "r2", "status": "completed"}, cfg.replies.unknown),
            ("202_missing_status", 202, {"run_id": "r3"}, cfg.replies.unknown),
            ("202_missing_run_id", 202, {"status": "running"}, cfg.replies.unknown),
        ]

        for label, status, payload, expected_reply in cases:
            slv.spoken.clear()

            async def _handler(req: web.Request, body: dict[str, Any], st=status, pl=payload) -> web.Response:
                if isinstance(pl, str):
                    return web.Response(status=st, text=pl, content_type="text/plain")
                return web.json_response(pl, status=st)

            arm.trigger_handler = _handler
            res = await service.trigger("dance", ctx=ctx, speak=True)
            assert res.started is False, f"case {label} wrongly claimed started"
            assert slv.spoken == [expected_reply], f"case {label}: got {slv.spoken}"
            assert "看我跳" not in slv.spoken[0], f"case {label} spoke start text!"

        # Timeout case (blocks longer than request_timeout_s)
        slv.spoken.clear()
        release_hung = asyncio.Event()

        async def _timeout_handler(req: web.Request, body: dict[str, Any]) -> web.Response:
            await release_hung.wait()
            return web.json_response({"run_id": "late", "status": "running"}, status=202)

        arm.trigger_handler = _timeout_handler
        res_to = await service.trigger("dance", ctx=ctx, speak=True)
        release_hung.set()
        assert res_to.started is False
        assert slv.spoken == [cfg.replies.timeout]
        assert "看我跳" not in slv.spoken[0]
        await service.close()

    # Connection refused (ephemeral closed loopback port)
    import socket

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    closed_port = s.getsockname()[1]
    s.close()

    cfg_down = _make_showroom_config(f"http://127.0.0.1:{closed_port}", connect_timeout_s=0.3, request_timeout_s=0.5)
    client_down = ArmClient(cfg_down.arm)
    slv_down = FakeSLV()
    ctx_down = ModeContext(
        config=Config(),
        slv=slv_down,
        llm=None,
        session=Session(),
        audio=FakeAudio(),
        events=EventBus(),
        broadcast=lambda *a, **k: asyncio.sleep(0),
    )
    svc_down = ShowroomService(cfg_down, client_down)
    res_conn = await svc_down.trigger("dance", ctx=ctx_down, speak=True)
    assert res_conn.started is False
    assert slv_down.spoken == [cfg_down.replies.ARM_OFFLINE]
    assert "看我跳" not in slv_down.spoken[0]
    await svc_down.close()

    # Token must NEVER leak into any log record or spoken reply.
    assert TEST_TOKEN not in caplog.text


# ── B11: 超时重试用同一 id，且最多一次 ────────────────────────────────────

@pytest.mark.asyncio
async def test_B11_timeout_retries_once_with_same_request_id() -> None:
    """B11: 超时后用同一 request_id 最多重试一次；不会换 id，也不会超过两次。"""
    async with FakeArmServer() as arm:
        cfg = _make_showroom_config(arm.base_url, request_timeout_s=0.25, connect_timeout_s=0.2)
        client = ArmClient(cfg.arm)
        service = ShowroomService(cfg, client)

        # Case 1: Attempt 1 times out, Attempt 2 returns 202 -> succeeds with same request_id!
        release_attempt1 = asyncio.Event()
        call_num = 0

        async def _flaky_once(req: web.Request, body: dict[str, Any]) -> web.Response:
            nonlocal call_num
            call_num += 1
            if call_num == 1:
                await release_attempt1.wait()
            return web.json_response(
                {"run_id": "run-ok", "status": "running", "expected_duration_s": 3.0, "deduplicated": False},
                status=202,
            )

        arm.trigger_handler = _flaky_once
        res1 = await service.trigger("dance", speak=False)
        release_attempt1.set()

        assert res1.started is True
        assert res1.attempts == 2
        assert len(arm.triggers) == 2
        assert arm.triggers[0]["request_id"] == arm.triggers[1]["request_id"] == res1.request_id
        assert arm.trigger_headers[0]["Authorization"] == f"Bearer {TEST_TOKEN}"

        # Case 2: Both attempts time out -> EXACTLY 2 requests with same id, never 3rd, never started!
        arm.triggers.clear()
        release_both = asyncio.Event()

        async def _always_timeout(req: web.Request, body: dict[str, Any]) -> web.Response:
            await release_both.wait()
            return web.json_response({"run_id": "x", "status": "running"}, status=202)

        arm.trigger_handler = _always_timeout
        res2 = await service.trigger("lift", speak=False)
        release_both.set()

        assert res2.started is False
        assert res2.attempts == 2
        assert len(arm.triggers) == 2
        assert arm.triggers[0]["request_id"] == arm.triggers[1]["request_id"] == res2.request_id
        assert res2.request_id != res1.request_id  # New intent -> new UUID
        assert arm.states >= 1  # Queried /api/state when still uncertain

        # Case 3: HTTP 409 does NOT retry (attempts == 1).
        arm.triggers.clear()

        async def _busy(req: web.Request, body: dict[str, Any]) -> web.Response:
            return web.json_response({"code": "ARM_BUSY", "message": "busy"}, status=409)

        arm.trigger_handler = _busy
        res3 = await service.trigger("dance", speak=False)
        assert res3.started is False
        assert res3.attempts == 1
        assert len(arm.triggers) == 1

        await service.close()


# ── B12: 停止时触发请求仍在途：迟到的 202 之后补发停止 ───────────────────

@pytest.mark.asyncio
async def test_B12_stop_races_inflight_trigger_late_202_sends_compensating_stop() -> None:
    """B12: 用 asyncio.Event 精确控制时序：停止发生后迟到的 202 必须补发一次停止且不说开始。"""
    async with FakeArmServer() as arm:
        trigger_entered = asyncio.Event()
        release_trigger = asyncio.Event()
        second_stop_arrived = asyncio.Event()

        async def _slow_trigger(req: web.Request, body: dict[str, Any]) -> web.Response:
            trigger_entered.set()
            await release_trigger.wait()
            return web.json_response(
                {"run_id": "run-late", "status": "running", "expected_duration_s": 8.0, "deduplicated": False},
                status=202,
            )

        async def _on_stop(req: web.Request) -> web.Response:
            if len(arm.stops) >= 2:
                second_stop_arrived.set()
            return web.json_response({"ok": True}, status=200)

        arm.trigger_handler = _slow_trigger
        arm.stop_handler = _on_stop

        cfg = _make_showroom_config(arm.base_url, request_timeout_s=5.0)
        client = ArmClient(cfg.arm)
        slv = FakeSLV()

        class _FakeApp:
            def __init__(self) -> None:
                self.slv = slv
                self.audio = FakeAudio()
                self._llm_turn_task: asyncio.Task[Any] | None = None

        fake_app = _FakeApp()
        service = ShowroomService(cfg, client, app=fake_app)

        # Simulate voice trigger running inside _llm_turn_task!
        trigger_task = asyncio.create_task(service.trigger("dance", source="voice", speak=True))
        fake_app._llm_turn_task = trigger_task

        # Wait deterministically until the server has received POST /api/trigger.
        await asyncio.wait_for(trigger_entered.wait(), timeout=2.0)

        # User hits stop while trigger is still in flight!
        stop_res = await service.stop(source="button", cancel_dialogue=True)
        assert stop_res.ok is True
        assert len(arm.stops) == 1  # Immediate stop #1

        # Now release the in-flight trigger so its late 202 arrives AFTER stop #1.
        release_trigger.set()

        # Wait deterministically for the compensating stop #2!
        await asyncio.wait_for(second_stop_arrived.wait(), timeout=2.0)
        assert len(arm.stops) == 2

        # Trigger task either returned cancelled_by_stop or was cancelled by stop().
        try:
            trig_res = await trigger_task
            assert trig_res.started is False
            assert trig_res.cancelled_by_stop is True
        except asyncio.CancelledError:
            pass

        # CRITICAL: "好，看我跳。" was NEVER spoken!
        assert slv.spoken == []
        await service.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case_name,outcome_factory,expect_compensating_stop",
    [
        (
            "202_running",
            lambda: _resp_202_running(),
            True,
        ),
        (
            "timeout",
            lambda: _resp_err("timeout"),
            True,
        ),
        (
            "disconnected_reset",
            lambda: _resp_err("disconnected"),
            True,
        ),
        (
            "invalid_json_202",
            lambda: _resp_err("invalid_json", http_status=202),
            True,
        ),
        (
            "5xx_with_json_code",
            lambda: _resp_http(503, code="ARM_FAULT", has_json_code=True),
            True,
        ),
        (
            "500_without_code",
            lambda: _resp_http(500, code=None, has_json_code=False),
            True,
        ),
        (
            "4xx_without_json_code",
            lambda: _resp_http(400, code=None, has_json_code=False),
            True,
        ),
        (
            "4xx_with_json_code_explicit_reject",
            lambda: _resp_http(409, code="ARM_BUSY", has_json_code=True),
            False,
        ),
        (
            "connect_refused_not_sent",
            lambda: _resp_err("connect_refused"),
            False,
        ),
        (
            "connect_timeout_not_sent",
            lambda: _resp_err("connect_timeout"),
            False,
        ),
    ],
)
async def test_B12_compensating_stop_matrix_all_error_kinds(
    case_name: str,
    outcome_factory,
    expect_compensating_stop: bool,
) -> None:
    """B12 (审查第 3 节): 除明确 4xx+JSON code 及建连阶段失败外，停止竞争一律补发 stop（事件同步，零 sleep）。"""
    from ovs_agent.apps.showroom_director.arm_client import ArmStopResponse

    trigger_entered = asyncio.Event()
    release_trigger = asyncio.Event()
    stop_count = 0
    second_stop = asyncio.Event()

    class _BarrierArmClient:
        async def trigger(self, action: str, request_id: str):
            trigger_entered.set()
            await release_trigger.wait()
            return outcome_factory()

        async def stop(self, *, timeout_s: float | None = None) -> ArmStopResponse:
            nonlocal stop_count
            stop_count += 1
            if stop_count >= 2:
                second_stop.set()
            return ArmStopResponse(ok=True, http_status=200)

        async def get_state(self, *, timeout_s: float | None = None):
            return {"state": "standby"}

        async def close(self) -> None:
            pass

    cfg = _make_showroom_config("http://127.0.0.1:9")
    service = ShowroomService(cfg, _BarrierArmClient())  # type: ignore[arg-type]
    try:
        trig_task = asyncio.create_task(service.trigger("dance", speak=False))
        await asyncio.wait_for(trigger_entered.wait(), timeout=2.0)

        stop_res = await service.stop(source="button", cancel_dialogue=False)
        assert stop_res.ok is True
        assert stop_count == 1

        release_trigger.set()
        trig_res = await asyncio.wait_for(trig_task, timeout=2.0)
        assert trig_res.started is False
        assert trig_res.cancelled_by_stop is True

        if expect_compensating_stop:
            await asyncio.wait_for(second_stop.wait(), timeout=2.0)
            assert stop_count == 2, f"case {case_name}: expected compensating stop"
            assert trig_res.compensated_stop is True
        else:
            assert stop_count == 1, f"case {case_name}: unexpected compensating stop"
            assert trig_res.compensated_stop is False
    finally:
        release_trigger.set()
        await service.close()


@pytest.mark.asyncio
async def test_B12_attempt1_uncertain_then_attempt2_connect_refused_still_compensates_and_replies_uncertain() -> None:
    """B12/B10 (审查第 3 节): 第 1 次断开/不确定、第 2 次建连失败时，竞态仍补发停止；无竞态时报不确定而非离线。"""
    from ovs_agent.apps.showroom_director.arm_client import ArmStopResponse

    # Part A: Stop arrives during Attempt 2 (which fails with connect_refused after Attempt 1 disconnected).
    attempt2_entered = asyncio.Event()
    release_attempt2 = asyncio.Event()
    stop_count = 0
    call_num = 0

    class _TwoStepArmClient:
        async def trigger(self, action: str, request_id: str):
            nonlocal call_num
            call_num += 1
            if call_num == 1:
                return _resp_err("disconnected")
            attempt2_entered.set()
            await release_attempt2.wait()
            return _resp_err("connect_refused")

        async def stop(self, *, timeout_s: float | None = None) -> ArmStopResponse:
            nonlocal stop_count
            stop_count += 1
            return ArmStopResponse(ok=True, http_status=200)

        async def get_state(self, *, timeout_s: float | None = None):
            return {"state": "standby"}

        async def close(self) -> None:
            pass

    cfg = _make_showroom_config("http://127.0.0.1:9")
    svc = ShowroomService(cfg, _TwoStepArmClient())  # type: ignore[arg-type]
    try:
        t = asyncio.create_task(svc.trigger("dance", speak=False))
        await asyncio.wait_for(attempt2_entered.wait(), timeout=2.0)

        await svc.stop(source="button", cancel_dialogue=False)
        assert stop_count == 1

        release_attempt2.set()
        res = await asyncio.wait_for(t, timeout=2.0)
        assert res.cancelled_by_stop is True
        assert res.compensated_stop is True
        assert stop_count == 2  # Must compensate because Attempt 1 was uncertain!
    finally:
        release_attempt2.set()
        await svc.close()

    # Part B: Real TCP disconnect / ServerDisconnectedError (no stop) -> speaks UNCERTAIN, NOT "离线"!
    drop_paths: list[str] = []

    async def _drop_connection(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        # Read request line/headers then immediately close socket without HTTP response -> ServerDisconnectedError.
        raw = await reader.read(4096)
        first_line = raw.decode("utf-8", errors="replace").splitlines()[0] if raw else ""
        drop_paths.append(first_line)
        writer.close()
        await writer.wait_closed()

    tcp_srv = await asyncio.start_server(_drop_connection, "127.0.0.1", 0)
    drop_port = tcp_srv.sockets[0].getsockname()[1]
    try:
        cfg_drop = _make_showroom_config(f"http://127.0.0.1:{drop_port}")
        slv = FakeSLV()
        ctx = ModeContext(
            config=Config(),
            slv=slv,
            llm=None,
            session=Session(),
            audio=FakeAudio(),
            events=EventBus(),
            broadcast=lambda *a, **k: asyncio.sleep(0),
        )
        svc_drop = ShowroomService(cfg_drop, ArmClient(cfg_drop.arm))
        try:
            res_drop = await svc_drop.trigger("dance", ctx=ctx, speak=True)
            assert res_drop.started is False
            assert res_drop.attempts == 2
            trigger_hits = [p for p in drop_paths if "POST /api/trigger" in p]
            state_hits = [p for p in drop_paths if "GET /api/state" in p]
            assert len(trigger_hits) == 2
            assert len(state_hits) >= 1
            assert slv.spoken == [cfg_drop.replies.timeout]
            assert "离线" not in slv.spoken[0]
            assert "看我跳" not in slv.spoken[0]
        finally:
            await svc_drop.close()
    finally:
        tcp_srv.close()
        await tcp_srv.wait_closed()

    # Part C: Attempt 1 disconnected + Attempt 2 connect_refused (no stop) -> STILL speaks UNCERTAIN, NOT "离线"!
    class _DisconnectThenRefusedClient:
        def __init__(self) -> None:
            self.n = 0
            self.state_probed = 0

        async def trigger(self, action: str, request_id: str):
            self.n += 1
            return _resp_err("disconnected") if self.n == 1 else _resp_err("connect_refused")

        async def get_state(self, *, timeout_s: float | None = None):
            self.state_probed += 1
            return None

        async def close(self) -> None:
            pass

    dtr_client = _DisconnectThenRefusedClient()
    slv_c = FakeSLV()
    ctx_c = ModeContext(
        config=Config(),
        slv=slv_c,
        llm=None,
        session=Session(),
        audio=FakeAudio(),
        events=EventBus(),
        broadcast=lambda *a, **k: asyncio.sleep(0),
    )
    svc_c = ShowroomService(cfg, dtr_client)  # type: ignore[arg-type]
    try:
        res_c = await svc_c.trigger("dance", ctx=ctx_c, speak=True)
        assert res_c.started is False
        assert dtr_client.state_probed == 1
        assert slv_c.spoken == [cfg.replies.timeout]
        assert "离线" not in slv_c.spoken[0]
    finally:
        await svc_c.close()


def _resp_202_running():
    from ovs_agent.apps.showroom_director.arm_client import ArmTriggerResponse

    return ArmTriggerResponse(
        http_status=202,
        run_id="r-race",
        status="running",
        expected_duration_s=5.0,
        deduplicated=False,
        error_kind=None,
    )


def _resp_err(error_kind: str, *, http_status: int | None = None):
    from ovs_agent.apps.showroom_director.arm_client import ArmTriggerResponse

    return ArmTriggerResponse(http_status=http_status, error_kind=error_kind, has_json_code=False)


def _resp_http(http_status: int, *, code: str | None, has_json_code: bool):
    from ovs_agent.apps.showroom_director.arm_client import ArmTriggerResponse

    return ArmTriggerResponse(
        http_status=http_status,
        code=code,
        error_kind="http_error",
        has_json_code=has_json_code,
    )


# ── B13: 停止先发给机械臂，不被挂起的 TTS、LLM 或 Reachy 阻塞；失败说请按现场急停 ──

@pytest.mark.asyncio
async def test_B13_arm_stop_fires_first_unblocked_by_hung_tts_llm_reachy() -> None:
    """B13: 机械臂停止最先发出，不被挂死的 TTS/LLM/Reachy 阻塞；停止失败说「请按现场急停」。"""
    order: list[str] = []
    never_set = asyncio.Event()

    async with FakeArmServer() as arm:
        async def _on_stop(req: web.Request) -> web.Response:
            order.append("arm_stop")
            return web.json_response({"ok": True}, status=200)

        arm.stop_handler = _on_stop

        async def _hung_abort() -> None:
            order.append("slv_abort")
            await never_set.wait()

        async def _hung_audio_stop() -> None:
            order.append("audio_stop")
            await never_set.wait()

        class _HungReachy:
            async def stop_motion(self) -> None:
                order.append("reachy_stop")
                await never_set.wait()

        async def _stubborn_llm_turn() -> None:
            # Simulates a badly behaved task that hangs even on cancellation.
            try:
                await never_set.wait()
            except asyncio.CancelledError:
                order.append("llm_cancelled")
                await never_set.wait()

        class _FakeApp:
            def __init__(self) -> None:
                self.slv = FakeSLV(abort_hook=_hung_abort)
                self.audio = FakeAudio(stop_hook=_hung_audio_stop)
                self._llm_turn_task = asyncio.create_task(_stubborn_llm_turn())

        fake_app = _FakeApp()
        cfg = _make_showroom_config(arm.base_url, stop_timeout_s=1.0)
        client = ArmClient(cfg.arm)
        service = ShowroomService(
            cfg,
            client,
            app=fake_app,
            reachy=_HungReachy(),
            cleanup_timeout_s=0.1,
        )

        # Must complete promptly even though TTS, audio, LLM, and Reachy all hang!
        orig_arm_stop = client.stop

        async def _spy_arm_stop(*args: Any, **kwargs: Any):
            order.append("arm_stop_dispatched")
            return await orig_arm_stop(*args, **kwargs)

        client.stop = _spy_arm_stop  # type: ignore[method-assign]

        try:
            res = await asyncio.wait_for(service.stop(source="button", cancel_dialogue=True), timeout=1.0)
            assert res.ok is True
            assert order[0] == "arm_stop_dispatched", (
                f"arm_stop must be dispatched before TTS/LLM/Reachy cleanup, got order={order}"
            )
            assert "arm_stop" in order  # Server actually received POST /api/actions/stop

            # Now test arm stop FAILURE -> speaks emergency button alert
            async def _fail_stop(req: web.Request) -> web.Response:
                return web.json_response({"code": "ARM_FAULT"}, status=503)

            arm.stop_handler = _fail_stop
            fake_app.slv = FakeSLV()
            fake_app.audio = FakeAudio()
            fail_res = await service.stop(source="voice", cancel_dialogue=False)
            assert fail_res.ok is False
            assert "红色紧急按钮" in fail_res.spoken_text
            assert fake_app.slv.spoken == [cfg.replies.stop_failed]
            assert fake_app.audio.armed >= 1
        finally:
            never_set.set()
            await service.close()


# ── B14, B15, B16: 按钮停止（全状态）、按钮与语音共用服务、按钮鉴权 ─────────

@pytest.mark.asyncio
async def test_B14_B15_B16_button_endpoints_auth_shared_service_and_all_states(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B14/B15/B16: :18000 按钮鉴权、与语音共用触发/停止服务、在 SLEEPING/LLM回合/SPEAKING 均有效。"""
    async with FakeArmServer() as arm:
        monkeypatch.setenv("REBOT_TRIGGER_TOKEN", TEST_TOKEN)
        monkeypatch.setenv("OVS_AGENT_SERVER_LOOP", "0")
        monkeypatch.setenv("OVS_DEBUG_DASHBOARD_BIND", "127.0.0.1")
        monkeypatch.setenv("OVS_CONTROL_API_KEY", "ctrl-secret-key")

        app = ShowroomDirectorApp(_make_app_config(arm.base_url, dashboard_port=0))
        app.slv = FakeSLV()
        app.audio = FakeAudio()
        await app.modes.start("showroom")

        # Start real DebugDashboardPlugin on ephemeral loopback port.
        dashboard = next(p for p in app.plugins if isinstance(p, DebugDashboardPlugin))
        dashboard._port = 0
        await dashboard.start()
        dash_port = dashboard._site._server.sockets[0].getsockname()[1]
        base = f"http://127.0.0.1:{dash_port}"

        try:
            async with aiohttp.ClientSession() as http:
                # ── B16: Auth required when OVS_CONTROL_API_KEY is set ──
                async with http.post(f"{base}/api/showroom/action", json={"action": "dance"}) as r:
                    assert r.status == 401
                async with http.post(
                    f"{base}/api/showroom/stop",
                    headers={"Authorization": "Bearer wrong-key"},
                ) as r:
                    assert r.status == 401
                assert len(arm.triggers) == 0
                assert len(arm.stops) == 0

                # Valid Bearer & X-OVS-Control-Token both work.
                auth_bearer = {"Authorization": "Bearer ctrl-secret-key"}
                auth_header = {"X-OVS-Control-Token": "ctrl-secret-key"}

                # ── B15: Button action & voice action share the exact same ShowroomService ──
                async with http.post(
                    f"{base}/api/showroom/action",
                    json={"action": "dance"},
                    headers=auth_bearer,
                ) as r:
                    assert r.status == 202
                    body = await r.json()
                    assert body["ok"] is True
                    assert body["started"] is True
                    assert body["action"] == "dance"

                # Voice trigger goes through the exact same service -> second trigger with new UUID.
                await app.on_user_utterance("举起来")
                assert len(arm.triggers) == 2
                assert arm.triggers[0]["action"] == "dance"
                assert arm.triggers[1]["action"] == "lift"
                assert arm.triggers[0]["request_id"] != arm.triggers[1]["request_id"]

                # Voice stop via BaseApp on_user_stop_intent bridge also hits the exact same service!
                await app.broadcast("on_user_stop_intent", "停下")
                assert len(arm.stops) == 1

                # ── B14: Button stop works in SLEEPING, LLM turn (THINKING), and SPEAKING ──
                # 1) SLEEPING: must NOT call wake() and must stay SLEEPING!
                wake_called = False

                async def _spy_wake(*args: Any, **kwargs: Any) -> None:
                    nonlocal wake_called
                    wake_called = True

                app.wake = _spy_wake
                app._state = ConvState.SLEEPING
                async with http.post(f"{base}/api/showroom/stop", headers=auth_header) as r:
                    assert r.status == 200
                assert wake_called is False
                assert app._state == ConvState.SLEEPING
                assert len(arm.stops) == 2

                # 2) Active LLM turn (where /api/control/inject_user_text would return 409!)
                llm_gate = asyncio.Event()

                async def _in_progress_llm() -> None:
                    await llm_gate.wait()

                app._state = ConvState.THINKING
                app._llm_turn_task = asyncio.create_task(_in_progress_llm())
                async with http.post(f"{base}/api/showroom/stop", headers=auth_bearer) as r:
                    assert r.status == 200
                await asyncio.sleep(0)
                assert app._llm_turn_task.cancelled() or app._llm_turn_task.done()
                assert len(arm.stops) == 3

                # 3) SPEAKING state: stops arm AND aborts TTS + playback
                app._state = ConvState.SPEAKING
                prev_aborts = app.slv.aborted
                prev_audio_stops = app.audio.stopped
                async with http.post(f"{base}/api/showroom/stop", headers=auth_bearer) as r:
                    assert r.status == 200
                await asyncio.sleep(0)
                assert len(arm.stops) == 4
                assert app.slv.aborted > prev_aborts
                assert app.audio.stopped > prev_audio_stops

                # Unknown action on button -> 404 without calling arm
                async with http.post(
                    f"{base}/api/showroom/action",
                    json={"action": "backflip"},
                    headers=auth_bearer,
                ) as r:
                    assert r.status == 404
                assert len(arm.triggers) == 2
        finally:
            await dashboard.stop()
            await app.showroom_service.close()


@pytest.mark.asyncio
async def test_B02_B03_B05_B08a_end_to_end_mode_routing_and_dual_stop_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B02/B03/B05/B08a 端到端 HTTP 桩验证：全量反例/白名单整句审查句/停止句/歧义句均断言真实 HTTP trigger/stop 次数。"""
    from tests.test_showroom_router import (
        B02_ALL_NON_TRIGGER_CASES,
        B03_ALL_STOP_UTTERANCES,
        B03_ANTI_STOP_EXCLUSIONS,
        B05_AMBIGUOUS_MULTI_ACTION,
    )

    async with FakeArmServer() as arm:
        monkeypatch.setenv("REBOT_TRIGGER_TOKEN", TEST_TOKEN)
        monkeypatch.setenv("OVS_AGENT_SERVER_LOOP", "0")
        monkeypatch.delenv("OVS_DEBUG_DASHBOARD_BIND", raising=False)

        app = ShowroomDirectorApp(_make_app_config(arm.base_url, dialogue_enabled=False))
        app.slv = FakeSLV()
        app.audio = FakeAudio()
        await app.modes.start("showroom")

        try:
            # B02: EVERY review false-positive & showroom counterexample -> 0 triggers, 0 stops!
            for text in B02_ALL_NON_TRIGGER_CASES:
                await app.on_user_utterance(text)
            assert len(arm.triggers) == 0, f"B02 unexpectedly triggered: {arm.triggers}"
            assert len(arm.stops) == 0, f"B02 unexpectedly stopped: {len(arm.stops)}"

            # Anti-stop exclusions ("不要停", "停车场在哪", "不停地跳舞", ...) -> 0 triggers, 0 stops!
            for text in B03_ANTI_STOP_EXCLUSIONS:
                await app.on_user_utterance(text)
            assert len(arm.triggers) == 0
            assert len(arm.stops) == 0

            # B05: EVERY ambiguous utterance -> 0 triggers, 0 stops, speaks clarification!
            for text in B05_AMBIGUOUS_MULTI_ACTION:
                app.slv.spoken.clear()
                await app.on_user_utterance(text)
                assert app.slv.spoken == [app.showroom_config.replies.ambiguous]
            assert len(arm.triggers) == 0
            assert len(arm.stops) == 0

            # B03: EVERY review stop phrase (12 + negation+action + extra) -> 0 triggers, exact 1 stop each!
            for idx, text in enumerate(B03_ALL_STOP_UTTERANCES, start=1):
                await app.on_user_utterance(text)
                assert len(arm.triggers) == 0, f"stop utterance {text!r} triggered arm!"
                assert len(arm.stops) == idx, f"stop utterance {text!r} did NOT send POST /api/actions/stop"

            stops_before_dispatch = len(arm.stops)

            # B03 dual stop paths via BaseApp._dispatch_one:
            # Path A: "停下" matches BaseApp._is_stop_intent -> on_user_stop_intent -> ShowroomStopBridgePlugin
            app._state = ConvState.IDLE
            app._eos_sent_this_turn = True
            await app._dispatch_one(ASRFinal(text="停下"))
            assert len(arm.stops) == stops_before_dispatch + 1

            # Path B: "小智停下" misses BaseApp._is_stop_intent -> ShowroomMode -> ShowroomService.stop
            app._state = ConvState.IDLE
            app._eos_sent_this_turn = True
            await app._dispatch_one(ASRFinal(text="小智停下"))
            if app._llm_turn_task is not None:
                await app._llm_turn_task
            assert len(arm.stops) == stops_before_dispatch + 2

            # Path B2: "停止跳舞" -> ShowroomMode -> ShowroomService.stop (0 triggers!)
            app._state = ConvState.IDLE
            app._eos_sent_this_turn = True
            await app._dispatch_one(ASRFinal(text="停止跳舞"))
            if app._llm_turn_task is not None:
                await app._llm_turn_task
            assert len(arm.stops) == stops_before_dispatch + 3
            assert len(arm.triggers) == 0
        finally:
            await app.showroom_service.close()


@pytest.mark.asyncio
async def test_B13_v15_all_stop_phrases_reach_arm_within_500ms_when_slv_abort_hangs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B13 (v1.5 §8 / Batch 3): 走真实 BaseApp._dispatch_one 终稿路径，slv.abort 永久挂起时，
    「停」「停下」「小智停下」「停止跳舞」均在 0.5 s 内让机械臂桩收到停止；ASR 分段加终稿 trigger 为 0。"""
    import time

    async with FakeArmServer() as arm:
        stop_received = asyncio.Event()

        async def _on_stop(req: web.Request) -> web.Response:
            stop_received.set()
            return web.json_response({"ok": True}, status=200)

        arm.stop_handler = _on_stop

        monkeypatch.setenv("REBOT_TRIGGER_TOKEN", TEST_TOKEN)
        monkeypatch.setenv("OVS_AGENT_SERVER_LOOP", "0")
        monkeypatch.delenv("OVS_DEBUG_DASHBOARD_BIND", raising=False)

        # 1) All 4 required stop utterances with permanently hung slv.abort()
        for stop_utterance in ("停", "停下", "小智停下", "停止跳舞"):
            stop_received.clear()
            stops_before = len(arm.stops)
            abort_hang = asyncio.Event()  # Never set during the 0.5 s SLA assertion!

            async def _hung_abort(ev: asyncio.Event = abort_hang) -> None:
                await ev.wait()

            app = ShowroomDirectorApp(_make_app_config(arm.base_url))
            app.slv = FakeSLV(abort_hook=_hung_abort)
            app.audio = FakeAudio()
            await app.modes.start("showroom")

            dispatch_task: asyncio.Task[Any] | None = None
            try:
                app._state = ConvState.SPEAKING
                app._eos_sent_this_turn = True
                t0 = time.monotonic()
                dispatch_task = asyncio.create_task(
                    app._dispatch_one(ASRFinal(text=stop_utterance))
                )
                await asyncio.wait_for(stop_received.wait(), timeout=0.5)
                elapsed = time.monotonic() - t0
                assert elapsed < 0.5, f"{stop_utterance!r} took {elapsed:.3f}s (>0.5s)"
                assert len(arm.stops) == stops_before + 1
                assert len(arm.triggers) == 0
            finally:
                abort_hang.set()
                if dispatch_task is not None:
                    await asyncio.wait_for(dispatch_task, timeout=1.0)
                if app._llm_turn_task is not None:
                    await asyncio.wait_for(app._llm_turn_task, timeout=1.0)
                await app.showroom_service.close()

        # 2) ASR mid-utterance segments + final: 0 triggers (even when a segment looks like an action)
        #    and same-utterance stop broadcasts are deduplicated to 1 stop!
        app2 = ShowroomDirectorApp(_make_app_config(arm.base_url))
        app2.slv = FakeSLV()
        app2.audio = FakeAudio()
        await app2.modes.start("showroom")
        try:
            # 2a) Mid-utterance "跳个舞" + "很难吗？" -> final "跳个舞很难吗？" -> 0 triggers!
            app2._state = ConvState.LISTENING
            app2._eos_sent_this_turn = False
            await app2._dispatch_one(ASRFinal(text="跳个舞"))
            await app2._dispatch_one(ASRFinal(text="很难吗？"))
            app2._eos_sent_this_turn = True
            await app2._dispatch_one(ASRFinal(text=""))
            if app2._llm_turn_task is not None:
                await app2._llm_turn_task
            assert len(arm.triggers) == 0

            # 2b) Mid-utterance "停下" + final "" -> at least 1 stop, 0 triggers!
            stops_before = len(arm.stops)
            app2._state = ConvState.LISTENING
            app2._eos_sent_this_turn = False
            await app2._dispatch_one(ASRFinal(text="停下"))
            app2._eos_sent_this_turn = True
            await app2._dispatch_one(ASRFinal(text=""))
            assert len(arm.stops) >= stops_before + 1
            assert len(arm.triggers) == 0

            # 2c) Mid-utterance "停止" + "跳舞" -> final "停止跳舞" -> at least 1 stop, 0 triggers!
            stops_before = len(arm.stops)
            app2._state = ConvState.LISTENING
            app2._eos_sent_this_turn = False
            await app2._dispatch_one(ASRFinal(text="停止"))
            await app2._dispatch_one(ASRFinal(text="跳舞"))
            app2._eos_sent_this_turn = True
            await app2._dispatch_one(ASRFinal(text=""))
            if app2._llm_turn_task is not None:
                await app2._llm_turn_task
            assert len(arm.stops) >= stops_before + 1
            assert len(arm.triggers) == 0
        finally:
            await app2.showroom_service.close()


@pytest.mark.asyncio
async def test_B13_v15_repeated_stops_in_same_utterance_speak_stop_failed_at_most_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B13 (v1.5 / Batch 3 要求 1): 机械臂停止失败时，同一句话的多次广播/兜底最多播报一次「没能停下来」。"""
    async with FakeArmServer() as arm:
        async def _fail_stop(req: web.Request) -> web.Response:
            return web.json_response({"code": "ARM_FAULT", "message": "stop failed"}, status=500)

        arm.stop_handler = _fail_stop

        monkeypatch.setenv("REBOT_TRIGGER_TOKEN", TEST_TOKEN)
        monkeypatch.setenv("OVS_AGENT_SERVER_LOOP", "0")
        monkeypatch.delenv("OVS_DEBUG_DASHBOARD_BIND", raising=False)

        app = ShowroomDirectorApp(_make_app_config(arm.base_url))
        app.slv = FakeSLV()
        app.audio = FakeAudio()
        await app.modes.start("showroom")
        try:
            stop_failed_text = app.showroom_config.replies.stop_failed

            # 1) Native stop word ("停下"): mid-utterance segment + final + on_user_stop_intent
            app.slv.spoken.clear()
            app._state = ConvState.LISTENING
            app._eos_sent_this_turn = False
            await app._dispatch_one(ASRFinal(text="停下"))
            app._eos_sent_this_turn = True
            await app._dispatch_one(ASRFinal(text=""))
            assert app.slv.spoken.count(stop_failed_text) == 1

            # 2) Mode stop phrase ("小智停下"): mid-utterance segment + final + ShowroomMode
            app.slv.spoken.clear()
            app._state = ConvState.LISTENING
            app._eos_sent_this_turn = False
            await app._dispatch_one(ASRFinal(text="小智停下"))
            app._eos_sent_this_turn = True
            await app._dispatch_one(ASRFinal(text=""))
            if app._llm_turn_task is not None:
                await app._llm_turn_task
            assert app.slv.spoken.count(stop_failed_text) == 1
        finally:
            await app.showroom_service.close()


@pytest.mark.asyncio
async def test_B13_v15_stop_bridge_plugin_tracks_tasks_and_cleans_up_on_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B13 (v1.5 / Batch 3 要求 2): ShowroomStopBridgePlugin 持有后台停止任务引用，并在 stop() 关闭时回收。"""
    from ovs_agent.apps.showroom_director.app import ShowroomStopBridgePlugin

    async with FakeArmServer() as arm:
        stop_entered = asyncio.Event()
        release_stop = asyncio.Event()

        async def _slow_stop(req: web.Request) -> web.Response:
            stop_entered.set()
            await release_stop.wait()
            return web.json_response({"ok": True}, status=200)

        arm.stop_handler = _slow_stop

        monkeypatch.setenv("REBOT_TRIGGER_TOKEN", TEST_TOKEN)
        monkeypatch.setenv("OVS_AGENT_SERVER_LOOP", "0")
        monkeypatch.delenv("OVS_DEBUG_DASHBOARD_BIND", raising=False)

        app = ShowroomDirectorApp(_make_app_config(arm.base_url))
        app.slv = FakeSLV()
        app.audio = FakeAudio()
        await app.modes.start("showroom")

        bridge = next(p for p in app.plugins if isinstance(p, ShowroomStopBridgePlugin))
        dispatch_task: asyncio.Task[Any] | None = None
        try:
            app._state = ConvState.IDLE
            app._eos_sent_this_turn = True
            dispatch_task = asyncio.create_task(app._dispatch_one(ASRFinal(text="停下")))
            await asyncio.wait_for(stop_entered.wait(), timeout=1.0)

            # Plugin holds live reference to the in-flight background stop task!
            assert len(bridge._tasks) == 1
            tracked = next(iter(bridge._tasks))
            assert not tracked.done()

            # Closing plugin cancels and reclaims all tracked tasks!
            await bridge.stop()
            assert len(bridge._tasks) == 0
            assert tracked.cancelled() or tracked.done()
        finally:
            release_stop.set()
            if dispatch_task is not None:
                await asyncio.wait_for(dispatch_task, timeout=1.0)
            await app.showroom_service.close()


@pytest.mark.asyncio
async def test_B13_v15_stop_followed_by_new_dance_not_misstopped_by_old_utterance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B13 (v1.5 / Batch 3 要求 3): 先说停紧接着新句/按钮触发跳舞，旧句的重复/延迟停止绝不误停新动作。"""
    async with FakeArmServer() as arm:
        stop_received = asyncio.Event()

        async def _on_stop(req: web.Request) -> web.Response:
            stop_received.set()
            return web.json_response({"ok": True}, status=200)

        arm.stop_handler = _on_stop

        monkeypatch.setenv("REBOT_TRIGGER_TOKEN", TEST_TOKEN)
        monkeypatch.setenv("OVS_AGENT_SERVER_LOOP", "0")
        monkeypatch.delenv("OVS_DEBUG_DASHBOARD_BIND", raising=False)

        # Case A: Voice "停下" with delayed slv.abort() -> button trigger("dance") ->
        #         delayed on_user_stop_intent("停下") MUST NOT stop the new dance!
        abort_entered = asyncio.Event()
        abort_release = asyncio.Event()

        async def _delayed_abort() -> None:
            abort_entered.set()
            await abort_release.wait()

        app = ShowroomDirectorApp(_make_app_config(arm.base_url))
        app.slv = FakeSLV(abort_hook=_delayed_abort)
        app.audio = FakeAudio()
        await app.modes.start("showroom")

        try:
            app._state = ConvState.SPEAKING
            app._eos_sent_this_turn = True
            dispatch_task = asyncio.create_task(app._dispatch_one(ASRFinal(text="停下")))
            await asyncio.wait_for(abort_entered.wait(), timeout=0.5)
            await asyncio.wait_for(stop_received.wait(), timeout=0.5)
            assert len(arm.stops) == 1

            # New trigger starts while old slv.abort() is still pending.
            trig = await app.showroom_service.trigger("dance", source="button", speak=False)
            assert trig.started is True
            assert len(arm.triggers) == 1

            # Old slv.abort() unblocks -> BaseApp broadcasts stale on_user_stop_intent("停下").
            abort_release.set()
            await asyncio.wait_for(dispatch_task, timeout=1.0)
            assert len(arm.stops) == 1  # Stale echo did NOT mis-stop dance!

            # Case B: Real voice "停下" (segment + final) immediately followed by voice "跳个舞"!
            app.slv = FakeSLV()
            app._state = ConvState.LISTENING
            app._eos_sent_this_turn = False
            await app._dispatch_one(ASRFinal(text="停下"))
            app._eos_sent_this_turn = True
            await app._dispatch_one(ASRFinal(text=""))
            stops_after_voice_stop = len(arm.stops)
            assert stops_after_voice_stop >= 2

            app._state = ConvState.IDLE
            app._eos_sent_this_turn = True
            await app._dispatch_one(ASRFinal(text="跳个舞"))
            if app._llm_turn_task is not None:
                await app._llm_turn_task
            assert len(arm.triggers) == 2
            assert arm.triggers[-1]["action"] == "dance"
            assert app.slv.spoken[-1] == "好，看我跳。"
            assert len(arm.stops) == stops_after_voice_stop  # No stray stop after new dance!

            # A genuinely NEW voice "停下" after the new dance MUST still stop!
            app._state = ConvState.IDLE
            app._eos_sent_this_turn = True
            await app._dispatch_one(ASRFinal(text="停下"))
            assert len(arm.stops) == stops_after_voice_stop + 1
        finally:
            abort_release.set()
            await app.showroom_service.close()


@pytest.mark.asyncio
async def test_B13_v18_early_stop_never_swallowed_after_failure_or_unconsumed_success() -> None:
    """B13 (v1-8 一 + M2 #5): 早停任务已完成时（无论失败还是成功未 consume），再次喊停绝不被吞，必须重新下发。"""
    async with FakeArmServer() as arm:
        call_n = 0

        async def _fail_first_two_then_ok(req: web.Request) -> web.Response:
            nonlocal call_n
            call_n += 1
            if call_n <= 2:
                return web.json_response({"code": "ARM_FAULT"}, status=500)
            return web.json_response({"ok": True}, status=200)

        arm.stop_handler = _fail_first_two_then_ok
        cfg = _make_showroom_config(arm.base_url)
        service = ShowroomService(cfg, ArmClient(cfg.arm))
        try:
            # 1) Stop #1 fails both initial + M2 #5 auto-retry -> subsequent stops MUST NOT be swallowed!
            r1 = await service.dispatch_early_stop("停")
            assert r1.ok is False
            assert len(arm.stops) == 2

            r2 = await service.dispatch_early_stop("停")
            assert r2.ok is True
            assert len(arm.stops) == 3

            r3 = await service.dispatch_early_stop("快停下")
            assert r3.ok is True
            assert len(arm.stops) == 4

            # 2) Stop succeeded and downstream NEVER consumed (e.g. external web UI started arm) ->
            #    new stop utterances MUST still dispatch!
            r4 = await service.dispatch_early_stop("停")
            assert r4.ok is True
            assert len(arm.stops) == 5

            r5 = await service.dispatch_early_stop("快停下")
            assert r5.ok is True
            assert len(arm.stops) == 6
        finally:
            await service.close()


@pytest.mark.asyncio
async def test_B13_v18_inflight_coalesced_stop_failure_retries_and_downstream_retries_failed_early_stop() -> None:
    """B13 (v1-8 一 + M2 #5): 在途合并的那次停止最终失败时必须补发；早停失败时下游 finalize_utterance_stop 须重发且不重复播报。"""
    async with FakeArmServer() as arm:
        stop1_entered = asyncio.Event()
        release_stop1 = asyncio.Event()
        stop_calls = 0
        fail_until = 1

        async def _stop_handler(req: web.Request) -> web.Response:
            nonlocal stop_calls
            stop_calls += 1
            if stop_calls == 1:
                stop1_entered.set()
                await release_stop1.wait()
                return web.json_response({"code": "ARM_FAULT"}, status=500)
            if stop_calls <= fail_until:
                return web.json_response({"code": "ARM_FAULT"}, status=500)
            return web.json_response({"ok": True}, status=200)

        arm.stop_handler = _stop_handler
        cfg = _make_showroom_config(arm.base_url)

        class _FakeApp:
            def __init__(self) -> None:
                self.slv = FakeSLV()
                self.audio = FakeAudio()

        fake_app = _FakeApp()
        service = ShowroomService(cfg, ArmClient(cfg.arm), app=fake_app)
        try:
            # Case 1: Stop #1 in flight -> Stop #2 coalesces -> Stop #1 fails -> automatic follow-up Stop #2!
            t1 = service.dispatch_early_stop("停")
            await asyncio.wait_for(stop1_entered.wait(), timeout=1.0)
            t2 = service.dispatch_early_stop("快停下")
            assert t2 is t1  # Coalesced while in flight

            release_stop1.set()
            res = await asyncio.wait_for(t1, timeout=1.0)
            assert res.ok is True
            assert len(arm.stops) == 2  # Initial failed stop + automatic follow-up!
            assert fake_app.slv.spoken == []  # Follow-up succeeded -> no false stop_failed alarm

            # Case 2: Early stop fails (both initial + M2 #5 auto-retry), then downstream finalize_utterance_stop retries & succeeds!
            stop_calls = 0
            fail_until = 2
            stop1_entered.clear()
            release_stop1.set()  # Fail #1 & #2, succeed #3
            stops_before_c2 = len(arm.stops)
            t_fail = service.dispatch_early_stop("停下")
            r_fail = await asyncio.wait_for(t_fail, timeout=1.0)
            assert r_fail.ok is False
            assert len(arm.stops) == stops_before_c2 + 2

            r_down = await service.finalize_utterance_stop("停下", source="base_stop_intent")
            assert r_down is not None and r_down.ok is True
            assert len(arm.stops) == stops_before_c2 + 3  # Downstream retried because early stop failed!

            # Case 3: Both early stop (initial + M2 #5 auto-retry) AND downstream retry fail ->
            #         downstream still retries HTTP, and stop_failed is spoken AT MOST ONCE for this utterance!
            async def _always_500(req: web.Request) -> web.Response:
                return web.json_response({"code": "ARM_FAULT"}, status=500)

            arm.stop_handler = _always_500
            fake_app.slv.spoken.clear()
            stops_before = len(arm.stops)
            t_fail2 = service.dispatch_early_stop("停下")
            r_fail2 = await asyncio.wait_for(t_fail2, timeout=1.0)
            assert r_fail2.ok is False
            r_down2 = await service.finalize_utterance_stop("停下", source="base_stop_intent")
            assert r_down2 is not None and r_down2.ok is False
            assert len(arm.stops) == stops_before + 3
            assert fake_app.slv.spoken.count(cfg.replies.stop_failed) == 1
        finally:
            release_stop1.set()
            await service.close()


@pytest.mark.asyncio
async def test_B13_v18_slv_abort_hung_double_stop_delivers_two_and_stale_echo_never_kills_new_dance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B13 (v1-8 一): slv.abort 永久挂起时连喊两次「停」，桩机械臂收到 >= 2 次；随后触发新动作后释放旧回声绝不误停。"""
    async with FakeArmServer() as arm:
        stop_events = [asyncio.Event(), asyncio.Event()]

        async def _on_stop(req: web.Request) -> web.Response:
            idx = len(arm.stops) - 1
            if 0 <= idx < len(stop_events):
                stop_events[idx].set()
            return web.json_response({"ok": True}, status=200)

        arm.stop_handler = _on_stop

        monkeypatch.setenv("REBOT_TRIGGER_TOKEN", TEST_TOKEN)
        monkeypatch.setenv("OVS_AGENT_SERVER_LOOP", "0")
        monkeypatch.delenv("OVS_DEBUG_DASHBOARD_BIND", raising=False)

        abort_hang = asyncio.Event()

        async def _hung_abort() -> None:
            await abort_hang.wait()

        app = ShowroomDirectorApp(_make_app_config(arm.base_url))
        app.slv = FakeSLV(abort_hook=_hung_abort)
        app.audio = FakeAudio()
        await app.modes.start("showroom")

        d1: asyncio.Task[Any] | None = None
        d2: asyncio.Task[Any] | None = None
        try:
            # 1st "停" while slv.abort hangs permanently -> arm gets stop #1 within 0.5 s
            app._state = ConvState.SPEAKING
            app._eos_sent_this_turn = True
            d1 = asyncio.create_task(app._dispatch_one(ASRFinal(text="停")))
            await asyncio.wait_for(stop_events[0].wait(), timeout=0.5)
            # Wait for early-stop task #1 to finish (still unconsumed because slv.abort is hung!)
            t1 = app.showroom_service._last_early_stop_task
            assert t1 is not None
            await asyncio.wait_for(t1, timeout=0.5)
            assert not d1.done()

            # 2nd "停" while slv.abort is STILL hung -> MUST NOT be swallowed -> arm gets stop #2 within 0.5 s!
            app._state = ConvState.SPEAKING
            app._eos_sent_this_turn = True
            d2 = asyncio.create_task(app._dispatch_one(ASRFinal(text="停")))
            await asyncio.wait_for(stop_events[1].wait(), timeout=0.5)
            t2 = app.showroom_service._last_early_stop_task
            assert t2 is not None
            await asyncio.wait_for(t2, timeout=0.5)
            assert len(arm.stops) >= 2

            # Now operator triggers a new dance via button, then old hung slv.abort() unblocks:
            # stale on_user_stop_intent("停") echoes MUST NOT send a late stop that kills dance!
            stops_before_dance = len(arm.stops)
            trig = await app.showroom_service.trigger("dance", source="button", speak=False)
            assert trig.started is True
            assert len(arm.triggers) == 1

            abort_hang.set()
            await asyncio.wait_for(d1, timeout=1.0)
            await asyncio.wait_for(d2, timeout=1.0)
            assert len(arm.stops) == stops_before_dance
        finally:
            abort_hang.set()
            for t in (d1, d2):
                if t is not None and not t.done():
                    await asyncio.gather(t, return_exceptions=True)
            await app.showroom_service.close()


@pytest.mark.asyncio
async def test_trigger_with_empty_start_skips_tts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When action_cfg.start is '', trigger succeeds silently without calling TTS."""
    from ovs_agent.apps.showroom_director.config import ActionConfig
    from ovs_agent.apps.showroom_director.catalog import ActionSnapshot
    from ovs_agent.apps.showroom_director.router import ShowroomRouter

    async with FakeArmServer() as arm:
        monkeypatch.setenv("REBOT_TRIGGER_TOKEN", TEST_TOKEN)
        monkeypatch.setenv("OVS_AGENT_SERVER_LOOP", "0")
        monkeypatch.delenv("OVS_DEBUG_DASHBOARD_BIND", raising=False)

        app = ShowroomDirectorApp(_make_app_config(arm.base_url))
        app.slv = FakeSLV()
        app.audio = FakeAudio()
        await app.modes.start("showroom")

        silent_action = ActionConfig(key="wave", phrases=("挥挥手",), start="", objects=())
        silent_snap = ActionSnapshot(
            source="catalog",
            revision="r-silent",
            actions={"wave": silent_action},
            router=ShowroomRouter(
                {"wave": silent_action},
                stop_phrases=app.showroom_config.stop_phrases,
            ),
            rejected=(),
            warnings=(),
        )
        try:
            res = await app.showroom_service.trigger(
                "wave",
                source="button",
                speak=True,
                snapshot=silent_snap,
            )
            assert res.ok is True
            assert res.started is True
            assert res.spoken_text == ""
            assert len(arm.triggers) == 1
            assert app.slv.spoken == []
            assert app.showroom_service.last_arm_result is not None
            assert app.showroom_service.last_arm_result["spoken_text"] == ""
        finally:
            await app.showroom_service.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("text, count", [
    ("你好，小哥！跳个舞", 1),
    ("不要说你好小哥跳个舞", 0),
    ("Don't say Hey Jarvis dance", 0),
    ("Who is it?", 0),
    ("你好小哥", 0),
])
async def test_sleeping_voice_to_showroom_route_and_spoken_reply(monkeypatch, tmp_path, text, count):
    from ovs_agent.vad import EnergyVAD
    import numpy as np

    monkeypatch.setenv("REBOT_TRIGGER_TOKEN", TEST_TOKEN)
    async with FakeArmServer() as arm:
        cfg = _make_app_config(arm.base_url)
        cfg.pipeline_mode = "wake_word"
        cfg.client_vad_backend = "energy"
        cfg.slv_config["asr_language"] = "en"
        cfg.metadata["wakeword"] = {
            "backend": "asr",
            "phrases": ["你好小哥", "Hey Jarvis"],
            "state_path": str(tmp_path / "wake.json"), "min_rms": 0.055,
        }
        app = ShowroomDirectorApp(cfg)
        src = app._asr_wake_source()
        assert src.status()["available"]
        assert app.slv.config["asr_language"] == "auto"
        assert "跳个舞" in app.slv.config["asr_context"]
        assert "你好小哥" in app.slv.config["asr_context"]
        app.slv = FakeSLV()
        app.slv.is_healthy = lambda: True
        app.slv.seconds_since_activity = lambda: 0
        app.audio = FakeAudio()
        await app.modes.start("showroom")
        try:
            app._state = ConvState.SLEEPING
            vad = EnergyVAD()
            for value, duration, expected in [(4000, 200, "start"), (0, 500, "eos")]:
                pcm = np.full(16 * duration, value, dtype=np.int16).tobytes()
                assert src.process_sleep_chunk(
                    pcm, chunk_ms=duration, is_speech=vad.is_speech(pcm), rms=value / 32768
                ) == expected
            await app._dispatch_one(ASRFinal(text=text, session_complete=False))
            if app._llm_turn_task is not None:
                await app._llm_turn_task
            assert [item["action"] for item in arm.triggers] == ["dance"] * count
            if count:
                assert app.slv.spoken == ["好，看我跳。"]
            elif text == src.phrases[0]:
                assert app._state == ConvState.IDLE
                assert arm.triggers == []
                app._state = ConvState.LISTENING
                app._eos_sent_this_turn = True
                await app._dispatch_one(ASRFinal(text="Who is it?", session_complete=False))
                if app._llm_turn_task is not None:
                    await app._llm_turn_task
                assert arm.triggers == []
                assert app.showroom_service.last_asr["text"] == "Who is it?"
                assert app.slv.spoken == ["To see a demo, try one of the phrases on the sign."]
                assert app.showroom_service.last_route["kind"] == "UNKNOWN"
            else:
                assert app._state == ConvState.SLEEPING
                assert app.slv.spoken == []
        finally:
            await app.showroom_service.close()


@pytest.mark.asyncio
async def test_execution_snapshot_unknown_and_concurrent_voice_stop(monkeypatch):
    async with FakeArmServer() as arm:
        cfg = _make_showroom_config(arm.base_url)
        client = ArmClient(cfg.arm)
        service = ShowroomService(cfg, client, active_run_unknown_failure_limit=1)
        try:
            assert (await service.trigger("dance", speak=False)).started
            # The loopback server has no run endpoint. Dashboard reads must not
            # consume the failure budget or infer idle from a failed probe.
            for _ in range(2):
                assert await service.execution_snapshot() == {"status": "unknown", "action": None}
            started = asyncio.Event()
            release = asyncio.Event()

            async def delayed_status(run_id, *, timeout_s):
                started.set()
                await release.wait()
                return {"run_id": run_id, "status": "running"}

            monkeypatch.setattr(client, "get_run", delayed_status)
            pending = asyncio.create_task(service.execution_snapshot())
            await asyncio.wait_for(started.wait(), 2)
            assert (await service.stop(source="voice")).ok
            release.set()
            assert await pending == {"status": "idle", "action": None}
            assert service.last_arm_result["started"] is True
        finally:
            await service.close()
