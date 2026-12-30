"""Regression tests for PR #142 pre-hardware review (P0 #1–#7, P1 #8–#10, P2 #12).

Every test uses ONLY public/existing runtime entry points (no new symbols) so it
produces genuine behavioral failure evidence against baseline commit ba43721 and
passes deterministically after the fixes.
"""
from __future__ import annotations

import asyncio
import math
import time
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import web
import numpy as np
import pytest
import yaml

from ovs_agent.apps.showroom_director.app import ShowroomDirectorApp
from ovs_agent.apps.showroom_director.arm_client import ArmClient
from ovs_agent.apps.showroom_director.config import (
    ActionConfig,
    ArmConfig,
    ReachyConfig,
    RepliesConfig,
    ShowroomConfig,
    parse_showroom_config,
    validate_dashboard_bind_security,
)
from ovs_agent.apps.showroom_director.reachy_plugin import ReachyClient, ReachyPlugin
from ovs_agent.apps.showroom_director.router import RouteKind, ShowroomRouter
from ovs_agent.apps.showroom_director.service import ShowroomService
from ovs_agent.config import Config, load_config
from ovs_agent.plugins.debug_dashboard import DebugDashboardPlugin
from ovs_agent.slv_client import ASRFinal, ASRPartial
from ovs_agent.state import ConvState

from tests.test_showroom_reachy import FakeReachyServer
from tests.test_showroom_router import make_test_router
from tests.test_showroom_service import (
    TEST_TOKEN,
    FakeArmServer,
    FakeAudio,
    FakeSLV,
    _make_app_config,
    _make_showroom_config,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEPLOY_DIR = REPO_ROOT / "deploy" / "showroom"


@pytest.fixture(autouse=True)
def _default_control_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OVS_CONTROL_API_KEY", "test-pr142-control-key")


class OldServerFakeSLV(FakeSLV):
    """Simulates the old J4012 speech image that predates `keep_asr`.

    Whenever `abort(...)` is called (even with `keep_asr=True`), this stub
    wipes any in-flight ASR buffer so un-emitted user speech is lost.
    """

    def __init__(self, *, abort_hook=None, speak_hook=None) -> None:
        super().__init__(abort_hook=abort_hook, speak_hook=speak_hook)
        self.abort_calls: list[dict[str, Any]] = []
        self.asr_eos_calls: int = 0
        self.inflight_asr_text: str = ""
        self.asr_wiped_by_abort: bool = False

    async def abort(self, *, keep_asr: bool = False) -> None:
        self.abort_calls.append({"keep_asr": keep_asr})
        # Old J4012 speech server ignores keep_asr and cancels in-flight ASR!
        if self.inflight_asr_text:
            self.inflight_asr_text = ""
            self.asr_wiped_by_abort = True
        await super().abort()

    async def asr_eos(self) -> None:
        self.asr_eos_calls += 1

    async def send_asr_eos(self) -> None:
        self.asr_eos_calls += 1


class _AlwaysSpeechVAD:
    name = "fake_vad"
    threshold = 0.5

    def __init__(self) -> None:
        self.speaking = True

    def is_speech(self, pcm: bytes) -> bool:  # noqa: ARG002
        return self.speaking

    def reset(self) -> None:
        pass


# ── P0 #1: 播报期间喊停不丢失（旧服务端忽略 keep_asr；头 500ms；单字与标点变体；回声不循环）──

@pytest.mark.asyncio
async def test_PR142_P0_1_stop_during_speaking_head_500ms_and_old_server_no_keep_asr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0 #1: 播报头 500ms 及 500ms 后喊「停」「停下」「别跳了」，在旧服务端忽略 keep_asr 时仍停止机械臂。"""
    async with FakeArmServer() as arm:
        monkeypatch.setenv("REBOT_TRIGGER_TOKEN", TEST_TOKEN)
        monkeypatch.setenv("OVS_AGENT_SERVER_LOOP", "0")
        monkeypatch.delenv("OVS_DEBUG_DASHBOARD_BIND", raising=False)

        # Load real mode-b2.yaml so YAML barge_in settings are exercised end-to-end.
        monkeypatch.setenv("REBOT_BASE_URL", arm.base_url)
        monkeypatch.setenv("WAKEWORD_BACKEND", "disabled")
        cfg = load_config(DEPLOY_DIR / "mode-b2.yaml")
        cfg.metadata["showroom"]["reachy"]["enabled"] = False
        app = ShowroomDirectorApp(cfg)
        slv = OldServerFakeSLV()
        audio = FakeAudio()
        app.slv = slv
        app.audio = audio
        vad = _AlwaysSpeechVAD()
        app._client_vad = vad
        await app.modes.start("showroom")

        try:
            # 1) Inside first 500 ms of playback (100 ms elapsed):
            #    VAD speech starts during playback, then partial "停" / "停下" / "别跳了" arrives.
            for word in ("停", "停下", "别跳了"):
                stops_before = len(arm.stops)
                slv.inflight_asr_text = word
                slv.asr_wiped_by_abort = False
                app._state = ConvState.SPEAKING
                audio.is_playing = True
                app._speaking_since_ts = time.monotonic() - 0.1  # 100 ms (< 500 ms!)
                app._vad_state = "idle"
                app._vad_speech_ms = 0
                app._vad_silence_ms = 0
                app._vad_echo_segment = False
                vad.speaking = True

                # Feed 250ms speech chunk to client VAD during head 500ms of playback
                await app._update_vad(b"\x00\x01" * 1600, 250.0)
                # Old server must NOT have had its in-flight ASR wiped by premature abort!
                assert slv.asr_wiped_by_abort is False, f"{word!r}: premature abort wiped ASR"

                # Partial arrives while still inside first 500ms of playback
                await app._dispatch_one(ASRPartial(text=word))
                await asyncio.sleep(0.05)
                assert len(arm.stops) >= stops_before + 1, (
                    f"P0 #1: partial {word!r} during head 500ms of playback did NOT stop arm"
                )
                assert len(arm.triggers) == 0

            # 2) After 500 ms of playback (800 ms elapsed):
            #    VAD onset MUST NOT abort old server before "别跳了" is transcribed!
            stops_before = len(arm.stops)
            slv.inflight_asr_text = "别跳了"
            slv.asr_wiped_by_abort = False
            app._state = ConvState.SPEAKING
            audio.is_playing = True
            app._speaking_since_ts = time.monotonic() - 0.8  # 800 ms (> 500 ms!)
            app._vad_state = "idle"
            app._vad_speech_ms = 0
            app._vad_silence_ms = 0
            vad.speaking = True
            await app._update_vad(b"\x00\x01" * 1600, 250.0)
            assert slv.asr_wiped_by_abort is False, (
                "P0 #1: VAD onset aborted old server and wiped in-flight ASR '别跳了'"
            )
            # Silence must not drive another dialogue EOS during playback.
            # A server endpoint final must still reach STOP without an abort.
            vad.speaking = False
            await app._update_vad(b"\x00\x00" * 1600, 700.0)
            assert slv.asr_eos_calls == 0
            assert app._state == ConvState.SPEAKING
            if slv.inflight_asr_text:
                await app._dispatch_one(ASRFinal(text=slv.inflight_asr_text))
                if app._llm_turn_task is not None:
                    await app._llm_turn_task
            assert len(arm.stops) >= stops_before + 1
            assert len(arm.triggers) == 0

            # 3) Punctuated single-char stop finals ("停…", "停、", "停~") MUST NOT be dropped
            #    by BaseApp's low-signal filter!
            for raw_stop in ("停…", "停、", "停~"):
                stops_before = len(arm.stops)
                app._state = ConvState.IDLE
                app._eos_sent_this_turn = True
                await app._dispatch_one(ASRFinal(text=raw_stop))
                if app._llm_turn_task is not None:
                    await app._llm_turn_task
                assert len(arm.stops) >= stops_before + 1, (
                    f"P0 #1: punctuated stop final {raw_stop!r} was dropped before stopping arm"
                )
        finally:
            await app.showroom_service.close()


@pytest.mark.asyncio
async def test_PR142_P0_1_own_tts_echo_never_triggers_action_or_self_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0 #1: 自己的播报回声不得触发动作，也不得触发提示语/对话自问自答循环。"""
    async with FakeArmServer() as arm:
        monkeypatch.setenv("REBOT_TRIGGER_TOKEN", TEST_TOKEN)
        monkeypatch.setenv("OVS_AGENT_SERVER_LOOP", "0")
        monkeypatch.delenv("OVS_DEBUG_DASHBOARD_BIND", raising=False)

        app = ShowroomDirectorApp(_make_app_config(arm.base_url, dialogue_enabled=False))
        app.slv = FakeSLV()
        app.audio = FakeAudio()
        await app.modes.start("showroom")
        try:
            await app.broadcast("on_wake", {"source": "test"})
            # Trigger dance -> speaks "好，看我跳。"
            await app.on_user_utterance("跳个舞")
            assert len(arm.triggers) == 1
            assert app.slv.spoken == ["好，看我跳。"]

            # Mic picks up assistant's own TTS echo "好，看我跳。" -> must stay SILENT
            # (must NOT speak action_only_hint and must NOT trigger arm again!)
            app.slv.spoken.clear()
            await app.on_user_utterance("好，看我跳。")
            assert len(arm.triggers) == 1
            assert app.slv.spoken == [], (
                f"P0 #1: own TTS echo triggered reply/loop: {app.slv.spoken!r}"
            )
        finally:
            await app.showroom_service.close()


# ── P0 #2: exit_words 不休眠；结束/退出/终止/中止停臂；运行中不休眠（有上限）──

@pytest.mark.asyncio
async def test_PR142_P0_2_exit_words_never_sleep_and_stop_words_stop_arm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0 #2: 结束/退出/终止/中止按停止处理且不休眠；再见/拜拜/退下不得导致休眠。"""
    async with FakeArmServer() as arm:
        monkeypatch.setenv("REBOT_TRIGGER_TOKEN", TEST_TOKEN)
        monkeypatch.setenv("OVS_AGENT_SERVER_LOOP", "0")
        monkeypatch.delenv("OVS_DEBUG_DASHBOARD_BIND", raising=False)

        app = ShowroomDirectorApp(_make_app_config(arm.base_url))
        app.slv = FakeSLV()
        app.audio = FakeAudio()
        app.config.pipeline_mode = "wake_word"
        await app.modes.start("showroom")
        try:
            # 1) "结束", "退出", "终止", "中止" -> STOP arm AND stay awake (NOT SLEEPING)!
            for word in ("结束", "退出", "终止", "中止"):
                stops_before = len(arm.stops)
                app._state = ConvState.IDLE
                app._eos_sent_this_turn = True
                await app._dispatch_one(ASRFinal(text=word))
                if app._llm_turn_task is not None:
                    await app._llm_turn_task
                assert app._state != ConvState.SLEEPING, f"P0 #2: {word!r} put showroom app to SLEEP"
                assert len(arm.stops) >= stops_before + 1, f"P0 #2: {word!r} did not stop arm"

            # 2) "再见", "拜拜", "退下" -> MUST NOT put assistant to sleep (subsequent stop works!)
            for word in ("再见", "拜拜", "退下"):
                app._state = ConvState.IDLE
                app._eos_sent_this_turn = True
                await app._dispatch_one(ASRFinal(text=word))
                if app._llm_turn_task is not None:
                    await app._llm_turn_task
                assert app._state != ConvState.SLEEPING, f"P0 #2: {word!r} caused SLEEPING!"

            # Subsequent "停下" still works because assistant did not sleep
            stops_before = len(arm.stops)
            app._eos_sent_this_turn = True
            await app._dispatch_one(ASRFinal(text="停下"))
            assert len(arm.stops) >= stops_before + 1
        finally:
            await app.showroom_service.close()


@pytest.mark.asyncio
async def test_PR142_P0_2_auto_sleep_deferred_while_arm_running_and_capped_when_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0 #2: 机械臂 run 未结束时不得休眠；终态后正常休眠；run 查不到时有上限不会永远不睡。"""
    run_state: dict[str, Any] = {"status": "running", "phase": "playing"}
    run_status_code = 200
    run_queries = 0

    async def _trigger(request: web.Request) -> web.Response:
        return web.json_response(
            {"run_id": "run-sleep-1", "status": "running", "expected_duration_s": 10.0, "deduplicated": False},
            status=202,
        )

    async def _get_run(request: web.Request) -> web.Response:
        nonlocal run_queries
        run_queries += 1
        if run_status_code != 200:
            return web.json_response({"code": "ARM_FAULT"}, status=run_status_code)
        return web.json_response(
            {"run_id": request.match_info["run_id"], **run_state},
            status=200,
        )

    arm_web = web.Application()
    arm_web.router.add_post("/api/trigger", _trigger)
    arm_web.router.add_get("/api/runs/{run_id}", _get_run)
    arm_runner = web.AppRunner(arm_web)
    await arm_runner.setup()
    arm_site = web.TCPSite(arm_runner, "127.0.0.1", 0)
    await arm_site.start()
    arm_port = arm_site._server.sockets[0].getsockname()[1]

    try:
        monkeypatch.setenv("REBOT_TRIGGER_TOKEN", TEST_TOKEN)
        monkeypatch.setenv("OVS_AGENT_SERVER_LOOP", "0")
        monkeypatch.delenv("OVS_DEBUG_DASHBOARD_BIND", raising=False)

        cfg = _make_app_config(f"http://127.0.0.1:{arm_port}")
        cfg.pipeline_mode = "wake_word"
        cfg.sleep_timeout_s = 0.03
        app = ShowroomDirectorApp(cfg)
        app.slv = FakeSLV()
        app.audio = FakeAudio()
        await app.modes.start("showroom")

        slept = asyncio.Event()

        async def _spy_sleep(*args: Any, **kwargs: Any) -> None:
            app._state = ConvState.SLEEPING
            slept.set()

        app.sleep = _spy_sleep
        try:
            # Start an arm run -> active run is "running"
            app._state = ConvState.IDLE
            res = await app.showroom_service.trigger("dance", speak=False)
            assert res.started is True

            # Trigger _sleep_after while run is still running -> MUST NOT sleep!
            await app._sleep_after(0.01)
            assert not slept.is_set(), "P0 #2: auto-sleep slept while arm run was still running!"
            assert app._state == ConvState.IDLE
            assert run_queries >= 1
            if app._sleep_task is not None:
                app._sleep_task.cancel()

            # Mark run completed -> next _sleep_after MUST sleep!
            run_state = {"status": "completed", "phase": None}
            await app._sleep_after(0.01)
            assert slept.is_set(), "P0 #2: auto-sleep did not sleep after run completed"

            # Unreachable /api/runs/{id} -> bounded cap so it eventually sleeps!
            slept.clear()
            app._state = ConvState.IDLE
            res2 = await app.showroom_service.trigger("dance", speak=False)
            assert res2.started is True
            run_status_code = 500
            for _ in range(10):
                if slept.is_set():
                    break
                if app._sleep_task is not None:
                    app._sleep_task.cancel()
                await app._sleep_after(0.005)
            assert slept.is_set(), "P0 #2: unreachable run status kept assistant awake forever!"
        finally:
            if app._sleep_task is not None and not app._sleep_task.done():
                app._sleep_task.cancel()
            await app.showroom_service.close()
    finally:
        await arm_runner.cleanup()


# ── P0 #3: 停止失败告警不被自己的 slv.abort/stop_playback 掐断，且挂起时仍有兜底 ──

@pytest.mark.asyncio
async def test_PR142_P0_3_stop_failed_alert_spoken_after_abort_and_audio_rearmed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0 #3: 停止失败告警必须在 slv.abort/stop_playback 之后、重新使能音频后播报，绝不被自己静音。"""
    async with FakeArmServer() as arm:
        async def _fail_stop(req: web.Request) -> web.Response:
            return web.json_response({"code": "ARM_FAULT"}, status=500)

        arm.stop_handler = _fail_stop
        monkeypatch.setenv("REBOT_TRIGGER_TOKEN", TEST_TOKEN)
        monkeypatch.setenv("OVS_AGENT_SERVER_LOOP", "0")
        monkeypatch.delenv("OVS_DEBUG_DASHBOARD_BIND", raising=False)

        events: list[str] = []

        class _OrderSLV(FakeSLV):
            async def abort(self, *, keep_asr: bool = False) -> None:  # noqa: ARG002
                # Yield briefly like real WS abort so early-stop task completes while abort is in flight.
                await asyncio.sleep(0.03)
                events.append("slv.abort")
                await super().abort()

            async def speak(self, text: str, conversation: str = "none") -> None:
                events.append(f"slv.speak:{text}")
                await super().speak(text, conversation=conversation)

        class _OrderAudio(FakeAudio):
            async def stop_playback(self) -> None:
                events.append("audio.stop_playback")
                await super().stop_playback()

            def arm_for_next_turn(self) -> None:
                events.append("audio.arm_for_next_turn")
                super().arm_for_next_turn()

        app = ShowroomDirectorApp(_make_app_config(arm.base_url))
        app.slv = _OrderSLV()
        app.audio = _OrderAudio()
        await app.modes.start("showroom")
        try:
            stop_failed = app.showroom_config.replies.stop_failed
            app._state = ConvState.SPEAKING
            app._eos_sent_this_turn = True
            await app._dispatch_one(ASRFinal(text="停下"))

            speak_indices = [i for i, e in enumerate(events) if e == f"slv.speak:{stop_failed}"]
            abort_indices = [i for i, e in enumerate(events) if e == "slv.abort"]
            stop_pb_indices = [i for i, e in enumerate(events) if e == "audio.stop_playback"]
            arm_indices = [i for i, e in enumerate(events) if e == "audio.arm_for_next_turn"]

            assert len(speak_indices) == 1, f"expected 1 stop_failed speak, events={events}"
            assert abort_indices and stop_pb_indices
            # Speak MUST happen AFTER abort and stop_playback (NOT muted by them!)
            assert speak_indices[0] > max(abort_indices), f"speak happened before abort: {events}"
            assert speak_indices[0] > max(stop_pb_indices), f"speak happened before stop_playback: {events}"
            assert any(stop_pb_indices[-1] < a < speak_indices[0] for a in arm_indices), (
                f"audio not re-armed between stop_playback and alert speak: {events}"
            )
        finally:
            await app.showroom_service.close()


@pytest.mark.asyncio
async def test_PR142_P0_3_stop_failed_fallback_alert_when_slv_abort_hangs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0 #3: slv.abort 永久挂起导致下游不消费时，停止失败仍能通过兜底在有限时间内播报一次。"""
    async with FakeArmServer() as arm:
        async def _fail_stop(req: web.Request) -> web.Response:
            return web.json_response({"code": "ARM_FAULT"}, status=500)

        arm.stop_handler = _fail_stop
        monkeypatch.setenv("REBOT_TRIGGER_TOKEN", TEST_TOKEN)
        monkeypatch.setenv("OVS_AGENT_SERVER_LOOP", "0")
        monkeypatch.delenv("OVS_DEBUG_DASHBOARD_BIND", raising=False)

        abort_hang = asyncio.Event()
        alert_spoken = asyncio.Event()

        async def _hung_abort() -> None:
            await abort_hang.wait()

        async def _on_speak(text: str) -> None:
            if "红色紧急按钮" in text:
                alert_spoken.set()

        app = ShowroomDirectorApp(_make_app_config(arm.base_url))
        app.slv = FakeSLV(abort_hook=_hung_abort, speak_hook=_on_speak)
        app.audio = FakeAudio()
        await app.modes.start("showroom")
        dispatch_task: asyncio.Task[Any] | None = None
        try:
            app._state = ConvState.SPEAKING
            app._eos_sent_this_turn = True
            dispatch_task = asyncio.create_task(app._dispatch_one(ASRFinal(text="停下")))
            await asyncio.wait_for(alert_spoken.wait(), timeout=2.0)
            assert not dispatch_task.done()  # slv.abort() is genuinely still hung!
            assert app.slv.spoken.count(app.showroom_config.replies.stop_failed) == 1
        finally:
            abort_hang.set()
            if dispatch_task is not None:
                await asyncio.wait_for(dispatch_task, timeout=1.0)
            await app.showroom_service.close()


# ── P0 #4: Router 漏停与误触发（全部 30+ 句实测问题）──────────────────────────

P0_4_MISSED_STOPS_FROM_CHAT = [
    "怎么还不停",
    "怎么不停啊",
    "它不停",
    "怎么停不下来",
    "机械臂停不下来了",
    "取消",
    "取消动作",
    "结束",
    "终止",
    "中止",
    "打住",
    "别做了",
    "不要做了",
    "算了",
    "够了",
]

P0_4_MISSED_STOPS_FROM_BLOCKED = [
    "不要表演跳舞",
    "别一直跳舞",
    "不要一直举起来",
    "别给我把盒子举起来",
]

P0_4_FALSE_ACTIONS_NO_PUNCT = [
    "机械臂跳舞呢",
    "你跳舞呢",
    "现在跳舞呢",
    "那跳舞呢",
    "小智跳舞呢",
    "你跳舞嘛",
    "机械臂开始跳舞啦",
    "好，机械臂跳舞啦",
    "好跳舞",
    "把机械臂抬起来可以吗",
    "把手臂抬起来可以吗",
]

P0_4_FALSE_ACTIONS_WITH_PUNCT = [
    "机械臂跳舞呢！",
    "你跳舞呢？",
    "现在跳舞呢。",
    "那跳舞呢！",
    "小智跳舞呢。",
    "你跳舞嘛？",
    "机械臂开始跳舞啦！",
    "好，机械臂跳舞啦！",
    "好跳舞。",
    "把机械臂抬起来可以吗？",
    "把手臂抬起来可以吗？",
]

P0_4_MUST_KEEP_ACTIONS = [
    ("跳个舞", "dance"),
    ("跳个舞吧", "dance"),
    ("跳个舞可以吗", "dance"),
    ("开始跳舞", "dance"),
    ("把机械臂抬起来", "lift"),
    ("把盒子举起来", "lift"),
]


@pytest.mark.parametrize("text", P0_4_MISSED_STOPS_FROM_CHAT + P0_4_MISSED_STOPS_FROM_BLOCKED)
def test_PR142_P0_4_missed_stops_must_route_to_stop(text: str) -> None:
    """P0 #4: 全部 19 句实测漏停句必须判 STOP。"""
    router = make_test_router()
    decision = router.route(text)
    assert decision.kind == RouteKind.STOP, f"P0 #4: {text!r} -> {decision}"


@pytest.mark.parametrize("text", P0_4_FALSE_ACTIONS_NO_PUNCT + P0_4_FALSE_ACTIONS_WITH_PUNCT)
def test_PR142_P0_4_false_positive_actions_must_not_trigger(text: str) -> None:
    """P0 #4: 全部 11 句实测误触发句（有无标点共 22 句）均不得判 ACTION。"""
    router = make_test_router()
    decision = router.route(text)
    assert decision.kind != RouteKind.ACTION, f"P0 #4: {text!r} unexpectedly triggered {decision}"


@pytest.mark.parametrize("text,expected_action", P0_4_MUST_KEEP_ACTIONS)
def test_PR142_P0_4_must_keep_actions(text: str, expected_action: str) -> None:
    """P0 #4: 必须保持触发的正例全部命中 ACTION。"""
    router = make_test_router()
    decision = router.route(text)
    assert decision.kind == RouteKind.ACTION, f"P0 #4: {text!r} -> {decision}"
    assert decision.action_key == expected_action


# ── P0 #5: Reachy 世界系朝向、任意态停止回中、失败恢复补做、超时不截断 ────────

@pytest.mark.asyncio
@pytest.mark.parametrize("deg", [0.0, 30.0, -30.0, 90.0, -90.0, 135.0, -135.0, 180.0, -180.0])
async def test_PR142_P0_5_reachy_world_frame_yaw_and_ik_limit(deg: float) -> None:
    """P0 #5: head_pose.yaw 须为世界系目标且 |head_yaw - body_yaw| <= 0.8 rad (< 65° IK 上限)。"""
    async with FakeReachyServer() as reachy_srv:
        cfg = ReachyConfig(enabled=True, base_url=reachy_srv.base_url, transport="wired")
        plugin = ReachyPlugin(app=None, config=cfg, arm_azimuth_deg=deg)
        try:
            turned = await plugin.on_arm_started(expected_duration_s=10.0)
            assert turned is True
            gotos = [b for _, p, b in reachy_srv.calls if p == "/api/move/goto"]
            assert len(gotos) == 1
            head_yaw = float(gotos[0]["head_pose"]["yaw"])
            body_yaw = float(gotos[0]["body_yaw"])
            target_rad = math.radians(deg)
            # World-frame head_yaw must reach target (within body_max + 0.8), NOT stop at 0.8 rad!
            assert head_yaw == pytest.approx(target_rad, abs=1e-3), (
                f"deg={deg}: head_yaw={head_yaw:.4f} rad != world target {target_rad:.4f} rad"
            )
            assert abs(head_yaw - body_yaw) <= 0.8 + 1e-6, (
                f"deg={deg}: |head_yaw - body_yaw|={abs(head_yaw - body_yaw):.4f} > 0.8 rad"
            )
        finally:
            await plugin.stop()


@pytest.mark.asyncio
async def test_PR142_P0_5_stop_motion_always_neutralizes_and_recovers_after_failure() -> None:
    """P0 #5: 无论是否处于看臂态，stop_motion 都关追踪并回中；失败时记脏标记，恢复连接后补回中且不重启 daemon。"""
    async with FakeReachyServer() as reachy_srv:
        cfg = ReachyConfig(
            enabled=True,
            base_url=reachy_srv.base_url,
            transport="wired",
            allow_daemon_restart=True,
        )
        plugin = ReachyPlugin(
            app=None,
            config=cfg,
            failure_limit=1,
            base_backoff_s=0.0,
            restart_cooldown_s=0.0,
        )
        try:
            # 1) NOT in arm_watching mode (e.g. thinking pose) -> stop_motion MUST still neutralize!
            await plugin.handle_phase("thinking")
            calls_before = len(reachy_srv.calls)
            await plugin.stop_motion()
            new_calls = reachy_srv.calls[calls_before:]
            assert any(p == "/api/media/tracking/disable" for _, p, _ in new_calls)
            gotos = [b for _, p, b in new_calls if p == "/api/move/goto"]
            assert gotos, "P0 #5: stop_motion did NOT send neutral goto when not arm-watching"
            assert gotos[-1]["head_pose"]["yaw"] == pytest.approx(0.0)
            assert gotos[-1]["body_yaw"] == pytest.approx(0.0)

            # 2) stop_motion fails while Reachy is down -> must NOT restart daemon; once Reachy recovers,
            #    next phase/idle tick MUST complete pending neutral recovery!
            reachy_srv.fail_all_status = 503
            await plugin.stop_motion()
            assert reachy_srv.daemon_restarts == 0, "P0 #5: stop_motion failure must not restart daemon"

            # Reachy comes back online -> next tick must send neutral goto!
            reachy_srv.fail_all_status = None
            plugin._backoff_until = 0.0
            calls_before = len(reachy_srv.calls)
            await plugin.idle_tick(now=time.monotonic() + 100.0)
            rec_gotos = [b for _, p, b in reachy_srv.calls[calls_before:] if p == "/api/move/goto"]
            assert rec_gotos and rec_gotos[-1]["head_pose"]["yaw"] == pytest.approx(0.0) and rec_gotos[-1]["body_yaw"] == pytest.approx(0.0), (
                f"P0 #5: failed stop_motion neutral was not retried after recovery: {rec_gotos}"
            )
        finally:
            await plugin.stop()


@pytest.mark.asyncio
async def test_PR142_P0_5_reachy_stop_motion_not_killed_at_500ms_and_never_slows_arm() -> None:
    """P0 #5: reachy.stop_motion() 耗时 0.7s 时不被 0.5s 提前取消且不拖慢机械臂停止。"""
    async with FakeArmServer() as arm:
        async with FakeReachyServer() as reachy_srv:
            neutral_sent = asyncio.Event()
            stop_entered = asyncio.Event()
            allow_stop_finish = asyncio.Event()

            async def _slow_reachy(request: web.Request, _body: Any) -> None:
                if request.path == "/api/media/tracking/disable":
                    stop_entered.set()
                    await allow_stop_finish.wait()
                if request.path == "/api/move/goto":
                    neutral_sent.set()

            reachy_srv.interceptor = _slow_reachy
            r_cfg = ReachyConfig(enabled=True, base_url=reachy_srv.base_url, transport="wired")
            plugin = ReachyPlugin(app=None, config=r_cfg, arm_azimuth_deg=30.0)
            s_cfg = _make_showroom_config(arm.base_url)
            service = ShowroomService(s_cfg, ArmClient(s_cfg.arm), reachy=plugin)
            try:
                t0 = time.monotonic()
                res = await service.stop(source="voice", cancel_dialogue=False)
                arm_elapsed = time.monotonic() - t0
                assert res.ok is True
                assert arm_elapsed < 0.3, f"Reachy slowed arm stop: {arm_elapsed:.3f}s"

                await asyncio.wait_for(stop_entered.wait(), timeout=1.0)
                # Wait past the old 0.5s timeout -> stop_motion MUST STILL BE ALIVE!
                await asyncio.sleep(0.6)
                allow_stop_finish.set()
                await asyncio.wait_for(neutral_sent.wait(), timeout=1.5)
            finally:
                allow_stop_finish.set()
                await service.close()
                await plugin.stop()


# ── P0 #7: J4012 speech start_period == 900s ───────────────────────────────

def test_PR142_P0_7_j4012_speech_start_period_is_900s() -> None:
    """P0 #7: J4012 compose speech healthcheck start_period 须为 900s。"""
    raw = yaml.safe_load((DEPLOY_DIR / "docker-compose.j4012.yml").read_text(encoding="utf-8"))
    assert raw["services"]["speech"]["healthcheck"]["start_period"] == "900s"


# ── P1 #8: :18000 鉴权（逗号空密钥、多密钥占位符、回环占位符、全路由默认鉴权）──

@pytest.mark.asyncio
async def test_PR142_P1_8_control_auth_comma_placeholder_and_all_routes_protected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1 #8 (aligned with passwordless default + optional OVS_CONTROL_API_KEY):
    1-3) 逗号空密钥/多密钥混入占位符/回环占位符在启动校验阶段仍拒绝；
    4) 显式配置 OVS_CONTROL_API_KEY 时 /api/showroom/* 与 /api/control/* 须鉴权（401/200），/health 免密 200；
       未配置时默认免密 200，且跨站 Origin 写请求必返 403。
    """
    # 1) Comma-only OVS_CONTROL_API_KEY refused at startup
    with pytest.raises(ValueError):
        validate_dashboard_bind_security(
            env={"OVS_DEBUG_DASHBOARD_BIND": "0.0.0.0", "OVS_CONTROL_API_KEY": ","}
        )
    with pytest.raises(ValueError):
        validate_dashboard_bind_security(
            env={"OVS_DEBUG_DASHBOARD_BIND": "127.0.0.1", "OVS_CONTROL_API_KEY": " , , "}
        )

    # 2) Multi-key containing a replace-with-* placeholder refused (loopback & non-loopback)
    with pytest.raises(ValueError) as exc1:
        validate_dashboard_bind_security(
            env={
                "OVS_DEBUG_DASHBOARD_BIND": "0.0.0.0",
                "OVS_CONTROL_API_KEY": "real-key-1, replace-with-leaked-placeholder",
            }
        )
    assert "replace-with-leaked-placeholder" not in str(exc1.value)

    # 3) Loopback bind ALSO rejects placeholder key!
    with pytest.raises(ValueError) as exc2:
        validate_dashboard_bind_security(
            env={
                "OVS_DEBUG_DASHBOARD_BIND": "127.0.0.1",
                "OVS_CONTROL_API_KEY": "replace-with-director-control-api-key",
            }
        )
    assert "replace-with-director-control-api-key" not in str(exc2.value)

    # 4) Live dashboard: optional OVS_CONTROL_API_KEY protects /api/showroom/* & /api/control/*,
    #    passwordless default when unset, and cross-origin write requests always return 403.
    async with FakeArmServer() as arm:
        monkeypatch.setenv("REBOT_TRIGGER_TOKEN", TEST_TOKEN)
        monkeypatch.setenv("OVS_AGENT_SERVER_LOOP", "0")
        monkeypatch.setenv("OVS_DEBUG_DASHBOARD_BIND", "127.0.0.1")
        monkeypatch.setenv("OVS_CONTROL_API_KEY", "strong-showroom-key")

        app = ShowroomDirectorApp(_make_app_config(arm.base_url, dashboard_port=0))
        app.slv = FakeSLV()
        app.audio = FakeAudio()
        dashboard = DebugDashboardPlugin(app)
        dashboard.setup()
        await dashboard.start()
        port = dashboard._site._server.sockets[0].getsockname()[1]
        base = f"http://127.0.0.1:{port}"
        try:
            async with aiohttp.ClientSession() as http:
                # Configured OVS_CONTROL_API_KEY protects /api/showroom/* & /api/control/*
                async with http.post(f"{base}/api/showroom/stop") as r:
                    assert r.status == 401, f"/api/showroom/stop unauthenticated status={r.status}"
                async with http.post(f"{base}/api/control/abort") as r:
                    assert r.status == 401, f"/api/control/abort unauthenticated status={r.status}"

                auth_headers = {"Authorization": "Bearer strong-showroom-key"}
                async with http.post(f"{base}/api/showroom/stop", headers=auth_headers) as r:
                    assert r.status == 200, f"/api/showroom/stop authenticated status={r.status}"
                async with http.post(f"{base}/api/control/abort", headers=auth_headers) as r:
                    assert r.status == 200, f"/api/control/abort authenticated status={r.status}"

                # Health check remains accessible without auth (200)
                async with http.get(f"{base}/health") as r:
                    assert r.status == 200

                # Without OVS_CONTROL_API_KEY: passwordless default (200), cross-origin write blocked (403)
                monkeypatch.delenv("OVS_CONTROL_API_KEY", raising=False)
                dashboard._control_api_keys = []
                async with http.get(f"{base}/api/showroom/status") as r:
                    assert r.status == 200, f"/api/showroom/status passwordless status={r.status}"
                async with http.get(f"{base}/api/agent/settings") as r:
                    assert r.status == 200, f"/api/agent/settings passwordless status={r.status}"
                async with http.post(
                    f"{base}/api/agent/settings",
                    headers={"Origin": "http://evil.example"},
                    json={"sleep_timeout_s": 60},
                ) as r:
                    assert r.status == 403, f"cross-origin write status={r.status}"
                async with http.post(
                    f"{base}/api/showroom/stop",
                    headers={"Origin": "http://evil.example"},
                ) as r:
                    assert r.status == 403, f"cross-origin showroom stop status={r.status}"
        finally:
            await dashboard.stop()
            await app.showroom_service.close()


# ── P1 #9: 停止请求不可被外层取消打断，同时不吞外层 CancelledError ────────────

@pytest.mark.asyncio
async def test_PR142_P1_9_stop_shielded_from_outer_cancellation_without_swallowing() -> None:
    """P1 #9: 外层调用 stop() / finalize_utterance_stop 被取消时，底层停止任务不被取消且继续发完，外层取消不被吞。"""
    async with FakeArmServer() as arm:
        stop_entered = asyncio.Event()
        release_stop = asyncio.Event()
        client_finished = asyncio.Event()
        client_cancelled = False

        async def _slow_stop(req: web.Request) -> web.Response:
            stop_entered.set()
            await release_stop.wait()
            return web.json_response({"ok": True}, status=200)

        arm.stop_handler = _slow_stop
        cfg = _make_showroom_config(arm.base_url)
        client = ArmClient(cfg.arm)
        orig_stop = client.stop

        async def _wrapped_stop(*args: Any, **kwargs: Any):
            nonlocal client_cancelled
            try:
                res = await orig_stop(*args, **kwargs)
                client_finished.set()
                return res
            except asyncio.CancelledError:
                client_cancelled = True
                raise

        client.stop = _wrapped_stop  # type: ignore[method-assign]
        service = ShowroomService(cfg, client)
        try:
            outer = asyncio.create_task(service.stop(source="voice", cancel_dialogue=False))
            await asyncio.wait_for(stop_entered.wait(), timeout=1.0)

            # Cancel outer caller while arm HTTP stop is in flight
            outer.cancel()
            with pytest.raises(asyncio.CancelledError):
                await outer

            # Release server -> shielded arm_stop_task MUST finish cleanly without CancelledError!
            release_stop.set()
            await asyncio.wait_for(client_finished.wait(), timeout=1.0)
            assert client_cancelled is False, "P1 #9: cancelling outer stop() cancelled arm_client.stop()!"
            assert len(arm.stops) == 1
        finally:
            release_stop.set()
            await service.close()

    # Subcase 2: finalize_utterance_stop shields early-stop task from outer cancellation,
    # while retrying when the early-stop task ITSELF is cancelled.
    async with FakeArmServer() as arm:
        stop_entered = asyncio.Event()
        release_stop = asyncio.Event()
        calls = 0

        async def _slow_then_fast(req: web.Request) -> web.Response:
            nonlocal calls
            calls += 1
            if calls == 1:
                stop_entered.set()
                await release_stop.wait()
            return web.json_response({"ok": True}, status=200)

        arm.stop_handler = _slow_then_fast
        cfg = _make_showroom_config(arm.base_url)
        service = ShowroomService(cfg, ArmClient(cfg.arm))
        try:
            early = service.dispatch_early_stop("停下")
            await asyncio.wait_for(stop_entered.wait(), timeout=1.0)

            outer_fin = asyncio.create_task(
                service.finalize_utterance_stop("停下", source="base_stop_intent")
            )
            await asyncio.sleep(0)
            outer_fin.cancel()
            with pytest.raises(asyncio.CancelledError):
                await outer_fin
            # Underlying early stop MUST NOT be cancelled!
            assert not early.cancelled()
            release_stop.set()
            early_res = await asyncio.wait_for(early, timeout=1.0)
            assert early_res.ok is True
            assert len(arm.stops) == 1

            # Contrast: if early-stop task ITSELF is cancelled, finalize_utterance_stop retries!
            stop_entered.clear()
            release_stop.clear()
            calls = 0
            early2 = service.dispatch_early_stop("停下")
            await asyncio.wait_for(stop_entered.wait(), timeout=1.0)
            early2.cancel()
            await asyncio.gather(early2, return_exceptions=True)
            release_stop.set()
            retry_res = await service.finalize_utterance_stop("停下", source="base_stop_intent")
            assert retry_res is not None and retry_res.ok is True
            assert len(arm.stops) >= 2
        finally:
            release_stop.set()
            await service.close()


@pytest.mark.asyncio
async def test_PR142_P2_12_pending_early_stop_echoes_bounded() -> None:
    """P2 #12: _pending_early_stop_echoes 有上界并清理旧代残留。"""
    async with FakeArmServer() as arm:
        cfg = _make_showroom_config(arm.base_url)
        service = ShowroomService(cfg, ArmClient(cfg.arm))
        try:
            for i in range(200):
                t = service.dispatch_early_stop(f"停下{i}")
                await t
            assert len(service._pending_early_stop_echoes) <= 64, (
                f"P2 #12: unbounded _pending_early_stop_echoes len={len(service._pending_early_stop_echoes)}"
            )
        finally:
            await service.close()


# ── P1 #10: 触发不确定、get_state 探测期间来了 stop -> 必须补发一次停止 ───────

@pytest.mark.asyncio
async def test_PR142_P1_10_stop_during_get_state_probe_issues_single_compensating_stop() -> None:
    """P1 #10: 触发两次超时进入 get_state 探测期间发生 stop，必须补发恰好一次停止。"""
    async with FakeArmServer() as arm:
        state_entered = asyncio.Event()
        release_state = asyncio.Event()

        async def _timeout_trigger(req: web.Request, body: dict[str, Any]) -> web.Response:
            await asyncio.sleep(5.0)
            return web.json_response({"ok": True}, status=200)

        async def _blocking_state(req: web.Request) -> web.Response:
            state_entered.set()
            await release_state.wait()
            return web.json_response({"state": "standby"}, status=200)

        arm.trigger_handler = _timeout_trigger
        arm.state_handler = _blocking_state

        cfg = _make_showroom_config(arm.base_url, request_timeout_s=0.05, connect_timeout_s=0.5)
        service = ShowroomService(cfg, ArmClient(cfg.arm))
        try:
            trig_task = asyncio.create_task(service.trigger("dance", speak=False))
            # Wait deterministically until both trigger timeouts finished and get_state() is in flight!
            await asyncio.wait_for(state_entered.wait(), timeout=2.0)

            # Stop arrives during get_state() probe -> arm receives stop #1
            stop_res = await service.stop(source="voice", cancel_dialogue=False)
            assert stop_res.ok is True
            assert len(arm.stops) == 1

            # Release get_state() -> trigger MUST issue compensating stop #2 (and NOT #3)!
            release_state.set()
            trig_res = await asyncio.wait_for(trig_task, timeout=2.0)
            assert trig_res.started is False
            assert trig_res.cancelled_by_stop is True
            assert trig_res.compensated_stop is True, (
                "P1 #10: stop during get_state() probe failed to issue compensating stop!"
            )
            assert len(arm.stops) == 2
        finally:
            release_state.set()
            await service.close()

    # Subcase 2: Boundary where stop() arrives right AFTER _execute_trigger_http returned
    # 202 running (compensated_stop=False) before trigger() resumes -> compensates ONCE (not twice!).
    async with FakeArmServer() as arm:
        cfg = _make_showroom_config(arm.base_url)
        service = ShowroomService(cfg, ArmClient(cfg.arm))
        orig_exec = service._execute_trigger_http

        async def _exec_then_stop_at_boundary(action_key: str, request_id: str, stop_gen_at_start: int):
            result = await orig_exec(action_key, request_id, stop_gen_at_start)
            # Simulate stop() landing right after http_task completed before trigger() checks stop_gen!
            await service.stop(source="boundary_stop", cancel_dialogue=False)
            return result

        service._execute_trigger_http = _exec_then_stop_at_boundary  # type: ignore[method-assign]
        try:
            trig_res = await service.trigger("dance", speak=False)
            assert trig_res.started is False
            assert trig_res.cancelled_by_stop is True
            assert trig_res.compensated_stop is True
            # 1 explicit boundary stop + exactly 1 compensating stop = 2 total (never duplicated!)
            assert len(arm.stops) == 2
        finally:
            await service.close()
