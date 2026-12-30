"""Regression tests ensuring assistant fixed replies never self-trigger STOP or ACTION,
while real human stops always fire (verified to fail on 6488454 before fixes).
"""
from __future__ import annotations

import asyncio
from dataclasses import fields as dataclass_fields
import time
from pathlib import Path
from typing import Any

from aiohttp import web
import pytest

from ovs_agent.apps.showroom_director.app import ShowroomDirectorApp
from ovs_agent.apps.showroom_director.config import (
    DEFAULT_REPLIES,
    RepliesConfig,
    parse_showroom_config,
)
from ovs_agent.apps.showroom_director.router import RouteKind, ShowroomRouter
from ovs_agent.config import load_config
from ovs_agent.slv_client import ASRFinal, ASRPartial
from ovs_agent.state import ConvState

from tests.test_showroom_service import (
    TEST_TOKEN,
    FakeArmServer,
    FakeAudio,
    FakeSLV,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEPLOY_DIR = REPO_ROOT / "deploy" / "showroom"
DEFAULT_APP_CONFIG = (
    REPO_ROOT / "agent" / "ovs_agent" / "apps" / "showroom_director" / "config.yaml"
)


@pytest.fixture(autouse=True)
def _default_control_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OVS_CONTROL_API_KEY", "test-echo-safety-control-key")


def _all_prefixes_and_suffixes(text: str) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    for i in range(1, len(text) + 1):
        items.append(("prefix", text[:i]))
    for i in range(1, len(text)):
        items.append(("suffix", text[i:]))
    return items


@pytest.mark.parametrize(
    "config_path",
    [
        DEFAULT_APP_CONFIG,
        DEPLOY_DIR / "mode-a.yaml",
        DEPLOY_DIR / "mode-b1.yaml",
        DEPLOY_DIR / "mode-b2.yaml",
    ],
)
def test_echo_safety_1_all_shipped_yamls_and_default_replies_prefixes_suffixes_safe(
    monkeypatch: pytest.MonkeyPatch,
    config_path: Path,
) -> None:
    """验收 1-①: 三份 mode yaml、默认配置与全部 DEFAULT_REPLIES 的任意前缀/后缀均不得判 STOP 或 ACTION。"""
    monkeypatch.setenv("REBOT_TRIGGER_TOKEN", TEST_TOKEN)
    monkeypatch.setenv("OVS_AGENT_SERVER_LOOP", "0")
    monkeypatch.setenv("OVS_DEBUG_DASHBOARD_BIND", "127.0.0.1")
    monkeypatch.setenv("WAKEWORD_BACKEND", "disabled")

    cfg = load_config(config_path)
    showroom_cfg = parse_showroom_config(cfg.metadata["showroom"])
    router = ShowroomRouter(
        showroom_cfg.actions,
        stop_phrases=showroom_cfg.stop_phrases,
        wake_phrases=list(cfg.wake_phrases or []),
    )

    spoken_items: list[tuple[str, str]] = [
        (f"actions.{k}.start", a.start) for k, a in showroom_cfg.actions.items()
    ]
    for f in dataclass_fields(RepliesConfig):
        spoken_items.append((f"replies.{f.name}", getattr(showroom_cfg.replies, f.name)))
    for k, v in DEFAULT_REPLIES.items():
        spoken_items.append((f"DEFAULT_REPLIES.{k}", v))

    violations: list[str] = []
    for field_name, text in spoken_items:
        for slice_kind, frag in _all_prefixes_and_suffixes(text):
            decision = router.route(frag)
            if decision.kind in (RouteKind.STOP, RouteKind.ACTION):
                violations.append(
                    f"{config_path.name}:{field_name} {slice_kind} {frag!r} -> "
                    f"{decision.kind.value} (matched={decision.matched_phrase!r})"
                )
    assert violations == [], "Fixed reply prefix/suffix self-triggered:\n" + "\n".join(violations[:20])


@pytest.mark.asyncio
async def test_echo_safety_2_stop_failed_echo_partial_and_final_never_loops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验收 1-②: 机械臂不可达时喊停后，把播报的 stop_failed 以 partial 和 final 两种方式喂回 6 轮，播报总数保持 1、不循环。"""
    async with FakeArmServer() as arm:
        async def _fail_stop(req: web.Request) -> web.Response:
            return web.json_response({"code": "ARM_FAULT"}, status=500)

        arm.stop_handler = _fail_stop
        monkeypatch.setenv("REBOT_TRIGGER_TOKEN", TEST_TOKEN)
        monkeypatch.setenv("REBOT_BASE_URL", arm.base_url)
        monkeypatch.setenv("OVS_AGENT_SERVER_LOOP", "0")
        monkeypatch.setenv("OVS_DEBUG_DASHBOARD_BIND", "127.0.0.1")
        monkeypatch.setenv("WAKEWORD_BACKEND", "disabled")

        cfg = load_config(DEPLOY_DIR / "mode-b2.yaml")
        cfg.metadata["showroom"]["reachy"]["enabled"] = False
        app = ShowroomDirectorApp(cfg)
        app.slv = FakeSLV()
        app.audio = FakeAudio()
        await app.modes.start("showroom")
        try:
            # 1) Real human says "停下" while arm is unreachable -> speaks stop_failed once
            app._state = ConvState.IDLE
            app._eos_sent_this_turn = True
            await app._dispatch_one(ASRFinal(text="停下"))
            assert len(app.slv.spoken) == 1
            alert_text = app.slv.spoken[0]
            stops_after_human = len(arm.stops)

            # 2) Feed the spoken alert back for 6 rounds as BOTH ASRPartial and ASRFinal!
            for _ in range(6):
                app._state = ConvState.SPEAKING
                app.audio.is_playing = True
                app._speaking_since_ts = time.monotonic() - 0.1
                for i in range(1, len(alert_text) + 1):
                    await app._dispatch_one(ASRPartial(text=alert_text[:i]))
                app._state = ConvState.IDLE
                app.audio.is_playing = False
                app._eos_sent_this_turn = True
                await app._dispatch_one(ASRFinal(text=alert_text))
                if app._llm_turn_task is not None:
                    await app._llm_turn_task
                await asyncio.sleep(0)

            assert len(app.slv.spoken) == 1, (
                f"stop_failed echo looped! spoken_count={len(app.slv.spoken)} spoken={app.slv.spoken!r}"
            )
            assert len(arm.stops) == stops_after_human, (
                f"stop_failed echo triggered extra arm stops: {len(arm.stops)} vs {stops_after_human}"
            )
        finally:
            await app.showroom_service.close()


@pytest.mark.asyncio
async def test_echo_safety_3_busy_reply_prefixes_never_stop_running_arm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验收 1-③: 动作运行中喂回忙碌提示的每一个前缀（partial & final），stop 数必须为 0。"""
    async with FakeArmServer() as arm:
        monkeypatch.setenv("REBOT_TRIGGER_TOKEN", TEST_TOKEN)
        monkeypatch.setenv("REBOT_BASE_URL", arm.base_url)
        monkeypatch.setenv("OVS_AGENT_SERVER_LOOP", "0")
        monkeypatch.setenv("OVS_DEBUG_DASHBOARD_BIND", "127.0.0.1")
        monkeypatch.setenv("WAKEWORD_BACKEND", "disabled")

        cfg = load_config(DEPLOY_DIR / "mode-b2.yaml")
        cfg.metadata["showroom"]["reachy"]["enabled"] = False
        app = ShowroomDirectorApp(cfg)
        app.slv = FakeSLV()
        app.audio = FakeAudio()
        await app.modes.start("showroom")
        try:
            # Start an action so arm is running
            res = await app.showroom_service.trigger("dance", speak=False)
            assert res.started is True
            assert len(arm.stops) == 0

            busy_text = app.showroom_config.replies.ARM_BUSY
            app.showroom_service.record_spoken_text(busy_text)

            # Feed every prefix of ARM_BUSY as ASRPartial during playback, and as ASRFinal
            app._state = ConvState.SPEAKING
            app.audio.is_playing = True
            app._speaking_since_ts = time.monotonic() - 0.1
            for i in range(1, len(busy_text) + 1):
                await app._dispatch_one(ASRPartial(text=busy_text[:i]))
            await asyncio.sleep(0.05)
            assert len(arm.stops) == 0, f"ARM_BUSY partial prefix triggered stop: {len(arm.stops)}"

            app._state = ConvState.IDLE
            app.audio.is_playing = False
            app._eos_sent_this_turn = True
            await app._dispatch_one(ASRFinal(text=busy_text))
            if app._llm_turn_task is not None:
                await app._llm_turn_task
            assert len(arm.stops) == 0, f"ARM_BUSY final triggered stop: {len(arm.stops)}"
        finally:
            await app.showroom_service.close()


@pytest.mark.asyncio
async def test_echo_safety_4_human_stops_still_trigger_every_time_including_playback_partial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验收 1-④: 紧接着播报之后，真人说「停」「停下」「结束」「取消」（含播报期间 partial 与 final）每句均触发 stop。"""
    async with FakeArmServer() as arm:
        monkeypatch.setenv("REBOT_TRIGGER_TOKEN", TEST_TOKEN)
        monkeypatch.setenv("REBOT_BASE_URL", arm.base_url)
        monkeypatch.setenv("OVS_AGENT_SERVER_LOOP", "0")
        monkeypatch.setenv("OVS_DEBUG_DASHBOARD_BIND", "127.0.0.1")
        monkeypatch.setenv("WAKEWORD_BACKEND", "disabled")

        cfg = load_config(DEPLOY_DIR / "mode-b2.yaml")
        cfg.metadata["showroom"]["reachy"]["enabled"] = False
        app = ShowroomDirectorApp(cfg)
        app.slv = FakeSLV()
        app.audio = FakeAudio()
        await app.modes.start("showroom")
        try:
            # Record busy & start replies as recently spoken (within echo window)
            app.showroom_service.record_spoken_text(app.showroom_config.replies.ARM_BUSY)
            app.showroom_service.record_spoken_text(app.showroom_config.actions["dance"].start)

            # 1) During playback (partial path): each human stop word fires stop!
            for word in ("停", "停下", "结束", "取消"):
                stops_before = len(arm.stops)
                app._state = ConvState.SPEAKING
                app.audio.is_playing = True
                app._speaking_since_ts = time.monotonic() - 0.1
                await app._dispatch_one(ASRPartial(text=word))
                t = app.showroom_service._last_early_stop_task
                if t is not None:
                    await asyncio.wait_for(t, timeout=1.0)
                assert len(arm.stops) >= stops_before + 1, (
                    f"human partial stop {word!r} during playback did not fire stop!"
                )

            # 2) Final path: each human stop word fires stop!
            for word in ("停", "停下", "结束", "取消"):
                stops_before = len(arm.stops)
                app._state = ConvState.IDLE
                app.audio.is_playing = False
                app._eos_sent_this_turn = True
                await app._dispatch_one(ASRFinal(text=word))
                if app._llm_turn_task is not None:
                    await app._llm_turn_task
                assert len(arm.stops) >= stops_before + 1, (
                    f"human final stop {word!r} did not fire stop!"
                )
        finally:
            await app.showroom_service.close()


def test_echo_safety_5_bad_config_with_stop_or_action_in_reply_refused_at_startup() -> None:
    """验收 2: 坏配置（固定回复含内置/自定义停止词或动作触发词，含前缀/后缀命中）启动即报错并指出字段名与命中片段。"""
    def _base() -> dict[str, Any]:
        return {
            "arm": {
                "base_url": "http://127.0.0.1:5000",
                "token_env": "REBOT_TRIGGER_TOKEN",
                "connect_timeout_s": 1.0,
                "request_timeout_s": 3.0,
                "azimuth_deg": 0,
            },
            "actions": {
                "dance": {"phrases": ["跳个舞", "跳舞"], "start": "好，看我跳。"},
                "lift": {"phrases": ["举起来", "抬起来"], "start": "好，看我的。"},
            },
            "stop_phrases": ["别跳了", "不要动了", "收工吧"],
            "replies": {
                "ARM_BUSY": "机械臂正在忙，请稍等一下。",
                "ARM_IN_TELEOP": "机械臂正在遥操作模式中，请先切回待机。",
                "ARM_OFFLINE": "机械臂目前离线，暂时无法演示。",
                "ARM_ESTOP": "机械臂已锁定，请工作人员现场确认安全后再解除。",
                "unknown": "机械臂暂时没有开始动作，请稍后再试。",
            },
            "reachy": {"enabled": False},
        }

    env = {"REBOT_TRIGGER_TOKEN": "strong-real-token"}

    # 1) Custom reply containing built-in stop word ("停止" / "结束" / "取消") -> rejected with field & fragment!
    for field_key, bad_reply in [
        ("ARM_BUSY", "机械臂正在忙，请等动作结束再试。"),
        ("ARM_ESTOP", "机械臂已停止工作，请现场检查。"),
        ("stopped", "这个动作已经被取消了。"),
        ("stop_failed", "没能停下来，请按现场急停。"),
    ]:
        raw = _base()
        raw["replies"][field_key] = bad_reply
        with pytest.raises(ValueError) as exc_info:
            parse_showroom_config(raw, env=env)
        msg = str(exc_info.value)
        assert f"replies.{field_key}" in msg, f"missing field name in error: {msg}"
        assert "STOP" in msg, f"missing STOP classification in error: {msg}"

    # 2) Custom reply containing a CUSTOM stop_phrase ("收工吧") -> rejected after custom stop_phrases take effect!
    raw_custom_stop = _base()
    raw_custom_stop["replies"]["unknown"] = "今天先收工吧，请稍后再试。"
    with pytest.raises(ValueError) as exc_custom:
        parse_showroom_config(raw_custom_stop, env=env)
    assert "replies.unknown" in str(exc_custom.value)
    assert "收工吧" in str(exc_custom.value)

    # 3) Custom reply containing an action phrase -> rejected with field name!
    raw_action = _base()
    raw_action["replies"]["action_only_hint"] = "我可以跳舞，请跟我说。"
    with pytest.raises(ValueError) as exc_act:
        parse_showroom_config(raw_action, env=env)
    assert "replies.action_only_hint" in str(exc_act.value)

    # 4) Verify old "结束再试" whitelist loophole is removed: "结束再试" now routes to STOP!
    parsed = parse_showroom_config(_base(), env=env)
    router = ShowroomRouter(parsed.actions, stop_phrases=parsed.stop_phrases)
    assert router.route("结束再试").kind == RouteKind.STOP
