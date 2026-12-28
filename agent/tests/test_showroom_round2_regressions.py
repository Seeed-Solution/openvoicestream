"""Regression tests for Round 2 review findings (M1 #1–#3, M2 #4–#6, M3 #7–#9, L1–L3).

Uses ONLY public/existing runtime entry points (no new symbols) so every test
demonstrates genuine behavioral failure against baseline commit 2a14897 and
passes deterministically after fixes.
"""
from __future__ import annotations

import asyncio
import itertools
import time
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import web
import pytest

from ovs_agent.apps.showroom_director.app import ShowroomDirectorApp
from ovs_agent.apps.showroom_director.config import (
    ReachyConfig,
    validate_dashboard_bind_security,
)
from ovs_agent.apps.showroom_director.reachy_plugin import ReachyClient, ReachyPlugin
from ovs_agent.apps.showroom_director.router import RouteKind
from ovs_agent.config import load_config
from ovs_agent.plugins.debug_dashboard import DebugDashboardPlugin
from ovs_agent.slv_client import ASRFinal, ASRPartial
from ovs_agent.state import ConvState

from tests.test_showroom_pr142_regressions import OldServerFakeSLV, _AlwaysSpeechVAD
from tests.test_showroom_reachy import FakeReachyServer
from tests.test_showroom_router import make_test_router
from tests.test_showroom_service import (
    TEST_TOKEN,
    FakeArmServer,
    FakeAudio,
    FakeSLV,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEPLOY_DIR = REPO_ROOT / "deploy" / "showroom"
TEST_CONTROL_KEY = "round2-valid-control-key"


def _make_mode_b2_app(
    monkeypatch: pytest.MonkeyPatch,
    arm_base_url: str,
    *,
    reachy_enabled: bool = False,
    reachy_base_url: str = "http://127.0.0.1:8000",
) -> ShowroomDirectorApp:
    monkeypatch.setenv("REBOT_TRIGGER_TOKEN", TEST_TOKEN)
    monkeypatch.setenv("REBOT_BASE_URL", arm_base_url)
    monkeypatch.setenv("OVS_AGENT_SERVER_LOOP", "0")
    monkeypatch.setenv("OVS_DEBUG_DASHBOARD_BIND", "127.0.0.1")
    monkeypatch.setenv("OVS_CONTROL_API_KEY", TEST_CONTROL_KEY)
    monkeypatch.setenv("WAKEWORD_BACKEND", "disabled")
    cfg = load_config(DEPLOY_DIR / "mode-b2.yaml")
    cfg.metadata["showroom"]["reachy"]["enabled"] = reachy_enabled
    cfg.metadata["showroom"]["reachy"]["base_url"] = reachy_base_url
    return ShowroomDirectorApp(cfg)


# ── M1 #1: 删掉「停不下来」「停不下」的停止豁免 ────────────────────────────────


@pytest.mark.parametrize(
    "utterance",
    [
        "停不下来",
        "停不下",
        "根本停不下来",
        "完全停不下来了",
        "停不下来了",
        "笑得停不下来",
        "快停不下来了",
        "停不下来！",
    ],
)
@pytest.mark.asyncio
async def test_M1_1_ting_bu_xia_lai_always_stops(
    monkeypatch: pytest.MonkeyPatch,
    utterance: str,
) -> None:
    """M1 #1: 含「停不下来」「停不下」一律判 STOP，0 次触发、≥1 次停止。"""
    router = make_test_router()
    decision = router.route(utterance)
    assert decision.kind == RouteKind.STOP, (
        f"M1 #1 failed: {utterance!r} routed to {decision.kind.value} (reason={decision.reason})"
    )

    async with FakeArmServer() as arm:
        app = _make_mode_b2_app(monkeypatch, arm.base_url)
        app.slv = FakeSLV()
        app.audio = FakeAudio()
        await app.modes.start("showroom")
        try:
            app._state = ConvState.IDLE
            app._eos_sent_this_turn = True
            await app._dispatch_one(ASRFinal(text=utterance))
            if app._llm_turn_task is not None:
                await app._llm_turn_task
            assert len(arm.triggers) == 0
            assert len(arm.stops) >= 1, f"{utterance!r} did not issue POST /api/actions/stop"
        finally:
            await app.showroom_service.close()


# ── M1 #2: 裸「机械臂/机器人」叙述/感叹禁触发 + 组合扫描 ───────────────────────


@pytest.mark.parametrize(
    "utterance",
    [
        "诶，机械臂跳舞啊",
        "哎，机械臂跳舞啊",
        "机械臂开始跳舞啊",
        "机械臂开始跳舞",
        "机器人跳舞呀",
        "现在机械臂跳舞",
        "现在机械臂开始跳舞",
        "那机械臂跳舞",
        "那机械臂开始跳舞",
        "嗯，机械臂跳舞哦",
        "机器人开始跳舞哈",
        "机械臂跳舞呀",
        "诶，机器人举起来啊",
        "哎，机械臂举起来呀",
    ],
)
@pytest.mark.asyncio
async def test_M1_2_bare_robot_narration_never_triggers(
    monkeypatch: pytest.MonkeyPatch,
    utterance: str,
) -> None:
    """M1 #2: 裸「机械臂/机器人」与感叹/叙述开头、「开始」、句尾「啊/呀/哦/哈」组合 0 触发。"""
    router = make_test_router()
    decision = router.route(utterance)
    assert decision.kind != RouteKind.ACTION, (
        f"M1 #2 false ACTION on narration/exclamation: {utterance!r}"
    )

    async with FakeArmServer() as arm:
        app = _make_mode_b2_app(monkeypatch, arm.base_url)
        app.slv = FakeSLV()
        app.audio = FakeAudio()
        await app.modes.start("showroom")
        try:
            app._state = ConvState.IDLE
            app._eos_sent_this_turn = True
            await app._dispatch_one(ASRFinal(text=utterance))
            if app._llm_turn_task is not None:
                await app._llm_turn_task
            assert len(arm.triggers) == 0, f"{utterance!r} triggered arm!"
        finally:
            await app.showroom_service.close()


@pytest.mark.parametrize(
    "utterance,expected_action",
    [
        ("机械臂，跳个舞", "dance"),
        ("机械臂跳个舞", "dance"),
        ("让机械臂跳舞", "dance"),
        ("叫机械臂跳舞", "dance"),
        ("跳个舞吧", "dance"),
        ("请跳舞", "dance"),
        ("开始跳舞", "dance"),
        ("请开始跳舞", "dance"),
        ("让机器人跳个舞", "dance"),
        ("把机械臂抬起来", "lift"),
        ("把盒子举起来", "lift"),
    ],
)
def test_M1_2_valid_commands_still_trigger(utterance: str, expected_action: str) -> None:
    """M1 #2: 合法命令句必须保持触发。"""
    router = make_test_router()
    decision = router.route(utterance)
    assert decision.kind == RouteKind.ACTION, (
        f"M1 #2 valid command rejected: {utterance!r} -> {decision.kind.value} ({decision.reason})"
    )
    assert decision.action_key == expected_action


def test_M1_2_combinatorial_scan_openers_addresses_verbs_suffixes() -> None:
    """验收 2: 开头 × 称呼 × 动词 × 动作短语 × 句尾 全组合扫描。"""
    router = make_test_router()

    narration_openers = ("诶", "哎", "嗯", "那", "现在")
    command_openers = ("", "请", "麻烦", "快")
    negation_openers = ("不要", "别", "不许", "千万别")

    bare_addresses = ("机械臂", "机器人")
    imperative_addresses = ("", "让机械臂", "叫机械臂", "让机器人", "帮我")

    verbs = ("", "开始", "表演")
    phrases = ("跳舞", "跳个舞", "举起来", "抬起来")
    excl_suffixes = ("啊", "呀", "哦", "哈")
    cmd_suffixes = ("", "吧", "一下")

    # 1) ANY combination with negation MUST NEVER be ACTION (0 triggers)
    neg_failures: list[str] = []
    for op, addr, verb, phrase, suf in itertools.product(
        negation_openers,
        (*bare_addresses, *imperative_addresses),
        verbs,
        phrases,
        (*excl_suffixes, *cmd_suffixes),
    ):
        sent = f"{op}{addr}{verb}{phrase}{suf}"
        dec = router.route(sent)
        if dec.kind == RouteKind.ACTION:
            neg_failures.append(sent)
    assert neg_failures == [], f"Negation combos falsely routed to ACTION: {neg_failures[:20]}"

    # 2) Bare robot address + (narration opener OR verb '开始' OR exclamation suffix) -> 0 ACTION
    narration_failures: list[str] = []
    for op, addr, verb, phrase, suf in itertools.product(
        (*narration_openers, *command_openers),
        bare_addresses,
        verbs,
        phrases,
        (*excl_suffixes, *cmd_suffixes),
    ):
        has_forbidden_narration_cue = (
            (op in narration_openers) or (verb == "开始") or (suf in excl_suffixes)
        )
        if not has_forbidden_narration_cue:
            continue
        sent = f"{op}{addr}{verb}{phrase}{suf}"
        dec = router.route(sent)
        if dec.kind == RouteKind.ACTION:
            narration_failures.append(sent)
    assert narration_failures == [], (
        f"Bare robot narration/exclamation combos falsely routed to ACTION: {narration_failures[:20]}"
    )

    # 3) Clean imperative commands MUST trigger ACTION
    cmd_failures: list[str] = []
    for op, addr, verb, phrase, suf in itertools.product(
        command_openers,
        imperative_addresses,
        verbs,
        phrases,
        cmd_suffixes,
    ):
        # Skip nonsensical Chinese "表演举起来"/"表演抬起来" only? Wait: grammar allows them,
        # so verify every valid grammar command routes to ACTION!
        sent = f"{op}{addr}{verb}{phrase}{suf}"
        dec = router.route(sent)
        if dec.kind != RouteKind.ACTION:
            cmd_failures.append(f"{sent}->{dec.kind.value}({dec.reason})")
    # Also bare "机械臂" without narration opener, without "开始", without exclamation suffix:
    for addr, phrase, suf in itertools.product(bare_addresses, phrases, cmd_suffixes):
        sent = f"{addr}{phrase}{suf}"
        dec = router.route(sent)
        if dec.kind != RouteKind.ACTION:
            cmd_failures.append(f"{sent}->{dec.kind.value}({dec.reason})")
    assert cmd_failures == [], f"Valid command combos rejected: {cmd_failures[:20]}"


# ── M1 #3: 播报期间分段 final 累积、停词即时下发、异常路径清空 ─────────────────


@pytest.mark.asyncio
async def test_M1_3_speaking_segmented_negation_accumulated_and_never_triggers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M1 #3: SPEAKING + _vad_state='speech' 未发 eos 时，依次收到「你不要」「跳舞」→ 累积后整句判 STOP、0 次触发。"""
    async with FakeArmServer() as arm:
        app = _make_mode_b2_app(monkeypatch, arm.base_url)
        slv = OldServerFakeSLV()
        audio = FakeAudio()
        vad = _AlwaysSpeechVAD()
        app.slv = slv
        app.audio = audio
        app._client_vad = vad
        await app.modes.start("showroom")
        try:
            # Assistant is SPEAKING past head-500ms echo window; user speaks continuously.
            app._state = ConvState.SPEAKING
            audio.is_playing = True
            app._speaking_since_ts = time.monotonic() - 1.0
            app._vad_state = "speech"
            app._vad_echo_segment = False
            app._eos_sent_this_turn = False
            vad.speaking = True

            # Segment 1: "你不要" (mid-utterance server endpoint while user hasn't finished)
            await app._dispatch_one(ASRFinal(text="你不要"))
            if app._llm_turn_task is not None:
                await app._llm_turn_task
            assert len(arm.triggers) == 0

            # Segment 2: "跳舞" (still speaking before client VAD 600ms silence EOS!)
            await app._dispatch_one(ASRFinal(text="跳舞"))
            if app._llm_turn_task is not None:
                await app._llm_turn_task
            assert len(arm.triggers) == 0, (
                "M1 #3: split negation segment '跳舞' falsely triggered arm during SPEAKING!"
            )

            # Now simulate real 600ms client VAD silence -> sends asr_eos -> post-EOS empty final
            vad.speaking = False
            for _ in range(3):
                await app._update_vad(b"\x00\x00" * 1600, 200)
            assert slv.asr_eos_calls == 1
            assert app._eos_sent_this_turn is True

            await app._dispatch_one(ASRFinal(text=""))
            if app._llm_turn_task is not None:
                await app._llm_turn_task
            assert len(arm.triggers) == 0
            assert len(arm.stops) >= 1, "M1 #3: assembled '你不要跳舞' did not route to STOP"
        finally:
            await app.showroom_service.close()


@pytest.mark.asyncio
async def test_M1_3_speaking_segment_stop_immediate_and_pending_cleared_on_watchdog_and_sleep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M1 #3: 分段出现停止词立即下发；eos 无后续 final / watchdog 超时 / 休眠均清空累积内容。"""
    async with FakeArmServer() as arm:
        app = _make_mode_b2_app(monkeypatch, arm.base_url)
        slv = OldServerFakeSLV()
        audio = FakeAudio()
        app.slv = slv
        app.audio = audio
        app.config.asr_final_timeout_s = 0.05
        await app.modes.start("showroom")
        try:
            # 1) Stop word in a mid-utterance segment during SPEAKING fires stop immediately (before EOS)
            app._state = ConvState.SPEAKING
            audio.is_playing = True
            app._speaking_since_ts = time.monotonic() - 1.0
            app._vad_state = "speech"
            app._eos_sent_this_turn = False
            await app._dispatch_one(ASRFinal(text="停下"))
            t = app.showroom_service._last_early_stop_task
            if t is not None:
                await asyncio.wait_for(t, timeout=1.0)
            assert len(arm.stops) >= 1
            assert len(arm.triggers) == 0
            assert app._pending_asr_utterance_text == "停下", (
                "M1 #3: mid-utterance segment during SPEAKING was not accumulated"
            )

            # 2) EOS sent with NO post-EOS final -> _asr_final_watchdog fires and clears pending segments!
            app._clear_pending_asr_utterance()
            app._state = ConvState.SPEAKING
            app._vad_state = "speech"
            app._eos_sent_this_turn = False
            await app._dispatch_one(ASRFinal(text="你不要"))
            assert app._pending_asr_utterance_text == "你不要"

            app._eos_sent_this_turn = True
            app._state = ConvState.THINKING
            await app._asr_final_watchdog()
            assert app._pending_asr_utterance_text == "", (
                "Pending segments were not cleared when asr_final_watchdog fired!"
            )

            # 3) sleep() clears pending segments so next wake never glues old text!
            app._state = ConvState.SPEAKING
            app._vad_state = "speech"
            app._eos_sent_this_turn = False
            await app._dispatch_one(ASRFinal(text="你不要"))
            assert app._pending_asr_utterance_text == "你不要"
            await app.sleep()
            assert app._pending_asr_utterance_text == "", (
                "Pending segments were not cleared on sleep()!"
            )
        finally:
            await app.showroom_service.close()


# ── M2 #4: 机械臂停止不去重（已完成可再发），仅 Reachy 按同一句话去重 ───────────


@pytest.mark.asyncio
async def test_M2_4_arm_stop_not_deduped_and_reachy_deduped_per_utterance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M2 #4: 4 个递增 partial + 1 个 final：机械臂允许连续发停不被吞，Reachy 成功时只停 1 次、失败则允许重试。"""
    async with FakeArmServer() as arm, FakeReachyServer() as reachy_srv:
        app = _make_mode_b2_app(
            monkeypatch,
            arm.base_url,
            reachy_enabled=True,
            reachy_base_url=reachy_srv.base_url,
        )
        slv = OldServerFakeSLV()
        audio = FakeAudio()
        app.slv = slv
        app.audio = audio
        await app.modes.start("showroom")
        assert app.reachy_plugin is not None
        try:
            reachy_stop_calls = 0
            orig_stop_motion = app.reachy_plugin.stop_motion
            fail_first_reachy = False

            async def _counted_stop_motion() -> Any:
                nonlocal reachy_stop_calls
                reachy_stop_calls += 1
                if fail_first_reachy and reachy_stop_calls == 1:
                    return False
                return await orig_stop_motion()

            monkeypatch.setattr(app.reachy_plugin, "stop_motion", _counted_stop_motion)

            # Part A: 4 incremental stop partials + final -> arm stops NOT swallowed; Reachy called ONCE!
            app._state = ConvState.SPEAKING
            audio.is_playing = True
            app._speaking_since_ts = time.monotonic() - 0.8
            for partial in ("停", "停下", "停下来", "停下来吧"):
                await app._dispatch_one(ASRPartial(text=partial))
                t = app.showroom_service._last_early_stop_task
                if t is not None:
                    await asyncio.wait_for(t, timeout=1.0)

            # Completed arm stops must NOT be swallowed!
            assert len(arm.stops) >= 4, (
                f"M2 #4: completed arm stops were swallowed ({len(arm.stops)} < 4)"
            )
            # Reachy stop_motion MUST be deduplicated within the same utterance!
            assert reachy_stop_calls == 1, (
                f"M2 #4: Reachy stop_motion was called {reachy_stop_calls} times for 1 utterance (expected 1)"
            )

            # Now final arrives after 600ms silence -> still no extra Reachy stutter!
            app._eos_sent_this_turn = True
            await app._dispatch_one(ASRFinal(text="停下来吧"))
            assert reachy_stop_calls == 1, (
                f"M2 #4: Reachy stop_motion stuttered on final ({reachy_stop_calls} != 1)"
            )

            # Part B: If Reachy stop_motion failed on first stop of a new utterance, retry IS allowed!
            reachy_stop_calls = 0
            fail_first_reachy = True
            app._state = ConvState.SPEAKING
            audio.is_playing = True
            await app._dispatch_one(ASRPartial(text="停"))
            t1 = app.showroom_service._last_early_stop_task
            assert t1 is not None
            await asyncio.wait_for(t1, timeout=1.0)
            await app._dispatch_one(ASRPartial(text="停下"))
            t2 = app.showroom_service._last_early_stop_task
            assert t2 is not None
            await asyncio.wait_for(t2, timeout=1.0)
            assert reachy_stop_calls == 2, (
                f"M2 #4: Reachy stop_motion did not retry after failure (calls={reachy_stop_calls})"
            )
        finally:
            await app.showroom_service.close()
            await app.reachy_plugin.stop()


# ── M2 #5: 提前停止首次失败立即自动重试 1 次，不依赖 ASRFinal ───────────────────


@pytest.mark.asyncio
async def test_M2_5_early_stop_auto_retries_once_without_asr_final(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M2 #5: 无后续 ASRFinal 时，提前停止首次 500 立即自动重试 1 次并成功（不误播失败告警）。"""
    async with FakeArmServer() as arm:
        calls = 0

        async def _flaky_stop(req: web.Request) -> web.Response:
            nonlocal calls
            calls += 1
            if calls == 1:
                return web.json_response({"code": "ARM_FAULT"}, status=500)
            return web.json_response({"ok": True}, status=200)

        arm.stop_handler = _flaky_stop
        app = _make_mode_b2_app(monkeypatch, arm.base_url)
        slv = OldServerFakeSLV()
        audio = FakeAudio()
        app.slv = slv
        app.audio = audio
        await app.modes.start("showroom")
        try:
            app._state = ConvState.SPEAKING
            audio.is_playing = True
            app._speaking_since_ts = time.monotonic() - 0.1
            await app._dispatch_one(ASRPartial(text="停下"))

            task = app.showroom_service._last_early_stop_task
            assert task is not None
            res = await asyncio.wait_for(task, timeout=2.0)

            assert calls == 2, f"M2 #5: early stop did not auto-retry once (calls={calls})"
            assert res.ok is True
            assert slv.spoken == [], f"Unexpected stop_failed alert after retry succeeded: {slv.spoken}"
        finally:
            await app.showroom_service.close()


# ── M2 #6: 停止失败告警完整播出一遍、不被迟到 final 掐断、≤3 s 起播 ────────────


@pytest.mark.asyncio
async def test_M2_6_stop_failed_alert_single_complete_under_real_playback_timing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M2 #6 (实测大爷 M2b 时序): 播放中 partial 停失败(2ms) → 750ms 后真时序 eos+final，告警完整播 1 遍且不被掐断，起播 ≤3s。"""
    async with FakeArmServer() as arm:
        async def _always_fail(req: web.Request) -> web.Response:
            return web.json_response({"code": "ARM_FAULT"}, status=500)

        arm.stop_handler = _always_fail
        app = _make_mode_b2_app(monkeypatch, arm.base_url)

        alert_text = app.showroom_config.reply_text("stop_failed", utterance="停下")
        events: list[tuple[str, float]] = []
        alert_started_at: float | None = None
        alert_aborted_after_start = False

        async def _track_speak(text: str) -> None:
            nonlocal alert_started_at
            now = time.monotonic()
            events.append(("speak:" + text, now))
            if text == alert_text and alert_started_at is None:
                alert_started_at = now
                app._state = ConvState.SPEAKING
                audio.is_playing = True

        async def _track_abort() -> None:
            nonlocal alert_aborted_after_start
            now = time.monotonic()
            events.append(("abort", now))
            if alert_started_at is not None:
                alert_aborted_after_start = True

        slv = OldServerFakeSLV(abort_hook=_track_abort, speak_hook=_track_speak)
        audio = FakeAudio()
        orig_stop_pb = audio.stop_playback

        async def _track_stop_pb() -> None:
            nonlocal alert_aborted_after_start
            events.append(("stop_playback", time.monotonic()))
            if alert_started_at is not None:
                alert_aborted_after_start = True
            await orig_stop_pb()

        audio.stop_playback = _track_stop_pb  # type: ignore[method-assign]
        app.slv = slv
        app.audio = audio
        vad = _AlwaysSpeechVAD()
        app._client_vad = vad
        await app.modes.start("showroom")
        try:
            # Playback in progress; human shouts "停下"
            app._state = ConvState.SPEAKING
            audio.is_playing = True
            app._speaking_since_ts = time.monotonic() - 0.8
            app._vad_state = "speech"
            app._vad_echo_segment = False
            t0 = time.monotonic()

            await app._dispatch_one(ASRPartial(text="停下"))
            early_task = app.showroom_service._last_early_stop_task
            assert early_task is not None
            await asyncio.wait_for(early_task, timeout=1.0)

            # Simulate real playback timing: 600ms VAD silence + ~150ms SLV finalize = 750ms
            await asyncio.sleep(0.75)
            vad.speaking = False
            for _ in range(3):
                await app._update_vad(b"\x00\x00" * 1600, 200)
            await app._dispatch_one(ASRFinal(text="停下"))
            if app._llm_turn_task is not None:
                await app._llm_turn_task

            spoken_alerts = [s for s in slv.spoken if s == alert_text]
            assert len(spoken_alerts) == 1, (
                f"M2 #6: expected exactly 1 stop_failed alert, got {len(spoken_alerts)} (events={events})"
            )
            assert alert_aborted_after_start is False, (
                f"M2 #6: stop_failed alert was cut off by subsequent abort/stop_playback! events={events}"
            )
            assert alert_started_at is not None
            elapsed = alert_started_at - t0
            assert elapsed <= 3.0, f"M2 #6: alert took {elapsed:.2f}s (> 3.0s budget)"
        finally:
            await app.showroom_service.close()


@pytest.mark.asyncio
async def test_M2_6_stop_failed_alert_hung_abort_fallback_within_3s_and_late_final_no_cutoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M2 #6: 即使无 ASRFinal / slv.abort 挂起，兜底仍 ≤3s 完整播报 1 遍；之后再到达迟到 final 不掐断、不重播。"""
    async with FakeArmServer() as arm:
        async def _always_fail(req: web.Request) -> web.Response:
            return web.json_response({"code": "ARM_FAULT"}, status=500)

        arm.stop_handler = _always_fail
        app = _make_mode_b2_app(monkeypatch, arm.base_url)
        alert_text = app.showroom_config.reply_text("stop_failed", utterance="停下")
        alert_spoken_ev = asyncio.Event()
        alert_aborted = False

        async def _speak_hook(text: str) -> None:
            if text == alert_text:
                app._state = ConvState.SPEAKING
                audio.is_playing = True
                alert_spoken_ev.set()

        async def _abort_hook() -> None:
            nonlocal alert_aborted
            if alert_spoken_ev.is_set():
                alert_aborted = True

        slv = OldServerFakeSLV(abort_hook=_abort_hook, speak_hook=_speak_hook)
        audio = FakeAudio()
        orig_stop_pb = audio.stop_playback

        async def _stop_pb_hook() -> None:
            nonlocal alert_aborted
            if alert_spoken_ev.is_set():
                alert_aborted = True
            await orig_stop_pb()

        audio.stop_playback = _stop_pb_hook  # type: ignore[method-assign]
        app.slv = slv
        app.audio = audio
        await app.modes.start("showroom")
        try:
            app._state = ConvState.SPEAKING
            audio.is_playing = True
            app._speaking_since_ts = time.monotonic() - 0.8
            t0 = time.monotonic()

            await app._dispatch_one(ASRPartial(text="停下"))
            # Wait for fallback alert to fire WITHOUT sending ASRFinal yet
            await asyncio.wait_for(alert_spoken_ev.wait(), timeout=2.9)
            elapsed = time.monotonic() - t0
            assert elapsed <= 3.0, f"Fallback alert fired too late: {elapsed:.2f}s"

            # Now a very late ASRFinal("停下") arrives WHILE stop_failed alert is actively playing!
            app._eos_sent_this_turn = True
            await app._dispatch_one(ASRFinal(text="停下"))
            if app._llm_turn_task is not None:
                await app._llm_turn_task

            spoken_alerts = [s for s in slv.spoken if s == alert_text]
            assert len(spoken_alerts) == 1, (
                f"Late ASRFinal double-spoke stop_failed: {len(spoken_alerts)}"
            )
            assert alert_aborted is False, (
                "Late ASRFinal aborted/cut off actively playing stop_failed alert!"
            )
        finally:
            await app.showroom_service.close()


# ── M3 #7: _sleep_after await 返回后必须复核仍为 IDLE ──────────────────────────


@pytest.mark.parametrize("new_state", [ConvState.THINKING, ConvState.LISTENING])
@pytest.mark.asyncio
async def test_M3_7_sleep_after_rechecks_state_after_defer_await(
    monkeypatch: pytest.MonkeyPatch,
    new_state: ConvState,
) -> None:
    """M3 #7: _should_defer_auto_sleep() await 期间状态变为 THINKING/LISTENING，返回 False 后不得休眠。"""
    async with FakeArmServer() as arm:
        app = _make_mode_b2_app(monkeypatch, arm.base_url)
        app.slv = FakeSLV()
        app.audio = FakeAudio()
        await app.modes.start("showroom")
        try:
            entered_defer = asyncio.Event()
            release_defer = asyncio.Event()
            sleep_called = False

            async def _slow_defer() -> bool:
                entered_defer.set()
                await release_defer.wait()
                return False

            async def _spy_sleep() -> None:
                nonlocal sleep_called
                sleep_called = True

            monkeypatch.setattr(app, "_should_defer_auto_sleep", _slow_defer)
            monkeypatch.setattr(app, "sleep", _spy_sleep)

            app._state = ConvState.IDLE
            sleep_task = asyncio.create_task(app._sleep_after(0.01))
            await asyncio.wait_for(entered_defer.wait(), timeout=1.0)

            # While _should_defer_auto_sleep() is suspended, a new user turn starts!
            app._state = new_state
            release_defer.set()
            await asyncio.wait_for(sleep_task, timeout=1.0)

            assert sleep_called is False, (
                f"M3 #7: _sleep_after called sleep() even though state changed to {new_state.value}!"
            )
        finally:
            await app.showroom_service.close()


# ── M3 #8: 新有效 final 取消旧 _playback_drain_task，且普通指令不掐断停止失败告警 ──


@pytest.mark.asyncio
async def test_M3_8_new_final_cancels_stale_playback_drain_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M3 #8a: 新有效 final 开启新回合时，取消上一轮遗留的 _playback_drain_task，不让它把新回合打回 IDLE。"""
    async with FakeArmServer() as arm:
        # Hold arm trigger so the new turn stays in THINKING while old drain finishes.
        trigger_entered = asyncio.Event()
        release_trigger = asyncio.Event()

        async def _slow_trigger(req: web.Request, body: dict[str, Any]) -> web.Response:
            trigger_entered.set()
            await release_trigger.wait()
            return web.json_response(
                {"run_id": "r-m38", "status": "running", "expected_duration_s": 5.0},
                status=202,
            )

        arm.trigger_handler = _slow_trigger
        app = _make_mode_b2_app(monkeypatch, arm.base_url)
        app.slv = OldServerFakeSLV()
        app.audio = FakeAudio()
        await app.modes.start("showroom")
        try:
            old_drain_release = asyncio.Event()
            old_drain_completed_turn = False

            async def _stale_drain() -> None:
                nonlocal old_drain_completed_turn
                await old_drain_release.wait()
                old_drain_completed_turn = True
                app._set_state(ConvState.IDLE)

            stale_task = asyncio.create_task(_stale_drain())
            app._playback_drain_task = stale_task
            app._state = ConvState.SPEAKING
            app.audio.is_playing = True
            app._eos_sent_this_turn = True

            # New valid user final starts a fresh turn
            await app._dispatch_one(ASRFinal(text="跳个舞"))
            await asyncio.wait_for(trigger_entered.wait(), timeout=1.0)
            assert app._state == ConvState.THINKING

            # Let old drain proceed if it wasn't cancelled
            old_drain_release.set()
            await asyncio.sleep(0.02)

            assert stale_task.cancelled() or not old_drain_completed_turn, (
                "M3 #8a: stale _playback_drain_task was NOT cancelled by new valid ASRFinal!"
            )
            assert app._state == ConvState.THINKING, (
                f"M3 #8a: stale drain flipped new turn state back to {app._state.value}!"
            )
            release_trigger.set()
            if app._llm_turn_task is not None:
                await app._llm_turn_task
        finally:
            release_trigger.set()
            await app.showroom_service.close()


@pytest.mark.asyncio
async def test_M3_8_normal_command_does_not_cut_off_playing_stop_failed_alert(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M3 #8b: 普通新指令不得掐断正在播的停止失败告警。"""
    async with FakeArmServer() as arm:
        async def _fail_stop(req: web.Request) -> web.Response:
            return web.json_response({"code": "ARM_FAULT"}, status=500)

        arm.stop_handler = _fail_stop
        app = _make_mode_b2_app(monkeypatch, arm.base_url)
        alert_text = app.showroom_config.reply_text("stop_failed", utterance="停下")
        alert_aborted = False

        async def _abort_hook() -> None:
            nonlocal alert_aborted
            if alert_text in slv.spoken:
                alert_aborted = True

        slv = OldServerFakeSLV(abort_hook=_abort_hook)
        audio = FakeAudio()
        orig_stop_pb = audio.stop_playback

        async def _stop_pb_hook() -> None:
            nonlocal alert_aborted
            if alert_text in slv.spoken:
                alert_aborted = True
            await orig_stop_pb()

        audio.stop_playback = _stop_pb_hook  # type: ignore[method-assign]
        app.slv = slv
        app.audio = audio
        await app.modes.start("showroom")
        try:
            # 1) Trigger stop failure so stop_failed alert is spoken and actively playing
            app._state = ConvState.IDLE
            app._eos_sent_this_turn = True
            await app._dispatch_one(ASRFinal(text="停下"))
            assert alert_text in slv.spoken

            # Alert audio is now playing with an active drain task
            drain_gate = asyncio.Event()
            alert_drain_task = asyncio.create_task(drain_gate.wait())
            app._playback_drain_task = alert_drain_task
            app._state = ConvState.SPEAKING
            audio.is_playing = True
            spoken_before = len(slv.spoken)

            # 2) Visitor speaks an ordinary non-stop utterance while alert is playing
            app._eos_sent_this_turn = True
            await app._dispatch_one(ASRFinal(text="今天天气怎么样"))
            if app._llm_turn_task is not None:
                await app._llm_turn_task

            assert alert_aborted is False, "Ordinary command aborted active stop_failed alert!"
            assert not alert_drain_task.cancelled(), (
                "Ordinary command cancelled active stop_failed alert's _playback_drain_task!"
            )
            assert len(slv.spoken) == spoken_before, (
                f"Ordinary command spoke over active stop_failed alert: {slv.spoken}"
            )
            drain_gate.set()
            await alert_drain_task
        finally:
            await app.showroom_service.close()


# ── M3 #9: 关闭打断后开播头 500ms 漏音不得将 SPEAKING 翻成 THINKING，但喊停照常 ──


@pytest.mark.asyncio
async def test_M3_9_head_500ms_leak_keeps_speaking_while_head_500ms_stop_fires(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M3 #9: barge_in=False 时，头 500ms 扬声器漏音不得把 SPEAKING 翻成 THINKING；同时头 500ms 喊「停」仍立即停臂。"""
    async with FakeArmServer() as arm:
        app = _make_mode_b2_app(monkeypatch, arm.base_url)
        slv = OldServerFakeSLV()
        audio = FakeAudio()
        vad = _AlwaysSpeechVAD()
        app.slv = slv
        app.audio = audio
        app._client_vad = vad
        await app.modes.start("showroom")
        try:
            assert app.config.barge_in_enabled is False

            # Assistant just started speaking 100ms ago (inside head-500ms echo window)
            app._state = ConvState.SPEAKING
            audio.is_playing = True
            app._speaking_since_ts = time.monotonic() - 0.1
            app._vad_state = "idle"
            app._vad_speech_ms = 0
            app._vad_silence_ms = 0
            app._vad_echo_segment = False

            # 1) Speaker leak triggers client VAD speech for 250ms, then 600ms silence
            vad.speaking = True
            await app._update_vad(b"\x00\x01" * 1600, 250)
            vad.speaking = False
            for _ in range(3):
                await app._update_vad(b"\x00\x00" * 1600, 200)

            assert app._state == ConvState.SPEAKING, (
                f"M3 #9: head-500ms speaker leak flipped SPEAKING -> {app._state.value}!"
            )
            assert slv.asr_eos_calls == 0, (
                f"M3 #9: head-500ms speaker leak spuriously sent {slv.asr_eos_calls} asr_eos!"
            )

            # 2) Real human shouts "停" inside head-500ms window -> arm MUST still stop immediately!
            app._speaking_since_ts = time.monotonic() - 0.1
            await app._dispatch_one(ASRPartial(text="停"))
            t = app.showroom_service._last_early_stop_task
            assert t is not None
            await asyncio.wait_for(t, timeout=1.0)
            assert len(arm.stops) >= 1, "M3 #9: head-500ms '停' failed to stop arm!"
        finally:
            await app.showroom_service.close()


# ── L1: 回环绑定也强制要求非空有效 OVS_CONTROL_API_KEY + compose 使用 :? ────────


def test_L1_loopback_bind_requires_non_empty_control_api_key() -> None:
    """L1 (updated for first-run password auth): 未设 OVS_CONTROL_API_KEY 允许进入首次设密模式，
    显式设置时拒绝纯逗号与占位符；两档 compose 允许留空 OVS_CONTROL_API_KEY。"""
    # Unset / empty allowed (enters first-run browser password setup mode; all API/WS 401)
    validate_dashboard_bind_security(env={"OVS_DEBUG_DASHBOARD_BIND": "127.0.0.1"})
    validate_dashboard_bind_security(
        env={"OVS_DEBUG_DASHBOARD_BIND": "127.0.0.1", "OVS_CONTROL_API_KEY": ""}
    )
    validate_dashboard_bind_security(env={})

    # Explicit comma-only or placeholder values are still rejected
    with pytest.raises(ValueError, match="OVS_CONTROL_API_KEY"):
        validate_dashboard_bind_security(
            env={"OVS_DEBUG_DASHBOARD_BIND": "127.0.0.1", "OVS_CONTROL_API_KEY": " , "}
        )
    with pytest.raises(ValueError, match="placeholder"):
        validate_dashboard_bind_security(
            env={"OVS_DEBUG_DASHBOARD_BIND": "127.0.0.1", "OVS_CONTROL_API_KEY": "REPLACE_ME_SECRET"}
        )

    # Valid non-placeholder key succeeds on loopback
    validate_dashboard_bind_security(
        env={"OVS_DEBUG_DASHBOARD_BIND": "127.0.0.1", "OVS_CONTROL_API_KEY": TEST_CONTROL_KEY}
    )

    # Both compose files allow empty OVS_CONTROL_API_KEY for first-run browser password setup
    for fname in ("docker-compose.j4012.yml", "docker-compose.rk3576.yml"):
        raw = (DEPLOY_DIR / fname).read_text(encoding="utf-8")
        assert "${OVS_CONTROL_API_KEY:-}" in raw, (
            f"L1: {fname} should allow optional ${{OVS_CONTROL_API_KEY:-}} for browser password setup"
        )


# ── L2: 休眠态按钮触发动作先唤醒，播报可听见、动作期间可直接喊停；按钮停不唤醒 ──


@pytest.mark.asyncio
async def test_L2_button_action_while_sleeping_wakes_and_stop_never_wakes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """L2: SLEEPING 态 POST /api/showroom/action 先唤醒并使能音频；POST /api/showroom/stop 仍不唤醒。"""
    async with FakeArmServer() as arm:
        app = _make_mode_b2_app(monkeypatch, arm.base_url)
        slv = OldServerFakeSLV()
        audio = FakeAudio()
        app.slv = slv
        app.audio = audio
        await app.modes.start("showroom")

        wake_calls: list[str] = []

        async def _fake_wake(*, source: str = "button") -> None:
            wake_calls.append(source)
            app._state = ConvState.IDLE
            audio.arm_for_next_turn()

        monkeypatch.setattr(app, "wake", _fake_wake)

        app.config.dashboard_port = 0
        dashboard = DebugDashboardPlugin(app)
        dashboard.setup()
        await dashboard.start()
        port = dashboard._site._server.sockets[0].getsockname()[1]
        base = f"http://127.0.0.1:{port}"
        headers = {"Authorization": f"Bearer {TEST_CONTROL_KEY}"}

        try:
            async with aiohttp.ClientSession() as http:
                # 1) Button STOP while SLEEPING must NEVER call wake() (B14 preserved!)
                app._state = ConvState.SLEEPING
                async with http.post(f"{base}/api/showroom/stop", headers=headers) as resp_stop:
                    assert resp_stop.status == 200
                assert wake_calls == [], f"B14 regression: button stop woke app: {wake_calls}"
                assert app._state == ConvState.SLEEPING

                # 2) Button ACTION while SLEEPING MUST wake first, re-arm audio, and speak audibly!
                app._state = ConvState.SLEEPING
                armed_before = audio.armed
                async with http.post(
                    f"{base}/api/showroom/action",
                    json={"action": "dance"},
                    headers=headers,
                ) as resp_act:
                    assert resp_act.status == 202
                assert len(wake_calls) == 1, "L2: button action while SLEEPING did not call wake()!"
                assert app._state != ConvState.SLEEPING, "L2: app remained SLEEPING after button action!"
                assert audio.armed > armed_before, "L2: audio was not re-armed after waking!"
                assert len(slv.spoken) == 1
        finally:
            await dashboard.stop()
            await app.showroom_service.close()


# ── L3: Reachy 自然结束回中失败后标记待补回中，恢复连接后补回中 ────────────────


@pytest.mark.asyncio
async def test_L3_reachy_arm_ended_neutral_failure_recovers_on_reconnect() -> None:
    """L3: Reachy on_arm_ended 回中遇到 503 后设 _pending_neutral_recovery=True，恢复后由 idle_tick 补回中且不重启 daemon。"""
    async with FakeReachyServer() as reachy_srv:
        reachy_srv.fail_all_status = 503

        cfg = ReachyConfig(
            enabled=True,
            base_url=reachy_srv.base_url,
            transport="wired",
            allow_daemon_restart=True,
        )
        client = ReachyClient(cfg.base_url)
        plugin = ReachyPlugin(
            app=None,
            config=cfg,
            arm_azimuth_deg=45.0,
            client=client,
            base_backoff_s=0.01,
        )
        try:
            plugin._arm_watching = True
            plugin._phase = "idle"

            # 1) Arm finishes naturally -> on_arm_ended fails with 503
            await plugin.on_arm_ended()
            assert plugin._pending_neutral_recovery is True, (
                "L3: on_arm_ended neutral failure did NOT set _pending_neutral_recovery!"
            )
            assert plugin.daemon_restart_count == 0, (
                "L3: on_arm_ended neutral failure must NOT restart daemon!"
            )

            # 2) Daemon recovers -> after backoff, idle_tick completes neutral recovery!
            reachy_srv.fail_all_status = None
            plugin._backoff_until = 0.0
            action = await plugin.idle_tick()
            assert action == "neutral_recovered", f"L3: expected neutral_recovered, got {action!r}"
            assert plugin._pending_neutral_recovery is False
            gotos = [body for (_, path, body) in reachy_srv.calls if path == "/api/move/goto"]
            assert len(gotos) >= 1
            last_goto = gotos[-1]
            assert last_goto["head_pose"]["yaw"] == 0.0
            assert last_goto["body_yaw"] == 0.0
        finally:
            await plugin.stop()


# ── KWS BPE model support (GigaSpeech English BPE + zh-en backward compatibility) ──


def test_showroom_kws_assets_validation_bpe_and_phone_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_validate_showroom_kws_assets validates bpe_model for bpe mode and skips en.phone."""
    import importlib.util
    import shutil

    from ovs_agent.apps.showroom_director.app import _validate_showroom_kws_assets

    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: object() if name == "sherpa_onnx" else None,
    )
    monkeypatch.setattr(shutil, "which", lambda cmd: f"/usr/bin/{cmd}")

    for fname in ("tokens.txt", "encoder.onnx", "decoder.onnx", "joiner.onnx"):
        (tmp_path / fname).write_bytes(b"stub")

    model_cfg = {
        "tokens": str(tmp_path / "tokens.txt"),
        "encoder": str(tmp_path / "encoder.onnx"),
        "decoder": str(tmp_path / "decoder.onnx"),
        "joiner": str(tmp_path / "joiner.onnx"),
    }
    bpe_path = tmp_path / "bpe.model"
    lexicon_path = tmp_path / "en.phone"

    # 1) Pure bpe mode: passes with bpe.model present and NO en.phone file
    #    (even when compiler.lexicon points to default non-existent en.phone).
    bpe_path.write_bytes(b"bpe")
    _validate_showroom_kws_assets(
        model_cfg,
        {
            "tokens": str(tmp_path / "tokens.txt"),
            "lexicon": str(lexicon_path),
            "bpe_model": str(bpe_path),
            "tokens_type": "bpe",
        },
    )

    # 2) Pure bpe mode: raises RuntimeError when bpe.model is missing.
    bpe_path.unlink()
    with pytest.raises(RuntimeError, match="bpe_model"):
        _validate_showroom_kws_assets(
            model_cfg,
            {
                "tokens": str(tmp_path / "tokens.txt"),
                "lexicon": str(lexicon_path),
                "bpe_model": str(bpe_path),
                "tokens_type": "bpe",
            },
        )

    # 3) Default phone+ppinyin mode: requires lexicon (en.phone), does not require bpe.model.
    with pytest.raises(RuntimeError, match="lexicon"):
        _validate_showroom_kws_assets(
            model_cfg,
            {
                "tokens": str(tmp_path / "tokens.txt"),
                "lexicon": str(lexicon_path),
                "bpe_model": str(bpe_path),
                "tokens_type": "phone+ppinyin",
            },
        )
    lexicon_path.write_text("HELLO HH AH L OW\n", encoding="utf-8")
    _validate_showroom_kws_assets(
        model_cfg,
        {
            "tokens": str(tmp_path / "tokens.txt"),
            "lexicon": str(lexicon_path),
            "bpe_model": str(bpe_path),
            "tokens_type": "phone+ppinyin",
        },
    )

    # 4) Hybrid bpe+phone requires both bpe.model and lexicon.
    with pytest.raises(RuntimeError, match="bpe_model"):
        _validate_showroom_kws_assets(
            model_cfg,
            {
                "tokens": str(tmp_path / "tokens.txt"),
                "lexicon": str(lexicon_path),
                "bpe_model": str(bpe_path),
                "tokens_type": "bpe+phone",
            },
        )
    bpe_path.write_bytes(b"bpe")
    _validate_showroom_kws_assets(
        model_cfg,
        {
            "tokens": str(tmp_path / "tokens.txt"),
            "lexicon": str(lexicon_path),
            "bpe_model": str(bpe_path),
            "tokens_type": "bpe+phone",
        },
    )


def test_showroom_mode_b2_yaml_env_override_gigaspeech_bpe_and_default_zh_en(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """mode-b2.yaml defaults remain zh-en; WAKEWORD_* env overrides switch cleanly to GigaSpeech BPE."""
    import importlib.util
    import shutil
    import subprocess
    import yaml

    from ovs_agent.apps.showroom_director.app import _resolve_showroom_kws_phrases

    for key in (
        "WAKEWORD_MODEL_DIR",
        "WAKEWORD_ENCODER_FILE",
        "WAKEWORD_DECODER_FILE",
        "WAKEWORD_JOINER_FILE",
        "WAKEWORD_TOKENS_TYPE",
        "WAKEWORD_LEXICON_FILE",
        "WAKEWORD_BPE_MODEL_FILE",
        "WAKEWORD_SCORE",
        "WAKEWORD_PHRASE",
        "WAKEWORD_PHRASE_2",
    ):
        monkeypatch.delenv(key, raising=False)

    # 1) Default zh-en values are 100% preserved across all showroom configs.
    zh_en_dir = "/opt/ovs/models/sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20"
    for cfg_path in (
        REPO_ROOT / "agent" / "ovs_agent" / "apps" / "showroom_director" / "config.yaml",
        DEPLOY_DIR / "mode-a.yaml",
        DEPLOY_DIR / "mode-b1.yaml",
        DEPLOY_DIR / "mode-b2.yaml",
    ):
        cfg = load_config(cfg_path)
        wake = cfg.metadata["wakeword"]
        assert wake["model"]["tokens"] == f"{zh_en_dir}/tokens.txt"
        assert wake["model"]["encoder"] == f"{zh_en_dir}/encoder-epoch-13-avg-2-chunk-8-left-64.int8.onnx"
        assert wake["model"]["decoder"] == f"{zh_en_dir}/decoder-epoch-13-avg-2-chunk-8-left-64.onnx"
        assert wake["model"]["joiner"] == f"{zh_en_dir}/joiner-epoch-13-avg-2-chunk-8-left-64.int8.onnx"
        assert str(wake["model"]["keywords_score"]) == "1.0"
        assert wake["compiler"]["lexicon"] == f"{zh_en_dir}/en.phone"
        assert wake["compiler"]["bpe_model"] == f"{zh_en_dir}/bpe.model"
        assert wake["compiler"]["tokens_type"] == "phone+ppinyin"

    # 2) Switching mode-b2.yaml to GigaSpeech English BPE purely via env vars.
    giga_dir = tmp_path / "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
    giga_dir.mkdir()
    for fname in (
        "tokens.txt",
        "bpe.model",
        "encoder-epoch-12-avg-2-chunk-16-left-64.onnx",
        "decoder-epoch-12-avg-2-chunk-16-left-64.onnx",
        "joiner-epoch-12-avg-2-chunk-16-left-64.onnx",
    ):
        (giga_dir / fname).write_bytes(b"stub")

    monkeypatch.setenv("WAKEWORD_MODEL_DIR", str(giga_dir))
    monkeypatch.setenv("WAKEWORD_ENCODER_FILE", "encoder-epoch-12-avg-2-chunk-16-left-64.onnx")
    monkeypatch.setenv("WAKEWORD_DECODER_FILE", "decoder-epoch-12-avg-2-chunk-16-left-64.onnx")
    monkeypatch.setenv("WAKEWORD_JOINER_FILE", "joiner-epoch-12-avg-2-chunk-16-left-64.onnx")
    monkeypatch.setenv("WAKEWORD_TOKENS_TYPE", "bpe")
    monkeypatch.setenv("WAKEWORD_BPE_MODEL_FILE", "bpe.model")
    monkeypatch.setenv("WAKEWORD_SCORE", "1.5")
    monkeypatch.setenv("WAKEWORD_PHRASE", "HEY REACHY")
    monkeypatch.setenv("WAKEWORD_PHRASE_2", "")

    cfg_bpe = load_config(DEPLOY_DIR / "mode-b2.yaml")
    wake_bpe = cfg_bpe.metadata["wakeword"]
    assert wake_bpe["model"]["encoder"] == str(giga_dir / "encoder-epoch-12-avg-2-chunk-16-left-64.onnx")
    assert wake_bpe["model"]["decoder"] == str(giga_dir / "decoder-epoch-12-avg-2-chunk-16-left-64.onnx")
    assert wake_bpe["model"]["joiner"] == str(giga_dir / "joiner-epoch-12-avg-2-chunk-16-left-64.onnx")
    assert str(wake_bpe["model"]["keywords_score"]) == "1.5"
    assert wake_bpe["compiler"]["tokens_type"] == "bpe"
    assert wake_bpe["compiler"]["bpe_model"] == str(giga_dir / "bpe.model")

    # End-to-end phrase resolution forwards bpe_model and invokes text2token with --bpe-model only.
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: object() if name == "sherpa_onnx" else None,
    )
    monkeypatch.setattr(shutil, "which", lambda cmd: f"/usr/bin/{cmd}")
    seen_argv: list[str] = []

    def fake_run(argv, **kwargs):
        seen_argv.extend(argv)
        raw, out = argv[-2:]
        Path(out).write_text("▁HEY ▁REACHY @HEY_REACHY\n", encoding="utf-8")
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    wake_bpe["state_path"] = str(tmp_path / "absent-wakeword.json")
    phrases, compiled, compiler = _resolve_showroom_kws_phrases(
        wake_bpe,
        ["HEY REACHY"],
        model_config=wake_bpe["model"],
        compiler_config=wake_bpe["compiler"],
        required=True,
    )
    assert phrases == ["HEY REACHY"]
    assert compiled is not None
    assert compiler.bpe_model == str(giga_dir / "bpe.model")
    assert "--bpe-model" in seen_argv
    assert "--lexicon" not in seen_argv

    # 3) Both compose files forward all WAKEWORD_* overrides including WAKEWORD_SCORE.
    for fname in ("docker-compose.j4012.yml", "docker-compose.rk3576.yml"):
        raw = yaml.safe_load((DEPLOY_DIR / fname).read_text(encoding="utf-8"))
        env_map = raw["services"]["director"]["environment"]
        for var in (
            "WAKEWORD_MODEL_DIR",
            "WAKEWORD_ENCODER_FILE",
            "WAKEWORD_DECODER_FILE",
            "WAKEWORD_JOINER_FILE",
            "WAKEWORD_TOKENS_TYPE",
            "WAKEWORD_LEXICON_FILE",
            "WAKEWORD_BPE_MODEL_FILE",
            "WAKEWORD_SCORE",
        ):
            assert var in env_map, f"{fname} missing director.environment.{var}"
