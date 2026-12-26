"""Regression tests for head-500ms echo-segment late ASRFinal handling (blocking fix after a8ba3bf).

Covers:
  - Speech onset at 100 ms vs 900 ms × second-half ASRFinal arriving BEFORE vs AFTER client VAD end
  - Split negation ("你不要" | "跳舞") and split narration ("她在" | "跳舞")
  - Late standalone stop ("停下") after echo segment end still stops immediately
  - New visitor utterance starting inside the bounded echo-tail window (no false trigger; stop still fires; FSM never stuck in THINKING)
  - Normal command ("跳个舞") after echo-tail window expires triggers cleanly once (zero residue)
  - Both ASRPartial and ASRFinal stop paths during the echo-tail window
  - Default-off guarantee: non-showroom BaseApp keeps zero echo-tail behavior change
"""
from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import pytest

from ovs_agent.app_base import BaseApp
from ovs_agent.apps.showroom_director.app import ShowroomDirectorApp
from ovs_agent.config import Config, load_config
from ovs_agent.slv_client import ASRFinal, ASRPartial
from ovs_agent.state import ConvState

from tests.test_showroom_pr142_regressions import OldServerFakeSLV, _AlwaysSpeechVAD
from tests.test_showroom_service import TEST_TOKEN, FakeArmServer, FakeAudio

REPO_ROOT = Path(__file__).resolve().parents[2]
DEPLOY_DIR = REPO_ROOT / "deploy" / "showroom"
TEST_CONTROL_KEY = "echo-tail-valid-control-key"


def _make_showroom_app(
    monkeypatch: pytest.MonkeyPatch,
    arm_base_url: str,
) -> ShowroomDirectorApp:
    monkeypatch.setenv("REBOT_TRIGGER_TOKEN", TEST_TOKEN)
    monkeypatch.setenv("REBOT_BASE_URL", arm_base_url)
    monkeypatch.setenv("OVS_AGENT_SERVER_LOOP", "0")
    monkeypatch.setenv("OVS_DEBUG_DASHBOARD_BIND", "127.0.0.1")
    monkeypatch.setenv("OVS_CONTROL_API_KEY", TEST_CONTROL_KEY)
    monkeypatch.setenv("WAKEWORD_BACKEND", "disabled")
    cfg = load_config(DEPLOY_DIR / "mode-b2.yaml")
    cfg.metadata["showroom"]["reachy"]["enabled"] = False
    return ShowroomDirectorApp(cfg)


async def _drive_vad_speech(app: Any, vad: _AlwaysSpeechVAD, duration_ms: int = 250) -> None:
    vad.speaking = True
    await app._update_vad(b"\x00\x01" * 1600, duration_ms)


async def _drive_vad_silence_to_end(app: Any, vad: _AlwaysSpeechVAD) -> None:
    vad.speaking = False
    for _ in range(3):
        await app._update_vad(b"\x00\x00" * 1600, 200)


# ── 1. 矩阵：起说 100/900 ms × 后半段早于/晚于 VAD 结束 × 「你不要|跳舞」「她在|跳舞」──


@pytest.mark.parametrize("onset_ms", [100, 900])
@pytest.mark.parametrize("second_half_order", ["before_vad_end", "after_vad_end"])
@pytest.mark.parametrize(
    "first_seg,second_seg,expect_stop",
    [
        ("你不要", "跳舞", True),
        ("她在", "跳舞", False),
    ],
)
@pytest.mark.asyncio
async def test_echo_tail_matrix_split_utterance_never_triggers(
    monkeypatch: pytest.MonkeyPatch,
    onset_ms: int,
    second_half_order: str,
    first_seg: str,
    second_seg: str,
    expect_stop: bool,
) -> None:
    """矩阵覆盖：100/900 ms × 早于/晚于 VAD 结束 × 「你不要|跳舞」「她在|跳舞」均 0 触发，否定句必停。"""
    async with FakeArmServer() as arm:
        app = _make_showroom_app(monkeypatch, arm.base_url)
        slv = OldServerFakeSLV()
        audio = FakeAudio()
        vad = _AlwaysSpeechVAD()
        app.slv = slv
        app.audio = audio
        app._client_vad = vad
        await app.modes.start("showroom")
        try:
            app._state = ConvState.SPEAKING
            audio.is_playing = True
            app._speaking_since_ts = time.monotonic() - (onset_ms / 1000.0)
            app._vad_state = "idle"
            app._vad_speech_ms = 0
            app._vad_silence_ms = 0
            app._vad_echo_segment = False
            app._eos_sent_this_turn = False

            # 1) Speech onset at onset_ms (100ms -> echo segment; 900ms -> normal segment)
            await _drive_vad_speech(app, vad, 250)

            # 2) First mid-utterance final arrives ("你不要" or "她在")
            await app._dispatch_one(ASRFinal(text=first_seg))
            if app._llm_turn_task is not None:
                await app._llm_turn_task
            assert len(arm.triggers) == 0

            if second_half_order == "before_vad_end":
                # 3a) Second half arrives BEFORE VAD 600ms silence ends
                await app._dispatch_one(ASRFinal(text=second_seg))
                t = app.showroom_service._last_early_stop_task
                if t is not None:
                    await asyncio.wait_for(t, timeout=1.0)
                if app._llm_turn_task is not None:
                    await app._llm_turn_task
                await _drive_vad_silence_to_end(app, vad)
                if onset_ms >= 500:
                    await app._dispatch_one(ASRFinal(text=""))
                    if app._llm_turn_task is not None:
                        await app._llm_turn_task
            else:
                # 3b) VAD crosses 600ms silence FIRST, then late second-half final arrives
                await _drive_vad_silence_to_end(app, vad)
                await app._dispatch_one(ASRFinal(text=second_seg))
                t = app.showroom_service._last_early_stop_task
                if t is not None:
                    await asyncio.wait_for(t, timeout=1.0)
                if app._llm_turn_task is not None:
                    await app._llm_turn_task

            assert len(arm.triggers) == 0, (
                f"False arm trigger! onset={onset_ms}ms order={second_half_order} "
                f"segs=({first_seg!r}, {second_seg!r}) state={app._state.value}"
            )
            if expect_stop:
                assert len(arm.stops) >= 1, (
                    f"Missed stop! onset={onset_ms}ms order={second_half_order} "
                    f"segs=({first_seg!r}, {second_seg!r})"
                )
            else:
                assert len(arm.stops) == 0, (
                    f"Unexpected stop on narration! onset={onset_ms}ms order={second_half_order} "
                    f"segs=({first_seg!r}, {second_seg!r})"
                )
                if onset_ms < 500 and second_half_order == "after_vad_end":
                    assert app._state == ConvState.SPEAKING, (
                        f"Late non-stop echo fragment flipped SPEAKING -> {app._state.value}!"
                    )
        finally:
            await app.showroom_service.close()


# ── 2. 晚到 final 单独为「停下」仍发停止（含前文为「她在」或空前文）──────────


@pytest.mark.parametrize("prior_seg", [None, "她在"])
@pytest.mark.asyncio
async def test_echo_tail_late_standalone_stop_still_fires(
    monkeypatch: pytest.MonkeyPatch,
    prior_seg: str | None,
) -> None:
    """回声段结束后，晚到 final 单独为「停下」必须立即发停止、0 次触发。"""
    async with FakeArmServer() as arm:
        app = _make_showroom_app(monkeypatch, arm.base_url)
        slv = OldServerFakeSLV()
        audio = FakeAudio()
        vad = _AlwaysSpeechVAD()
        app.slv = slv
        app.audio = audio
        app._client_vad = vad
        await app.modes.start("showroom")
        try:
            app._state = ConvState.SPEAKING
            audio.is_playing = True
            app._speaking_since_ts = time.monotonic() - 0.1
            app._vad_state = "idle"
            app._vad_speech_ms = 0
            app._vad_silence_ms = 0
            app._vad_echo_segment = False
            app._eos_sent_this_turn = False

            await _drive_vad_speech(app, vad, 250)
            if prior_seg is not None:
                await app._dispatch_one(ASRFinal(text=prior_seg))
            await _drive_vad_silence_to_end(app, vad)

            await app._dispatch_one(ASRFinal(text="停下"))
            t = app.showroom_service._last_early_stop_task
            if t is not None:
                await asyncio.wait_for(t, timeout=1.0)
            if app._llm_turn_task is not None:
                await app._llm_turn_task

            assert len(arm.triggers) == 0
            assert len(arm.stops) >= 1
        finally:
            await app.showroom_service.close()


# ── 3. partial 与 final 两条停止路径（含拆分否定 partial）───────────────────────


@pytest.mark.asyncio
async def test_echo_tail_both_partial_and_final_stop_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """回声段收尾窗口内，ASRPartial 与 ASRFinal 两条路径均能触发停止（含「你不要」+ 晚到 partial「跳舞」与「停下」）。"""
    async with FakeArmServer() as arm:
        app = _make_showroom_app(monkeypatch, arm.base_url)
        slv = OldServerFakeSLV()
        audio = FakeAudio()
        vad = _AlwaysSpeechVAD()
        app.slv = slv
        app.audio = audio
        app._client_vad = vad
        await app.modes.start("showroom")
        try:
            # Case A: "你不要" in echo segment -> VAD ends -> late ASRPartial("跳舞") fires stop!
            app._state = ConvState.SPEAKING
            audio.is_playing = True
            app._speaking_since_ts = time.monotonic() - 0.1
            app._vad_state = "idle"
            app._vad_speech_ms = 0
            app._vad_silence_ms = 0
            app._vad_echo_segment = False
            app._eos_sent_this_turn = False

            await _drive_vad_speech(app, vad, 250)
            await app._dispatch_one(ASRFinal(text="你不要"))
            await _drive_vad_silence_to_end(app, vad)

            stops_before = len(arm.stops)
            await app._dispatch_one(ASRPartial(text="跳舞"))
            t = app.showroom_service._last_early_stop_task
            assert t is not None, "Late ASRPartial('跳舞') after '你不要' echo tail did not dispatch stop!"
            await asyncio.wait_for(t, timeout=1.0)
            assert len(arm.stops) >= stops_before + 1
            assert len(arm.triggers) == 0

            # Case B: late ASRPartial("停下") in echo tail fires stop!
            stops_before = len(arm.stops)
            await app._dispatch_one(ASRPartial(text="停下"))
            t2 = app.showroom_service._last_early_stop_task
            assert t2 is not None
            await asyncio.wait_for(t2, timeout=1.0)
            assert len(arm.stops) >= stops_before + 1
            assert len(arm.triggers) == 0

            # Case C: late ASRFinal("跳舞") following "你不要" echo tail fires stop!
            app._state = ConvState.SPEAKING
            audio.is_playing = True
            app._speaking_since_ts = time.monotonic() - 0.1
            app._vad_state = "idle"
            app._vad_speech_ms = 0
            app._vad_silence_ms = 0
            app._vad_echo_segment = False
            app._eos_sent_this_turn = False

            await _drive_vad_speech(app, vad, 250)
            await app._dispatch_one(ASRFinal(text="你不要"))
            await _drive_vad_silence_to_end(app, vad)

            stops_before = len(arm.stops)
            await app._dispatch_one(ASRFinal(text="跳舞"))
            if app._llm_turn_task is not None:
                await app._llm_turn_task
            assert len(arm.stops) >= stops_before + 1
            assert len(arm.triggers) == 0
        finally:
            await app.showroom_service.close()


# ── 4. 窗口内开始新一句：归属不明不触发、停词照停、不卡 THINKING、不泄到下一轮 ──


@pytest.mark.asyncio
async def test_echo_tail_new_utterance_inside_window_safe_and_post_window_recovers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """窗口内新起句不误触发动作且不卡死在 THINKING，停止照常生效；窗口过后「跳个舞」正常触发 1 次且无残留。"""
    async with FakeArmServer() as arm:
        app = _make_showroom_app(monkeypatch, arm.base_url)
        slv = OldServerFakeSLV()
        audio = FakeAudio()
        vad = _AlwaysSpeechVAD()
        app.slv = slv
        app.audio = audio
        app._client_vad = vad
        await app.modes.start("showroom")
        try:
            # --- Part A1: Echo segment ("她在") ends; inside window, new speech starts & finishes with "跳个舞" ---
            app._state = ConvState.SPEAKING
            audio.is_playing = True
            app._speaking_since_ts = time.monotonic() - 0.1
            app._vad_state = "idle"
            app._vad_speech_ms = 0
            app._vad_silence_ms = 0
            app._vad_echo_segment = False
            app._eos_sent_this_turn = False

            await _drive_vad_speech(app, vad, 250)
            await app._dispatch_one(ASRFinal(text="她在"))
            await _drive_vad_silence_to_end(app, vad)

            # Playback finishes -> IDLE, while echo-tail window is STILL active!
            app._state = ConvState.IDLE
            audio.is_playing = False

            # Visitor starts a new utterance inside the echo-tail window and finishes inside window
            await _drive_vad_speech(app, vad, 250)
            assert app._state == ConvState.LISTENING
            await _drive_vad_silence_to_end(app, vad)
            assert app._state == ConvState.THINKING

            # Post-EOS final arrives still inside window -> ambiguous attribution -> 0 triggers, recovers to IDLE!
            await app._dispatch_one(ASRFinal(text="跳个舞"))
            if app._llm_turn_task is not None:
                await app._llm_turn_task
            assert len(arm.triggers) == 0, "Ambiguous utterance inside echo-tail window triggered arm!"
            assert app._state == ConvState.IDLE, (
                f"FSM stranded in {app._state.value} after suppressing post-EOS final inside echo-tail window!"
            )

            # --- Part A2: Mid-speech late "跳舞" during window must NOT leak into _pending_asr_utterance_text ---
            app._state = ConvState.SPEAKING
            audio.is_playing = True
            app._speaking_since_ts = time.monotonic() - 0.1
            app._vad_state = "idle"
            app._vad_speech_ms = 0
            app._vad_silence_ms = 0
            app._vad_echo_segment = False
            app._eos_sent_this_turn = False

            await _drive_vad_speech(app, vad, 250)
            await app._dispatch_one(ASRFinal(text="她在"))
            await _drive_vad_silence_to_end(app, vad)

            app._state = ConvState.IDLE
            audio.is_playing = False
            await _drive_vad_speech(app, vad, 250)
            # Late "跳舞" from echo segment arrives while visitor just started speaking inside window
            await app._dispatch_one(ASRFinal(text="跳舞"))
            assert app._pending_asr_utterance_text == "", (
                f"Late echo fragment leaked into _pending_asr_utterance_text: {app._pending_asr_utterance_text!r}"
            )
            await _drive_vad_silence_to_end(app, vad)
            await app._dispatch_one(ASRFinal(text=""))
            if app._llm_turn_task is not None:
                await app._llm_turn_task
            assert len(arm.triggers) == 0

            # --- Part B: Inside window, visitor says "停下" -> MUST still stop immediately! ---
            app._state = ConvState.SPEAKING
            audio.is_playing = True
            app._speaking_since_ts = time.monotonic() - 0.1
            app._vad_state = "idle"
            app._vad_speech_ms = 0
            app._vad_silence_ms = 0
            app._vad_echo_segment = False
            app._eos_sent_this_turn = False

            await _drive_vad_speech(app, vad, 250)
            await app._dispatch_one(ASRFinal(text="她在"))
            await _drive_vad_silence_to_end(app, vad)

            app._state = ConvState.IDLE
            audio.is_playing = False
            await _drive_vad_speech(app, vad, 250)
            await _drive_vad_silence_to_end(app, vad)
            stops_before = len(arm.stops)
            await app._dispatch_one(ASRFinal(text="停下"))
            if app._llm_turn_task is not None:
                await app._llm_turn_task
            assert len(arm.stops) >= stops_before + 1
            assert len(arm.triggers) == 0

            # --- Part C: After real bounded echo-tail window expires, normal "跳个舞" triggers ONCE! ---
            app._state = ConvState.SPEAKING
            audio.is_playing = True
            app._speaking_since_ts = time.monotonic() - 0.1
            app._vad_state = "idle"
            app._vad_speech_ms = 0
            app._vad_silence_ms = 0
            app._vad_echo_segment = False
            app._eos_sent_this_turn = False

            await _drive_vad_speech(app, vad, 250)
            await app._dispatch_one(ASRFinal(text="你不要"))
            await _drive_vad_silence_to_end(app, vad)

            # Wait strictly past the bounded echo-tail window (real clock!)
            tail_s = float(getattr(app, "_speaking_echo_tail_window_s", lambda: 1.0)())
            await asyncio.sleep(max(tail_s, 0.2) + 0.08)

            app._state = ConvState.IDLE
            audio.is_playing = False
            app._eos_sent_this_turn = True
            await app._dispatch_one(ASRFinal(text="跳个舞"))
            if app._llm_turn_task is not None:
                await app._llm_turn_task

            assert len(arm.triggers) == 1, (
                f"Expected normal post-window '跳个舞' to trigger once, got {len(arm.triggers)} "
                f"(possible stale echo-tail residue!)"
            )
            assert arm.triggers[0]["action"] == "dance"
        finally:
            await app.showroom_service.close()


# ── 5. 未启用钩子的普通 BaseApp 行为保持不变 ───────────────────────────────────


@pytest.mark.asyncio
async def test_echo_tail_default_off_other_apps_unchanged() -> None:
    """未启用展厅钩子的普通 BaseApp，不启用回声收尾窗口，既有行为完全不变。"""
    dispatched: list[str] = []

    class _PlainApp(BaseApp):
        async def _run_user_utterance(self, text: str, language: str | None = None) -> None:
            dispatched.append(text)

    cfg = Config(
        server_loop=False,
        barge_in_enabled=True,
        client_vad_drive_eos=True,
        llm_backend="noop",
        llm_availability_enabled=False,
        pipeline_mode="always_on",
    )
    app = _PlainApp(cfg)
    app.slv = OldServerFakeSLV()
    app.audio = FakeAudio()
    vad = _AlwaysSpeechVAD()
    app._client_vad = vad

    # Head-500ms echo segment in standard barge-in app ends without setting any showroom tail window
    app._state = ConvState.SPEAKING
    app.audio.is_playing = True
    app._speaking_since_ts = time.monotonic() - 0.1
    app._vad_state = "idle"
    app._vad_speech_ms = 0
    app._vad_silence_ms = 0
    app._vad_echo_segment = False

    await _drive_vad_speech(app, vad, 250)
    await _drive_vad_silence_to_end(app, vad)

    # Immediately following final is NOT suppressed by any showroom echo-tail window
    app._state = ConvState.IDLE
    app.audio.is_playing = False
    app._eos_sent_this_turn = True
    await app._dispatch_one(ASRFinal(text="你好呀"))
    if app._llm_turn_task is not None:
        await app._llm_turn_task

    assert dispatched == ["你好呀"]
