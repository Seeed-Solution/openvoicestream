"""Real showroom pipeline, deterministic PCM and loopback-only transports."""

import asyncio
import struct
import time
from unittest.mock import Mock

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from ovs_agent.apps.showroom_director.app import ShowroomDirectorApp
from ovs_agent.audio.xvf3800 import DoaSample
from ovs_agent.config import load_config
from ovs_agent.plugins.acoustic_profile import apply_acoustic_profile
from ovs_agent.plugins.debug_dashboard import DebugDashboardPlugin
from ovs_agent.state import ConvState
from ovs_agent.wake_sources.asr_wake import AsrWakeSource

from .test_dialogue_config_api import _free_port, _make_config, _StubOpenAIServer
from .test_showroom_catalog import (
    DEFAULT_APP_CONFIG,
    DEPLOY_DIR,
    FakeCatalogArmServer,
    _catalog,
    _invocation,
)
from .test_showroom_service import FakeAudio


class LLM(_StubOpenAIServer):
    delay = 0

    async def _handle_chat(self, request):
        await asyncio.sleep(self.delay)
        return await super()._handle_chat(request)


class Rig:
    def __init__(self):
        self.frames = asyncio.Queue()
        self.spoken = []
        self.eos = 0
        self.audio = 0
        self.pcm = []
        self.connections = 0
        self.states = []

    async def stream(self, request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        self.ws = ws
        self.connections += 1
        async for msg in ws:
            if msg.type == aiohttp.WSMsgType.BINARY:
                self.audio += 1
                self.pcm.append(msg.data)
            else:
                data = msg.json()
                if data["type"] == "text":
                    self.spoken.append(data["text"])
                elif data["type"] == "asr_eos":
                    self.eos += 1
                await self.frames.put(data["type"])
        return ws

    async def until(self, kind):
        while await asyncio.wait_for(self.frames.get(), 3) != kind:
            pass

    async def inject(self, kind, **kw):
        await self.ws.send_json({"type": kind, "session_complete": False, **kw})
        await self.dispatch()

    async def dispatch(self):
        evt = await asyncio.wait_for(self.app.slv.events().__anext__(), 2)
        await self.app._dispatch_one(evt)

    async def speech(self):
        async def capture():
            for value in [6000] * 5 + [0] * 8:
                yield struct.pack("<h", value) * 1600

        self.app.audio.start_capture = capture
        await self.app._mic_pump()

    async def say(self, text, *, wait=True):
        await self.speech()
        await self.until("asr_eos")
        await self.inject("asr_final", text=text)
        if wait and self.app._llm_turn_task:
            await asyncio.wait_for(self.app._llm_turn_task, 6)

    async def playback(self):
        await self.until("tts_flush")
        await self.inject("tts_started", sentence=self.spoken[-1])
        await self.ws.send_bytes(struct.pack("<Ih", 24000, 42))
        await self.dispatch()
        assert self.app._state == ConvState.SPEAKING

    async def finish(self):
        await self.inject("tts_done")
        assert self.app._state == ConvState.IDLE

    async def request(self, path="/api/showroom/status", **body):
        async with self.http.request(
            "PATCH" if body else "GET", self.base + path, json=body or None
        ) as response:
            assert response.status == 200, await response.text()
            return await response.json()


@pytest.fixture
async def rig(tmp_path, monkeypatch, request):
    monkeypatch.setenv("OVS_DEBUG_DASHBOARD_BIND", "127.0.0.1")
    monkeypatch.delenv("OVS_CONTROL_API_KEY", raising=False)
    monkeypatch.setattr("ovs_agent.plugins.doa_lock.discover_xvf3800_usb", lambda: None)
    r = Rig()
    server = web.Application()
    server.router.add_get("/stream", r.stream)
    arm = r.arm = FakeCatalogArmServer()
    arm.catalog_payload = _catalog(
        "1",
        ("wave", _invocation(["say hi", "挥挥手"])),
        ("dance", _invocation(["dance", "跳舞"])),
    )
    server.router.add_get("/api/catalog", arm._on_catalog)
    server.router.add_post("/api/trigger", arm._on_trigger)
    server.router.add_post("/api/actions/stop", arm._on_stop)

    async def run(request):
        return web.json_response(
            {"run_id": request.match_info["id"], "status": "completed"}
        )

    server.router.add_get("/api/runs/{id}", run)
    async with TestServer(server) as slv, aiohttp.ClientSession() as http:
        r.http = http
        r.llm = LLM()
        await r.llm.start()
        port = _free_port()
        r.base = f"http://127.0.0.1:{port}"
        cfg = _make_config(tmp_path, port)
        cfg.metadata["acoustic_profile_state_path"] = str(tmp_path / "profile.json")
        cfg.pipeline_mode = "wake_word"
        cfg.realtime_protocol_version = 1
        cfg.slv_url = str(slv.make_url("/stream").with_scheme("ws"))
        cfg.metadata["wakeword"] = {
            "backend": "asr",
            "phrases": ["Hey Jarvis", "你好小哥"],
            "cooldown_s": 0,
            "state_path": str(tmp_path / "wake"),
            **getattr(request, "param", {}),
        }
        cfg.metadata["showroom"]["arm"].update(
            base_url=str(slv.make_url("/")).rstrip("/"), catalog_sync=True
        )
        cfg.client_vad_backend = "energy"
        vad = Mock(is_speech=lambda chunk: any(chunk))
        monkeypatch.setattr("ovs_agent.app_base.create_vad", lambda *a, **kw: vad)
        monkeypatch.setattr(
            "ovs_agent.app_base.resolve_mic_setup",
            Mock(return_value=Mock(channels=1, channel_select=0, makeup_gain=1)),
        )
        monkeypatch.setattr(
            ShowroomDirectorApp, "AUDIO_IO_CLASS", Mock(return_value=FakeAudio())
        )
        cfg.client_vad_drive_eos = True
        cfg.client_vad_speech_min_ms = 200
        cfg.client_vad_silence_ms = 600
        cfg.sleep_timeout_s = 20
        app = r.app = ShowroomDirectorApp(cfg)
        app._state = ConvState.SLEEPING
        app.audio.set_output_sample_rate = Mock()

        async def play(pcm):
            app.audio.is_playing = True

        app.audio.play = play
        app.audio.mark_playback_done = lambda: setattr(app.audio, "is_playing", False)
        app._play_wake_tone = Mock()
        app.events.subscribe(
            "state_change", lambda d: r.states.append((d["prev"], d["state"]))
        )
        dash = DebugDashboardPlugin(app)
        assert app.register(dash)
        await dash.start()
        await app.modes.start("showroom")
        app.slv._RECONNECT_GRACE_S = 0.01
        await app.slv.connect()
        try:
            await r.request(
                "/api/dialogue/config",
                enabled=True,
                base_url=r.llm.base_url,
                model="mock-gpt",
                system_prompt="Custom rules",
            )
            assert arm.catalog_hits
            yield r
        finally:
            await app.sleep()
            await dash.stop()
            await app.slv.close()
            await app.catalog_sync.stop()
            await app.showroom_service.close()
            await r.llm.stop()


@pytest.mark.parametrize(
    "lang,wake,question,rule",
    [
        ("en", "Hey Jarvis", "How is the weather?", "English"),
        ("zh", "你好小哥", "今天天气怎么样", "中文"),
    ],
)
async def test_chat(rig, lang, wake, question, rule):
    rig.app.config.slv_config["asr_language"] = lang
    async with rig.http.ws_connect(rig.base + "/ws") as ws:
        await rig.say(wake)
        await rig.say(question)
        assert (await rig.request())["last_route_kind"] == "chat"
        for _ in range(30):
            evt = await ws.receive_json(timeout=2)
            if evt["event"] == "on_showroom_route":
                break
        assert evt["event"] == "on_showroom_route"
        assert evt["data"]["route_kind"] == "chat"
        prompt = rig.llm.chat_calls[0]["messages"][0]["content"]
        assert rule in prompt and "Custom rules" in prompt
        assert not rig.arm.triggers


async def test_inline_and_stop(rig):
    rig.app.config.wake_reply_text = "我在"
    await rig.say("Hey Jarvis, say hi")
    await rig.playback()
    assert "我在" not in rig.spoken
    assert (await rig.request())["last_arm_result"]["http_status"] == 202
    await rig.finish()
    await rig.speech()
    assert rig.app._state == ConvState.IDLE and rig.app._vad_state == "idle"
    await asyncio.sleep(0.42)
    await rig.say("停下")
    await rig.say("跳舞")
    await rig.inject("asr_final", text="stop")
    assert len(rig.arm.triggers) == len(rig.arm.stops) == 2
    assert not rig.llm.chat_calls


async def test_overlap(rig):
    await rig.say("Hey Jarvis")
    rig.llm.delay = 1.5
    await rig.say("What is the weather?", wait=False)
    await rig.speech()
    await rig.playback()
    await asyncio.sleep(0.55)
    await rig.speech()
    await rig.inject("asr_final", text="dance")
    assert not rig.arm.triggers and rig.app._state == ConvState.SPEAKING
    await rig.inject("asr_partial", text="stop")
    await asyncio.wait_for(rig.app.showroom_service._last_early_stop_task, 2)
    assert rig.arm.stops
    assert ("thinking", "listening") not in rig.states
    assert ("speaking", "thinking") not in rig.states
    assert rig.eos == 2 and len(rig.llm.chat_calls) == 1


async def test_doa_sleep(rig):
    app = rig.app
    doa = app._doa_lock()
    now = time.monotonic()
    doa._client = Mock(read_doa=lambda **kw: None, read_version=lambda: None)
    doa._clock = lambda: now
    doa.setup()
    try:
        doa.record_sample(DoaSample(now, 30, True, 1))
        await rig.say("Hey Jarvis")
        assert doa.status()["locked_deg"] == 30
        now += 16
        doa.record_sample(DoaSample(now, 120, True, 1))
        before = rig.audio
        await rig.speech()
        await rig.inject("asr_endpoint")
        assert app._state == ConvState.IDLE and rig.audio == before
        assert not rig.llm.chat_calls
        for name in ("quiet", "normal", "noisy"):
            apply_acoustic_profile(app, name)
            assert doa.lock_duration_s >= app.config.sleep_timeout_s
        now += 60
        assert not doa.allows_onset()[0] and not doa.allows_onset()[0]
        await app._sleep_after(0)
        assert app._state == ConvState.SLEEPING
    finally:
        doa.teardown()


async def test_history(rig):
    await rig.say("Hey Jarvis")
    for i in range(8):
        rig.llm.reply_text = f"Answer number {i}."
        await rig.say(f"Visitor question number {i}")
        await rig.until("tts_flush")
        await rig.finish()
    assert max(len(c["messages"]) for c in rig.llm.chat_calls) <= 12
    assert 8 <= len(rig.app.session.history) <= 12
    await rig.app.sleep()
    await rig.say("Hey Jarvis")
    await rig.say("New question")
    assert len(rig.llm.chat_calls[-1]["messages"]) == 2


async def test_late_final(rig):
    await rig.say("Hey Jarvis")
    rig.app.config.asr_final_timeout_s = 0.05
    await rig.speech()
    await rig.until("asr_eos")
    await asyncio.sleep(0.1)
    assert rig.app._state == ConvState.IDLE
    await rig.inject("asr_final", text="What time is it?", session_complete=True)
    assert rig.connections == 2 and rig.app._llm_turn_task is None
    assert not rig.llm.chat_calls and not rig.arm.triggers
    await rig.inject("asr_final", text="stop")
    assert rig.arm.stops
    await rig.say("What day is it?")
    assert len(rig.llm.chat_calls) == 1


async def test_hot_config_and_degradation(rig):
    await rig.say("Hey Jarvis")
    for enabled, phrase in [(False, "Action-only"), (True, "temporarily unavailable")]:
        await rig.request("/api/dialogue/config", enabled=enabled)
        rig.llm.chat_status = 500
        await rig.say("What time is it?")
        await rig.until("tts_flush")
        assert phrase in rig.spoken[-1]
        assert bool(rig.llm.chat_calls) == enabled
        await rig.finish()
        await rig.say("dance")
        await rig.until("tts_flush")
        await rig.finish()
        await rig.say("stop")
    assert len(rig.arm.triggers) == 2


async def test_stale_fragment(rig):
    await rig.say("Hey Jarvis")
    rig.app._accumulate_asr_segment("那个星期我们不是有一个很。")
    await rig.say("Say hi.")
    assert len(rig.arm.triggers) == 1


async def test_observe_inhibits_start_but_never_stop(rig):
    async with rig.http.ws_connect(
        rig.base + "/ws", headers={"X-OVS-Observe": "1"}
    ) as ws:
        assert (await ws.receive_json())["data"]["observe"]
        await rig.say("Hey Jarvis, say hi")
        assert (await rig.request())["last_arm_result"]["code"] == "OBSERVE_ONLY"
        await rig.inject("asr_final", text="stop")
        assert not rig.arm.triggers and rig.arm.stops
        assert (await rig.request())["last_stop_result"]["ok"]


async def test_missing_final_isolated_from_next_socket(rig):
    await rig.say("Hey Jarvis")
    rig.app.config.asr_final_timeout_s = 0.05
    await rig.speech()
    await rig.until("asr_eos")
    await asyncio.sleep(0.1)
    await rig.say("Say hi")
    assert rig.connections == 2 and len(rig.arm.triggers) == 1


async def test_playback_audio_does_not_survive_drain(rig):
    rig.app.config.wake_reply_text = "我在"
    await rig.say("Hey Jarvis")
    await rig.playback()
    assert rig.spoken == ["我在"]
    await rig.speech()
    await rig.finish()
    await rig.until("abort")
    assert rig.eos == 1 and not rig.arm.triggers and not rig.llm.chat_calls


async def test_gpd_against_actual_dashboard(rig, monkeypatch, unused_tcp_port):
    """Exercise real route names, WS payloads, pairing and catalog validation."""
    from .test_gpd_voice_e2e import gpd

    app = rig.app
    app.config.wake_reply_text = "我在"
    doa = app._doa_lock()
    doa.available = True
    doa.record_sample(DoaSample(time.monotonic(), 30, True, 1))

    class LoopbackPlayer:
        async def prepare(self, dry, keys):
            self.keys = keys

        async def enable(self):
            self.enabled = True

        async def restore(self):
            self.enabled = False

        async def play(self, key):
            assert self.enabled and key in self.keys
            doa.record_sample(DoaSample(time.monotonic(), 30, True, 1))
            if key == "noise":
                await rig.speech()
                await asyncio.sleep(0.65)  # playback continues during the echo tail
                await rig.finish()
                return
            rig.llm.reply_text = (
                "天空很蓝。" if key.endswith("_zh") else "Because of the atmosphere."
            )
            await rig.say(gpd.CLIPS[key])
            if key.startswith("stop") or key == "background":
                return
            await rig.playback()
            if key != "question":
                await rig.finish()
            if key == "followup":
                # Shorten only this inactivity timer. Keep real VAD and echo windows.
                app._sleep_task.cancel()
                app._sleep_task = asyncio.create_task(app._sleep_after(0.8))

    monkeypatch.setattr(gpd, "LIMIT", 3)
    monkeypatch.setattr(gpd, "NEGATIVE", 0.05)
    monkeypatch.setattr(gpd, "SETTLE", 0.45)
    args = gpd.parse(
        [
            "--director-url",
            rig.base,
            "--arm-mode",
            "mock",
            "--mock-arm-url",
            f"http://127.0.0.1:{unused_tcp_port}",
        ]
    )
    player = LoopbackPlayer()
    assert await gpd.run(args, player) == 0
    assert not player.enabled and not rig.arm.triggers and not rig.arm.stops


async def test_manual_wake_without_direction_accepts_action(rig):
    doa = rig.app._doa_lock()
    doa.available = True  # attached XVF3800, no samples in a quiet room
    async with rig.http.post(rig.base + "/api/showroom/wake") as response:
        assert response.status == 200
        assert (await response.json())["conv_state"] == "idle"
    assert doa._locked_deg is None
    assert doa.allows_onset() == (True, {"reason": "unlocked"})
    await rig.say("Say hi.")
    assert [item["action"] for item in rig.arm.triggers] == ["wave"]
    assert not rig.llm.chat_calls and not doa.status()["locked"]


async def test_stale_sample_allows_speech_without_renewing_lock(rig):
    doa = rig.app._doa_lock()
    doa.available = True
    now = time.monotonic()
    doa._clock = lambda: now
    doa.record_sample(DoaSample(now, 30, True, 1))
    await rig.say("Hey Jarvis")
    deadline = doa._expires_at
    now += doa.stale_sample_s + 0.1
    assert doa.allows_onset() == (True, {"reason": "stale"})
    await rig.say("Say hi.")
    assert len(rig.arm.triggers) == 1 and doa._expires_at == deadline
    doa.record_sample(DoaSample(now, 120, True, 1))
    assert not doa.allows_onset()[0]
    now = deadline
    assert doa.allows_onset() == (False, {"reason": "expired"})


def pcm(level):
    return struct.pack("<h", level) * 1600  # 100 ms at 16 kHz


@pytest.mark.parametrize("off_axis", [False, True])
async def test_command_prefix(rig, off_axis):
    doa = rig.app._doa_lock()
    doa.available = True
    doa.record_sample(DoaSample(time.monotonic(), 30, True, 1))
    await rig.say("Hey Jarvis")
    assert doa.status()["locked_deg"] == 30
    rig.app.config.energy_gate_enabled = True
    rig.app.config.energy_gate_open_rms = 0.065
    rig.pcm.clear()
    prefix = [pcm(500), pcm(660)]
    vowel = [pcm(4000), pcm(5000)]

    async def capture():
        if off_axis:
            doa.record_sample(DoaSample(time.monotonic(), 120, True, 1))
        for frame in prefix:
            yield frame
        doa.record_sample(DoaSample(time.monotonic(), 30, True, 1))
        for frame in vowel + [pcm(0)] * 6:
            yield frame

    rig.app.audio.start_capture = capture
    await rig.app._mic_pump()
    await rig.until("asr_eos")
    expected = vowel if off_axis else prefix + vowel
    assert [p for p in rig.pcm if any(p)] == expected
    await rig.inject("asr_final", text="停下")
    assert rig.arm.stops


async def test_running_gate_profile(rig):
    await rig.say("Hey Jarvis")
    app = rig.app
    app.config.energy_gate_enabled = True
    path = "/api/audio/acoustic-profile"
    await rig.request(path, profile="noisy")
    states = []

    async def capture():
        for profile in ("noisy", "normal", "noisy", None):
            if profile is None:
                app.config.energy_gate_open_rms = float("nan")
            else:
                await rig.request(path, profile=profile)
            yield pcm(1475)
            yield pcm(1475)
            states.append(app._state)
            for _ in range(6):
                yield pcm(0)
            if app._state == ConvState.THINKING:
                await rig.until("asr_eos")
                await rig.inject("asr_final", text="")

    app.audio.start_capture = capture
    await app._mic_pump()
    assert states == [
        ConvState.IDLE,
        ConvState.LISTENING,
        ConvState.IDLE,
        ConvState.IDLE,
    ]
    assert rig.eos == 2


@pytest.mark.parametrize("frames", [4, 6])
async def test_waiting_wake_prefix(rig, frames):
    prefix = [pcm(4000 + i) for i in range(frames)]
    suffix = [pcm(6000)] * 3

    async def capture():
        for frame in [pcm(5000)] * 3 + [pcm(0)] * 5:
            yield frame
        await rig.until("asr_eos")
        rig.pcm.clear()
        for frame in prefix:
            yield frame
        await rig.inject("asr_final", text="office chatter")
        for frame in suffix + [pcm(0)] * 5:
            yield frame

    rig.app.audio.start_capture = capture
    await rig.app._mic_pump()
    await rig.until("asr_eos")
    assert [p for p in rig.pcm if any(p)] == prefix + suffix
    await rig.inject("asr_final", text="Hey Jarvis, say hi")
    assert rig.arm.triggers and rig.app._state != ConvState.SLEEPING


async def test_long_playback_lock(rig):
    doa = rig.app._doa_lock()
    doa.available = True
    now = time.monotonic()
    doa._clock = lambda: now
    doa.record_sample(DoaSample(now, 30, True, 1))
    await rig.say("Hey Jarvis")
    await rig.say("Why is the sky blue?")
    await rig.playback()
    now += 14
    await rig.finish()
    now += 10
    doa.record_sample(DoaSample(now, 30, True, 1))
    allowed, info = doa.allows_onset()
    assert allowed and "diff_deg" in info
    now += doa.lock_duration_s
    assert doa.allows_onset() == (False, {"reason": "expired"})


@pytest.mark.parametrize(
    "rig,delay,expired",
    [
        ({}, 5.5, False),
        ({}, 11.9, False),
        ({}, 12.1, True),
        ({"awaiting_final_timeout_s": "7.0"}, 7.1, True),
    ],
    indirect=["rig"],
)
async def test_cold_asr_wake(rig, monkeypatch, delay, expired):
    # Advance only the wake and DOA clocks, leaving asyncio and the WS loop real.
    now = time.monotonic()
    clock = Mock(monotonic=lambda: now)
    monkeypatch.setattr("ovs_agent.wake_sources.asr_wake.time", clock)
    doa = rig.app._doa_lock()
    doa.available = True
    doa._clock = clock.monotonic
    probes = []

    async def capture():
        nonlocal now
        for level in [6000] * 5 + [0] * 5:
            now += 0.1
            if level:
                doa.record_sample(DoaSample(now, 30, True, 1))
            yield pcm(level)
        await rig.until("asr_eos")
        eos = now
        for elapsed in (4.0, delay):
            now = eos + elapsed
            doa.record_sample(DoaSample(now, 120, True, 1))
            yield pcm(0)
            probes.append((elapsed, rig.connections))

    rig.app.audio.start_capture = capture
    await rig.app._mic_pump()
    assert probes == [(4.0, 1), (delay, 2 if expired else 1)]
    if expired:
        assert rig.app._state == ConvState.SLEEPING
        await rig.say("Hey Jarvis")  # Next request on the replacement socket works.
        assert rig.connections == 2
    else:
        await rig.inject("asr_final", text="Hey Jarvis")
        assert rig.connections == 1
        assert doa.status()["locked_deg"] == pytest.approx(30)
    assert rig.app._state == ConvState.IDLE


def test_cold_asr_source_default():
    src = AsrWakeSource(Mock(), phrases=["Hey Jarvis"])

    def step(now, speech):
        return src.process_sleep_chunk(
            pcm(6000 if speech else 0),
            chunk_ms=100,
            is_speech=speech,
            rms=0.18 if speech else 0,
            now=now,
        )

    for i in range(10):
        action = step(i / 10, i < 5)
    assert action == "eos"
    assert step(0.9 + 5.5, False) == "waiting"
    assert step(0.9 + 12.1, False) == "timeout"


@pytest.mark.parametrize(
    "path",
    [
        DEFAULT_APP_CONFIG,
        *(DEPLOY_DIR / f"mode-{mode}.yaml" for mode in ("a", "b1", "b2")),
    ],
    ids=["default", "a", "b1", "b2"],
)
def test_cold_asr_config(path, monkeypatch):
    monkeypatch.delenv("ASR_FINAL_TIMEOUT_S", raising=False)
    monkeypatch.delenv("WAKEWORD_AWAITING_FINAL_TIMEOUT_S", raising=False)
    cfg = load_config(path)
    assert float(cfg.asr_final_timeout_s) >= 10
    assert float(cfg.metadata["wakeword"]["awaiting_final_timeout_s"]) >= 12
    monkeypatch.setenv("ASR_FINAL_TIMEOUT_S", "13.5")
    monkeypatch.setenv("WAKEWORD_AWAITING_FINAL_TIMEOUT_S", "14.5")
    cfg = load_config(path)
    assert float(cfg.asr_final_timeout_s) == 13.5
    assert float(cfg.metadata["wakeword"]["awaiting_final_timeout_s"]) == 14.5
