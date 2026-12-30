"""Run the GPD CLI logic over real loopback HTTP and WebSockets without audio devices."""

import asyncio
import copy
import importlib.util
import json
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

script = Path(__file__).resolve().parents[2] / "deploy/showroom/gpd_voice_e2e.py"
spec = importlib.util.spec_from_file_location("gpd_voice_e2e", script)
gpd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gpd)


class Director:
    fault = ""
    volume = (True, 12)
    played = False
    restored = False

    def __init__(self):
        self.original = "http://127.0.0.1:1"
        self.settings = {
            gpd.CAPS: {"wakeword": {"running": True}, "effective_asr_language": "auto"},
            gpd.SETTINGS: {
                "asr_language": "auto",
                "wake_reply_text": "我在",
                "sleep_timeout_s": 20,
            },
            gpd.WAKE: {"phrases": ["Hello Robot"]},
            gpd.DIALOGUE: {"configured": True, "enabled": False},
            gpd.PROFILE: {"profile": "quiet"},
        }
        self.transcripts = {}
        self.saved = copy.deepcopy(self.settings)
        self.status = {
            "action_only_hint": "蓝天",
            "paired": True,
            "has_token": True,
            "base_url": self.original,
            "barge_in_enabled": False,
            "conv_state": "sleeping",
            "history_messages": 0,
            "doa": {
                "available": True,
                "sample_age_s": 0.1,
                "locked": False,
                "lock_duration_s": 32,
            },
            "catalog": {
                "last_sync_ok": True,
                "active": [
                    {
                        "key": "wave",
                        "phrases": ["say hi", "挥挥手"],
                        "start": "Here we go.",
                    },
                    {"key": "dance", "phrases": ["dance"], "start": "Here we go."},
                ],
            },
        }
        self.writes = []
        self.stops = 0
        self.triggers = 0

    async def handle(self, req):
        if req.path == "/ws":
            self.ws = web.WebSocketResponse()
            await self.ws.prepare(req)
            self.observe = req.headers.get("X-OVS-Observe") == "1"
            await self.emit("snapshot", {"observe": self.observe})
            async for _ in self.ws:
                pass
            return self.ws
        key = req.path
        if req.method == "GET":
            return web.json_response(
                self.status if key == gpd.STATUS else self.settings[key]
            )
        data = await req.json() if req.can_read_body else {}
        self.writes.append(key)
        if key == gpd.ARM:
            self.status["base_url"] = data["base_url"]
            if data["base_url"] == self.original:
                assert data["token"] == "original-token"
            else:
                async with self.http.get(data["base_url"] + "/api/catalog") as response:
                    catalog = await response.json()
                self.status["catalog"] = {
                    "revision": catalog["revision"],
                    "last_sync_ok": True,
                    "active": [
                        dict(key=i["key"], **i["invocation"])
                        for i in catalog["actions"]
                    ],
                }
        elif key == gpd.SLEEP:
            self.status.update(conv_state="sleeping", history_messages=0)
        elif key != gpd.STOP:
            self.settings[key].update(data)
            self.settings[gpd.CAPS]["effective_asr_language"] = self.settings[
                gpd.SETTINGS
            ]["asr_language"]
        return web.json_response({"ok": True})

    async def emit(self, name, data=None):
        await self.ws.send_json({"event": name, "data": data})

    async def state(self, state):
        await self.emit(
            "on_state_change", {"prev": self.status["conv_state"], "state": state}
        )
        self.status["conv_state"] = state

    async def prepare(self, dry, keys):
        self.keys = keys

    async def enable(self):
        self.volume = False, 50

    async def restore(self):
        self.volume = True, 12
        self.restored = True

    async def done(self):
        await self.state("idle")
        await self.emit("on_assistant_done")

    async def play(self, key):
        assert key in self.keys
        self.played = True
        if self.fault in ("cancel", "error"):
            self.settings[gpd.PROFILE]["profile"] = "noisy"
            if self.fault == "cancel":
                raise asyncio.CancelledError()
            raise OSError("player failed")
        if key == "noise":
            if self.fault == "overlap":
                await self.state("thinking")
            await self.done()
            return
        if key == "background":
            if self.fault == "falsewake":
                await self.emit("on_wake")
            return
        text = self.transcripts.get(key, gpd.CLIPS[key])
        await self.emit("on_asr_final", "wrong" if self.fault == "asr" else text)
        if key.startswith("wake") or key == "inline":
            await self.emit("on_wake")
            self.status["doa"]["locked"] = self.fault != "doa"
            if key != "inline" or self.fault == "double":
                await self.emit("on_assistant_sentence_start", "我在")
                await self.done()
                if key != "inline":
                    return
        enabled = self.settings[gpd.DIALOGUE]["enabled"]
        action = key in ("inline", "wave_zh", "dance")
        stop = key.startswith("stop")
        kind = "STOP" if stop else "ACTION" if action else "UNKNOWN"
        route = "chat" if enabled and kind == "UNKNOWN" else "action"
        self.status.update(
            last_route_kind=route, last_route={"kind": kind}, dialogue_enabled=enabled
        )
        await self.emit(
            "on_showroom_route",
            {"route_kind": "bad" if self.fault == "route" else route},
        )
        base = self.status["base_url"]
        if stop:
            if base != self.original:
                async with self.http.post(base + "/api/actions/stop") as response:
                    assert response.status == 200
            self.stops += 1
            self.status["last_stop_result"] = {
                "ok": True,
                "http_status": 200,
                "ts": self.stops,
            }
            await self.emit("on_user_stop_intent", text)
            return
        await self.state("thinking")
        if self.fault == "thinking":
            await self.state("listening")
        if action:
            assert not self.observe
            arm_key = "dance" if key == "dance" else "wave"
            code = 202
            if base != self.original:
                async with self.http.post(
                    base + "/api/trigger", json={"action": arm_key}
                ) as response:
                    code = response.status
            self.triggers += 1
            self.status["last_arm_result"] = {
                "action": arm_key,
                "started": True,
                "ts": self.triggers,
                "http_status": 500 if self.fault == "arm" else code,
            }
            reply = "Here we go."
        else:
            reply = (
                "蓝天"
                if key.endswith("_zh") or self.fault == "language"
                else "Blue sky"
            )
            if enabled:
                await self.emit("on_assistant_token", reply)
                self.status["history_messages"] += 2
        await self.emit("on_assistant_sentence_start", reply)
        await self.state("speaking")
        if key != "question":
            await self.done()
        if key == "followup":

            async def auto_sleep():
                await asyncio.sleep(0.04)
                await self.state("sleeping")
                self.status["doa"]["locked"] = False
                if self.fault != "history":
                    self.status["history_messages"] = 0

            self.timer = asyncio.create_task(auto_sleep())


@pytest.fixture
async def director(monkeypatch, tmp_path, unused_tcp_port):
    monkeypatch.setenv("REBOT_TRIGGER_TOKEN", "original-token")
    monkeypatch.setattr(gpd, "SETTLE", 0.003)
    monkeypatch.setattr(gpd, "NEGATIVE", 0.01)
    monkeypatch.setattr(gpd, "LIMIT", 0.3)
    monkeypatch.setattr(gpd, "INTERFERENCE_DELAY", 0.002)
    d = Director()
    app = web.Application()
    app.router.add_route("*", "/{rest:.*}", d.handle)
    async with TestServer(app) as server, aiohttp.ClientSession() as http:
        d.http = http
        d.argv = [
            "--director-url",
            str(server.make_url("/")),
            "--json-out",
            str(tmp_path / "log.json"),
            "--mock-arm-url",
            f"http://127.0.0.1:{unused_tcp_port}",
        ]
        yield d
        assert d.settings == d.saved
        assert d.volume == (True, 12)
        assert d.status["conv_state"] == "sleeping"
        assert d.status["base_url"] == d.original


@pytest.mark.parametrize("mode", ["observe", "mock", "live"])
async def test_run(director, mode):
    args = gpd.parse(director.argv + ["--arm-mode", mode, "--confirm-clear-table"])
    assert args.scenario == "all"
    assert await gpd.run(args, director) == 0
    report = json.loads(args.json_out.read_text())
    assert report["timeline"] and len(report["results"]) >= 11
    assert director.triggers == (0 if mode == "observe" else 3)
    assert director.writes.count(gpd.ARM) == (2 if mode == "mock" else 0)
    assert director.restored


@pytest.mark.parametrize(
    "fault",
    [
        "falsewake",
        "asr",
        "doa",
        "route",
        "language",
        "history",
        "thinking",
        "overlap",
        "double",
        "arm",
        "error",
        "cancel",
    ],
)
async def test_fails_closed(director, fault):
    director.fault = fault
    args = gpd.parse(director.argv + ["--arm-mode", "mock"])
    assert await gpd.run(args, director) == 1
    errors = json.loads(args.json_out.read_text())["errors"]
    assert errors and director.restored
    expected = {
        "thinking": "Illegal transition",
        "overlap": "Illegal transition",
        "falsewake": "False wake",
        "asr": "Unexpected ASR",
        "doa": "DOA lock",
        "route": "Missing on_showroom_route",
        "language": "TTS language",
        "history": "Sleep did not reset",
        "double": "Inline double reply",
        "arm": "Missing fresh HTTP 202",
        "error": "player failed",
        "cancel": "CancelledError",
    }
    assert expected[fault] in str(errors)


async def test_dry_run(director):
    assert await gpd.run(gpd.parse(director.argv + ["--dry-run"]), director) == 0
    assert not director.writes and not director.played


def test_live_requires_confirmation():
    with pytest.raises(SystemExit) as exc:
        gpd.parse(["--director-url", "http://localhost", "--arm-mode", "live"])
    assert exc.value.code == 2


@pytest.mark.parametrize("volume", [1, 85, 100])
async def test_player_restores_original_channels_and_mute(
    monkeypatch, tmp_path, volume
):
    calls = []

    async def fake_command(*args):
        calls.append(args)
        return {
            "get-default-sink": "gpd-speaker",
            "get-sink-volume": "Volume: front-left: 12345 / 19%, front-right: 34567 / 53%",
            "get-sink-mute": "Mute: yes",
        }.get(args[1], "")

    monkeypatch.setattr(gpd, "command", fake_command)
    monkeypatch.setattr(gpd.shutil, "which", lambda cmd: cmd)
    args = gpd.parse(["--director-url", "http://localhost", "--volume", str(volume)])
    player = gpd.Player(tmp_path, args.volume)
    player.path("wake").touch()
    await player.prepare(False, ["wake"])
    await player.enable()
    await player.play("wake")
    await player.restore()
    assert ("pactl", "set-sink-volume", "gpd-speaker", f"{volume}%") in calls
    assert calls[-2:] == [
        ("pactl", "set-sink-mute", "gpd-speaker", "1"),
        ("pactl", "set-sink-volume", "gpd-speaker", "12345", "34567"),
    ]
    assert not any(call[0] == "edge-tts" for call in calls)


@pytest.mark.parametrize(
    "key,variant,wrong",
    [
        ("wake", "Hey, JARVIS!", "Hey James"),
        ("question", "Why is it blue in the sky?", "Why is the sky grey?"),
        ("followup", "What about a sunset?", "What about sunrise?"),
        ("inline", "Hey Jarvis, please say hi.", "Hey Jarvis, don't say hi."),
        ("dance", "Dance please!", "cancel the dance"),
        ("stop", "Please stop!", "nonstop"),
        ("wake_zh", "你好，小哥啊", "你好小狗"),
        ("question_zh", "天空为什么是蓝色", "天空为什么这么亮"),
        ("followup_zh", "那晚霞呢啊", "那朝霞呢"),
        ("wave_zh", "请挥一挥手吧", "别挥手"),
        ("stop_zh", "停下来！", "不要停"),
    ],
)
def test_asr_intent(key, variant, wrong):
    assert gpd.matches_asr(key, gpd.CLIPS[key])
    assert gpd.matches_asr(key, variant)
    for rejected in (wrong, "???", None):
        assert not gpd.matches_asr(key, rejected)


@pytest.mark.parametrize("value", ["0", "101", "-1", "1.5"])
def test_invalid_volume(value):
    with pytest.raises(SystemExit) as exc:
        gpd.parse(["--director-url", "http://localhost", "--volume", value])
    assert exc.value.code == 2


async def test_optional_doa_with_asr_variants(director):
    director.status["doa"] = {"available": False}
    director.fault = "doa"
    director.transcripts = {
        "followup": "What about a sunset?",
        "question_zh": "天空为什么是蓝色",
    }
    args = gpd.parse(director.argv)
    assert args.volume == 85
    assert await gpd.run(args, director) == 0
    assert director.played and director.restored


@pytest.mark.parametrize("available,age", [(False, None), (True, 2), (True, None)])
async def test_expect_doa_requires_fresh_sample(director, available, age):
    director.status["doa"].update(available=available, sample_age_s=age)
    args = gpd.parse(director.argv + ["--expect-doa"])
    assert await gpd.run(args, director) == 1
    assert not director.played and not director.writes
    assert "No fresh DOA" in str(json.loads(args.json_out.read_text())["errors"])


async def test_mock_bind_independent_of_advertised_address(unused_tcp_port):
    url = "http://director.example:18555"
    args = gpd.parse(
        [
            "--director-url",
            "http://localhost",
            "--arm-mode",
            "mock",
            "--mock-arm-url",
            url,
            "--mock-arm-bind",
            f"127.0.0.1:{unused_tcp_port}",
        ]
    )
    bridge = gpd.Bridge()
    try:
        await bridge.start(args.mock_arm_url, args.mock_arm_bind)
        assert args.mock_arm_url == url
        async with (
            aiohttp.ClientSession() as http,
            http.get(f"http://127.0.0.1:{unused_tcp_port}/api/catalog") as response,
        ):
            assert (await response.json())["revision"] == bridge.revision
    finally:
        await bridge.runner.cleanup()


async def test_edge_tts_module_fallback(monkeypatch, tmp_path):
    calls = []

    async def fake_command(*args):
        calls.append(args)
        if args[0] == "ffmpeg":
            args[-1].touch()
        return {
            "get-sink-volume": "Volume: mono: 12345 / 19%",
            "get-sink-mute": "Mute: no",
        }.get(args[1], "")

    monkeypatch.setattr(gpd, "command", fake_command)
    monkeypatch.setattr(
        gpd.shutil, "which", lambda name: None if name == "edge-tts" else name
    )
    monkeypatch.setattr(
        gpd.importlib.util,
        "find_spec",
        lambda name: object() if name == "edge_tts" else None,
    )
    player = gpd.Player(tmp_path)
    await player.prepare(False, ["wake_zh"])
    assert any(
        call[:3] == (gpd.sys.executable, "-m", "edge_tts") and "你好小哥" in call
        for call in calls
    )
    assert player.path("wake_zh").is_file()


@pytest.mark.parametrize(
    "scenario,mode,triggers,stops",
    [
        ("dialogue", "observe", 0, 0),
        ("actions", "observe", 0, 1),
        ("actions", "mock", 3, 4),
    ],
)
async def test_scenario(director, scenario, mode, triggers, stops):
    args = gpd.parse(director.argv + ["--arm-mode", mode, "--scenario", scenario])
    if scenario == "actions":
        director.settings[gpd.DIALOGUE]["configured"] = False
        director.saved[gpd.DIALOGUE]["configured"] = False
    assert await gpd.run(args, director) == 0
    report = json.loads(args.json_out.read_text())
    played = {e["data"] for e in report["timeline"] if e["event"] == "clip"}
    assert played == set(director.keys)
    assert ("question" in played) == (scenario == "dialogue")
    assert (director.triggers, director.stops) == (triggers, stops)


def test_invalid_scenario():
    with pytest.raises(SystemExit) as exc:
        gpd.parse(["--director-url", "http://localhost", "--scenario", "invalid"])
    assert exc.value.code == 2
