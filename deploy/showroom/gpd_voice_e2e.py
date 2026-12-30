#!/usr/bin/env python3
"""Acoustic showroom checks from a PulseAudio host. See gpd_voice_e2e.md."""

import argparse
import asyncio
import importlib.util
import json
import os
import re
import secrets
import shutil
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

import aiohttp
from aiohttp import web

STATUS = "/api/showroom/status"
CAPS = "/api/console/capabilities"
SETTINGS = "/api/agent/settings"
PROFILE = "/api/audio/acoustic-profile"
WAKE = "/api/wakeword/runtime"
DIALOGUE = "/api/dialogue/config"
ARM = "/api/showroom/arm"
SLEEP = "/api/control/sleep"
STOP = "/api/showroom/stop"
SETTLE = 1.25
NEGATIVE = 4
LIMIT = 20
INTERFERENCE_DELAY = 0.55

CLIPS = {
    "background": "It is a beautiful afternoon.",
    "wake": "Hey Jarvis",
    "question": "Why is the sky blue?",
    "followup": "What about the sunset?",
    "noise": "Where is the train station?",
    "inline": "Hey Jarvis, say hi",
    "dance": "Dance",
    "stop": "Stop",
    "wake_zh": "你好小哥",
    "question_zh": "天空为什么是蓝色的",
    "followup_zh": "那晚霞呢",
    "wave_zh": "挥挥手",
    "stop_zh": "停下",
}
# Background and interference clips must not produce an accepted turn.
# Anchor commands so a negation or a different action cannot pass on a substring.
ASR_PATTERNS = {
    "wake": r"^hey\s*jarvis$",
    "question": r"\b(?:sky\b.*\bblue|blue\b.*\bsky)\b",
    "followup": r"\bsunset\b",
    "inline": r"^hey\s*jarvis\s*(?:please\s+)?say\s*hi$",
    "dance": r"^(?:please\s+)?dance(?:\s+please)?$",
    "stop": r"^(?:please\s+)?stop(?:\s+please)?$",
    "wake_zh": r"^你好.*小哥[啊呀]?$",
    "question_zh": r"天空.*蓝",
    "followup_zh": r"晚霞",
    "wave_zh": r"^(?:请|请你)?挥(?:挥|一挥|一下)?手[吧啊呀]?$",
    "stop_zh": r"^(?:请|快)?停(?:下|下来|止)?[吧啊呀]?$",
}


def matches_asr(key, text):
    if not isinstance(text, str):
        return False
    words = re.sub(r"[^\w]+", " ", text.casefold()).strip()
    if key.endswith("_zh"):
        words = words.replace(" ", "")
    return re.search(ASR_PATTERNS[key], words) is not None


CJK = re.compile(r"[\u3400-\u9fff]")


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def norm(text):
    return "".join(c for c in text.casefold() if c.isalnum())


async def command(*args):
    proc = await asyncio.create_subprocess_exec(
        *args, stdout=asyncio.subprocess.PIPE, env=dict(os.environ, LC_ALL="C")
    )
    try:
        out, _ = await proc.communicate()
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
    check(proc.returncode == 0, f"{args[0]} failed")
    return out.decode().strip()


class Player:
    def __init__(self, directory, volume_pct=85):
        self.volume_pct = volume_pct
        self.directory = directory

    def path(self, key):
        return self.directory / (key + ".wav")

    async def prepare(self, dry, keys):
        missing = [key for key in keys if not self.path(key).is_file()]
        for tool in ["pactl", "paplay"] + (["ffmpeg"] if missing else []):
            check(shutil.which(tool), f"Missing {tool}")
        if missing:
            tts = ["edge-tts"]
            if not shutil.which("edge-tts"):
                check(
                    importlib.util.find_spec("edge_tts") is not None, "Missing edge-tts"
                )
                tts = [sys.executable, "-m", "edge_tts"]
        self.sink = await command("pactl", "get-default-sink")
        vol = await command("pactl", "get-sink-volume", self.sink)
        self.volume = re.findall(r":\s*(\d+)\s*/", vol)
        mute = await command("pactl", "get-sink-mute", self.sink)
        check(self.volume and mute in ("Mute: yes", "Mute: no"), "Unknown pactl output")
        self.mute = "1" if mute.endswith("yes") else "0"
        if dry:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        for key in missing:
            voice = (
                "zh-CN-XiaoxiaoNeural"
                if CJK.search(CLIPS[key])
                else "en-US-JennyNeural"
            )
            with tempfile.TemporaryDirectory(dir=self.directory) as folder:
                mp3 = Path(folder) / "clip.mp3"
                wav = Path(folder) / "clip.wav"
                await command(
                    *tts,
                    "--voice",
                    voice,
                    "--text",
                    CLIPS[key],
                    "--write-media",
                    mp3,
                )
                await command(
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-i",
                    mp3,
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    wav,
                )
                wav.replace(self.path(key))

    async def enable(self):
        await command("pactl", "set-sink-volume", self.sink, f"{self.volume_pct}%")
        await command("pactl", "set-sink-mute", self.sink, "0")

    async def restore(self):
        try:
            await command("pactl", "set-sink-mute", self.sink, self.mute)
        finally:
            await command("pactl", "set-sink-volume", self.sink, *self.volume)

    async def play(self, key):
        await command("paplay", "--device", self.sink, self.path(key))


class Bridge:
    def __init__(self):
        self.revision = secrets.token_hex(12)
        self.actions = []
        self.stops = 0
        self.runner = None

    async def start(self, url, bind=None):
        addr = urlsplit(url)
        check(
            addr.scheme == "http"
            and addr.hostname
            and addr.path in ("", "/")
            and not (addr.username or addr.query or addr.fragment),
            "Invalid mock URL",
        )
        app = web.Application()
        app.router.add_get("/api/catalog", self.catalog)
        app.router.add_post("/api/trigger", self.trigger)
        app.router.add_post("/api/actions/stop", self.stop)
        app.router.add_get("/api/runs/{id}", self.run)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        host, port = bind or (addr.hostname, addr.port or 80)
        await web.TCPSite(self.runner, host, port).start()

    async def catalog(self, request):
        items = [
            {
                "key": key,
                "name": key,
                "duration_s": 2,
                "invocation": {
                    "phrases": phrases,
                    "objects": [],
                    "start": "Here we go.",
                },
            }
            for key, phrases in (
                ("wave", ["say hi", "挥挥手"]),
                ("dance", ["dance", "跳舞"]),
            )
        ]
        return web.json_response({"revision": self.revision, "actions": items})

    async def trigger(self, request):
        self.actions.append((await request.json())["action"])
        return web.json_response(
            {
                "run_id": str(len(self.actions)),
                "status": "running",
                "expected_duration_s": 2,
                "deduplicated": False,
            },
            status=202,
        )

    async def stop(self, request):
        self.stops += 1
        return web.json_response({"ok": True})

    async def run(self, request):
        return web.json_response(
            {"run_id": request.match_info["id"], "status": "completed"}
        )


class Suite:
    def __init__(self, args, player, http):
        self.args, self.player, self.http = args, player, http
        self.base = args.director_url.rstrip("/")
        self.events = []
        self.results = []
        self.bridge = Bridge()
        self.errors = []
        self.current = "preflight"
        self.changed = asyncio.Event()
        self.observe = args.arm_mode == "observe" or args.scenario == "dialogue"
        self.mock = args.arm_mode == "mock" and not self.observe

    async def api(self, path, method="GET", **body):
        async with self.http.request(
            method, self.base + path, json=body or None, allow_redirects=False
        ) as resp:
            check(200 <= resp.status < 300, f"{method} {path} HTTP {resp.status}")
            obj = await resp.json()
            check(obj.get("ok") is not False, f"{method} {path} rejected")
            return obj

    async def read(self, ws):
        try:
            async for msg in ws:
                evt = msg.json()
                evt["received"] = time.monotonic()
                self.events.append(evt)
                if evt["event"] == "on_state_change":
                    data = evt["data"]
                    pair = data["prev"], data["state"]
                    if pair in (("thinking", "listening"), ("speaking", "thinking")):
                        self.errors.append(f"Illegal transition {pair}")
                self.changed.set()
        except Exception as exc:
            self.errors.append(str(exc))
        finally:
            self.changed.set()

    def healthy(self):
        check(not self.errors, str(self.errors))
        check(not self.reader.done(), "Director WS disconnected")

    def seen(self, name):
        return [e for e in self.events[self.mark :] if e["event"] == name]

    async def wait(self, name, predicate=lambda data: True, timeout=None):
        end = time.monotonic() + (timeout or LIMIT)
        while True:
            self.healthy()
            self.changed.clear()
            for evt in self.seen(name):
                if predicate(evt["data"]):
                    return evt
            try:
                await asyncio.wait_for(self.changed.wait(), end - time.monotonic())
            except asyncio.TimeoutError:
                raise AssertionError(f"Missing {name}") from None

    def passed(self, **metrics):
        self.healthy()
        self.results.append(dict(case=self.current, passed=True, **metrics))

    async def play(self, key, expected=None):
        self.current = key
        self.healthy()
        self.mark = len(self.events)
        self.events.append({"event": "clip", "data": key, "received": time.monotonic()})
        await self.player.play(key)
        if key == "background":
            await asyncio.sleep(NEGATIVE)
            check(
                not self.seen("on_wake")
                and not self.seen("on_showroom_route")
                and not self.seen("on_state_change")
                and (await self.api(STATUS))["conv_state"] == "sleeping",
                "False wake",
            )
            return
        final = await self.wait("on_asr_final")
        check(matches_asr(key, final["data"]), f"Unexpected ASR {final['data']!r}")
        if expected:
            await self.wait("on_showroom_route", lambda d: d["route_kind"] == expected)
        return final

    def check_doa(self, status):
        doa = status.get("doa") or {}
        if self.args.expect_doa:
            age = doa.get("sample_age_s")
            check(
                doa.get("available") is True
                and type(age) in (int, float)
                and 0 <= age < 2,
                "No fresh DOA",
            )
        return doa

    async def wake(self, lang):
        key = "wake" if lang == "en" else "wake_zh"
        await self.api(SETTINGS, "POST", asr_language=lang)
        await self.api(WAKE, "PATCH", phrases=[CLIPS[key]])
        check(
            (await self.api(CAPS))["effective_asr_language"] == lang,
            "Language conflict",
        )
        await self.play(key)
        await self.wait("on_wake")
        if self.greetings:
            await self.wait("on_assistant_done")
        await asyncio.sleep(SETTLE)
        status = await self.api(STATUS)
        check(
            status["conv_state"] == "idle" and not self.seen("on_showroom_route"),
            "Wake failed",
        )
        if self.greetings:
            check(
                norm(
                    "".join(e["data"] for e in self.seen("on_assistant_sentence_start"))
                )
                in self.greetings,
                "Wrong wake reply",
            )
        check(status["history_messages"] == 0, "Visitor history retained")
        doa = self.check_doa(status)
        if doa.get("available"):
            check(
                doa["locked"] and doa["lock_duration_s"] >= self.timeout,
                "DOA lock missing or short",
            )
        self.passed()

    async def chat(self, key, noise=False, disabled=False):
        route = "action" if disabled else "chat"
        final = await self.play(key, route)
        first = await self.wait("on_assistant_sentence_start")
        if noise:
            await self.wait("on_state_change", lambda d: d["state"] == "speaking")
            await asyncio.sleep(INTERFERENCE_DELAY)
            check(
                (await self.api(STATUS))["conv_state"] == "speaking",
                "Reply too short for interference",
            )
            self.events.append(
                {"event": "clip", "data": "noise", "received": time.monotonic()}
            )
            await self.player.play("noise")
        await self.wait("on_assistant_done")
        await asyncio.sleep(SETTLE)
        status = await self.api(STATUS)
        check(
            status["conv_state"] == "idle"
            and status["last_route_kind"] == route
            and len(self.seen("on_showroom_route"))
            == len(self.seen("on_asr_final"))
            == 1,
            "Unexpected extra turn or route",
        )
        check(status["last_route"]["kind"] == "UNKNOWN", "Non-chat intent")
        text = " ".join(e["data"] for e in self.seen("on_assistant_sentence_start"))
        zh = key.endswith("_zh")
        check(
            CJK.search(text)
            if zh
            else re.search("[A-Za-z]", text) and not CJK.search(text),
            f"TTS language mismatch {text!r}",
        )
        if disabled:
            check(
                norm(text) == norm(status["action_only_hint"])
                and not self.seen("on_assistant_token")
                and not status["dialogue_enabled"],
                "Dialogue still active",
            )
        else:
            check(
                self.seen("on_assistant_token")
                and 2 <= status["history_messages"] <= 12,
                "Missing AI response or unbounded history",
            )
        latency = first["received"] - final["received"]
        check(0 <= latency <= 6, f"ASR to TTS {latency:.2f}s")
        self.passed(latency_s=latency)
        return latency

    async def stop(self, key):
        before = (await self.api(STATUS)).get("last_stop_result")
        count = self.bridge.stops
        await self.play(key, "action")
        await self.wait("on_user_stop_intent")
        # Dashboard and STOP hooks run concurrently. Wait for this HTTP ack.
        for _ in range(30):
            status = await self.api(STATUS)
            result = status["last_stop_result"]
            if result and result != before and status["last_route"]["kind"] == "STOP":
                break
            await asyncio.sleep(0.1)
        check(
            status["last_route"]["kind"] == "STOP"
            and result != before
            and result["ok"]
            and result["http_status"] == 200,
            "No fresh arm stop acknowledgement",
        )
        if self.mock:
            check(self.bridge.stops > count, "Missing mock POST /api/actions/stop")
        self.passed()
        await asyncio.sleep(SETTLE)

    async def action(self, key):
        before = await self.api(STATUS)
        phrase = "say hi" if key == "inline" else CLIPS[key]
        matches = [
            item
            for item in before["catalog"]["active"]
            if norm(phrase) in map(norm, item["phrases"])
        ]
        check(len(matches) == 1, f"Missing or ambiguous catalog phrase {phrase}")
        item = matches[0]
        if self.mock:
            check(
                before["base_url"] == self.args.mock_arm_url
                and before["catalog"]["revision"] == self.bridge.revision,
                "Mock pairing lost",
            )
        count = len(self.bridge.actions)
        await self.play(key, "action")
        await self.wait("on_assistant_done")
        status = await self.api(STATUS)
        result = status["last_arm_result"]
        check(
            status["last_route"]["kind"] == "ACTION"
            and status["last_route_kind"] == "action"
            and result != before.get("last_arm_result")
            and result["started"] is True
            and result["http_status"] == 202
            and result["action"] == item["key"],
            "Missing fresh HTTP 202 for expected action",
        )
        if self.mock:
            check(
                self.bridge.actions[count:] == [item["key"]],
                "Wrong mock trigger count or action",
            )
        if key == "inline":
            await asyncio.sleep(SETTLE)
            sentences = [
                norm(e["data"]) for e in self.seen("on_assistant_sentence_start")
            ]
            check(
                self.seen("on_wake")
                and "".join(sentences) == norm(item["start"])
                and not set(sentences).intersection(self.greetings)
                and len(self.seen("on_assistant_done")) == 1,
                "Inline double reply",
            )
        self.passed()
        await asyncio.sleep(SETTLE)
        await self.stop("stop_zh" if key.endswith("_zh") else "stop")

    async def scenarios(self):
        await self.api(SLEEP, "POST")
        if self.args.scenario == "actions":
            await self.api(DIALOGUE, "PATCH", enabled=False)
            await self.wake("zh")
        else:
            await self.dialogue()
        if self.args.scenario != "dialogue":
            await self.actions()

    async def dialogue(self):
        await self.api(DIALOGUE, "PATCH", enabled=True)
        await self.play("background")
        self.passed()
        for lang in ("en", "zh"):
            await self.wake(lang)
            suffix = "" if lang == "en" else "_zh"
            baseline = await self.chat("question" + suffix, noise=lang == "en")
            follow = await self.chat("followup" + suffix)
            check(follow <= max(2, baseline * 3), "Multi-turn latency regression")
            if lang == "en":
                self.current = "auto_sleep"
                await self.wait(
                    "on_state_change",
                    lambda d: d["state"] == "sleeping",
                    timeout=self.timeout + 5,
                )
                state = await self.api(STATUS)
                check(
                    state["conv_state"] == "sleeping"
                    and not (state.get("doa") or {}).get("locked")
                    and state["history_messages"] == 0,
                    "Sleep did not reset visitor",
                )
                self.passed()
        await self.api(DIALOGUE, "PATCH", enabled=False)
        await self.chat("question_zh", disabled=True)

    async def actions(self):
        await self.stop("stop_zh")
        if not self.observe:
            await self.action("wave_zh")
            await self.api(SLEEP, "POST")
            await self.api(SETTINGS, "POST", asr_language="en")
            await self.api(WAKE, "PATCH", phrases=[CLIPS["wake"]])
            await asyncio.sleep(SETTLE * 2)
            await self.action("inline")
            await self.action("dance")

    async def run(self):
        args = self.args
        saved = {
            path: await self.api(path)
            for path in (CAPS, STATUS, DIALOGUE, SETTINGS, PROFILE, WAKE)
        }
        status = saved[STATUS]
        self.timeout = saved[SETTINGS]["sleep_timeout_s"]
        self.greetings = {
            norm(t) for t in saved[SETTINGS]["wake_reply_text"].split(",") if t.strip()
        }
        check(
            saved[CAPS]["wakeword"]["running"]
            and saved[WAKE]["phrases"]
            and (args.scenario == "actions" or saved[DIALOGUE]["configured"])
            and self.timeout > 0
            and status["barge_in_enabled"] is False,
            "Requires wake mode and configured dialogue",
        )
        check(
            saved[PROFILE]["profile"] in ("quiet", "normal", "noisy"), "Unknown profile"
        )
        self.check_doa(status)
        token = os.getenv("REBOT_TRIGGER_TOKEN", "") if status["has_token"] else ""
        if self.mock:
            check(
                not status["has_token"] or token,
                "Need REBOT_TRIGGER_TOKEN to restore pairing",
            )
        else:
            check(
                status["catalog"]["last_sync_ok"]
                and status["catalog"]["active"]
                and status["paired"],
                "Catalog not synchronized",
            )
        motion = {"wave_zh", "dance", "inline", "stop"}
        keys = set(CLIPS)
        if args.scenario == "actions":
            keys = motion | {"wake_zh", "stop_zh"}
        elif args.scenario == "dialogue":
            keys.remove("stop_zh")
        if self.observe:
            keys -= motion
        keys = [key for key in CLIPS if key in keys]
        await self.player.prepare(args.dry_run, keys)
        headers = {"X-OVS-Observe": "1"} if self.observe and not args.dry_run else {}
        async with self.http.ws_connect(
            args.director_url.rstrip("/") + "/ws", headers=headers
        ) as ws:
            self.mark = 0
            self.reader = asyncio.create_task(self.read(ws))
            restore = []
            armed = False
            try:
                snapshot = (await self.wait("snapshot"))["data"]
                check(
                    not headers or snapshot.get("observe") is True,
                    "No server trigger inhibition",
                )
                self.passed()
                if args.dry_run:
                    return
                restore = [
                    (
                        SETTINGS,
                        "POST",
                        {"asr_language": saved[SETTINGS]["asr_language"]},
                    ),
                    (WAKE, "PATCH", {"phrases": saved[WAKE]["phrases"]}),
                    (DIALOGUE, "PATCH", {"enabled": saved[DIALOGUE]["enabled"]}),
                    (SLEEP, "POST", {}),
                ]
                if self.mock:
                    await self.bridge.start(args.mock_arm_url, args.mock_arm_bind)
                    restore.insert(
                        -1,
                        (ARM, "PUT", {"base_url": status["base_url"], "token": token})
                        if status["paired"]
                        else (ARM, "DELETE", {}),
                    )
                    await self.api(ARM, "PUT", base_url=args.mock_arm_url, token="")
                    paired = await self.api(STATUS)
                    check(
                        paired["catalog"]["revision"] == self.bridge.revision
                        and paired["catalog"]["last_sync_ok"],
                        "Mock catalog not confirmed",
                    )
                armed = not self.observe
                await self.player.enable()
                await self.scenarios()
            finally:
                if restore:
                    restore.insert(0, (SLEEP, "POST", {}))
                    if armed:
                        restore.insert(0, (STOP, "POST", {}))
                    try:
                        await self.player.restore()
                    except Exception as exc:
                        self.errors.append(f"Speaker restore failed {exc}")
                    for path, method, body in restore:
                        try:
                            await self.api(path, method, **body)
                        except Exception as exc:
                            self.errors.append(f"Restore {path} failed {exc}")
                    try:
                        # Do not overwrite site-specific thresholds with a preset on every run.
                        if (await self.api(PROFILE))["profile"] != saved[PROFILE][
                            "profile"
                        ]:
                            await self.api(
                                PROFILE, "PATCH", profile=saved[PROFILE]["profile"]
                            )
                        for path, field in [
                            (SETTINGS, "asr_language"),
                            (WAKE, "phrases"),
                            (DIALOGUE, "enabled"),
                            (PROFILE, "profile"),
                        ]:
                            check(
                                (await self.api(path))[field] == saved[path][field],
                                f"Not restored {field}",
                            )
                        final = await self.api(STATUS)
                        check(final["conv_state"] == "sleeping", "Still awake")
                        for field in ("base_url", "paired", "has_token"):
                            check(
                                final[field] == status[field],
                                f"Pairing changed {field}",
                            )
                    except Exception as exc:
                        self.errors.append(f"Restore verification failed {exc}")
                self.reader.cancel()
                await asyncio.gather(self.reader, return_exceptions=True)
                if self.bridge.runner:
                    await self.bridge.runner.cleanup()


async def run(args, player=None):
    token = os.environ.get("OVS_CONTROL_API_KEY")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    async with aiohttp.ClientSession(
        headers=headers, timeout=aiohttp.ClientTimeout(total=12)
    ) as http:
        suite = Suite(args, player or Player(args.clips_dir, args.volume), http)
        try:
            await suite.run()
        except (Exception, asyncio.CancelledError) as exc:
            suite.errors.append(f"{suite.current} {type(exc).__name__} {exc}")
    for case in suite.results:
        print(f"{case['case']:20} PASS", case.get("latency_s", ""))
    for error in suite.errors:
        print("FAIL", error)
    if args.json_out:
        args.json_out.write_text(
            json.dumps(
                {
                    "results": suite.results,
                    "errors": suite.errors,
                    "timeline": suite.events,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    return int(bool(suite.errors))


def parse_bind(value):
    addr = urlsplit("//" + value)
    if (
        not addr.hostname
        or not addr.port
        or addr.username is not None
        or addr.path
        or addr.query
        or addr.fragment
    ):
        raise argparse.ArgumentTypeError("Expected HOST:PORT")
    return addr.hostname, addr.port


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--director-url", required=True)
    parser.add_argument(
        "--scenario",
        choices=["all", "dialogue", "actions"],
        default="all",
        help="Dialogue always uses observe protection. Actions in observe only checks wake and STOP.",
    )
    parser.add_argument("--clips-dir", type=Path, default=Path("gpd-clips"))
    parser.add_argument(
        "--arm-mode", choices=["observe", "mock", "live"], default="observe"
    )
    parser.add_argument("--mock-arm-url", default="http://127.0.0.1:18555")
    parser.add_argument(
        "--confirm-clear-table",
        action="store_true",
        help="Confirm clear table and human at the physical e-stop",
    )
    parser.add_argument(
        "--mock-arm-bind",
        type=parse_bind,
        metavar="HOST:PORT",
        help="Local mock listener, defaults to the advertised URL host and port",
    )
    parser.add_argument(
        "--volume",
        type=int,
        default=85,
        help="Playback volume in percent (1-100, default 85)",
    )
    parser.add_argument(
        "--expect-doa",
        action="store_true",
        help="Require fresh XVF3800 direction samples",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args(argv)
    if not 1 <= args.volume <= 100:
        parser.error("--volume must be between 1 and 100")
    args.mock_arm_url = args.mock_arm_url.rstrip("/")
    if args.arm_mode == "live" and not args.confirm_clear_table:
        parser.error("live requires --confirm-clear-table and a human at the e-stop")
    return args


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run(parse())))
