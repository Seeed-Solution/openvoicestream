"""Unit tests for optional MiniCPM5-2B Jetson & RK presets and deployment files."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest
import yaml

from ovs_agent.config import load_config
from ovs_agent.llm.openai_compat import OpenAICompatBackend

REPO_ROOT = Path(__file__).resolve().parents[2]
MINICPM5_PRESET = REPO_ROOT / "deploy" / "conversation" / "agent-config.minicpm5-2b.yaml"
DEFAULT_CONFIG = REPO_ROOT / "deploy" / "conversation" / "agent-config.yaml"
LAUNCHER_SCRIPT = REPO_ROOT / "deploy" / "scripts" / "run-minicpm5-llama-server.sh"
JETSON_COMPOSE = REPO_ROOT / "deploy" / "docker-compose.minicpm5-jetson.yml"
RK_COMPOSE = REPO_ROOT / "deploy" / "docker-compose.minicpm5-rk.yml"

PINNED_HF_REVISION = "8ad02b786ab81e33d465e1c80562640c55ab2877"
PINNED_MODEL_MD5 = "992b33f05c29648987c63e9376c88047"
PINNED_Q4_0_BF16_MD5 = "aff3ec50f4e512bd4f6e88e4a214e3e4"
PINNED_Q4_0_F16_MD5 = "701dd383c95963dac593170e53d4374c"


def test_minicpm5_preset_loads_cleanly_without_unknown_keys(monkeypatch):
    for var in (
        "LLM_BACKEND",
        "LLM_BASE_URL",
        "LLM_API_KEY",
        "LLM_MODEL",
        "SYSTEM_PROMPT",
        "OVS_SLV_URL",
    ):
        monkeypatch.delenv(var, raising=False)

    cfg = load_config(MINICPM5_PRESET)

    assert cfg.llm_backend == "openai_compat"
    assert cfg.llm_base_url == "http://127.0.0.1:8000/v1"
    assert cfg.llm_model == "MiniCPM5-2B"
    assert cfg.llm_enable_thinking is False
    assert cfg.metadata.get("llm_preset") == "minicpm5-2b-gguf"


def test_default_conversation_config_is_not_switched_to_minicpm5(monkeypatch):
    for var in ("LLM_BACKEND", "LLM_BASE_URL", "LLM_MODEL"):
        monkeypatch.delenv(var, raising=False)

    cfg = load_config(DEFAULT_CONFIG)

    assert cfg.llm_model != "MiniCPM5-2B"


@pytest.mark.parametrize(
    ("platform", "extra_env", "expected_tokens"),
    [
        (
            "jetson",
            {},
            ["-ngl 99", "--flash-attn on", "MiniCPM5-2B-Q4_K_M.gguf", "--jinja", "--reasoning off", "--min-p 0.0", "--host 127.0.0.1"],
        ),
        (
            "rk",
            {"MINICPM5_CPU_AFFINITY": "0-7", "MINICPM5_THREADS": "4"},
            ["-ngl 0", "-t 4", "MiniCPM5-2B-Q4_0.gguf", "--jinja", "--reasoning off", "--min-p 0.0", "--host 127.0.0.1"],
        ),
        (
            "rk",
            {"MINICPM5_QUANT": "Q4_K_M", "MINICPM5_THREADS": "4"},
            ["-ngl 0", "-t 4", "MiniCPM5-2B-Q4_K_M.gguf", "--jinja", "--reasoning off", "--min-p 0.0"],
        ),
    ],
)
def test_launcher_script_dry_run_flags(platform, extra_env, expected_tokens):
    env = {**os.environ, "MINICPM5_DRY_RUN": "1", "MINICPM5_PLATFORM": platform, **extra_env}
    for k in ("MINICPM5_QUANT", "MINICPM5_MODEL_FILE", "MINICPM5_MODEL_PATH"):
        if k not in extra_env:
            env.pop(k, None)
    proc = subprocess.run(
        ["bash", str(LAUNCHER_SCRIPT)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    out = proc.stdout.strip()
    for token in expected_tokens:
        assert token in out, f"missing {token!r} in {out!r}"


def test_launcher_script_strict_md5_and_path_conflict_rejections(tmp_path):
    # 1. Custom file/path with VERIFY_MD5=1 and no MD5 MUST fail.
    env_custom = {
        **os.environ,
        "MINICPM5_PLATFORM": "rk",
        "MINICPM5_MODEL_PATH": "/etc/hosts",
        "MINICPM5_MODEL_FILE": "custom.gguf",
        "MINICPM5_VERIFY_MD5": "1",
        "MINICPM5_LLAMA_SERVER_BIN": "/bin/true",
    }
    env_custom.pop("MINICPM5_MODEL_MD5", None)
    env_custom.pop("MINICPM5_QUANT", None)
    p1 = subprocess.run(
        ["bash", str(LAUNCHER_SCRIPT)], env=env_custom, capture_output=True, text=True, check=False
    )
    assert p1.returncode == 1 and "requires MINICPM5_MODEL_MD5" in p1.stderr

    # 2. MINICPM5_QUANT conflicting with basename(MINICPM5_MODEL_PATH) MUST fail (Minor 1).
    env_path_conflict = {
        **os.environ,
        "MINICPM5_DRY_RUN": "1",
        "MINICPM5_PLATFORM": "rk",
        "MINICPM5_QUANT": "Q4_0",
        "MINICPM5_MODEL_PATH": "/opt/models/MiniCPM5-2B-Q4_K_M.gguf",
    }
    env_path_conflict.pop("MINICPM5_MODEL_FILE", None)
    p2 = subprocess.run(
        ["bash", str(LAUNCHER_SCRIPT)], env=env_path_conflict, capture_output=True, text=True, check=False
    )
    assert p2.returncode == 2 and "conflicts with MINICPM5_MODEL_PATH" in p2.stderr

    # 3. Missing md5sum AND md5 in PATH with VERIFY_MD5=1 MUST fail (Minor 1).
    dummy = tmp_path / "MiniCPM5-2B-Q4_0.gguf"
    dummy.write_bytes(b"fake")
    minimal_bin = tmp_path / "bin"
    minimal_bin.mkdir()
    for tool in ("basename", "dirname", "awk"):
        for src_dir in ("/usr/bin", "/bin"):
            cand = Path(src_dir) / tool
            if cand.exists():
                (minimal_bin / tool).symlink_to(cand)
                break
    env_nomd5 = {
        "PATH": str(minimal_bin),
        "MINICPM5_PLATFORM": "rk",
        "MINICPM5_MODEL_PATH": str(dummy),
        "MINICPM5_VERIFY_MD5": "1",
        "MINICPM5_LLAMA_SERVER_BIN": "/bin/true",
    }
    p3 = subprocess.run(
        ["/bin/bash", str(LAUNCHER_SCRIPT)], env=env_nomd5, capture_output=True, text=True, check=False
    )
    assert p3.returncode == 1 and "requires md5sum or md5" in p3.stderr

    # 4. Upstream openbmb/MiniCPM5-2B-GGUF override + Q4_0 refuses guaranteed 404.
    env_404 = {
        **os.environ,
        "MINICPM5_PLATFORM": "rk",
        "MINICPM5_QUANT": "Q4_0",
        "MINICPM5_HF_REPO": "openbmb/MiniCPM5-2B-GGUF",
        "MINICPM5_MODEL_DIR": str(tmp_path / "empty"),
        "MINICPM5_LLAMA_SERVER_BIN": "/bin/true",
    }
    p4 = subprocess.run(
        ["bash", str(LAUNCHER_SCRIPT)], env=env_404, capture_output=True, text=True, check=False
    )
    assert p4.returncode == 1 and "does not publish MiniCPM5-2B-Q4_0.gguf" in p4.stderr


@pytest.mark.parametrize("compose_path", [JETSON_COMPOSE, RK_COMPOSE])
def test_minicpm5_sidecar_composes_pin_model_and_default_loopback(compose_path: Path):
    data = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    svc = data["services"]["minicpm5-llm"]
    env = svc["environment"]

    assert svc["network_mode"] == "host"
    assert svc["stop_grace_period"] == "15s"
    assert "healthcheck" in svc
    if compose_path == JETSON_COMPOSE:
        assert PINNED_HF_REVISION in str(env["MINICPM5_HF_REVISION"])
        assert PINNED_MODEL_MD5 in str(env["MINICPM5_MODEL_MD5"])
    else:
        assert env["MINICPM5_QUANT"] == "${MINICPM5_QUANT:-}"
        assert env["MINICPM5_HF_REPO"] == "${MINICPM5_HF_REPO:-}"
        launcher_text = LAUNCHER_SCRIPT.read_text(encoding="utf-8")
        assert "harvestsu/seeed-local-voice-rk-artifacts" in launcher_text
        assert "rk3588/minicpm5-2b" in launcher_text
        assert PINNED_MODEL_MD5 in launcher_text
        assert PINNED_Q4_0_BF16_MD5 in launcher_text
        assert PINNED_Q4_0_F16_MD5 in launcher_text
    assert "127.0.0.1" in str(env["MINICPM5_HOST"])
    assert "0.0" in str(env["MINICPM5_MIN_P"])


def test_rk_compose_uses_all_cores_with_4_threads_and_reuses_rk_image():
    data = yaml.safe_load(RK_COMPOSE.read_text(encoding="utf-8"))
    svc = data["services"]["minicpm5-llm"]
    assert svc["cpuset"] == "${MINICPM5_CPUSET:-0-7}"
    assert svc["environment"]["MINICPM5_THREADS"] == "${MINICPM5_THREADS:-4}"
    assert svc["environment"]["MINICPM5_PLATFORM"] == "rk"
    assert "openvoicestream:rk-slim" in svc["image"]


def test_dockerignore_allows_minicpm5_launcher_and_jetson_build_args_match():
    dockerignore = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert "!deploy/scripts/" in dockerignore
    assert "!deploy/scripts/run-minicpm5-llama-server.sh" in dockerignore

    dockerfile = (REPO_ROOT / "deploy" / "docker" / "Dockerfile.jetson.minicpm5").read_text(
        encoding="utf-8"
    )
    compose = yaml.safe_load(JETSON_COMPOSE.read_text(encoding="utf-8"))
    svc = compose["services"]["minicpm5-llm"]
    build_args = svc["build"]["args"]
    for arg_name in build_args:
        assert f"ARG {arg_name}=" in dockerfile, f"missing ARG {arg_name} in Dockerfile.jetson.minicpm5"
    # JetPack nvidia-container-runtime CSV mode only mounts /dev/nvmap and Tegra GPU nodes
    # when NVIDIA_VISIBLE_DEVICES is set; without it llama-server silently falls back to CPU.
    assert "ENV NVIDIA_VISIBLE_DEVICES=all" in dockerfile
    assert "NVIDIA_VISIBLE_DEVICES" in svc["environment"]
    assert "NVIDIA_DRIVER_CAPABILITIES" in svc["environment"]


@pytest.mark.asyncio
async def test_openai_compat_streams_minicpm5_tool_call_deltas(monkeypatch):
    """Verify OpenAICompatBackend assembles llama-server MiniCPM5 SSE tool_calls."""

    async def _fake_stream():
        yield SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content=None,
                        tool_calls=[
                            SimpleNamespace(
                                index=0,
                                id="call_minicpm5_1",
                                function=SimpleNamespace(name="turn_on", arguments='{"device":'),
                            )
                        ],
                    ),
                    finish_reason=None,
                )
            ]
        )
        yield SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content=None,
                        tool_calls=[
                            SimpleNamespace(
                                index=0,
                                id=None,
                                function=SimpleNamespace(name=None, arguments='"客厅灯"}'),
                            )
                        ],
                    ),
                    finish_reason=None,
                )
            ]
        )
        yield SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(content=None, tool_calls=None),
                    finish_reason="tool_calls",
                )
            ]
        )

    captured: dict = {}

    async def _fake_create(**kwargs):
        captured.update(kwargs)
        return _fake_stream()

    backend = OpenAICompatBackend(
        base_url="http://127.0.0.1:8000/v1",
        api_key="EMPTY",
        model="MiniCPM5-2B",
    )
    monkeypatch.setattr(backend.client.chat.completions, "create", _fake_create)

    events = [
        ev
        async for ev in backend.stream_events(
            [{"role": "user", "content": "把客厅灯打开"}],
            extra_body={"enable_thinking": False},
        )
    ]

    assert captured["model"] == "MiniCPM5-2B"
    assert captured["extra_body"] == {"enable_thinking": False}
    deltas = [e for e in events if e.kind == "tool_call_delta"]
    assert len(deltas) == 2
    assert deltas[0].tool_call_id == "call_minicpm5_1"
    assert deltas[0].name == "turn_on"
    assert "".join(d.arguments or "" for d in deltas) == '{"device":"客厅灯"}'
    assert events[-1].kind == "finish"
    assert events[-1].finish_reason == "tool_calls"


@pytest.mark.asyncio
async def test_openai_compat_shielded_close_survives_repeated_cancel_and_propagates(
    monkeypatch,
):
    """Major 6: repeated CancelledError during suspended response.close()
    still completes close() and propagates CancelledError outward."""
    import asyncio
    from contextlib import aclosing

    close_entered, release_close = asyncio.Event(), asyncio.Event()
    close_finished = False

    class _SlowCloseStream:
        def __aiter__(self):
            return self

        async def __anext__(self):
            return SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content="你好", tool_calls=None), finish_reason=None)]
            )

        async def close(self):
            nonlocal close_finished
            close_entered.set()
            await release_close.wait()
            close_finished = True

    async def _fake_create(**kwargs):
        return _SlowCloseStream()

    backend = OpenAICompatBackend("http://127.0.0.1:8000/v1", "EMPTY", "MiniCPM5-2B")
    monkeypatch.setattr(backend.client.chat.completions, "create", _fake_create)

    async def _consume():
        async with aclosing(backend.stream_events([{"role": "user", "content": "hi"}])) as s:
            async for ev in s:
                assert ev.kind == "text"
                await asyncio.sleep(10)

    task = asyncio.create_task(_consume())
    await asyncio.sleep(0.01)
    task.cancel()
    await asyncio.wait_for(close_entered.wait(), timeout=2.0)
    task.cancel()
    await asyncio.sleep(0.01)
    assert not close_finished
    task.cancel()
    await asyncio.sleep(0.01)
    release_close.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert close_finished is True

    # Major 3: synchronous close() raising Exception must NOT mask CancelledError.
    class _SyncErrorCloseStream(_SlowCloseStream):
        def close(self):
            raise RuntimeError("sync close boom")

    async def _fake_create_sync(**kwargs):
        return _SyncErrorCloseStream()

    monkeypatch.setattr(backend.client.chat.completions, "create", _fake_create_sync)

    async def _consume_sync():
        async with aclosing(backend.stream_events([{"role": "user", "content": "hi"}])) as s:
            async for _ in s:
                await asyncio.sleep(10)

    t2 = asyncio.create_task(_consume_sync())
    await asyncio.sleep(0.01)
    t2.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t2

    # Major 4: CancelledError during response.close() must NOT mask outer RuntimeError("boom").
    close_entered2, release_close2 = asyncio.Event(), asyncio.Event()
    close_done2 = False

    class _BoomThenSlowCloseStream:
        def __aiter__(self):
            return self

        async def __anext__(self):
            raise RuntimeError("boom")

        async def close(self):
            nonlocal close_done2
            close_entered2.set()
            await release_close2.wait()
            close_done2 = True

    async def _fake_create_boom(**kwargs):
        return _BoomThenSlowCloseStream()

    monkeypatch.setattr(backend.client.chat.completions, "create", _fake_create_boom)

    async def _consume_boom():
        async with aclosing(backend.stream_events([{"role": "user", "content": "hi"}])) as s:
            async for _ in s:
                pass

    t3 = asyncio.create_task(_consume_boom())
    await asyncio.wait_for(close_entered2.wait(), timeout=2.0)
    t3.cancel()
    await asyncio.sleep(0.01)
    assert not close_done2
    release_close2.set()
    with pytest.raises(RuntimeError, match="boom"):
        await t3
    assert close_done2 is True


@pytest.mark.asyncio
async def test_abort_single_owner_bargein_turn_gen_and_error_reporting():
    """Major 2 + Major 5: per-gen coalesced abort, full _turn_gen guard across
    all side effects, watchdog single abort, and disconnected SLV failure report."""
    import asyncio
    from unittest.mock import AsyncMock
    from ovs_agent.app_base import BaseApp, ConvState
    from ovs_agent.app_mode import ModeContext
    from ovs_agent.event_bus import EventBus
    from ovs_agent.llm.base import LLMEvent
    from ovs_agent.plugins.debug_dashboard import DebugDashboardPlugin
    from ovs_agent.session import Session
    from ovs_agent.slv_client import SLVClient

    def _make_app_and_ctx(abort_fn):
        app = BaseApp.__new__(BaseApp)
        app._turn_gen = 1
        app._abort_owned_tasks = set()
        app._turn_abort_tasks = {}
        app._last_aborted_turn_gen = None
        app._llm_turn_task = None
        for attr in ("_thinking_watchdog_task", "_asr_watchdog_task", "_stall_watchdog_task",
                     "_wake_command_timeout_task", "_bargein_eos_fallback_task", "_playback_drain_task"):
            setattr(app, attr, None)
        app._pending_asr_utterance_text = "stale"
        app._eos_sent_this_turn = False
        app._first_tts_seen = False
        app._sleep_after_assistant_turn = False
        app._in_wake_greeting = False
        app._client_vad = None
        app._state = ConvState.THINKING
        app.config = SimpleNamespace(
            pipeline_mode="always_on", system_prompt="sys", tools_enabled=False,
            llm_enable_thinking=False, llm_first_token_timeout_s=5.0, llm_idle_timeout_s=5.0,
            thinking_timeout_s=0.01,
        )
        app.slv = SimpleNamespace(
            abort=abort_fn, send_text=AsyncMock(), flush_tts=AsyncMock(), reconnect=AsyncMock(),
        )
        app.audio = SimpleNamespace(stop_playback=AsyncMock())
        app._set_state = lambda s: setattr(app, "_state", s)
        app._broadcast = AsyncMock()
        app._broadcast.__self__ = app
        app._readvertise_after_reconnect = AsyncMock()
        app._reset_sleep_timer = lambda: None
        token_sent = asyncio.Event()

        class _SlowLLM:
            async def stream_events(self, messages, **kw):
                yield LLMEvent(kind="text", text="半句")
                token_sent.set()
                await asyncio.sleep(10)

        ctx = ModeContext(
            session=Session(), llm=_SlowLLM(), slv=app.slv,
            audio=app.audio, events=EventBus(), broadcast=app._broadcast, config=app.config,
        )
        return app, ctx, token_sent

    # (a) THINKING dashboard abort: single slv.abort(), watchdog + state reset
    calls_a: list[dict] = []
    app_a, ctx_a, tok_a = _make_app_and_ctx(lambda **kw: (calls_a.append(kw), asyncio.sleep(0))[1])
    app_a._llm_turn_task = asyncio.create_task(ctx_a.run_default_dialogue_turn("hi"))
    await asyncio.wait_for(tok_a.wait(), timeout=2.0)
    wd_a = asyncio.create_task(asyncio.sleep(20))
    app_a._thinking_watchdog_task = wd_a
    plugin = DebugDashboardPlugin.__new__(DebugDashboardPlugin)
    plugin.app = app_a
    resp = await plugin._api_abort(SimpleNamespace())
    await asyncio.sleep(0)
    assert resp.status == 200 and wd_a.cancelled() and app_a._state == ConvState.IDLE and calls_a == [{}]

    # (b) Barge-in sends ONLY ONE slv.abort(keep_asr=True)
    calls_b: list[dict] = []
    app_b, ctx_b, tok_b = _make_app_and_ctx(lambda **kw: (calls_b.append(kw), asyncio.sleep(0))[1])
    app_b._state = ConvState.SPEAKING
    app_b._arm_bargein_eos_fallback = lambda: None
    app_b._llm_turn_task = asyncio.create_task(ctx_b.run_default_dialogue_turn("hi"))
    await asyncio.wait_for(tok_b.wait(), timeout=2.0)
    await app_b._interrupt_current_turn_for_barge_in()
    assert calls_b == [{"keep_asr": True}]

    # (c) Two concurrent gen-1 aborts while gen-2 starts: ZERO side effects on gen-2!
    calls_c: list[dict] = []
    app_c, _, _ = _make_app_and_ctx(lambda **kw: (calls_c.append(kw), asyncio.sleep(0))[1])
    new_wd = asyncio.create_task(asyncio.sleep(20))
    gate = asyncio.Event()

    async def _slow_cancel():
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            # Gen 2 starts while gen 1 LLM unwinds
            app_c._turn_gen = 2
            app_c._state = ConvState.THINKING
            app_c._thinking_watchdog_task = new_wd
            await gate.wait()
            raise

    app_c._llm_turn_task = asyncio.create_task(_slow_cancel())
    await asyncio.sleep(0)
    req1 = asyncio.create_task(app_c.abort_current_turn(reason="stale_1"))
    req2 = asyncio.create_task(app_c.abort_current_turn(reason="stale_2"))
    await asyncio.sleep(0.01)
    gate.set()
    assert await asyncio.gather(req1, req2) == [[], []]
    assert calls_c == [] and app_c.audio.stop_playback.await_count == 0
    assert app_c._state == ConvState.THINKING and not new_wd.cancelled()
    new_wd.cancel()

    # (d) Watchdog + Dashboard concurrent abort coalesce to ONE slv.abort() (not [1, 1])
    calls_w: list[dict] = []
    wd_abort_entered, wd_abort_release = asyncio.Event(), asyncio.Event()

    async def _slow_abort_w(**kw):
        calls_w.append(kw)
        wd_abort_entered.set()
        await wd_abort_release.wait()
        return True

    app_w, ctx_w, tok_w = _make_app_and_ctx(_slow_abort_w)
    app_w._llm_turn_task = asyncio.create_task(ctx_w.run_default_dialogue_turn("hi"))
    await asyncio.wait_for(tok_w.wait(), timeout=2.0)
    wd_runner = asyncio.create_task(app_w._thinking_watchdog())
    await asyncio.wait_for(wd_abort_entered.wait(), timeout=2.0)
    dash_runner = asyncio.create_task(app_w.abort_current_turn(reason="dashboard"))
    await asyncio.sleep(0.01)
    wd_abort_release.set()
    await asyncio.gather(wd_runner, dash_runner)
    assert calls_w == [{}]

    # (d2) Stop-intent cancels via single entry point (no duplicate slv.abort with app_mode)
    calls_s: list[dict] = []
    app_s, ctx_s, tok_s = _make_app_and_ctx(lambda **kw: (calls_s.append(kw), asyncio.sleep(0))[1])
    app_s._llm_turn_task = asyncio.create_task(ctx_s.run_default_dialogue_turn("hi"))
    await asyncio.wait_for(tok_s.wait(), timeout=2.0)
    app_s._is_exit_intent = lambda _t: False
    app_s._is_stop_intent = lambda t: t == "停下"
    app_s._pending_asr_utterance_text = ""
    from ovs_agent.slv_client import ASRFinal
    await app_s._dispatch_one(ASRFinal(text="停下", session_complete=False))
    assert calls_s == [{}]

    # (e) SLVClient._send_lock contention across gen 1 -> gen 2 (deterministic Event handshake):
    # zero stale frames sent & gen 2 _llm_turn_task untouched!
    sent_frames: list[str] = []
    lock_wait_entered = asyncio.Event()

    class _FakeWS:
        async def send(self, data):
            sent_frames.append(data)

    class _SignallingLock(asyncio.Lock):
        async def acquire(self):
            if self.locked():
                lock_wait_entered.set()
            return await super().acquire()

    app_g, _, _ = _make_app_and_ctx(AsyncMock())
    slv_g = SLVClient("ws://127.0.0.1:1/v2v/stream", {})
    slv_g._ws = _FakeWS()
    slv_g._send_lock = _SignallingLock()
    app_g.slv = slv_g
    gen2_llm = asyncio.create_task(asyncio.sleep(10))
    async with slv_g._send_lock:
        t_gen1_abort = asyncio.create_task(app_g.abort_current_turn(reason="gen1_stale"))
        await asyncio.wait_for(lock_wait_entered.wait(), timeout=2.0)
        # Advance to gen 2 only after gen 1 is deterministically queued on _send_lock!
        app_g._turn_gen = 2
        app_g._llm_turn_task = gen2_llm
        app_g._state = ConvState.THINKING
    errs_g = await t_gen1_abort
    assert errs_g == [] and sent_frames == [] and not gen2_llm.cancelled() and app_g._state == ConvState.THINKING
    gen2_llm.cancel()

    # (f) Disconnected SLVClient reports explicit abort send failure (never silent ok)
    app_d, _, _ = _make_app_and_ctx(AsyncMock())
    app_d.slv = SLVClient("ws://127.0.0.1:1/v2v/stream", {})
    errs_d = await app_d.abort_current_turn(reason="dashboard")
    assert any("disconnected" in e for e in errs_d), errs_d

    # (g) Default no-farewell exit_intent -> sleep (while playing!) emits ONLY 1 slv.abort()
    calls_e: list[dict] = []
    app_e, ctx_e, tok_e = _make_app_and_ctx(lambda **kw: (calls_e.append(kw), asyncio.sleep(0))[1])
    app_e.audio.is_playing = True
    app_e._sleep_task = None
    app_e._barge_in_enabled = lambda: True
    app_e._server_loop_enabled = lambda: False
    app_e._is_exit_intent = lambda t: t == "退下"
    app_e._is_stop_intent = lambda _t: False
    app_e._get_exit_reply_text = lambda: ""
    app_e._pending_asr_utterance_text = ""
    app_e._llm_turn_task = asyncio.create_task(ctx_e.run_default_dialogue_turn("hi"))
    await asyncio.wait_for(tok_e.wait(), timeout=2.0)
    await app_e._dispatch_one(ASRFinal(text="退下", session_complete=False))
    assert calls_e == [{}] and app_e._state == ConvState.SLEEPING

    # (h) Major 2: partial text + RuntimeError("boom") + outer barge-in during response.close()
    # emits ONLY ONE slv.abort(keep_asr=True) (no keep_asr=False race from except Exception)
    calls_m2: list[dict] = []
    m2_close_entered, m2_close_release = asyncio.Event(), asyncio.Event()

    class _PartialThenBoomStream:
        def __init__(self):
            self._step = 0
        def __aiter__(self):
            return self
        async def __anext__(self):
            if self._step == 0:
                self._step = 1
                return SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content="半句", tool_calls=None), finish_reason=None)]
                )
            raise RuntimeError("boom")
        async def close(self):
            m2_close_entered.set()
            await m2_close_release.wait()

    app_m2, _, _ = _make_app_and_ctx(lambda **kw: (calls_m2.append(kw), asyncio.sleep(0))[1])
    app_m2._state = ConvState.SPEAKING
    app_m2._arm_bargein_eos_fallback = lambda: None
    llm_m2 = OpenAICompatBackend("http://127.0.0.1:8000/v1", "EMPTY", "MiniCPM5-2B")
    async def _create_m2(**kw):
        return _PartialThenBoomStream()
    llm_m2.client.chat.completions.create = _create_m2
    ctx_m2 = ModeContext(
        session=Session(), llm=llm_m2, slv=app_m2.slv,
        audio=app_m2.audio, events=EventBus(), broadcast=app_m2._broadcast, config=app_m2.config,
    )
    app_m2._llm_turn_task = asyncio.create_task(ctx_m2.run_default_dialogue_turn("hi"))
    await asyncio.wait_for(m2_close_entered.wait(), timeout=2.0)
    app_m2.slv.send_text.assert_awaited_once_with("半句")
    barge_task = asyncio.create_task(app_m2._interrupt_current_turn_for_barge_in())
    while app_m2._llm_turn_task not in app_m2._abort_owned_tasks:
        await asyncio.sleep(0)
    m2_close_release.set()
    await barge_task
    assert calls_m2 == [{"keep_asr": True}]
    assert not app_m2._llm_turn_task.cancelled()
    assert isinstance(app_m2._llm_turn_task.exception(), RuntimeError)
    assert str(app_m2._llm_turn_task.exception()) == "boom"


@pytest.mark.asyncio
async def test_warmup_timeout_sanitizes_non_finite_values(monkeypatch):
    """Minor 3: non-finite / non-positive OVS_LLM_WARMUP_TIMEOUT_S falls back to 45.0s."""
    import asyncio

    captured_timeouts: list[float] = []
    orig_wait_for = asyncio.wait_for

    async def _spy_wait_for(coro, timeout=None):
        captured_timeouts.append(timeout)
        return await orig_wait_for(coro, timeout=timeout)

    async def _empty_stream(*args, **kwargs):
        if False:
            yield None

    backend = OpenAICompatBackend("http://127.0.0.1:8000/v1", "EMPTY", "MiniCPM5-2B")
    monkeypatch.setattr(backend, "_do_stream", _empty_stream)
    monkeypatch.setattr(asyncio, "wait_for", _spy_wait_for)
    for bad in ("inf", "nan", "-5", "0"):
        monkeypatch.setenv("OVS_LLM_WARMUP_TIMEOUT_S", bad)
        res = await backend.warmup(timeout_s=None)
        assert res["graph_warmed"] is True
    assert captured_timeouts == [45.0, 45.0, 45.0, 45.0]
