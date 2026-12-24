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
            ["-ngl 99", "--flash-attn on", "--jinja", "--reasoning off", "--min-p 0.0", "--host 127.0.0.1"],
        ),
        (
            "rk",
            {"MINICPM5_CPU_AFFINITY": "4-7", "MINICPM5_THREADS": "4"},
            ["-ngl 0", "-t 4", "--jinja", "--reasoning off", "--min-p 0.0", "--host 127.0.0.1"],
        ),
    ],
)
def test_launcher_script_dry_run_flags(platform, extra_env, expected_tokens):
    env = {**os.environ, "MINICPM5_DRY_RUN": "1", "MINICPM5_PLATFORM": platform, **extra_env}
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


@pytest.mark.parametrize("compose_path", [JETSON_COMPOSE, RK_COMPOSE])
def test_minicpm5_sidecar_composes_pin_model_and_default_loopback(compose_path: Path):
    data = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    svc = data["services"]["minicpm5-llm"]
    env = svc["environment"]

    assert svc["network_mode"] == "host"
    assert svc["stop_grace_period"] == "15s"
    assert "healthcheck" in svc
    assert PINNED_HF_REVISION in str(env["MINICPM5_HF_REVISION"])
    assert PINNED_MODEL_MD5 in str(env["MINICPM5_MODEL_MD5"])
    assert "127.0.0.1" in str(env["MINICPM5_HOST"])
    assert "0.0" in str(env["MINICPM5_MIN_P"])


def test_rk_compose_pins_big_cores_and_reuses_rk_image():
    data = yaml.safe_load(RK_COMPOSE.read_text(encoding="utf-8"))
    svc = data["services"]["minicpm5-llm"]
    assert svc["cpuset"] == "${MINICPM5_CPUSET:-4-7}"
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
