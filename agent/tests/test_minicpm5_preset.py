"""Unit tests for the optional MiniCPM5-2B conversation preset."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from ovs_agent.config import load_config
from ovs_agent.llm.openai_compat import OpenAICompatBackend

REPO_ROOT = Path(__file__).resolve().parents[2]
MINICPM5_PRESET = REPO_ROOT / "deploy" / "conversation" / "agent-config.minicpm5-2b.yaml"
DEFAULT_CONFIG = REPO_ROOT / "deploy" / "conversation" / "agent-config.yaml"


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
