from __future__ import annotations

from pathlib import Path

from ovs_agent.config import load_config


CONFIG = Path(__file__).parents[1] / "ovs_agent" / "apps" / "conversation" / "config.yaml"


def test_conversation_template_keeps_defaults_without_language_env(monkeypatch):
    monkeypatch.delenv("ASR_LANGUAGE", raising=False)
    monkeypatch.delenv("TTS_LANGUAGE", raising=False)
    cfg = load_config(CONFIG)
    assert cfg.slv_config["asr_language"] == "auto"
    assert cfg.slv_config["tts_language"] == "zh"


def test_conversation_template_expands_profile_languages(monkeypatch):
    monkeypatch.setenv("ASR_LANGUAGE", "ja")
    monkeypatch.setenv("TTS_LANGUAGE", "de")
    cfg = load_config(CONFIG)
    assert cfg.slv_config["asr_language"] == "ja"
    assert cfg.slv_config["tts_language"] == "de"
