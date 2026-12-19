from __future__ import annotations

import json
from pathlib import Path

from server.core.tts_speakers import available_speakers, speaker_kwargs_for_id


ROOT = Path(__file__).parents[2]
PROFILE = ROOT / "configs" / "profiles" / "rk3576-supertonic3.json"
PROFILE_3588 = ROOT / "configs" / "profiles" / "rk3588-supertonic3.json"


def test_supertonic_profile_keeps_qwen_asr_and_serial_npu_policy():
    profile = json.loads(PROFILE.read_text(encoding="utf-8"))
    assert profile["tts_backend"] == "rk.supertonic3"
    assert profile["asr_backend"] == "rk.asr"
    assert profile["asr_model_id"] == "qwen3-asr"
    assert profile["execution_policy"] == {"mode": "serialized", "shared_resource": "npu"}
    assert profile["tts_model_id"] == "supertonic3-rk3576"
    assert profile["env"]["TTS_SUPERTONIC_MODEL_DIR"].endswith("/supertonic3")
    assert profile["env"]["RK_ENSURE_MATCHA_RESOURCES"] == "0"
    assert "MATCHA_MODEL" not in profile["env"]
    assert "VOCOS_MODEL" not in profile["env"]


def test_supertonic_speaker_presets_are_stable():
    speakers = available_speakers("supertonic3-rk3576")
    assert [(item["id"], item["label"]) for item in speakers] == [(0, "F1"), (1, "M3")]
    assert speaker_kwargs_for_id(0, "supertonic3-rk3576") == {"speaker_id": 0, "speaker": "F1"}
    assert speaker_kwargs_for_id(1, "supertonic3-rk3576") == {"speaker_id": 1, "speaker": "M3"}
    # The shared registry preserves its legacy numeric fallback for unknown IDs.
    # The Supertonic backend validates the resulting voice before synthesis.


def test_rk3588_supertonic_profile_uses_existing_asr_and_separate_model_dir():
    profile = json.loads(PROFILE_3588.read_text(encoding="utf-8"))
    assert profile["tts_backend"] == "rk.supertonic3"
    assert profile["asr_model_id"] == "qwen3-asr"
    assert profile["env"]["RK_PLATFORM"] == "rk3588"
    assert profile["env"]["RK_ARTIFACT_SET"] == "rk3588-supertonic3-2026-12-14"
    assert profile["env"]["TTS_SUPERTONIC_MODEL_DIR"] == "/opt/tts/models/supertonic3-rk3588"
    assert profile["tts_model_id"] == "supertonic3-rk3588"
    assert "MATCHA_MODEL" not in profile["env"]
    assert [(item["id"], item["label"]) for item in available_speakers("supertonic3-rk3588")] == [(0, "F1"), (1, "M3")]
