"""Contract checks for the opt-in Supertonic RK3576 artifact set."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "deploy/artifacts/rk_manifest.json"


def _manifest():
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def test_supertonic_profile_points_at_supertonic_set():
    profile = json.loads(
        (ROOT / "configs/profiles/rk3576-supertonic3.json").read_text(encoding="utf-8")
    )
    assert profile["env"]["RK_ARTIFACT_SET"] == "rk3576-supertonic3-2026-12-14"
    assert profile["tts_backend"] == "rk.supertonic3"


@pytest.mark.parametrize(
    ("soc", "set_name", "sha_name"),
    [
        ("rk3576", "rk3576-supertonic3-2026-12-14", "supertonic3-rk3576.sha256"),
        ("rk3588", "rk3588-supertonic3-2026-12-14", "supertonic3-rk3588.sha256"),
    ],
)
def test_supertonic_sets_preserve_asr_contract_and_tts_checksums(soc, set_name, sha_name):
    sets = _manifest()["artifact_sets"]
    selected = sets[set_name]
    base = sets[f"{soc}-multilang-2026-05-17"]
    assert selected["soc"] == soc
    assert {
        key: value
        for key, value in selected["runtime_contract"]["env"].items()
        if key.startswith("ASR_") or key.startswith("QWEN3_")
    } == {
        key: value
        for key, value in base["runtime_contract"]["env"].items()
        if key.startswith("ASR_") or key.startswith("QWEN3_")
    }
    selected_asr = [item for item in selected["files"] if "/asr/" in item["path"]]
    base_asr = [item for item in base["files"] if "/asr/" in item["path"]]
    assert selected_asr == base_asr

    checksum_file = ROOT / "deploy/artifacts" / sha_name
    expected = {
        line.split(None, 1)[1].strip(): line.split(None, 1)[0]
        for line in checksum_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    profile = json.loads(
        (ROOT / "configs/profiles" / f"{soc}-supertonic3.json").read_text(encoding="utf-8")
    )
    model_root = profile["env"]["TTS_SUPERTONIC_MODEL_DIR"].lstrip("/")
    tts = [item for item in selected["files"] if item["path"].startswith(model_root + "/")]
    assert len(tts) == 16
    assert {
        item["path"][len(model_root) + 1 :] for item in tts
    } == set(expected)
    for item in tts:
        relative = item["path"][len(model_root) + 1 :]
        assert relative in expected
        assert item["sha256"] == expected[relative]
        assert item["source_path"] == f"{soc}/opt/tts/models/supertonic3/{relative}"
    assert profile["env"]["RK_ENSURE_MATCHA_RESOURCES"] == "0"


def test_compose_empty_overrides_load_profiles_and_contracts():
    """Compose defaults stay explicit while empty overrides defer to profiles."""
    expected_images = {
        "deploy/docker-compose.rk.yml": "${SPEECH_IMAGE:-sensecraft-missionpack.seeed.cn/solution/seeed-local-voice:rk-20261219-unified}",
        "deploy/docker-compose.rk3588.yml": "${SPEECH_IMAGE:-sensecraft-missionpack.seeed.cn/solution/seeed-local-voice:rk-20261219-unified}",
        "deploy/docker-compose.rk3588-ha.yml": "${VOICE_IMAGE:-sensecraft-missionpack.seeed.cn/solution/seeed-local-voice:rk-20261219-unified}",
    }
    for compose_path, image in expected_images.items():
        compose = (ROOT / compose_path).read_text(encoding="utf-8")
        assert image in compose
        assert "TTS_BACKEND=${TTS_BACKEND:-}" in compose
        assert "RK_ARTIFACT_SET=${RK_ARTIFACT_SET:-}" in compose
        assert "RK_ARTIFACT_AUTO_DOWNLOAD=${RK_ARTIFACT_AUTO_DOWNLOAD:-}" in compose
        assert "RK_ARTIFACT_MANIFEST=${RK_ARTIFACT_MANIFEST:-" in compose
        assert "HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}" in compose
        assert "OVS_PROFILE=${OVS_PROFILE:-" in compose
        assert "TTS_SUPERTONIC_JA_KANA=${TTS_SUPERTONIC_JA_KANA:-0}" in compose
    probe = """
import json, os
from pathlib import Path
from server.core import profile_loader
from server.core.rk_artifacts import _validate_runtime_contract
root = Path.cwd()
name = os.environ["OVS_PROFILE"]
profile = profile_loader.apply_profile_from_env()
manifest = json.loads((root / "deploy/artifacts/rk_manifest.json").read_text())
spec = manifest["artifact_sets"][profile["env"]["RK_ARTIFACT_SET"]]
_validate_runtime_contract(spec)
print(json.dumps({"name": profile["name"], "set": os.environ.get("RK_ARTIFACT_SET"),
                  "backend": os.environ.get("TTS_BACKEND", ""),
                  "profile_tts": profile["tts_backend"],
                  "auto": os.environ.get("RK_ARTIFACT_AUTO_DOWNLOAD", "")}, ensure_ascii=False))
"""
    expected = {
        "rk3576-default": ("matcha_rknn", "rk.tts"),
        "rk3576-piper": ("piper_rknn", "rk.tts"),
        "rk3576-supertonic3": ("", "rk.supertonic3"),
        "rk3588-default": ("matcha_rknn", "rk.tts"),
        "rk3588-supertonic3": ("", "rk.supertonic3"),
    }
    for name in expected:
        env = os.environ.copy()
        env.update({"OVS_PROFILE": name, "TTS_BACKEND": "", "RK_ARTIFACT_SET": "",
                    "RK_ARTIFACT_AUTO_DOWNLOAD": ""})
        env.pop("OVS_PROFILE_JSON", None)
        result = subprocess.run(
            [sys.executable, "-c", probe], cwd=ROOT, env=env,
            check=True, capture_output=True, text=True,
        )
        observed = json.loads(result.stdout.strip().splitlines()[-1])
        assert observed["name"] == name
        assert observed["set"] == json.loads(
            (ROOT / "configs/profiles" / f"{name}.json").read_text()
        )["env"]["RK_ARTIFACT_SET"]
        assert (observed["backend"], observed["profile_tts"]) == expected[name]
        if name == "rk3576-piper":
            assert observed["auto"] == "0"


def test_profile_injection_with_auto_download_disabled_does_not_read_manifest():
    probe = """
import os
from server.core import profile_loader
from server.core.rk_artifacts import ensure_rk_artifacts
p = profile_loader.apply_profile_from_env()
ensure_rk_artifacts()
print(p["name"], p["env"]["RK_ARTIFACT_SET"])
"""
    for name in ("rk3576-supertonic3", "rk3588-supertonic3"):
        env = os.environ.copy()
        env.update({
            "OVS_PROFILE": name,
            "RK_ARTIFACT_AUTO_DOWNLOAD": "0",
            "RK_ARTIFACT_MANIFEST": "/path/that/must/not/be/read.json",
        })
        env.pop("OVS_PROFILE_JSON", None)
        result = subprocess.run(
            [sys.executable, "-c", probe], cwd=ROOT, env=env,
            check=True, capture_output=True, text=True,
        )
        assert result.stdout.strip().split() == [name, f"{name}-2026-12-14"]


@pytest.mark.parametrize("set_name", [
    "rk3576-supertonic3-2026-12-14",
    "rk3588-supertonic3-2026-12-14",
])
def test_supertonic_contract_rejects_asr_quantization_drift(monkeypatch, set_name):
    from server.core.rk_artifacts import RKArtifactError, _validate_runtime_contract

    spec = _manifest()["artifact_sets"][set_name]
    drift = "w8a8" if spec["runtime_contract"]["env"]["ASR_DECODER_QUANT"] != "w8a8" else "w4a16_g128"
    monkeypatch.setenv("ASR_DECODER_QUANT", drift)
    for key, value in spec["runtime_contract"]["env"].items():
        if key != "ASR_DECODER_QUANT":
            monkeypatch.setenv(key, value)
    with pytest.raises(RKArtifactError, match="ASR_DECODER_QUANT"):
        _validate_runtime_contract(spec)


@pytest.mark.parametrize("set_name", [
    "rk3576-supertonic3-2026-12-14",
    "rk3588-supertonic3-2026-12-14",
])
def test_supertonic_set_has_no_matcha_or_vocos_files(set_name):
    selected = _manifest()["artifact_sets"][set_name]
    assert all("matcha" not in item["path"].lower() for item in selected["files"])
    assert all("vocos" not in item["path"].lower() for item in selected["files"])
