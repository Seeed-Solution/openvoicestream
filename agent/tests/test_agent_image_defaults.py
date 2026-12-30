"""Regression guards for image-level defaults that are not app presets."""

from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "dockerfile",
    [
        Path(__file__).parents[1] / "Dockerfile",
        Path(__file__).parents[2] / "deploy/docker/Dockerfile.rk.agent",
    ],
)
def test_agent_images_do_not_enable_server_loop(dockerfile: Path):
    text = dockerfile.read_text(encoding="utf-8")
    assert "OVS_AGENT_SERVER_LOOP=1" not in text
    assert "OVS_AGENT_SERVER_LOOP=0" in text


def test_rk_agent_image_checks_installed_console_and_audio_dependencies():
    repo = Path(__file__).parents[2]
    text = (repo / "deploy/docker/Dockerfile.rk.agent").read_text()
    assert "COPY agent/ovs_agent" in text
    assert "2>/dev/null; :" not in text
    for dependency in ("aiohttp", "httpx", "openai", "numpy", "websockets", "sounddevice",
                       "onnxruntime", "silero-vad", "libportaudio2", "libasound2-plugins"):
        assert dependency in text
    smoke = text.split("RUN python3 - <<'PY'")[1].split("\nPY\n")[0]
    # Reuse the build check verbatim in the offline suite.
    exec(compile(smoke, "Dockerfile.rk.agent", "exec"), {})
