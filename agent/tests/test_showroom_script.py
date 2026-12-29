"""Offline tests for deploy/showroom/showroom.sh using a fake docker binary and spaced paths."""
from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "deploy" / "showroom" / "showroom.sh"


def _make_fake_env(tmp_path: Path) -> dict[str, Path]:
    spaced = tmp_path / "dir with spaces"
    bin_dir = tmp_path / "bin"
    snd_dir = tmp_path / "snd"
    spaced.mkdir()
    bin_dir.mkdir()
    snd_dir.mkdir()

    fake_docker = bin_dir / "docker"
    fake_docker.write_text(
        """#!/usr/bin/env bash
printf '%s\\n' "$*" >> "${FAKE_DOCKER_LOG}"
if [[ "${1:-}" == "compose" && "${2:-}" == "version" ]]; then
  echo "${FAKE_COMPOSE_VERSION:-2.24.4}"
  exit 0
fi
if [[ "${1:-}" == "image" && "${2:-}" == "inspect" ]]; then
  exit "${FAKE_IMAGE_EXISTS:-0}"
fi
if [[ "${1:-}" == "compose" ]]; then
  for arg in "$@"; do
    if [[ "$arg" == "ps" ]]; then
      echo "NAME STATUS"
      echo "showroom-director Up"
      exit 0
    fi
  done
fi
exit 0
""",
        encoding="utf-8",
    )
    fake_docker.chmod(0o755)

    empty_tcp = tmp_path / "tcp_empty"
    empty_tcp.write_text("  sl  local_address rem_address st\n", encoding="utf-8")
    docker_log = tmp_path / "docker.log"
    docker_log.write_text("", encoding="utf-8")

    # Fake chip trees
    j4012 = tmp_path / "chip-j4012"
    rk3576 = tmp_path / "chip-rk3576"
    rk3588 = tmp_path / "chip-rk3588"
    unknown = tmp_path / "chip-unknown"
    for d in (j4012, rk3576, rk3588, unknown):
        d.mkdir()
    (j4012 / "tegra").write_text(
        "# R36 (release), REVISION: 4.3, GCID: 38968081, BOARD: generic, EABI: aarch64\n",
        encoding="utf-8",
    )
    (j4012 / "tegra_r35").write_text(
        "# R35 (release), REVISION: 5.0, GCID: 35550185, BOARD: t186ref, EABI: aarch64\n",
        encoding="utf-8",
    )
    (j4012 / "nvidia_libs").mkdir()
    (j4012 / "tensorrt_py").mkdir()
    (j4012 / "model").write_bytes(b"NVIDIA Orin NX Developer Kit\0")
    (rk3576 / "rknpu").touch()
    (rk3576 / "compat").write_bytes(b"rockchip,rk3576\0")
    (rk3588 / "rknpu").touch()
    (rk3588 / "compat").write_bytes(b"rockchip,rk3588\0")
    (unknown / "model").write_bytes(b"generic board\0")

    arm_env = spaced / "arm showroom.env"
    arm_env.write_text("REBOT_TRIGGER_TOKEN=trg_secret_from_arm_123456\n", encoding="utf-8")

    return {
        "spaced": spaced,
        "docker": fake_docker,
        "log": docker_log,
        "empty_tcp": empty_tcp,
        "snd": snd_dir,
        "arm_env": arm_env,
        "j4012": j4012,
        "rk3576": rk3576,
        "rk3588": rk3588,
        "unknown": unknown,
        "missing": tmp_path / "nonexistent",
    }


def _parse_env(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k] = v
    return out


def test_setup_reachy_defaults_no_reachy_warns_and_preserves_existing(tmp_path: Path) -> None:
    fx = _make_fake_env(tmp_path)
    j_env = fx["spaced"] / "j4012.env"
    env_j = {
        **os.environ,
        "DOCKER_BIN": str(fx["docker"]),
        "FAKE_DOCKER_LOG": str(fx["log"]),
        "PROC_NET_TCP": str(fx["empty_tcp"]),
        "PROC_NET_TCP6": str(fx["empty_tcp"]),
        "SND_DIR": str(fx["snd"]),
        "TEGRA_RELEASE_PATH": str(fx["j4012"] / "tegra"),
        "SHOWROOM_J4012_NVIDIA_LIBS_DIR": str(fx["j4012"] / "nvidia_libs"),
        "SHOWROOM_J4012_TENSORRT_PY_DIR": str(fx["j4012"] / "tensorrt_py"),
        "DEVICE_TREE_MODEL_PATH": str(fx["j4012"] / "model"),
        "DEVICE_TREE_COMPAT_PATH": str(fx["missing"]),
        "CPUINFO_PATH": str(fx["missing"]),
        "RKNPU_PATH": str(fx["missing"]),
    }

    res = subprocess.run(
        [str(SCRIPT), "setup", "--env-file", str(j_env), "--arm-env", str(fx["arm_env"]), "--reachy", "--non-interactive"],
        capture_output=True,
        text=True,
        env=env_j,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "target board: j4012" in res.stdout
    assert stat.S_IMODE(j_env.stat().st_mode) == 0o600
    data = _parse_env(j_env)
    assert data["SHOWROOM_CONFIG"] == "mode-b2.yaml"
    assert data["AUDIO_INPUT_DEVICE"] == '"Reachy Mini Audio"'
    assert data["AUDIO_OUTPUT_DEVICE"] == '"Reachy Mini Audio"'
    assert data["REBOT_TRIGGER_TOKEN"] == "trg_secret_from_arm_123456"
    combined = res.stdout + res.stderr
    assert data["OVS_CONTROL_API_KEY"] == ""
    assert data["REBOT_TRIGGER_TOKEN"] not in combined

    # Re-run setup must not overwrite existing values and keeps chmod 600.
    j_env.write_text(j_env.read_text().replace("OVS_CONTROL_API_KEY=", "OVS_CONTROL_API_KEY=operator-key"))
    j_env.chmod(0o644)
    res2 = subprocess.run(
        [str(SCRIPT), "setup", "--env-file", str(j_env), "--no-reachy", "--non-interactive"],
        capture_output=True,
        text=True,
        env=env_j,
        check=False,
    )
    assert _parse_env(j_env)["OVS_CONTROL_API_KEY"] == "operator-key"
    assert "operator-key" not in res2.stdout + res2.stderr
    assert res2.returncode == 0, res2.stderr
    assert stat.S_IMODE(j_env.stat().st_mode) == 0o600
    assert _parse_env(j_env) == {**data, "OVS_CONTROL_API_KEY": "operator-key"}

    # --no-reachy keeps auto and emits an explicit warning to pin device names.
    a_env = fx["spaced"] / "mode_a.env"
    res_a = subprocess.run(
        [str(SCRIPT), "setup", "--env-file", str(a_env), "--arm-env", str(fx["arm_env"]), "--no-reachy", "--non-interactive"],
        capture_output=True,
        text=True,
        env=env_j,
        check=False,
    )
    assert res_a.returncode == 0, res_a.stderr
    data_a = _parse_env(a_env)
    assert data_a["SHOWROOM_CONFIG"] == "mode-a.yaml"
    assert data_a["AUDIO_INPUT_DEVICE"] == "auto"
    assert data_a["AUDIO_OUTPUT_DEVICE"] == "auto"
    assert "auto" in res_a.stderr and "microphone" in res_a.stderr.lower()


def test_target_detection_compose_selection_and_down_no_volumes(tmp_path: Path) -> None:
    fx = _make_fake_env(tmp_path)
    base_env = {
        **os.environ,
        "DOCKER_BIN": str(fx["docker"]),
        "FAKE_DOCKER_LOG": str(fx["log"]),
        "PROC_NET_TCP": str(fx["empty_tcp"]),
        "PROC_NET_TCP6": str(fx["empty_tcp"]),
        "SND_DIR": str(fx["snd"]),
        "TEGRA_RELEASE_PATH": str(fx["missing"]),
        "DEVICE_TREE_MODEL_PATH": str(fx["missing"]),
        "DEVICE_TREE_COMPAT_PATH": str(fx["missing"]),
        "CPUINFO_PATH": str(fx["missing"]),
        "RKNPU_PATH": str(fx["missing"]),
    }

    # RK3588 and unknown SoC must fail cleanly
    rk3588_res = subprocess.run(
        [str(SCRIPT), "setup", "--env-file", str(fx["spaced"] / "bad.env"), "--non-interactive"],
        env={**base_env, "RKNPU_PATH": str(fx["rk3588"] / "rknpu"), "DEVICE_TREE_COMPAT_PATH": str(fx["rk3588"] / "compat")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert rk3588_res.returncode != 0
    assert "RK3588" in rk3588_res.stderr

    unk_res = subprocess.run(
        [str(SCRIPT), "setup", "--env-file", str(fx["spaced"] / "unk.env"), "--non-interactive"],
        env={**base_env, "DEVICE_TREE_MODEL_PATH": str(fx["unknown"] / "model")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert unk_res.returncode != 0

    # RK3576 missing /opt/rknn-matmul-parallel prints INFO note and does NOT block setup or up
    rk_env = fx["spaced"] / "rk3576.env"
    env_rk = {
        **base_env,
        "RKNPU_PATH": str(fx["rk3576"] / "rknpu"),
        "DEVICE_TREE_COMPAT_PATH": str(fx["rk3576"] / "compat"),
    }
    rk_setup = subprocess.run(
        [str(SCRIPT), "setup", "--env-file", str(rk_env), "--arm-env", str(fx["arm_env"]), "--reachy", "--non-interactive"],
        env=env_rk,
        capture_output=True,
        text=True,
        check=False,
    )
    assert rk_setup.returncode == 0, rk_setup.stderr
    assert "target board: rk3576" in rk_setup.stdout
    assert "rkllm" in rk_setup.stdout and "not used" in rk_setup.stdout.lower()

    fx["log"].write_text("", encoding="utf-8")
    rk_up = subprocess.run(
        [str(SCRIPT), "up", "--target", "rk3576", "--env-file", str(rk_env)],
        env=env_rk,
        capture_output=True,
        text=True,
        check=False,
    )
    assert rk_up.returncode == 0, rk_up.stderr
    rk_log = fx["log"].read_text(encoding="utf-8")
    assert "-p showroom" in rk_log
    assert "docker-compose.rk.yml" in rk_log
    assert "docker-compose.rk3576.yml" in rk_log
    assert "config -q" in rk_log

    # J4012 uses docker-compose.j4012.yml (requires JetPack 6.2 / R36 + host libs)
    fx["log"].write_text("", encoding="utf-8")
    env_j = {
        **base_env,
        "SHOWROOM_TEGRA_RELEASE_FILE": str(fx["j4012"] / "tegra"),
        "SHOWROOM_J4012_NVIDIA_LIBS_DIR": str(fx["j4012"] / "nvidia_libs"),
        "SHOWROOM_J4012_TENSORRT_PY_DIR": str(fx["j4012"] / "tensorrt_py"),
        "DEVICE_TREE_MODEL_PATH": str(fx["j4012"] / "model"),
    }
    j_up = subprocess.run(
        [str(SCRIPT), "up", "--target", "j4012", "--env-file", str(rk_env)],
        env=env_j,
        capture_output=True,
        text=True,
        check=False,
    )
    assert j_up.returncode == 0, j_up.stderr
    assert "docker-compose.j4012.yml" in fx["log"].read_text(encoding="utf-8")

    # down must never pass -v or --volumes
    fx["log"].write_text("", encoding="utf-8")
    down_res = subprocess.run(
        [str(SCRIPT), "down", "--target", "rk3576", "--env-file", str(rk_env)],
        env=env_rk,
        capture_output=True,
        text=True,
        check=False,
    )
    assert down_res.returncode == 0, down_res.stderr
    down_log = fx["log"].read_text(encoding="utf-8")
    assert "down" in down_log
    assert " -v" not in down_log
    assert "--volumes" not in down_log


def test_rk3576_speech_healthcheck_override_and_env_ignored() -> None:
    base = yaml.safe_load((REPO_ROOT / "deploy" / "docker-compose.rk.yml").read_text(encoding="utf-8"))
    override = yaml.safe_load(
        (REPO_ROOT / "deploy" / "showroom" / "docker-compose.rk3576.yml").read_text(encoding="utf-8")
    )
    base_hc = base["services"]["speech"]["healthcheck"]
    over_hc = override["services"]["speech"]["healthcheck"]
    # Override changes only start_period; test/interval/timeout/retries stay inherited from base.
    assert over_hc == {"start_period": "1800s"}
    assert base_hc["test"] == ["CMD", "curl", "-fsS", "http://127.0.0.1:8621/readyz"]
    assert base_hc["interval"] == "30s"
    assert base_hc["timeout"] == "5s"
    assert base_hc["retries"] == 3

    ign = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "check-ignore", "deploy/showroom/.env"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ign.returncode == 0
    dockerignore = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert "deploy/" in dockerignore
    assert not any(line.startswith("!deploy/showroom") for line in dockerignore)


def test_j4012_jetpack_version_and_host_path_preflight(tmp_path: Path) -> None:
    fx = _make_fake_env(tmp_path)
    base_env = {
        **os.environ,
        "DOCKER_BIN": str(fx["docker"]),
        "FAKE_DOCKER_LOG": str(fx["log"]),
        "PROC_NET_TCP": str(fx["empty_tcp"]),
        "PROC_NET_TCP6": str(fx["empty_tcp"]),
        "SND_DIR": str(fx["snd"]),
        "DEVICE_TREE_MODEL_PATH": str(fx["j4012"] / "model"),
        "DEVICE_TREE_COMPAT_PATH": str(fx["missing"]),
        "CPUINFO_PATH": str(fx["missing"]),
        "RKNPU_PATH": str(fx["missing"]),
    }

    # 1. JetPack 5 / L4T R35 must be rejected by both setup and up with clear JetPack 6.2 message.
    env_r35 = {
        **base_env,
        "SHOWROOM_TEGRA_RELEASE_FILE": str(fx["j4012"] / "tegra_r35"),
        "SHOWROOM_J4012_NVIDIA_LIBS_DIR": str(fx["j4012"] / "nvidia_libs"),
        "SHOWROOM_J4012_TENSORRT_PY_DIR": str(fx["j4012"] / "tensorrt_py"),
    }
    r35_env_file = fx["spaced"] / "r35.env"
    res_r35_setup = subprocess.run(
        [str(SCRIPT), "setup", "--target", "j4012", "--env-file", str(r35_env_file), "--non-interactive"],
        env=env_r35,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_r35_setup.returncode != 0
    assert "JetPack 6.2" in res_r35_setup.stderr
    assert "R36" in res_r35_setup.stderr
    assert "R35" in res_r35_setup.stderr
    assert not r35_env_file.exists()

    # Valid env file for testing `up` rejection on R35.
    valid_env_file = fx["spaced"] / "valid.env"
    env_r36_ok = {
        **base_env,
        "SHOWROOM_TEGRA_RELEASE_FILE": str(fx["j4012"] / "tegra"),
        "SHOWROOM_J4012_NVIDIA_LIBS_DIR": str(fx["j4012"] / "nvidia_libs"),
        "SHOWROOM_J4012_TENSORRT_PY_DIR": str(fx["j4012"] / "tensorrt_py"),
    }
    res_r36_setup = subprocess.run(
        [
            str(SCRIPT),
            "setup",
            "--target",
            "j4012",
            "--env-file",
            str(valid_env_file),
            "--arm-env",
            str(fx["arm_env"]),
            "--reachy",
            "--non-interactive",
        ],
        env=env_r36_ok,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_r36_setup.returncode == 0, res_r36_setup.stderr
    assert "R36" in res_r36_setup.stdout

    res_r35_up = subprocess.run(
        [str(SCRIPT), "up", "--target", "j4012", "--env-file", str(valid_env_file)],
        env=env_r35,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_r35_up.returncode != 0
    assert "JetPack 6.2" in res_r35_up.stderr
    assert "R35" in res_r35_up.stderr

    # 2. R36 with missing NVIDIA or TensorRT host paths must also be rejected.
    env_missing_trt = {
        **env_r36_ok,
        "SHOWROOM_J4012_TENSORRT_PY_DIR": str(fx["missing"]),
    }
    res_missing_trt = subprocess.run(
        [str(SCRIPT), "up", "--target", "j4012", "--env-file", str(valid_env_file)],
        env=env_missing_trt,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_missing_trt.returncode != 0
    assert "JetPack 6.2" in res_missing_trt.stderr
    assert str(fx["missing"]) in res_missing_trt.stderr

    env_missing_nv = {
        **env_r36_ok,
        "SHOWROOM_J4012_NVIDIA_LIBS_DIR": str(fx["missing"]),
    }
    res_missing_nv = subprocess.run(
        [str(SCRIPT), "setup", "--target", "j4012", "--env-file", str(fx["spaced"] / "missing_nv.env"), "--non-interactive"],
        env=env_missing_nv,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_missing_nv.returncode != 0
    assert "JetPack 6.2" in res_missing_nv.stderr

    # 3. R36 + both required paths present succeeds on `up`.
    res_r36_up = subprocess.run(
        [str(SCRIPT), "up", "--target", "j4012", "--env-file", str(valid_env_file)],
        env=env_r36_ok,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_r36_up.returncode == 0, res_r36_up.stderr
    assert "R36" in res_r36_up.stdout


def test_j4012_healthcheck_uses_health_and_env_is_bash_sourceable(tmp_path: Path) -> None:
    # F5: J4012 speech healthcheck and showroom.sh status probe /health (not /readyz),
    # because SessionLimiter=1 returns 503 sessions_full once director connects.
    j4012 = yaml.safe_load(
        (REPO_ROOT / "deploy" / "showroom" / "docker-compose.j4012.yml").read_text(encoding="utf-8")
    )
    assert j4012["services"]["speech"]["healthcheck"]["test"] == [
        "CMD",
        "curl",
        "-fsS",
        "http://127.0.0.1:8621/health",
    ]
    script_text = SCRIPT.read_text(encoding="utf-8")
    assert "http://127.0.0.1:8621/health" in script_text
    assert "http://127.0.0.1:8621/readyz" not in script_text

    # F8: .env.example and setup-generated .env must be cleanly sourceable by bash
    # (no unquoted spaces like WAKEWORD_PHRASE=HELLO ROBOT causing `ROBOT: command not found`).
    env_example = REPO_ROOT / "deploy" / "showroom" / ".env.example"
    src_example = subprocess.run(
        [
            "bash",
            "-c",
            'set -euo pipefail; set -a; source "$1"; set +a; printf "%s" "$WAKEWORD_PHRASE"',
            "--",
            str(env_example),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert src_example.returncode == 0, src_example.stderr
    assert src_example.stdout == "HELLO ROBOT"

    fx = _make_fake_env(tmp_path)
    gen_env = fx["spaced"] / "generated.env"
    env_j = {
        **os.environ,
        "DOCKER_BIN": str(fx["docker"]),
        "FAKE_DOCKER_LOG": str(fx["log"]),
        "PROC_NET_TCP": str(fx["empty_tcp"]),
        "PROC_NET_TCP6": str(fx["empty_tcp"]),
        "SND_DIR": str(fx["snd"]),
        "SHOWROOM_TEGRA_RELEASE_FILE": str(fx["j4012"] / "tegra"),
        "SHOWROOM_J4012_NVIDIA_LIBS_DIR": str(fx["j4012"] / "nvidia_libs"),
        "SHOWROOM_J4012_TENSORRT_PY_DIR": str(fx["j4012"] / "tensorrt_py"),
        "DEVICE_TREE_MODEL_PATH": str(fx["j4012"] / "model"),
        "DEVICE_TREE_COMPAT_PATH": str(fx["missing"]),
        "CPUINFO_PATH": str(fx["missing"]),
        "RKNPU_PATH": str(fx["missing"]),
    }
    setup_res = subprocess.run(
        [
            str(SCRIPT),
            "setup",
            "--target",
            "j4012",
            "--env-file",
            str(gen_env),
            "--arm-env",
            str(fx["arm_env"]),
            "--reachy",
            "--non-interactive",
        ],
        env=env_j,
        capture_output=True,
        text=True,
        check=False,
    )
    assert setup_res.returncode == 0, setup_res.stderr
    src_gen = subprocess.run(
        [
            "bash",
            "-c",
            'set -euo pipefail; set -a; source "$1"; set +a; printf "%s|%s" "$WAKEWORD_PHRASE" "$AUDIO_INPUT_DEVICE"',
            "--",
            str(gen_env),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert src_gen.returncode == 0, src_gen.stderr
    assert src_gen.stdout == "HELLO ROBOT|Reachy Mini Audio"
