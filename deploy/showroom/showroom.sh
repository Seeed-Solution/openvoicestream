#!/usr/bin/env bash
set -euo pipefail

# Showroom deployment helper for OpenVoiceStream (speech + showroom_director).
# Decoupled: communicates with the arm service solely via HTTP + Bearer tokens.
# Safety: never installs system packages, never edits system config, never manages
# reachy-mini-daemon (only checks :8000), never prints secrets, and `down` never uses -v.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DEPLOY_DIR="${REPO_ROOT}/deploy"
COMPOSE_J4012="${SCRIPT_DIR}/docker-compose.j4012.yml"
COMPOSE_RK_BASE="${DEPLOY_DIR}/docker-compose.rk.yml"
COMPOSE_RK3576="${SCRIPT_DIR}/docker-compose.rk3576.yml"
DEFAULT_ENV_FILE="${SCRIPT_DIR}/.env"
PROJECT_NAME="showroom"
MIN_COMPOSE_VERSION="2.20.0"

# Testable / overridable environment hooks.
DOCKER_BIN="${DOCKER_BIN:-docker}"
TEGRA_RELEASE_PATH="${SHOWROOM_TEGRA_RELEASE_FILE:-${TEGRA_RELEASE_PATH:-/etc/nv_tegra_release}}"
J4012_NVIDIA_LIBS_DIR="${SHOWROOM_J4012_NVIDIA_LIBS_DIR:-${J4012_NVIDIA_LIBS_DIR:-/usr/lib/aarch64-linux-gnu/nvidia}}"
J4012_TENSORRT_PY_DIR="${SHOWROOM_J4012_TENSORRT_PY_DIR:-${J4012_TENSORRT_PY_DIR:-/usr/lib/python3.10/dist-packages/tensorrt}}"
DEVICE_TREE_MODEL_PATH="${DEVICE_TREE_MODEL_PATH:-/proc/device-tree/model}"
DEVICE_TREE_COMPAT_PATH="${DEVICE_TREE_COMPAT_PATH:-/proc/device-tree/compatible}"
CPUINFO_PATH="${CPUINFO_PATH:-/proc/cpuinfo}"
RKNPU_PATH="${RKNPU_PATH:-/dev/rknpu}"
SND_DIR="${SND_DIR:-/dev/snd}"
PROC_NET_TCP="${PROC_NET_TCP:-/proc/net/tcp}"
PROC_NET_TCP6="${PROC_NET_TCP6:-/proc/net/tcp6}"

usage() {
  cat <<'EOF'
Usage:
  deploy/showroom/showroom.sh setup [--target auto|j4012|rk3576] [--reachy|--no-reachy]
                                    [--asr-language auto|en|zh] [--env-file <path>]
                                    [--arm-env <path>] [--non-interactive]
  deploy/showroom/showroom.sh up    [--target auto|j4012|rk3576] [--env-file <path>] [--build]
  deploy/showroom/showroom.sh down  [--target auto|j4012|rk3576] [--env-file <path>]
  deploy/showroom/showroom.sh status [--target auto|j4012|rk3576] [--env-file <path>]
  deploy/showroom/showroom.sh logs  [--target auto|j4012|rk3576] [--env-file <path>] [service] [-f] [--tail <n>]

Options:
  --target <name>       Target board: auto (default), j4012, or rk3576 (RK3588 is rejected)
  --reachy              Use mode-b2.yaml (wired Reachy Mini + box + arm)
  --no-reachy           Use mode-a.yaml (box + arm only, no Reachy Mini)
  --asr-language <lang> Set ASR_LANGUAGE in .env: auto (default), en, or zh
  --env-file <path>     Path to .env file (default: deploy/showroom/.env)
  --arm-env <path>      Read REBOT_TRIGGER_TOKEN from the arm repo's .env (value is never printed)
  --build               Force director image rebuild during `up`
  --non-interactive     Do not prompt for interactive input during `setup`
  -h, --help            Show this help message
EOF
}

info() {
  echo "INFO: $*"
}

warn() {
  echo "WARN: $*" >&2
}

die() {
  echo "ERROR: $*" >&2
  exit 1
}

trim_cr() {
  printf '%s' "${1%$'\r'}"
}

read_env_value() {
  local file="$1" key="$2" line val
  [[ -f "${file}" ]] || return 1
  while IFS= read -r line || [[ -n "${line}" ]]; do
    line="$(trim_cr "${line}")"
    [[ "${line}" == "${key}="* ]] || continue
    val="${line#*=}"
    if [[ "${val}" == \"*\" && "${val}" == *\" && ${#val} -ge 2 ]]; then
      val="${val:1:${#val}-2}"
    elif [[ "${val}" == \'*\' && "${val}" == *\' && ${#val} -ge 2 ]]; then
      val="${val:1:${#val}-2}"
    fi
    printf '%s' "${val}"
    return 0
  done < "${file}"
  return 1
}

has_env_key() {
  local file="$1" key="$2" line
  [[ -f "${file}" ]] || return 1
  while IFS= read -r line || [[ -n "${line}" ]]; do
    line="$(trim_cr "${line}")"
    if [[ "${line}" == "${key}="* ]]; then
      return 0
    fi
  done < "${file}"
  return 1
}

append_env_kv() {
  local file="$1" key="$2" val="$3"
  printf '%s=%s\n' "${key}" "${val}" >> "${file}"
}

set_env_kv() {
  local file="$1" key="$2" val="$3"
  if has_env_key "${file}" "${key}"; then
    local tmp
    tmp="$(mktemp "${file}.tmp.XXXXXX")"
    chmod 600 "${tmp}"
    awk -v k="${key}" -v v="${val}" '
      BEGIN { prefix = k "="; done = 0 }
      index($0, prefix) == 1 { print prefix v; done = 1; next }
      { print }
    ' "${file}" > "${tmp}"
    mv "${tmp}" "${file}"
  else
    append_env_kv "${file}" "${key}" "${val}"
  fi
}

validate_asr_language() {
  local lang="$1"
  case "${lang}" in
    auto|en|zh) return 0 ;;
    *) die "invalid --asr-language: '${lang}' (expected: auto|en|zh)" ;;
  esac
}

generate_secret() {
  local prefix="$1"
  if command -v python3 >/dev/null 2>&1; then
    python3 -c 'import secrets, sys; print(sys.argv[1] + secrets.token_hex(24))' "${prefix}"
  elif command -v openssl >/dev/null 2>&1; then
    printf '%s%s\n' "${prefix}" "$(openssl rand -hex 24)"
  else
    printf '%s%s\n' "${prefix}" "$(od -An -N24 -tx1 /dev/urandom | tr -d ' \n')"
  fi
}

version_ge() {
  local a="$1" b="$2"
  local a1 a2 a3 b1 b2 b3
  IFS='.' read -r a1 a2 a3 <<< "${a%%[-+]*}"
  IFS='.' read -r b1 b2 b3 <<< "${b%%[-+]*}"
  a1="${a1:-0}"; a2="${a2:-0}"; a3="${a3:-0}"
  b1="${b1:-0}"; b2="${b2:-0}"; b3="${b3:-0}"
  [[ "${a1}" =~ ^[0-9]+$ && "${a2}" =~ ^[0-9]+$ && "${a3}" =~ ^[0-9]+$ ]] || return 1
  if (( a1 != b1 )); then (( a1 > b1 )); return; fi
  if (( a2 != b2 )); then (( a2 > b2 )); return; fi
  (( a3 >= b3 ))
}

check_docker_compose() {
  command -v "${DOCKER_BIN}" >/dev/null 2>&1 || die "docker command not found: ${DOCKER_BIN}"
  local raw ver
  raw="$("${DOCKER_BIN}" compose version --short 2>/dev/null || "${DOCKER_BIN}" compose version 2>/dev/null || true)"
  [[ -n "${raw}" ]] || die "docker compose v2 plugin not available"
  ver="$(printf '%s\n' "${raw}" | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -n 1 || true)"
  [[ -n "${ver}" ]] || die "could not parse docker compose version from: ${raw}"
  if ! version_ge "${ver}" "${MIN_COMPOSE_VERSION}"; then
    die "docker compose >= ${MIN_COMPOSE_VERSION} required (found ${ver})"
  fi
  info "docker compose version: ${ver}"
}

detect_target() {
  local model="" compat="" cpuinfo=""
  if [[ -r "${DEVICE_TREE_MODEL_PATH}" ]]; then
    model="$(tr -d '\0' < "${DEVICE_TREE_MODEL_PATH}" 2>/dev/null || true)"
  fi
  if [[ -r "${DEVICE_TREE_COMPAT_PATH}" ]]; then
    compat="$(tr '\0' ' ' < "${DEVICE_TREE_COMPAT_PATH}" 2>/dev/null || true)"
  fi
  if [[ -r "${CPUINFO_PATH}" ]]; then
    cpuinfo="$(cat "${CPUINFO_PATH}" 2>/dev/null || true)"
  fi

  local combined="${model} ${compat} ${cpuinfo}"
  if printf '%s' "${combined}" | grep -qiE '\brk3588\b'; then
    die "unsupported SoC detected: RK3588 (showroom.sh supports only j4012 and rk3576)"
  fi

  if [[ -e "${TEGRA_RELEASE_PATH}" ]]; then
    if printf '%s' "${model}" | grep -qiE 'orin nx|j4012'; then
      echo "j4012"
      return 0
    fi
    die "Jetson device detected, but model is not Orin NX / J4012 (model=${model:-unknown}); pass --target j4012 only if verified"
  fi

  if [[ -e "${RKNPU_PATH}" ]]; then
    if printf '%s' "${combined}" | grep -qiE '\brk3576\b'; then
      echo "rk3576"
      return 0
    fi
    die "RK NPU detected, but SoC is not unambiguously RK3576 (refusing to guess); pass --target rk3576"
  fi

  if printf '%s' "${combined}" | grep -qiE '\brk3576\b'; then
    echo "rk3576"
    return 0
  fi

  die "unable to detect supported showroom board (expected J4012/Orin NX or RK3576); pass --target j4012|rk3576"
}

resolve_target() {
  local requested="$1"
  case "${requested}" in
    auto) detect_target ;;
    j4012|rk3576) echo "${requested}" ;;
    rk3588) die "unsupported target: rk3588 (showroom.sh supports only j4012 and rk3576)" ;;
    *) die "invalid --target: ${requested} (expected auto|j4012|rk3576)" ;;
  esac
}

setup_compose_cmd() {
  local target="$1" env_file="$2"
  if [[ "${target}" == "j4012" ]]; then
    COMPOSE_CMD=(
      "${DOCKER_BIN}" compose
      -p "${PROJECT_NAME}"
      -f "${COMPOSE_J4012}"
      --env-file "${env_file}"
    )
  else
    COMPOSE_CMD=(
      "${DOCKER_BIN}" compose
      -p "${PROJECT_NAME}"
      -f "${COMPOSE_RK_BASE}"
      -f "${COMPOSE_RK3576}"
      --env-file "${env_file}"
    )
  fi
}

port_is_listening() {
  local port="$1" hex_port f
  hex_port="$(printf '%04X' "${port}")"
  for f in "${PROC_NET_TCP}" "${PROC_NET_TCP6}"; do
    [[ -r "${f}" ]] || continue
    if awk -v p=":${hex_port}$" 'NR>1 && $4=="0A" && $2 ~ p {found=1} END {exit !found}' "${f}" 2>/dev/null; then
      return 0
    fi
  done
  if command -v ss >/dev/null 2>&1; then
    if ss -ltn 2>/dev/null | awk -v p=":${port}$" 'NR>1 && $4 ~ p {found=1} END {exit !found}'; then
      return 0
    fi
  fi
  return 1
}

check_arch() {
  local arch
  arch="$(uname -m)"
  case "${arch}" in
    aarch64|arm64) info "architecture: ${arch}" ;;
    *) warn "expected arm64/aarch64 for J4012/RK3576 showroom runtime (found ${arch})" ;;
  esac
}

check_j4012_jetpack_prereqs() {
  if [[ ! -r "${TEGRA_RELEASE_PATH}" ]]; then
    die "J4012 GPU speech image requires JetPack 6.2 (L4T R36), but ${TEGRA_RELEASE_PATH} was not found or is not readable"
  fi
  local first_line="" l4t_major=""
  first_line="$(head -n 1 "${TEGRA_RELEASE_PATH}" 2>/dev/null || true)"
  first_line="$(trim_cr "${first_line}")"
  if [[ "${first_line}" =~ R([0-9]+) ]]; then
    l4t_major="${BASH_REMATCH[1]}"
  fi
  if [[ "${l4t_major}" != "36" ]]; then
    die "unsupported Jetson L4T release (${first_line:-empty}); J4012 GPU speech image requires JetPack 6.2 (L4T R36)"
  fi

  local -a missing_paths=()
  [[ -d "${J4012_NVIDIA_LIBS_DIR}" ]] || missing_paths+=("${J4012_NVIDIA_LIBS_DIR}")
  [[ -d "${J4012_TENSORRT_PY_DIR}" ]] || missing_paths+=("${J4012_TENSORRT_PY_DIR}")
  if (( ${#missing_paths[@]} > 0 )); then
    die "J4012 GPU speech image requires JetPack 6.2 (L4T R36), but required host path(s) are missing: ${missing_paths[*]}"
  fi
  info "J4012 JetPack/L4T verified (R36): ${first_line}"
}

check_target_prereqs() {
  local target="$1" env_file="$2"
  if [[ -d "${SND_DIR}" ]]; then
    info "audio devices directory present: ${SND_DIR}"
  else
    warn "${SND_DIR} not found; director container requires ALSA sound devices on the real box"
  fi
  if [[ "${target}" == "rk3576" ]]; then
    local helper_dir=""
    helper_dir="$(read_env_value "${env_file}" "RKNN_MATMUL_PARALLEL_DIR" || true)"
    helper_dir="${helper_dir:-/opt/rknn-matmul-parallel}"
    if [[ -d "${helper_dir}" ]]; then
      info "RKNN matmul helper directory present: ${helper_dir}"
    else
      info "RKNN matmul helper directory not present (${helper_dir}); not used by default rk3576-default profile (rkllm decoder; only decoder_type=matmul needs it per engine.py:224-229, not yet board-verified)."
    fi
  fi
}

check_reachy_hint() {
  local env_file="$1" cfg
  cfg="$(read_env_value "${env_file}" "SHOWROOM_CONFIG" || true)"
  cfg="${cfg:-mode-b2.yaml}"
  if [[ "${cfg}" == "mode-b2.yaml" ]]; then
    if port_is_listening 8000; then
      info "reachy-mini-daemon port :8000 is listening"
    else
      warn "mode-b2.yaml is selected, but :8000 is not listening (showroom.sh does NOT start reachy-mini-daemon)."
      warn "Start it separately before testing Reachy motion, e.g.: reachy-mini-daemon --no-media"
    fi
  fi
}

cmd_setup() {
  local target="$1"
  local env_file="$2"
  local arm_env="$3"
  local reachy_mode="$4"
  local non_interactive="$5"
  local asr_language="${6:-}"

  if [[ -n "${asr_language}" ]]; then
    validate_asr_language "${asr_language}"
  fi

  check_docker_compose
  check_arch
  info "target board: ${target}"
  if [[ "${target}" == "j4012" ]]; then
    check_j4012_jetpack_prereqs
  fi

  local port_name
  for port_name in 8621 18000; do
    if port_is_listening "${port_name}"; then
      die "port ${port_name} is already in use; stop the conflicting service before setup"
    fi
  done
  info "ports 8621 and 18000 are free"

  local existing=0
  if [[ -f "${env_file}" ]]; then
    existing=1
    info "existing env file detected; will NOT overwrite existing keys: ${env_file}"
  else
    mkdir -p "$(dirname "${env_file}")"
    ( umask 077 && : > "${env_file}" )
    info "created new env file (mode 600): ${env_file}"
  fi

  local showroom_cfg=""
  if [[ "${reachy_mode}" == "yes" ]]; then
    showroom_cfg="mode-b2.yaml"
  elif [[ "${reachy_mode}" == "no" ]]; then
    showroom_cfg="mode-a.yaml"
  elif ! has_env_key "${env_file}" "SHOWROOM_CONFIG"; then
    if (( non_interactive == 0 )) && [[ -t 0 ]]; then
      local ans=""
      read -r -p "Use wired Reachy Mini (mode-b2.yaml)? [Y/n]: " ans || true
      case "${ans}" in
        n|N|no|NO) showroom_cfg="mode-a.yaml" ;;
        *) showroom_cfg="mode-b2.yaml" ;;
      esac
    else
      showroom_cfg="mode-b2.yaml"
    fi
  fi

  local -a added=()
  add_if_missing() {
    local k="$1" v="$2"
    if ! has_env_key "${env_file}" "${k}"; then
      append_env_kv "${env_file}" "${k}" "${v}"
      added+=("${k}")
    fi
  }

  add_if_missing "AGENT_IMAGE" "ovs-agent:showroom-director"
  [[ -n "${showroom_cfg}" ]] && add_if_missing "SHOWROOM_CONFIG" "${showroom_cfg}"
  add_if_missing "DIALOGUE_ENABLED" "false"
  add_if_missing "LLM_BACKEND" "noop"
  add_if_missing "LLM_BASE_URL" ""
  add_if_missing "LLM_API_KEY" "EMPTY"
  add_if_missing "LANGUAGE" "en"
  if [[ -n "${asr_language}" ]]; then
    set_env_kv "${env_file}" "ASR_LANGUAGE" "${asr_language}"
    added+=("ASR_LANGUAGE=${asr_language}")
  else
    add_if_missing "ASR_LANGUAGE" "auto"
  fi
  add_if_missing "TTS_LANGUAGE" "auto"
  add_if_missing "SHOWROOM_PRIMARY_LANGUAGE" "en"
  add_if_missing "PIPELINE_MODE" "wake_word"
  add_if_missing "SLEEP_TIMEOUT_S" "20"
  add_if_missing "ENERGY_GATE_ENABLED" "true"
  add_if_missing "ENERGY_GATE_OPEN_RMS" "0.055"
  add_if_missing "WAKEWORD_BACKEND" "asr"
  add_if_missing "WAKEWORD_PHRASE" "\"HELLO ROBOT\""
  add_if_missing "WAKEWORD_PHRASE_2" "你好小智"
  add_if_missing "WAKEWORD_MIN_RMS" "0.055"
  add_if_missing "WAKEWORD_MIC_SKIP_MS" "120"
  local effective_cfg="${showroom_cfg}"
  if [[ -z "${effective_cfg}" ]]; then
    effective_cfg="$(read_env_value "${env_file}" "SHOWROOM_CONFIG" || true)"
  fi
  if [[ "${effective_cfg}" == "mode-b2.yaml" ]]; then
    add_if_missing "AUDIO_INPUT_DEVICE" "\"Reachy Mini Audio\""
    add_if_missing "AUDIO_OUTPUT_DEVICE" "\"Reachy Mini Audio\""
  else
    add_if_missing "AUDIO_INPUT_DEVICE" "auto"
    add_if_missing "AUDIO_OUTPUT_DEVICE" "auto"
    local cur_in cur_out
    cur_in="$(read_env_value "${env_file}" "AUDIO_INPUT_DEVICE" || true)"
    cur_out="$(read_env_value "${env_file}" "AUDIO_OUTPUT_DEVICE" || true)"
    if [[ "${cur_in}" == "auto" || "${cur_out}" == "auto" ]]; then
      warn "AUDIO_INPUT_DEVICE/AUDIO_OUTPUT_DEVICE is set to 'auto'; please pin your actual microphone and speaker names before long-term operation"
    fi
  fi
  add_if_missing "MIC_MAKEUP_GAIN" "1.0"
  add_if_missing "OVS_AUTO_DOWNLOAD_ARTIFACTS" "1"
  add_if_missing "REBOT_BASE_URL" "http://127.0.0.1:5000"
  add_if_missing "OVS_DEBUG_DASHBOARD_BIND" "127.0.0.1"
  add_if_missing "OVS_SPEECH_BIND" "127.0.0.1"
  add_if_missing "OVS_SLV_URL" "ws://127.0.0.1:8621/v2v/stream"
  add_if_missing "REACHY_BASE_URL" "http://127.0.0.1:8000"
  add_if_missing "ARM_AZIMUTH_DEG" "30"
  if [[ "${target}" == "rk3576" ]]; then
    add_if_missing "RKNN_MATMUL_PARALLEL_DIR" "/opt/rknn-matmul-parallel"
    add_if_missing "RK_ARTIFACT_AUTO_DOWNLOAD" "1"
    add_if_missing "RK3576_SPEECH_MEM_LIMIT" "5000m"
    add_if_missing "RK3576_DIRECTOR_MEM_LIMIT" "768m"
  fi

  # Secrets (written with umask 077, NEVER printed to stdout/stderr)
  local prev_umask
  prev_umask="$(umask)"
  umask 077
  if ! has_env_key "${env_file}" "OVS_CONTROL_API_KEY"; then
    append_env_kv "${env_file}" "OVS_CONTROL_API_KEY" "$(generate_secret "ctl_")"
    added+=("OVS_CONTROL_API_KEY")
  fi

  if ! has_env_key "${env_file}" "REBOT_TRIGGER_TOKEN"; then
    local trig_tok=""
    if [[ -n "${arm_env}" ]]; then
      [[ -f "${arm_env}" ]] || die "arm env file not found: ${arm_env}"
      trig_tok="$(read_env_value "${arm_env}" "REBOT_TRIGGER_TOKEN" || true)"
      [[ -n "${trig_tok}" && "${trig_tok}" != replace-with-* ]] \
        || die "REBOT_TRIGGER_TOKEN missing or placeholder in arm env file: ${arm_env}"
      info "imported REBOT_TRIGGER_TOKEN from ${arm_env} (value hidden)"
    else
      trig_tok=""
      info "REBOT_TRIGGER_TOKEN left empty (supports auth-free arm or pairing later in :18000 dashboard)"
    fi
    append_env_kv "${env_file}" "REBOT_TRIGGER_TOKEN" "${trig_tok}"
    added+=("REBOT_TRIGGER_TOKEN")
  elif [[ -n "${arm_env}" ]]; then
    warn "REBOT_TRIGGER_TOKEN already exists in ${env_file}; keeping existing value (not overwritten)"
  fi
  umask "${prev_umask}"

  chmod 600 "${env_file}"
  if [[ "${target}" == "j4012" ]]; then
    check_j4012_jetpack_prereqs
  fi
  check_target_prereqs "${target}" "${env_file}"

  if (( existing == 1 && ${#added[@]} == 0 )); then
    info "env file already complete; no keys added (permissions ensured: 600)"
  elif (( ${#added[@]} > 0 )); then
    info "added missing key(s) to ${env_file} (values hidden): ${added[*]}"
  fi

  echo "Next steps:"
  echo "  1. Ensure REBOT_TRIGGER_TOKEN in ${env_file} matches the arm repo's .env (without printing it)."
  echo "  2. If using mode-b2.yaml, start reachy-mini-daemon separately before testing Reachy motion."
  echo "  3. Start services: deploy/showroom/showroom.sh up --target ${target} --env-file \"${env_file}\""
}

cmd_up() {
  local target="$1"
  local env_file="$2"
  local force_build="$3"

  check_docker_compose
  [[ -f "${env_file}" ]] || die "env file not found: ${env_file} (run 'deploy/showroom/showroom.sh setup' first)"

  local ctrl_key trig_tok agent_img
  ctrl_key="$(read_env_value "${env_file}" "OVS_CONTROL_API_KEY" || true)"
  trig_tok="$(read_env_value "${env_file}" "REBOT_TRIGGER_TOKEN" || true)"
  agent_img="$(read_env_value "${env_file}" "AGENT_IMAGE" || true)"
  agent_img="${agent_img:-ovs-agent:showroom-director}"

  [[ "${ctrl_key}" != replace-with-* && "${ctrl_key}" != REPLACE_ME_* && "${ctrl_key}" != REPLACE_ME ]] \
    || die "OVS_CONTROL_API_KEY still uses a placeholder in ${env_file} (set a real key or leave empty for passwordless internal dashboard)"
  [[ "${trig_tok}" != replace-with-* && "${trig_tok}" != REPLACE_ME_* && "${trig_tok}" != REPLACE_ME ]] \
    || die "REBOT_TRIGGER_TOKEN still uses a placeholder in ${env_file} (set a real token or leave empty for auth-free/unpaired arm)"

  if [[ "${target}" == "j4012" ]]; then
    check_j4012_jetpack_prereqs
  fi
  check_target_prereqs "${target}" "${env_file}"
  check_reachy_hint "${env_file}"

  setup_compose_cmd "${target}" "${env_file}"
  "${COMPOSE_CMD[@]}" config -q
  info "compose config check passed (target=${target})"

  local need_build="${force_build}"
  if (( need_build == 0 )); then
    if ! "${DOCKER_BIN}" image inspect "${agent_img}" >/dev/null 2>&1; then
      need_build=1
      info "image ${agent_img} not found locally; will build director"
    fi
  fi

  if (( need_build == 1 )); then
    "${COMPOSE_CMD[@]}" build director
  fi
  "${COMPOSE_CMD[@]}" up -d
  info "showroom voice services started (target=${target})"
}

cmd_down() {
  local target="$1"
  local env_file="$2"
  check_docker_compose
  [[ -f "${env_file}" ]] || die "env file not found: ${env_file}"
  setup_compose_cmd "${target}" "${env_file}"
  # Never pass -v: downloaded models and wakeword state must be preserved.
  "${COMPOSE_CMD[@]}" down
  info "showroom voice services stopped (volumes preserved)"
}

cmd_status() {
  local target="$1"
  local env_file="$2"
  check_docker_compose
  [[ -f "${env_file}" ]] || die "env file not found: ${env_file}"

  setup_compose_cmd "${target}" "${env_file}"
  echo "=== Showroom Voice Status (target=${target}) ==="
  local ps_out=""
  if ps_out="$("${COMPOSE_CMD[@]}" ps 2>&1)"; then
    echo "${ps_out}"
  else
    warn "failed to query compose status"
    echo "${ps_out}"
  fi

  local failed=0
  if command -v curl >/dev/null 2>&1; then
    if curl -fsS --max-time 2 "http://127.0.0.1:8621/health" >/dev/null 2>&1; then
      echo "speech (:8621/health): OK"
    else
      echo "speech (:8621/health): FAILED"
      failed=1
    fi
    if curl -fsS --max-time 2 "http://127.0.0.1:18000/health" >/dev/null 2>&1; then
      echo "director (:18000/health): OK"
    else
      echo "director (:18000/health): FAILED"
      failed=1
    fi
  else
    info "curl not found; skipping HTTP health probes"
  fi
  check_reachy_hint "${env_file}"
  if (( failed == 1 )); then
    echo "Next step: deploy/showroom/showroom.sh logs --target ${target} --env-file \"${env_file}\" --tail 80"
  fi
}

cmd_logs() {
  local target="$1"
  local env_file="$2"
  shift 2
  check_docker_compose
  [[ -f "${env_file}" ]] || die "env file not found: ${env_file}"
  setup_compose_cmd "${target}" "${env_file}"
  "${COMPOSE_CMD[@]}" logs "$@"
}

main() {
  local subcmd="${1:-}"
  if [[ -z "${subcmd}" || "${subcmd}" == "-h" || "${subcmd}" == "--help" ]]; then
    usage
    exit 0
  fi
  shift

  local target_req="auto"
  local env_file="${DEFAULT_ENV_FILE}"
  local arm_env=""
  local reachy_mode=""
  local asr_language=""
  local force_build=0
  local non_interactive=0
  local -a extra_args=()

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --target) target_req="${2:-}"; shift 2 ;;
      --target=*) target_req="${1#*=}"; shift ;;
      --env-file) env_file="${2:-}"; shift 2 ;;
      --env-file=*) env_file="${1#*=}"; shift ;;
      --arm-env) arm_env="${2:-}"; shift 2 ;;
      --arm-env=*) arm_env="${1#*=}"; shift ;;
      --asr-language)
        [[ $# -ge 2 ]] || die "--asr-language requires a value (auto|en|zh)"
        asr_language="$2"; validate_asr_language "${asr_language}"; shift 2 ;;
      --asr-language=*)
        asr_language="${1#*=}"; validate_asr_language "${asr_language}"; shift ;;
      --reachy) reachy_mode="yes"; shift ;;
      --no-reachy) reachy_mode="no"; shift ;;
      --build) force_build=1; shift ;;
      --non-interactive) non_interactive=1; shift ;;
      -h|--help) usage; exit 0 ;;
      *) extra_args+=("$1"); shift ;;
    esac
  done

  local target
  target="$(resolve_target "${target_req}")"

  case "${subcmd}" in
    setup) cmd_setup "${target}" "${env_file}" "${arm_env}" "${reachy_mode}" "${non_interactive}" "${asr_language}" ;;
    up) cmd_up "${target}" "${env_file}" "${force_build}" ;;
    down) cmd_down "${target}" "${env_file}" ;;
    status) cmd_status "${target}" "${env_file}" ;;
    logs) cmd_logs "${target}" "${env_file}" "${extra_args[@]}" ;;
    *) die "unknown subcommand: ${subcmd} (expected: setup|up|down|status|logs)" ;;
  esac
}

main "$@"
