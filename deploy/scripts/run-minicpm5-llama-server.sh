#!/usr/bin/env bash
# Launch MiniCPM5-2B (GGUF Q4_K_M) via llama-server for OpenVoiceStream.
#
# Supports both Jetson Orin (CUDA, default) and Rockchip RK3588/RK3576 (CPU ARM64).
# Safe by default: binds loopback (127.0.0.1:8000), verifies pinned GGUF MD5 before
# startup, and execs llama-server directly so SIGTERM shuts down cleanly.
#
# Usage:
#   MINICPM5_PLATFORM=jetson deploy/scripts/run-minicpm5-llama-server.sh
#   MINICPM5_PLATFORM=rk MINICPM5_THREADS=4 MINICPM5_CPU_AFFINITY=4-7 \
#     deploy/scripts/run-minicpm5-llama-server.sh

set -euo pipefail

PLATFORM="${MINICPM5_PLATFORM:-jetson}"
LLAMA_SERVER_BIN="${MINICPM5_LLAMA_SERVER_BIN:-llama-server}"
MODEL_DIR="${MINICPM5_MODEL_DIR:-/opt/models/minicpm5-2b}"
MODEL_FILE="${MINICPM5_MODEL_FILE:-MiniCPM5-2B-Q4_K_M.gguf}"
MODEL_PATH="${MINICPM5_MODEL_PATH:-${MODEL_DIR}/${MODEL_FILE}}"
MODEL_ALIAS="${MINICPM5_MODEL_ALIAS:-MiniCPM5-2B}"

HF_REPO="${MINICPM5_HF_REPO:-openbmb/MiniCPM5-2B-GGUF}"
HF_REVISION="${MINICPM5_HF_REVISION:-8ad02b786ab81e33d465e1c80562640c55ab2877}"
EXPECTED_MD5="${MINICPM5_MODEL_MD5:-992b33f05c29648987c63e9376c88047}"
AUTO_DOWNLOAD="${MINICPM5_AUTO_DOWNLOAD:-1}"
VERIFY_MD5="${MINICPM5_VERIFY_MD5:-1}"
HF_BASE="${HF_ENDPOINT:-https://hf-mirror.com}"
HF_BASE="${HF_BASE%/}"

HOST="${MINICPM5_HOST:-127.0.0.1}"
PORT="${MINICPM5_PORT:-8000}"
CTX="${MINICPM5_CTX:-4096}"
SLOTS="${MINICPM5_SLOTS:-1}"
MIN_P="${MINICPM5_MIN_P:-0.0}"
THREADS="${MINICPM5_THREADS:-4}"
CPU_AFFINITY="${MINICPM5_CPU_AFFINITY:-}"
DRY_RUN="${MINICPM5_DRY_RUN:-0}"

case "${PLATFORM}" in
  jetson|rk) ;;
  *)
    echo "ERROR: MINICPM5_PLATFORM must be 'jetson' or 'rk' (got '${PLATFORM}')" >&2
    exit 2
    ;;
esac

if [ "${DRY_RUN}" != "1" ] && ! command -v "${LLAMA_SERVER_BIN}" >/dev/null 2>&1 && [ ! -x "${LLAMA_SERVER_BIN}" ]; then
  echo "ERROR: llama-server binary not found: ${LLAMA_SERVER_BIN}" >&2
  exit 127
fi

verify_md5() {
  local path="$1"
  [ "${VERIFY_MD5}" = "1" ] || return 0
  [ -n "${EXPECTED_MD5}" ] || return 0
  if ! command -v md5sum >/dev/null 2>&1; then
    echo "WARN: md5sum unavailable; skipping checksum verification for ${path}" >&2
    return 0
  fi
  local actual
  actual="$(md5sum "${path}" | awk '{print $1}')"
  if [ "${actual}" != "${EXPECTED_MD5}" ]; then
    echo "ERROR: MD5 mismatch for ${path}: expected ${EXPECTED_MD5}, got ${actual}" >&2
    return 1
  fi
  echo "[minicpm5] verified MD5 (${actual}): ${path}" >&2
}

ensure_model() {
  if [ -f "${MODEL_PATH}" ]; then
    verify_md5 "${MODEL_PATH}"
    return 0
  fi
  if [ "${AUTO_DOWNLOAD}" != "1" ]; then
    echo "ERROR: model file missing (${MODEL_PATH}) and MINICPM5_AUTO_DOWNLOAD=${AUTO_DOWNLOAD}" >&2
    exit 1
  fi
  mkdir -p "$(dirname "${MODEL_PATH}")"
  local url="${HF_BASE}/${HF_REPO}/resolve/${HF_REVISION}/${MODEL_FILE}"
  local tmp="${MODEL_PATH}.tmp.$$"
  trap 'rm -f "${tmp}"' EXIT
  echo "[minicpm5] downloading ${url} -> ${MODEL_PATH}" >&2
  curl -fSL --retry 3 --retry-delay 2 -o "${tmp}" "${url}"
  verify_md5 "${tmp}"
  mv "${tmp}" "${MODEL_PATH}"
  trap - EXIT
}

if [ "${DRY_RUN}" != "1" ]; then
  ensure_model
fi

ARGS=(
  "${LLAMA_SERVER_BIN}"
  -m "${MODEL_PATH}"
  -a "${MODEL_ALIAS}"
  --host "${HOST}"
  --port "${PORT}"
  -c "${CTX}"
  -np "${SLOTS}"
  --jinja
  --reasoning off
  --min-p "${MIN_P}"
)

if [ "${PLATFORM}" = "jetson" ]; then
  ARGS+=(-ngl 99 --flash-attn on)
else
  ARGS+=(-ngl 0 -t "${THREADS}")
fi

PREFIX=()
if [ "${PLATFORM}" = "rk" ] && [ -n "${CPU_AFFINITY}" ]; then
  if command -v taskset >/dev/null 2>&1; then
    PREFIX=(taskset -c "${CPU_AFFINITY}")
  else
    echo "WARN: taskset unavailable; ignoring MINICPM5_CPU_AFFINITY=${CPU_AFFINITY}" >&2
  fi
fi

if [ "${DRY_RUN}" = "1" ]; then
  printf '%q ' "${PREFIX[@]}" "${ARGS[@]}"
  printf '\n'
  exit 0
fi

echo "[minicpm5] starting (${PLATFORM}): ${PREFIX[*]:+${PREFIX[*]} }${ARGS[*]}" >&2
exec "${PREFIX[@]}" "${ARGS[@]}"
