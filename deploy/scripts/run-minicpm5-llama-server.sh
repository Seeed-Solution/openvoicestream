#!/usr/bin/env bash
# Launch MiniCPM5-2B (GGUF Q4_0 on RK3588, Q4_K_M on Jetson) via llama-server.
# Loopback-only by default (127.0.0.1:8000); enforces pinned MD5 before startup.
set -euo pipefail

PLATFORM="${MINICPM5_PLATFORM:-jetson}"
case "${PLATFORM}" in
  jetson|rk) ;;
  *) echo "ERROR: MINICPM5_PLATFORM must be 'jetson' or 'rk' (got '${PLATFORM}')" >&2; exit 2 ;;
esac

LLAMA_SERVER_BIN="${MINICPM5_LLAMA_SERVER_BIN:-llama-server}"
MODEL_DIR="${MINICPM5_MODEL_DIR:-/opt/models/minicpm5-2b}"
RAW_QUANT="${MINICPM5_QUANT:-}"
RAW_MODEL_FILE="${MINICPM5_MODEL_FILE:-}"
RAW_MODEL_PATH="${MINICPM5_MODEL_PATH:-}"
MODEL_FILE="${RAW_MODEL_FILE}"
MODEL_ALIAS="${MINICPM5_MODEL_ALIAS:-MiniCPM5-2B}"

Q4_K_M_FILE="MiniCPM5-2B-Q4_K_M.gguf"
Q4_K_M_MD5="992b33f05c29648987c63e9376c88047"
Q4_K_M_DEFAULT_REPO="openbmb/MiniCPM5-2B-GGUF"
Q4_K_M_DEFAULT_REV="8ad02b786ab81e33d465e1c80562640c55ab2877"

Q4_0_FILE="MiniCPM5-2B-Q4_0.gguf"
Q4_0_F16_MD5="701dd383c95963dac593170e53d4374c"
Q4_0_BF16_MD5="aff3ec50f4e512bd4f6e88e4a214e3e4"
Q4_0_MD5="${Q4_0_F16_MD5},${Q4_0_BF16_MD5}"
Q4_0_DEFAULT_REPO="harvestsu/seeed-local-voice-rk-artifacts"
Q4_0_DEFAULT_REV="main"
Q4_0_DEFAULT_SUBPATH="rk3588/minicpm5-2b"

infer_quant() {
  case "$1" in
    *Q4_0*|*q4_0*)     echo "Q4_0" ;;
    *Q4_K_M*|*q4_k_m*) echo "Q4_K_M" ;;
    *)                 echo "" ;;
  esac
}

QUANT="${RAW_QUANT}"
if [ -n "${QUANT}" ]; then
  case "${QUANT}" in
    Q4_K_M|q4_k_m) QUANT="Q4_K_M" ;;
    Q4_0|q4_0)     QUANT="Q4_0" ;;
    *) echo "ERROR: MINICPM5_QUANT must be 'Q4_K_M' or 'Q4_0' (got '${QUANT}')" >&2; exit 2 ;;
  esac
fi

RAW_PATH_BASE=""
[ -n "${RAW_MODEL_PATH}" ] && RAW_PATH_BASE="$(basename "${RAW_MODEL_PATH}")"
FILE_QUANT="$(infer_quant "${RAW_MODEL_FILE}")"
PATH_QUANT="$(infer_quant "${RAW_PATH_BASE}")"

[ -n "${QUANT}" ] && [ -n "${FILE_QUANT}" ] && [ "${QUANT}" != "${FILE_QUANT}" ] && {
  echo "ERROR: MINICPM5_QUANT=${QUANT} conflicts with MINICPM5_MODEL_FILE=${RAW_MODEL_FILE}" >&2; exit 2; }
[ -n "${QUANT}" ] && [ -n "${PATH_QUANT}" ] && [ "${QUANT}" != "${PATH_QUANT}" ] && {
  echo "ERROR: MINICPM5_QUANT=${QUANT} conflicts with MINICPM5_MODEL_PATH=${RAW_MODEL_PATH}" >&2; exit 2; }
[ -n "${FILE_QUANT}" ] && [ -n "${PATH_QUANT}" ] && [ "${FILE_QUANT}" != "${PATH_QUANT}" ] && {
  echo "ERROR: MINICPM5_MODEL_FILE=${RAW_MODEL_FILE} conflicts with MINICPM5_MODEL_PATH=${RAW_MODEL_PATH}" >&2; exit 2; }

if [ -z "${QUANT}" ]; then
  if [ -n "${PATH_QUANT}" ]; then QUANT="${PATH_QUANT}"
  elif [ -n "${FILE_QUANT}" ]; then QUANT="${FILE_QUANT}"
  elif [ "${PLATFORM}" = "rk" ]; then QUANT="Q4_0"
  else QUANT="Q4_K_M"
  fi
fi

if [ "${QUANT}" = "Q4_0" ]; then
  MODEL_FILE="${MODEL_FILE:-${Q4_0_FILE}}"
  HF_REPO="${MINICPM5_HF_REPO:-${Q4_0_DEFAULT_REPO}}"
  HF_REVISION="${MINICPM5_HF_REVISION:-${Q4_0_DEFAULT_REV}}"
else
  MODEL_FILE="${MODEL_FILE:-${Q4_K_M_FILE}}"
  HF_REPO="${MINICPM5_HF_REPO:-${Q4_K_M_DEFAULT_REPO}}"
  HF_REVISION="${MINICPM5_HF_REVISION:-${Q4_K_M_DEFAULT_REV}}"
fi

MODEL_PATH="${RAW_MODEL_PATH:-${MODEL_DIR}/${MODEL_FILE}}"
MODEL_BASENAME="$(basename "${MODEL_PATH}")"
EXPECTED_MD5="${MINICPM5_MODEL_MD5:-}"
AUTO_DOWNLOAD="${MINICPM5_AUTO_DOWNLOAD:-1}"
VERIFY_MD5="${MINICPM5_VERIFY_MD5:-1}"
HF_BASE="${HF_ENDPOINT:-https://hf-mirror.com}"
HF_BASE="${HF_BASE%/}"

if [ -z "${EXPECTED_MD5}" ]; then
  if [ "${QUANT}" = "Q4_K_M" ] && [ "${MODEL_FILE}" = "${Q4_K_M_FILE}" ] && [ "${MODEL_BASENAME}" = "${Q4_K_M_FILE}" ]; then
    EXPECTED_MD5="${Q4_K_M_MD5}"
  elif [ "${QUANT}" = "Q4_0" ] && [ "${MODEL_FILE}" = "${Q4_0_FILE}" ] && [ "${MODEL_BASENAME}" = "${Q4_0_FILE}" ]; then
    EXPECTED_MD5="${Q4_0_MD5}"
  fi
fi

HOST="${MINICPM5_HOST:-127.0.0.1}"
PORT="${MINICPM5_PORT:-8000}"
CTX="${MINICPM5_CTX:-4096}"
SLOTS="${MINICPM5_SLOTS:-1}"
MIN_P="${MINICPM5_MIN_P:-0.0}"
THREADS="${MINICPM5_THREADS:-4}"
CPU_AFFINITY="${MINICPM5_CPU_AFFINITY:-}"
DRY_RUN="${MINICPM5_DRY_RUN:-0}"

if [ "${DRY_RUN}" != "1" ] && ! command -v "${LLAMA_SERVER_BIN}" >/dev/null 2>&1 && [ ! -x "${LLAMA_SERVER_BIN}" ]; then
  echo "ERROR: llama-server binary not found: ${LLAMA_SERVER_BIN}" >&2
  exit 127
fi

compute_md5() {
  if command -v md5sum >/dev/null 2>&1; then md5sum "$1" | awk '{print $1}'
  elif command -v md5 >/dev/null 2>&1; then md5 -q "$1"
  else
    echo "ERROR: MINICPM5_VERIFY_MD5=1 requires md5sum or md5 (neither found in PATH); set MINICPM5_VERIFY_MD5=0 to bypass" >&2
    return 1
  fi
}

verify_md5() {
  local path="$1"
  [ "${VERIFY_MD5}" = "1" ] || return 0
  if [ -z "${EXPECTED_MD5}" ]; then
    echo "ERROR: MINICPM5_VERIFY_MD5=1 requires MINICPM5_MODEL_MD5 for custom model (${path}); set MINICPM5_MODEL_MD5=<md5> or MINICPM5_VERIFY_MD5=0" >&2
    return 1
  fi
  local actual matched=0 candidate IFS=','
  actual="$(compute_md5 "${path}")"
  for candidate in ${EXPECTED_MD5}; do
    [ "${actual}" = "${candidate}" ] && { matched=1; break; }
  done
  if [ "${matched}" != "1" ]; then
    echo "ERROR: MD5 mismatch for ${path}: expected ${EXPECTED_MD5}, got ${actual}" >&2
    return 1
  fi
  echo "[minicpm5] verified MD5 (${actual}): ${path}" >&2
}

ensure_model() {
  if [ -f "${MODEL_PATH}" ]; then verify_md5 "${MODEL_PATH}"; return 0; fi
  if [ "${AUTO_DOWNLOAD}" != "1" ]; then
    echo "ERROR: model file missing (${MODEL_PATH}) and MINICPM5_AUTO_DOWNLOAD=${AUTO_DOWNLOAD}" >&2; exit 1
  fi
  if [ "${QUANT}" = "Q4_0" ] && [ "${HF_REPO}" = "${Q4_K_M_DEFAULT_REPO}" ]; then
    echo "ERROR: ${HF_REPO} does not publish ${Q4_0_FILE}; use default ${Q4_0_DEFAULT_REPO} or MINICPM5_QUANT=Q4_K_M" >&2; exit 1
  fi
  mkdir -p "$(dirname "${MODEL_PATH}")"
  local remote_path="${MODEL_FILE}"
  if [ "${HF_REPO}" = "${Q4_0_DEFAULT_REPO}" ] && [ "${MODEL_FILE}" = "${Q4_0_FILE}" ]; then
    remote_path="${Q4_0_DEFAULT_SUBPATH}/${MODEL_FILE}"
  elif [ -n "${MINICPM5_HF_SUBPATH:-}" ]; then
    remote_path="${MINICPM5_HF_SUBPATH%/}/${MODEL_FILE}"
  fi
  local url="${HF_BASE}/${HF_REPO}/resolve/${HF_REVISION}/${remote_path}" tmp="${MODEL_PATH}.tmp.$$"
  trap 'rm -f "${tmp}"' EXIT
  echo "[minicpm5] downloading ${url} -> ${MODEL_PATH}" >&2
  curl -fSL --retry 3 --retry-delay 2 -o "${tmp}" "${url}"
  verify_md5 "${tmp}"
  mv "${tmp}" "${MODEL_PATH}"
  trap - EXIT
}

[ "${DRY_RUN}" != "1" ] && ensure_model

ARGS=("${LLAMA_SERVER_BIN}" -m "${MODEL_PATH}" -a "${MODEL_ALIAS}" --host "${HOST}" --port "${PORT}" -c "${CTX}" -np "${SLOTS}" --jinja --reasoning off --min-p "${MIN_P}")
if [ "${PLATFORM}" = "jetson" ]; then
  ARGS+=(-ngl "${MINICPM5_NGL:-99}")
  [ "${MINICPM5_FLASH_ATTN:-1}" = "1" ] && ARGS+=(--flash-attn on)
  [ -n "${MINICPM5_FIT:-}" ] && ARGS+=(--fit "${MINICPM5_FIT}")
else
  ARGS+=(-ngl 0 -t "${THREADS}")
fi
if [ -n "${MINICPM5_EXTRA_ARGS:-}" ]; then
  # shellcheck disable=SC2206
  EXTRA_ARR=(${MINICPM5_EXTRA_ARGS}); ARGS+=("${EXTRA_ARR[@]}")
fi
if [ "${DRY_RUN}" = "1" ]; then printf '%q ' "${ARGS[@]}"; printf '\n'; exit 0; fi

echo "[minicpm5] starting (${PLATFORM}, ${QUANT}): ${ARGS[*]}" >&2
if [ "${PLATFORM}" = "rk" ] && [ -n "${CPU_AFFINITY}" ] && command -v taskset >/dev/null 2>&1; then
  exec taskset -c "${CPU_AFFINITY}" "${ARGS[@]}"
fi
exec "${ARGS[@]}"
