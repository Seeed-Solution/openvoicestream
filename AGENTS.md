# AGENTS.md — seeed-local-voice

Repository-level operational boundaries for coding agents. Keep this file short
and reserve it for rules that cannot be enforced by CI or tests.

## 1. Three-Repository Boundaries

- **`seeed-local-voice` (this repo)**: Product & deployment shell — FastAPI
  `server/`, standalone `agent/` (`ovs_agent`, own uv venv), `configs/`,
  `deploy/`.
- **`../voxedge` (sibling repo)**: Pure-Python core library (numpy-only, no env
  reads, no CUDA/torch at import). Publish a new PyPI version **before** bumping
  any pin here; never commit wheels under `deploy/wheels/`.
- **`../voxedge-engine` & `third_party/`**: Native TensorRT-Edge-LLM overlay and
  submodules (`rkvoice-stream`, `qwen3-edgellm-jetson`). CI checks out with
  submodules disabled.
- **Migration twins**: Do **not** add new features to `server/core/coordinator.py`
  or `server/core/capability_resolver.py` (target lives in `voxedge/engine/`).

## 2. Physical Hardware & Device Safety Red Lines

Source of truth: `agent/ovs_agent/apps/voice_rebot_arm/RUNBOOK.md`.

- On `seeed-orin-nx`, **`/dev/ttyACM1`** is Damiao B601-DM; **`/dev/ttyACM0` is
  SO-ARM — DO NOT TOUCH**.
- `voice-rebot-arm` (B601-DM) and `voice-arm` (SO-ARM) share the single
  reSpeaker mic and 16 GB RAM and are mutually exclusive. Never `stop`/`down`
  shared `seeed-voice` or `edge-llm` containers.
- Any real-arm motion, HTTP action test (`/actions/*/test`), or eye-in-hand
  calibration (`hand_eye.npz`) requires a clear table and a human at the e-stop.

## 3. Single Authorities & Executable Gates

- **`VOXEDGE_VERSION` pin**: `server/requirements.txt` is the single authority.
  `tests/test_voxedge_version_pin.py` enforces sync across non-archive
  Dockerfiles, `scripts/build_voxedge_wheel.sh`, `.github/workflows/ci.yml`, and
  `DEVELOP.md`.
- **Agent HTTP auth**: `/api/control/*` uses `OVS_CONTROL_API_KEY` (`Bearer` or
  `X-OVS-Control-Token`); `/api/mcp/*` uses `X-Admin-Token` plus `verify_csrf`
  same-origin checks (`agent/ovs_agent/plugins/mcp_manager.py`).
- **Offline verification gates** (mirroring `.github/workflows/ci.yml`):
  ```bash
  PYTHONPATH=. pytest server/tests \
    --ignore=server/tests/test_kokoro_dualbucket_execution.py
  PYTHONPATH=. pytest tests \
    --ignore=tests/test_v2v_latency.py \
    --ignore=tests/test_promote_edgellm_v010_release_lock.py \
    --ignore=tests/test_spark_llm_cache_patch.py \
    --ignore=tests/test_v010_candidate_release_contract.py
  (cd agent && uv sync --extra rebot --extra mcp --extra e2e \
    && uv pip install --no-deps silero-vad==6.2.1 \
    && REQUIRE_CHROMIUM=1 REQUIRE_SILERO=1 uv run --no-sync pytest tests \
       --ignore=tests/e2e --ignore=tests/test_e2e_orin.py)
  (cd bench/asr_bench && uv run --with pytest pytest test_bench_collection.py -q)
  ```
- **Test layering**:
  - **L1 Behavior & safety invariants** (hard-locked in CI): state machines, auth/CSRF, safety guards, `exit_words == []`, language locking.
  - **L2 Black-box golden voice eval** (`deploy/showroom/eval_voice_live.py`): run before field rollouts or model/engine swaps.
  - **L3 Config sanity bounds**: assert valid ranges rather than pinning live tuning numbers.

## 4. On-Demand References

- Architecture & dataflow: `ARCHITECTURE.md`, `DEVELOP.md`
- Config & profiles: `docs/CONFIGURATION.md`
- Active & archived specs: `docs/specs/README.md`
- Control API & auth: `docs/guides/agent-control-api-and-auth.md`
- Upstream NPU/TRT/ASR quirks & ops: `docs/known-issues/`, `docs/ops/`
