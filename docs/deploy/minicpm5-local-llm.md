# Optional Local LLM: MiniCPM5-2B (`llama.cpp` on Jetson & Rockchip)

This guide documents running **`openbmb/MiniCPM5-2B-GGUF` (`Q4_K_M`, Apache-2.0, standard `LlamaForCausalLM`)** as an optional lightweight OpenAI-compatible local LLM sidecar for OpenVoiceStream on **Jetson Orin** and **Rockchip RK3588**.

All files are strictly **opt-in** and leave every default profile (`Qwen3.5-4B` TRT-Edge-LLM on Orin NX, `Qwen3-4B` on RK1828, `OVS_TRANSLATOR_BACKEND=none`, and `deploy/conversation/agent-config.yaml`) unchanged.

## Platform Support Matrix

| Target Platform / Path | Status | Measured Speed & Footprint | Recommended Role |
|---|---|---|---|
| **Jetson Orin Nano 8 GB** (CUDA SM87 `llama.cpp`) | **Verified usable** | `40.0 tok/s` (`tg128: 40.8`), `52.8 ms` chat TTFT, `209 ms` tool TTFT, `1,548 MiB` CUDA0 (`~1.72 GiB` total) | **Primary optional local-LLM preset** (co-resides with Qwen3-ASR + Matcha TTS on 8 GB) |
| **Jetson Orin NX 16 GB** (CUDA SM87 `llama.cpp`) | **Verified usable** | `34.3 tok/s` (under ~45% CV load; `~40 tok/s` idle), `58.6 ms` chat TTFT, `1,548 MiB` CUDA0 | Optional lightweight / zero-TRT-build alternative; keep `Qwen3.5-4B` TRT-Edge-LLM (`48.3 tok/s`) as default |
| **RK3588 16 GB** (CPU ARM64 via `Dockerfile.rk` `llama-server`) | **Verified usable (fallback)** | `Q4_K_M`: `9.8–11.8 tok/s` (`~842 ms` warm chat TTFT, `~0.93–1.40 s` warm tool TTFT, `+1.55 GiB` RAM); **`Q4_0` (RK default) + `0-7 -t 4` + first-clause TTS**: `1.78×–1.96×` faster prefill (`11/12` tool-call), live `radxa` validation reached warm E2E p50 `1,921.8 ms` pure / `2,521.8 ms` perceived (chat, with ASR tail-skip benchmark) | Optional **zero-NPU-card offline fallback**; `MINICPM5_PLATFORM=rk` defaults to **`Q4_0`** (auto-downloaded from `harvestsu/seeed-local-voice-rk-artifacts`) and **`cpuset: 0-7` with `-t 4`** (avoids head-on contention with Qwen3-ASR threads pinned to `4–7`). Faster than RK3588 NPU `w8a8` (`8.21 tok/s`); do **not** enable KleidiAI on A76 (`6%–23%` slower + GCC 12.2 `-O3` ICE) |
| **RK3588 + RK1828 PCIe NPU** | **Not applicable — keep `Qwen3-4B`** | Live `Qwen3-4B` RK1828: `74.5 tok/s`, `148 ms` chat TTFT, `11/12` tool-call | No `MiniCPM5` example/export in proprietary RKNN3 V1.0.4 model zoo; `Qwen3-4B` is `~7.5×` faster |
| **RK3588 / RK3576 RKLLM NPU** (`librkllmrt v1.2.3`) | **Half-duplex only (no OVS server yet)** | Exported in `37–55 s` (`rkllm-toolkit 1.2.3`). Standalone: RK3576 `w4a16_g128` 2-core **`6.06 tok/s` / `466 ms` TTFT / `VmHWM 1.70 GB`**; RK3588 `w8a8` 3-core **`8.21 tok/s` / `215 ms` TTFT** | Concurrent overlap with `Qwen3-ASR (RKLLM) + Matcha (RKNN)` contends on NPU Core0 and RKNPU `v0.9.8` IOMMU domains (RK3576 ASR RTF `0.313 → 1.096` `+250%`, TTS TTFA `+166%`; RK3588 ASR RTF `0.203 → 0.952` `+369%`, TTS TTFA `+143%`; 1-core cap worsens ASR to `1.156` / `1.996`). Use **strict half-duplex turns or `rkllm_abort` before ASR** (`base_domain_id=2`) |
| **RK3576 8 GB** (CPU ARM64 `llama.cpp`) | **Not viable (disqualified)** | Full 8-core cold prefill `8.1–9.1 tok/s` (`18.0 s` chat / `~52.3 s` 463-tok / `103.9 s` 961-tok), warm TTFT `2.41–3.65 s`, decode `4.83–5.23 tok/s` (`2.14–2.67 tok/s` concurrent) | A72+A53 are ARMv8.0 (no `dotprod`/`i8mm`); concurrent `-t 8` pushes ASR RTF `0.318 → 1.042` (`+228%`), and pinning `4-7` collides with OVS `ASR_ENABLED_CPUS=4` (ASR RTF **`3.520`**, `+1,008%`). **Recommended for RK3576 8 GB: local ASR+TTS + external LLM**; offline single-board fallback should use RKLLM `w4a16_g128` 2-core + half-duplex/`rkllm_abort` |
| **RK3576 4 GB** (e.g. `rk3576-personal`) | **Not feasible (OOM)** | Only `~735–751 MiB` free RAM alongside speech stack | Insufficient RAM for 1.49 GiB GGUF + KV cache or 1.70 GiB RKLLM runtime |

> **Do not use `MiniCPM5-1B` with tool calling / MCP:** in no-think voice-assistant testing it passed only `2/9` positive tool calls (`5/12` overall). See [evaluation report](../perf/minicpm5-2b-edge-llm-evaluation-20261224.md).

---

## 1. Model Provenance (Pinned)

- **Jetson default (`MINICPM5_PLATFORM=jetson`, `MINICPM5_QUANT=Q4_K_M`)**:
  - Repository: `openbmb/MiniCPM5-2B-GGUF` (Apache-2.0), pinned revision `8ad02b786ab81e33d465e1c80562640c55ab2877`
  - Artifact: `MiniCPM5-2B-Q4_K_M.gguf` (`1,489.0 MiB`, MD5 `992b33f05c29648987c63e9376c88047`)
- **RK3588 default (`MINICPM5_PLATFORM=rk`, `MINICPM5_QUANT=Q4_0`)**:
  - Repository: `harvestsu/seeed-local-voice-rk-artifacts`, path `rk3588/minicpm5-2b/MiniCPM5-2B-Q4_0.gguf` (`1,416.4 MiB`, `1.78×–1.96×` faster prefill under `Dockerfile.rk` `CPU_REPACK` and `11/12` tool-calling accuracy with 0 leaks)
  - Verified provenance MD5s accepted by `run-minicpm5-llama-server.sh`:
    - `701dd383c95963dac593170e53d4374c` (default uploaded artifact; quantized from official `openbmb/MiniCPM5-2B-GGUF/MiniCPM5-2B-F16.gguf` via `llama-quantize MiniCPM5-2B-F16.gguf MiniCPM5-2B-Q4_0.gguf Q4_0`)
    - `aff3ec50f4e512bd4f6e88e4a214e3e4` (quantized from official `openbmb/MiniCPM5-2B` BF16 safetensors)

`deploy/scripts/run-minicpm5-llama-server.sh` automatically downloads the platform-default artifact (`Q4_0` on `rk`, `Q4_K_M` on `jetson`) into `MINICPM5_MODEL_DIR` and enforces strict MD5 verification before starting `llama-server` (custom model files require `MINICPM5_MODEL_MD5` unless `MINICPM5_VERIFY_MD5=0`). For devices outside mainland China, set `HF_ENDPOINT=https://huggingface.co` (defaults to `https://hf-mirror.com` for domestic edge devices).

---

## 2. Jetson Orin Deployment (8 GB Orin Nano / 16 GB Orin NX)

### Option A — Optional Sidecar Docker Compose (Recommended, Verified Live on `orin-nano`)

Builds `deploy/docker/Dockerfile.jetson.minicpm5` (`ubuntu:22.04` + minimal CUDA 12.6 build packages → `482 MB` runtime image, `llama.cpp` `1d113fe07aaf9ab8cd2348b386df10c6df711374` / `b13681`, CUDA SM87) and launches loopback `127.0.0.1:8000` (`healthy` in `~14s` on Orin Nano):

```bash
# From repo root on Jetson Orin (JetPack 6.2 / CUDA 12.6):
docker compose -f deploy/docker-compose.minicpm5-jetson.yml up -d --build
curl -fsS http://127.0.0.1:8000/health
```

For builds in mainland China, pass mirror overrides via environment variables (`MINICPM5_JETSON_BASE_IMAGE`, `MINICPM5_UBUNTU_APT_MIRROR=mirrors.tuna.tsinghua.edu.cn`, `MINICPM5_CUDA_APT_REPO=https://developer.download.nvidia.cn/compute/cuda/repos/ubuntu2204/sbsa`). Both the Dockerfile and compose file set `NVIDIA_VISIBLE_DEVICES=all` and `NVIDIA_DRIVER_CAPABILITIES=compute,utility` so JetPack's `nvidia-container-runtime` mounts `/dev/nvmap` and `/dev/nvhost-gpu` for `CUDA0: Orin` offload.

### Option B — Host Binary Launcher (Verified Live on `orin-nano`)

```bash
MINICPM5_PLATFORM=jetson \
MINICPM5_LLAMA_SERVER_BIN=/path/to/llama-server \
MINICPM5_MODEL_DIR=/opt/models/minicpm5-2b \
  deploy/scripts/run-minicpm5-llama-server.sh
```

---

## 3. Rockchip RK3588 Deployment (CPU ARM64, No RK1828 Card)

`deploy/docker/Dockerfile.rk` **already** builds `/usr/local/bin/llama-server` at `llama.cpp` commit `1e411d8f5a1e` (PR #22836 `STQ1_0`), which we verified directly on `radxa` (RK3588) already includes `common_chat_params_init_minicpm5` (XML tool calling) and `--reasoning off` without affecting `Hy-MT1.5-1.8B-1.25bit` translation.

### Option A — Optional Sidecar Docker Compose (Reuses `Dockerfile.rk` Image, Verified on ARM64)

```bash
# Default RK3588 Q4_0 (auto-downloads from harvestsu/seeed-local-voice-rk-artifacts):
SPEECH_IMAGE=openvoicestream:rk-slim \
  docker compose -f deploy/docker-compose.minicpm5-rk.yml up -d

# Optional fallback to upstream Q4_K_M (openbmb/MiniCPM5-2B-GGUF):
MINICPM5_QUANT=Q4_K_M SPEECH_IMAGE=openvoicestream:rk-slim \
  docker compose -f deploy/docker-compose.minicpm5-rk.yml up -d
curl -fsS http://127.0.0.1:8000/health
```

### Option B — Host Binary Launcher (Verified Live on `radxa` RK3588)

```bash
MINICPM5_PLATFORM=rk \
MINICPM5_QUANT=Q4_0 \
MINICPM5_THREADS=4 \
MINICPM5_CPU_AFFINITY=0-7 \
MINICPM5_LLAMA_SERVER_BIN=/usr/local/bin/llama-server \
MINICPM5_MODEL_DIR=/opt/models/minicpm5-2b \
  deploy/scripts/run-minicpm5-llama-server.sh
```

> **Why `MINICPM5_CPUSET=0-7` + `-t 4` (not `4-7`) and `Q4_0` on RK3588 (and why NOT KleidiAI or RK3576):**
> 1. **CPU scheduling (`0-7` + `-t 4`):** On RK3588 (`4× A55` on `0–3`, `4× A76` on `4–7`), `Qwen3-ASR`'s 4 `librkllmrt` threads are hard-pinned to cores `4–7` (and Matcha ORT runs on `0–5, 7`). Hard-pinning `llama-server` to `4–7` causes direct contention during ASR/LLM overlap; allowing `cpuset: 0-7` with `-t 4` lets Linux CFS keep solo LLM decode on the 4 big A76 cores while migrating off `4–7` whenever Qwen3-ASR is active.
> 2. **`Q4_0` vs `Q4_K_M`:** Under `Dockerfile.rk` (`llama.cpp 1e411d8f`) `CPU_REPACK` kernels, `Q4_0` speeds up prefill by **`1.78×–1.96×`** over `Q4_K_M` and scored **`11/12`** (`0` leaks) on the 12-case tool-calling suite (vs `10/12` for `Q4_K_M`).
> 3. **Do NOT enable KleidiAI (`v1.32.0`) on RK3588:** On Cortex-A76 (ARMv8.2, no `i8mm`), KleidiAI hits a GCC 12.2 `-O3` ICE and regresses performance by **`6%–23%`**.
> 4. **Do NOT deploy on RK3576:** ARMv8.0 A72+A53 lacks `dotprod`/`i8mm`; live `cat-remote` testing showed `18–104 s` cold prefill and severe `ASR_ENABLED_CPUS=4` core contention (`ASR RTF 3.520` when pinned to `4–7`).

---

## 4. Connect `ovs-agent`

Use the optional preset `deploy/conversation/agent-config.minicpm5-2b.yaml` (leaves the default `deploy/conversation/agent-config.yaml` unchanged):

```bash
ovs-agent run conversation --config deploy/conversation/agent-config.minicpm5-2b.yaml
```

Or override environment variables in an existing conversation stack:

```bash
LLM_BACKEND=openai_compat \
LLM_BASE_URL=http://127.0.0.1:8000/v1 \
LLM_API_KEY=EMPTY \
LLM_MODEL=MiniCPM5-2B
```

### Mandatory `llama-server` Flags & Operational Notes

- **`--jinja`**: enables native MiniCPM5 XML tool-call parsing (`common_chat_dialect_minicpm5` / `common_chat_params_init_minicpm5`).
- **`--reasoning off`**: **mandatory** for OpenVoiceStream. `ovs-agent` sends top-level `enable_thinking: false`, which `llama-server` ignores unless `--reasoning off` is set on the server.
- **`--min-p 0.0`**: OpenBMB's recommended setting to avoid repetition loops from `llama.cpp`'s default `min_p=0.05`.
- **`-np 1 -c 4096`**: allocates one 4K KV slot (`168 MiB` on Jetson) for single-session voice co-residency.
- **Chinese smart-home device-name grounding:** without prior device grounding, `MiniCPM5-2B` can emit an English device alias (e.g. `"living room light"` for `"客厅灯"`). In live multi-turn `OpenAICompatBackend` testing on both `orin-nano` and `radxa` (RK3588), once `list_devices()` returned the Chinese device list (`客厅灯`, `书房台灯`), `MiniCPM5-2B` emitted exact Chinese arguments (`turn_on({"device":"客厅灯"})`, `set_brightness({"device":"书房台灯","percent":60})`) verbatim.
- **V2V server-path scope (`legacy /v2v/stream` vs `OVS_V2V_ENGINE=voxedge`):** The first-clause `LowLatencyTTSBuffer` (`6 / 22 / 22` -> `15 / 24 / 40`) takes effect on the default legacy `/v2v/stream` handler (`OVS_V2V_ENGINE` unset, as used by `conversational-voice-speech` and `agent-config.minicpm5-2b.yaml` client-loop). Deployments enabling `OVS_V2V_ENGINE=voxedge` (such as `deploy/docker-compose.rk3588.yml` RK1828 server-loop) use `voxedge`'s internal `LowLatencyTTSBuffer` and will receive parity in `voxedge 0.0.15a5`. Energy-based RK ASR trailing-silence skip (`~110–150 ms` on `client_eos`) is likewise deferred to `rkvoice-stream` / `voxedge 0.0.15a5` so server-side `client_eos` never truncates `<400 ms` utterances or unpadded tails.
