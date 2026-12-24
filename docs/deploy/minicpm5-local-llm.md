# Optional Local LLM: MiniCPM5-2B (`llama.cpp` on Jetson & Rockchip)

This guide documents running **`openbmb/MiniCPM5-2B-GGUF` (`Q4_K_M`, Apache-2.0, standard `LlamaForCausalLM`)** as an optional lightweight OpenAI-compatible local LLM sidecar for OpenVoiceStream on **Jetson Orin** and **Rockchip RK3588**.

All files are strictly **opt-in** and leave every default profile (`Qwen3.5-4B` TRT-Edge-LLM on Orin NX, `Qwen3-4B` on RK1828, `OVS_TRANSLATOR_BACKEND=none`, and `deploy/conversation/agent-config.yaml`) unchanged.

## Platform Support Matrix

| Target Platform / Path | Status | Measured Speed & Footprint | Recommended Role |
|---|---|---|---|
| **Jetson Orin Nano 8 GB** (CUDA SM87 `llama.cpp`) | **Verified usable** | `40.0 tok/s` (`tg128: 40.8`), `52.8 ms` chat TTFT, `209 ms` tool TTFT, `1,548 MiB` CUDA0 (`~1.72 GiB` total) | **Primary optional local-LLM preset** (co-resides with Qwen3-ASR + Matcha TTS on 8 GB) |
| **Jetson Orin NX 16 GB** (CUDA SM87 `llama.cpp`) | **Verified usable** | `34.3 tok/s` (under ~45% CV load; `~40 tok/s` idle), `58.6 ms` chat TTFT, `1,548 MiB` CUDA0 | Optional lightweight / zero-TRT-build alternative; keep `Qwen3.5-4B` TRT-Edge-LLM (`48.3 tok/s`) as default |
| **RK3588 16 GB** (CPU ARM64 via `Dockerfile.rk` `llama-server`) | **Verified usable (fallback)** | `9.8–11.8 tok/s` (4× A76 `cpuset 4-7`), `~842 ms` warm chat TTFT, `~0.93–1.40 s` warm tool TTFT, `+1.55 GiB` RAM | Optional **zero-NPU-card offline fallback**; cold tool prefill is `~16.9 s` so agent warmup is required |
| **RK3588 + RK1828 PCIe NPU** | **Not applicable — keep `Qwen3-4B`** | Live `Qwen3-4B` RK1828: `74.5 tok/s`, `148 ms` chat TTFT, `11/12` tool-call | No `MiniCPM5` example/export in proprietary RKNN3 V1.0.4 model zoo; `Qwen3-4B` is `~7.5×` faster |
| **RK3588 / RK3576 RKLLM NPU** (`librkllmrt`) | **Not yet supported / unverified** | N/A | `rkllm-toolkit` requires x86_64 conversion host, upstream `rknn-llm` v2.0.0 lists MiniCPM3/4 (not MiniCPM5), and OVS speech already occupies NPU cores for Qwen3-ASR RKLLM + Matcha RKNN |
| **RK3576 4 GB** (e.g. `rk3576-personal`) | **Not feasible (OOM)** | Only `~751 MiB` free RAM alongside speech stack | Insufficient RAM for 1.49 GiB GGUF + KV cache; 8 GB RK3576 CPU (`cat-remote`, untested live due to peer soak) is config-compatible only if `>3 GiB` RAM is free |

> **Do not use `MiniCPM5-1B` with tool calling / MCP:** in no-think voice-assistant testing it passed only `2/9` positive tool calls (`5/12` overall). See [evaluation report](../perf/minicpm5-2b-edge-llm-evaluation-20261224.md).

---

## 1. Model Provenance (Pinned)

- Repository: `openbmb/MiniCPM5-2B-GGUF` (Apache-2.0)
- Pinned revision: `8ad02b786ab81e33d465e1c80562640c55ab2877`
- Artifact: `MiniCPM5-2B-Q4_K_M.gguf` (`1,489.0 MiB`, MD5 `992b33f05c29648987c63e9376c88047`)

`deploy/scripts/run-minicpm5-llama-server.sh` automatically downloads this exact pinned artifact into `MINICPM5_MODEL_DIR` and verifies its MD5 before starting `llama-server`. For devices outside mainland China, set `HF_ENDPOINT=https://huggingface.co` (defaults to `https://hf-mirror.com` for domestic edge devices).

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
# Build (or point MINICPM5_RK_IMAGE / SPEECH_IMAGE at) a Dockerfile.rk image containing /usr/local/bin/llama-server:
#   docker build -f deploy/docker/Dockerfile.rk --target runtime-os -t openvoicestream:rk-slim .
SPEECH_IMAGE=openvoicestream:rk-slim \
  docker compose -f deploy/docker-compose.minicpm5-rk.yml up -d
curl -fsS http://127.0.0.1:8000/health
```

### Option B — Host Binary Launcher (Verified Live on `radxa` RK3588)

```bash
MINICPM5_PLATFORM=rk \
MINICPM5_THREADS=4 \
MINICPM5_CPU_AFFINITY=4-7 \
MINICPM5_LLAMA_SERVER_BIN=/usr/local/bin/llama-server \
MINICPM5_MODEL_DIR=/opt/models/minicpm5-2b \
  deploy/scripts/run-minicpm5-llama-server.sh
```

> **Why `MINICPM5_CPU_AFFINITY=4-7` and `-t 4` on RK3588:** On RK3588's big.LITTLE topology (4× Cortex-A55 on `0-3`, 4× Cortex-A76 on `4-7`), pinning to the 4 big A76 cores achieved **`9.88 tok/s`** (`tg64`) vs **`7.65 tok/s`** across all 8 cores (`+29%` faster), while leaving `0-3` and all NPU cores free for OpenVoiceStream speech.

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
