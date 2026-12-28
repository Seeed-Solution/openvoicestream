# MiniCPM5 Edge LLM Evaluation (Jetson Orin NX / Orin Nano vs 4B Baselines)

**Date:** 2026-12-24  
**Scope:** Pure-text MiniCPM5 LLMs (`MiniCPM5-2B`, `MiniCPM5-1B`; excludes MiniCPM-o / VoxCPM2) evaluated as local OpenAI-compatible LLM backends for OpenVoiceStream.  
**Verdict:** **Conditionally usable — adopt `MiniCPM5-2B-Q4_K_M` (`llama.cpp` CUDA) as an optional lightweight local-LLM preset, primarily to unlock local LLM co-residency on 8 GB Jetson Orin Nano. Do NOT replace the 16 GB Orin NX default `Qwen3.5-4B` (TensorRT-Edge-LLM W4A16 GDN+MTP) baseline. Do NOT use `MiniCPM5-1B` for tool-calling voice agents.**

---

## 1. Environment, Models, and Provenance

### Devices Tested

| Device | Hardware / RAM | OS / Kernel / Drivers | Inference Engine | Background Load During Run |
|---|---|---|---|---|
| `orin-nx` | Jetson Orin NX 16 GB (`15,656 MiB` unified), `MAXN_SUPER` | L4T R36 (`5.15.148-tegra`), CUDA `12.6.68`, TensorRT `10.3.0.30`, SM `87` | `llama.cpp` `b13681` (`1d113fe`, CUDA SM87, `-fa on`) | Active CV containers (`edge-security-demo` + parking bench), baseline `GR3D` 15–48% (all 3 models tested back-to-back under identical load) |
| `orin-nano` | Jetson Orin Nano Super 8 GB (`7,620 MiB` unified), `MAXN_SUPER` | L4T R36 (`5.15.148-tegra`), CUDA `12.6.68`, TensorRT `10.3.0.30`, SM `87` | `llama.cpp` `b13681` (`1d113fe`, CUDA SM87, `-fa on`) | Home Assistant + `edge-waste-app` (`3.1 GiB` baseline RAM); GPU idle (`GR3D` `0%`) |
| `radxa` | Radxa ROCK 5T (RK3588 16 GB) + RK1828 PCIe NPU | Linux `6.1.84-8-rk2410`, RKNPU `v0.9.8` | `edge-llm-rk1828:20260731-kvreuse` (`:1828`), `llama.cpp 1e411d8f`, `librkllmrt v1.2.3` | Live `conversational-voice-speech` (`rk3588-default`) + `conversational-voice-llm` (idle for solo runs; active for coexistence runs) |
| `cat-remote` | RK3576 8 GB (4× A72 + 4× A53, 0 Swap) | Linux `6.1.99-rk3576`, RKNPU `v0.9.8` | `librkllmrt v1.2.3` & `llama.cpp 1e411d8f` | Live `openvoicestream` (`qwen3_asr_rk w4a16_g128` + `matcha_rknn` + `vocos`, `ASR_ENABLED_CPUS=4`, `TTS_NUM_THREADS=4`; NPU `0%` before runs) |

> **Note on unreachable / under-provisioned devices:** `seeed-orin-nx` was unreachable over Tailscale (`connection timed out`); `rk3576-personal` had `3.8 GiB` total RAM (`735–774 MiB` available) and cannot host a 2B local LLM; `rk3576-armbian` timed out and `rk3576-devkit-key` failed SSH auth.

### Models & Licenses

| Model | HF Repository | Pinned Revision | Artifact / Quant | Architecture | License | File Size / MD5 |
|---|---|---|---|---|---|---|
| `MiniCPM5-2B` | `openbmb/MiniCPM5-2B-GGUF` (base `openbmb/MiniCPM5-2B` `@d51d4c66...`) | `8ad02b786ab81e33d465e1c80562640c55ab2877` | `MiniCPM5-2B-Q4_K_M.gguf` (2.52B params) | Standard `LlamaForCausalLM` (42L, 16Q/2KV GQA, 130,560 vocab) | **Apache-2.0** | `1,489.0 MiB` / `992b33f05c29648987c63e9376c88047` |
| `MiniCPM5-1B` | `openbmb/MiniCPM5-1B-GGUF` (base `openbmb/MiniCPM5-1B` `@ac83f813...`) | `5385560dd3e232bcc3577fd9442c332cad2facbd` | `MiniCPM5-1B-Q4_K_M.gguf` (1.08B params) | Standard `LlamaForCausalLM` (24L, 16Q/2KV GQA) | **Apache-2.0** | `656.2 MiB` / `a5f29552a5abcc0533f18066851fe8dc` |
| `Qwen3.5-4B` (same-engine baseline) | `ggml-org/Qwen3.5-4B-GGUF` (base `Qwen/Qwen3.5-4B`) | `8d43d974efc48399cb58957ad49c8b26bf5a109c` | `Qwen3.5-4B-Q4_K_M.gguf` (4.21B params) | Hybrid GDN + Attention (`qwen35`) | **Apache-2.0** | `2,891.6 MiB` / `81172fdbbd53ab5cffcc0f7bb00b799d` |
| `Qwen3.5-4B` (production baseline) | `harvestsu/qwen3.5-4b-gdn-mtp-jetson-artifacts` | `adb1c78fb61513e2d7d8e7f889f6196dbefb1e5e` | TensorRT-Edge-LLM v0.9.1 W4A16 AWQ GDN+MTP 8K | Hybrid GDN + MTP | Apache-2.0 | `3,876 MiB` bundle (recorded in `bench/perf/baselines/edgellm-v091-orin-nx-qualification.json`) |
| `Qwen3-4B` (RK1828 baseline) | `rk1828/opt/llm/qwen3-4b` | Deployed container `edge-llm-rk1828:20260731-kvreuse` | RK1828 NPU W4A16 | `Qwen3ForCausalLM` | Apache-2.0 | Live on `radxa:1828` |

---

## 2. Benchmark Results

All live runs used the identical harness (`bench/perf/eval_minicpm5_voice_llm.py`): bilingual voice-assistant system prompt, 7 OpenAI tool schemas (`home_assistant` + `companion_robot`), thinking disabled, 2 chat + 1 tool warmup turns, 10 chat latency turns (~161 prompt tokens), 10 tool-prompt latency turns (~962–1,032 prompt tokens), 5 sustained 128-token decode turns, 12 tool-calling accuracy cases (9 positive + 3 negative), and 6 voice dialogue quality checks.

### 2A. Same-Engine Comparison (`llama.cpp b13681 CUDA SM87`, `Q4_K_M`, `-c 4096 --flash-attn on --jinja`)

> **Important measurement note:** `llama-server` enables KV prefix caching across turns (`cache_n ≈ 137–140` for chat, `948–1015` for tool prompts), matching multi-turn voice assistant behavior. Both cold first-turn prefill (from `server.log`) and warm prefix-cached p50/p95 TTFT are reported below.

| Device / Model | Chat TTFT warm p50 / p95 (ms) | Tool TTFT warm p50 / p95 (ms) | Cold Prefill 150 / ~962–1031 tok (ms) | Decode p50 / p95 (tok/s) | `llama-bench` pp512 / tg128 (tok/s) | CUDA0 Mem `-np 1 -c 4096` (model + KV + comp) | Tool-Call Pass (Name / Strict Args / Neg) | Leaks (XML / `<think>` / MD) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Orin NX** · `Qwen3.5-4B-Q4_K_M` | 266.8 / 313.0 | 718.8 / 762.6 | 573.9 / 2,437.9 | 15.43 / 15.46 | 480.9 / 15.33 | **3,134 MiB** (2,881 + 178 + 75) | **10/12** (9/9, 7/9, 3/3) | 0 / 0 / 0 |
| **Orin NX** · `MiniCPM5-2B-Q4_K_M` | **58.6 / 73.0** | **237.8 / 254.8** | **197.0 / 889.0** | **34.29 / 35.33** | **1,002.1 / 34.57** | **1,548 MiB** (1,340 + 168 + 40)* | **10/12** (9/9, 7/9, 3/3) | 0 / 0 / 0 |
| **Orin NX** · `MiniCPM5-1B-Q4_K_M` | 26.7 / 37.8 | 32.8 / 40.4 | 79.0 / 334.2 | 70.33 / 71.18 | 2,702.9 / 72.32 | **670 MiB** (543 + 96 + 31)* | **5/12** (2/9, 2/9, 3/3) | 0 / 0 / 0 |
| **Orin Nano 8GB** · `MiniCPM5-2B-Q4_K_M` | **52.8 / 79.2** | **209.0 / 222.8** | **222.4 / 728.5** | **39.98 / 42.86** | **1,233.0 / 40.83** | **1,548 MiB** (1,340 + 168 + 40) | **10/12** (9/9, 7/9, 3/3) | 0 / 0 / 0 |
| **Orin Nano 8GB** · `MiniCPM5-1B-Q4_K_M` | 28.4 / 36.1 | 34.2 / 46.5 | 118.5 / 304.9 | 84.74 / 85.29 | 3,136.4 / 89.42 | **670 MiB** (543 + 96 + 31) | **5/12** (2/9, 2/9, 3/3) | 0 / 0 / 0 |

\* CUDA0 self-allocation is identical on Orin NX and Orin Nano (same SM87 binary, `-np 1 -c 4096`); total process footprint adds ~168 MiB (`MiniCPM5-2B`) / ~127 MiB (`MiniCPM5-1B`) / ~371 MiB (`Qwen3.5-4B`) of pinned `CUDA_Host` buffers.  
\*\* Orin Nano achieved higher throughput than Orin NX (`40.8` vs `34.6 tok/s` for `MiniCPM5-2B`) because both boards share `102 GB/s` LPDDR5 bandwidth in `MAXN_SUPER` mode and Orin Nano had `0%` background GPU load while Orin NX ran co-resident CV detectors (`15–48%` baseline `GR3D`).

### 2B. Cross-Engine Reference Comparison (Different Engines & Quantization — Do Not Conflate with 2A)

| Device / Model | Engine & Quant | Warm TTFT | Decode Throughput | Peak Memory | Tool-Call Pass (This Suite) |
|---|---|---|---|---|---|
| **Orin NX 16GB** · `Qwen3.5-4B` (production default) | TensorRT-Edge-LLM v0.9.1 W4A16 AWQ GDN+MTP 8K | 71–73 ms (short) / ~600 ms (long w/ prefix cache) | **48.26 tok/s** (MTP) / 39.24 tok/s (vanilla) | 2,393 MiB engine peak | Not re-run live here (no TRT container active on `orin-nx`); recorded in `docs/validation/edgellm-v091-production-migration.md` |
| **Radxa RK3588 + RK1828** · `Qwen3-4B` (live) | RK1828 PCIe NPU W4A16 (`:1828`) | 148.5 / 159.5 ms (chat), 426.9 / 531.4 ms (tool) | **74.51 / 75.65 tok/s** | Dedicated RK1828 NPU RAM | **11/12** (8/9 pos, 3/3 neg; failed `tc12` as raw text `'turn_off("阳台灯")'`) |
| **Orin Nano 8GB** · `MiniCPM5-2B` (optional candidate) | `llama.cpp` `b13681` CUDA SM87 `Q4_K_M` (`-c 4096 -np 1`) | **52.8 / 79.2 ms** (chat), **209.0 / 222.8 ms** (tool) | **39.98 / 42.86 tok/s** (`tg128`: 40.83) | **1,548 MiB CUDA0** (~1.72 GiB total) | **10/12** (9/9 tool name, 9/9 valid JSON, 7/9 strict args, 3/3 neg) |

---

## 3. Memory & 8 GB Orin Nano Co-Residency Analysis

On 8 GB Jetson Orin Nano (`7,620 MiB` unified RAM):
- OS + Docker baseline: `~1.3–1.6 GiB`
- OpenVoiceStream speech stack (`Qwen3-ASR 0.6B TRT int4` + `Matcha TRT`): `~1.8–2.2 GiB`
- Remaining budget for local LLM + safety margin: `~3.8–4.5 GiB`
- **`MiniCPM5-2B-Q4_K_M` (`-np 1 -c 4096`)**: `1,548 MiB` CUDA0 + `168 MiB` pinned host = **`~1.72 GiB`** total (`tegrastats` measured `+1,187 MiB` net delta on live `orin-nano`, leaving `3,337 MiB` available even while Home Assistant and `edge-waste-app` were running). **Co-residency with ASR + Matcha TTS on 8 GB Orin Nano is feasible with `>1.8 GiB` headroom.**
- **`Qwen3.5-4B-Q4_K_M` (`-np 1 -c 4096`)**: `3,134 MiB` CUDA0 + `371 MiB` pinned host = **`~3.50 GiB`** total (`2.02×` larger), leaving `<0.5 GiB` headroom alongside ASR + TTS on 8 GB Orin Nano and running at only `15.3 tok/s` in `llama.cpp`.

---

## 4. Tool-Calling & Voice Quality Findings (with Failure Cases)

### Tool-Calling (12 Cases)

- **Native XML parsing works out of the box in `llama.cpp >= b13681`:** `common/parsers/minicpm5.cpp` (`common_chat_dialect_minicpm5`) auto-detects MiniCPM5's `<function name="..."><param name="...">...</param></function>` format and attaches a lazy grammar triggered on `<function`. Result: **9/9 valid JSON**, **0 XML leaks**, **0 `<think>` leaks**, **0 chatter before tool calls**.
- **`MiniCPM5-2B` vs `Qwen3.5-4B` (both 10/12 strict pass):**
  - `tc01_zh_single_on` (`"把客厅灯打开"`): `MiniCPM5-2B` called `turn_on(device="living room light")` under the English system prompt and still exhibited this English-alias prior (`"living room light"`) in live `OpenAICompatBackend` testing even with Chinese tool/system prompts unless a very short explicit Chinese-only instruction was used (`"设备名必须保持用户原话的中文名称，不要翻译成英文"` yielded `"客厅灯"`). `Qwen3.5-4B` preserved `"客厅灯"` verbatim under the English tool schema. Note that `tc03` (`"书房台灯"`) and `tc04` (`"客厅空调"`) were preserved verbatim in Chinese by `MiniCPM5-2B`; for Home Assistant deployments, calling `list_devices()` first or supporting bilingual aliases mitigates this prior.
  - `tc05_zh_robot_head` (`"把头往左转0.5弧度，抬头0.2弧度"`): `MiniCPM5-2B` passed (`yaw=0.5, pitch=0.2`); `Qwen3.5-4B` returned `yaw=-0.5, pitch=0.2` (sign-convention ambiguity).
  - `tc12_tricky_negation` (`"别开卧室灯，把阳台灯关掉"`): **All models struggled** — both `MiniCPM5-2B` and `Qwen3.5-4B` called `turn_off(device="卧室灯")`, and `Qwen3-4B` RK1828 fell back to plain text `'turn_off("阳台灯")'`.
- **`MiniCPM5-1B` failure (5/12 — disqualified for tool use):** Missed 7/9 positive tool calls by replying in natural text (e.g. `"我需要调用 set_temperature 函数..."`), and output Japanese (`"はい、確認しましょう。"`) on Chinese prompt `tc12`.

### Voice Dialogue Quality (6 Cases)

- **`MiniCPM5-2B`:** Concise, spoken Chinese and English (`avg 45–52 chars`), `0` Markdown formatting, `0` `<think>` leaks, and followed the clarification rule on `q03_zh_clarify` (`"好的，请告诉我您希望设置的闹钟时间。"` — whereas `Qwen3.5-4B` hallucinated `"好的，已为您设置明天早上的闹钟。"`). Like `Qwen3-4B` and `Qwen3.5-4B`, it kept Arabic digits in `q02_zh_spoken_numbers` (TTS text normalization handles pronunciation).
- **`MiniCPM5-1B`:** Produced superficial/non-answers on `q02` (`"好的，我将为您播报这个信息。"`) and `q06` (`"好的，我明白了。"`).

### Critical `llama-server` Integration Requirement

OpenVoiceStream's `OpenAICompatBackend` (`agent/ovs_agent/app_mode.py`) sends top-level `{"enable_thinking": false}` when `llm_enable_thinking: false` is configured. In `llama.cpp` (`tools/server/server-common.cpp`), `llama-server` ignores top-level `enable_thinking` and reads `--reasoning off` (or `chat_template_kwargs.enable_thinking`). Therefore, `llama-server` **must** be started with `--reasoning off --jinja --min-p 0.0`.

**Live `OpenAICompatBackend` smoke test (`orin-nano`, `MiniCPM5-2B-Q4_K_M`, `deploy/conversation/agent-config.minicpm5-2b.yaml`):**
- `warmup(enable_thinking=False)`: `graph_warmed=True` (`211–308 ms`), HTTP 200.
- Streaming Chinese chat: `'因为太阳光穿过空气时，短波蓝光更容易散射。'`, `0` `<think>` leaks.
- Multi-turn grounded `ha_tools` workflow (after `list_devices()` returns `客厅灯` and `书房台灯`):
  - `"把客厅灯打开"` → `turn_on({"device": "客厅灯"})`, `text=""`, `finish_reason="tool_calls"`.
  - `"把书房台灯亮度调到百分之六十"` → `set_brightness({"device": "书房台灯", "percent": 60})`, `text=""`, `finish_reason="tool_calls"`.

---

## 5. Rockchip RK3588 / RK3576 / RK1828 Evaluation & Path Audit

### 5A. RK3588 CPU ARM64 Real-Device Measurement (`radxa`, `Dockerfile.rk` Pinned `llama.cpp 1e411d8f5a1e`)

We checked `deploy/docker/Dockerfile.rk`'s pinned `llama.cpp` commit (`1e411d8f5a1e`, PR #22836 `STQ1_0`) and confirmed it **already includes** `common_chat_params_init_minicpm5` (`common/chat.cpp:2949`) and `--reasoning off` (`common/arg.cpp`). Building that exact commit natively on `radxa` (Radxa ROCK 5T, RK3588 16 GB, `cortex-a76.cortex-a55+crypto+dotprod`) inside `/dev/shm` (zero root-disk usage) and running `deploy/scripts/run-minicpm5-llama-server.sh` yielded:

| Configuration (RK3588 CPU, `MiniCPM5-2B-Q4_K_M`, `1e411d8f5a1e`) | `pp128` (tok/s) | `pp512` (tok/s) | `tg64` (tok/s) | Warm Chat TTFT / Decode (`~63 tok`, `cache_n=44`) | Warm Tool TTFT / Decode (`~468 tok`, `cache_n=451`) | Cold Tool Prefill (`463 tok`) | Net RAM Delta / `VmHWM` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **4× Cortex-A76 big cores** (`taskset -c 4-7`, `-t 4`) | `27.61 ± 2.08` | `27.16 ± 0.19` | **`9.88 ± 1.79`** | **`841.9 ms`** / **`9.82 tok/s`** | **`0.93–1.40 s`** / **`11.3–11.8 tok/s`** | `16.9 s` | **`+1,549 MiB`** / `2,956 MiB` |
| All 8 cores (`-t 8`, 4×A76 + 4×A55) | `30.58 ± 0.80` | `28.74 ± 1.63` | `7.65 ± 0.79` | — | — | — | — |

- **Tool-calling & quality smoke on RK3588 (`1e411d8f5a1e`, grounded `list_devices()`):**
  - `"把客厅灯打开"` → `turn_on({"device":"客厅灯"})`, `content=""`, `finish_reason="tool_calls"` (**PASS**)
  - `"把书房台灯亮度调到百分之六十"` → `set_brightness({"device":"书房台灯","percent":60})`, `content=""`, `finish_reason="tool_calls"` (**PASS**)
  - `"今天适合喝茶还是咖啡？"` → `tool_calls=[]`, natural Chinese spoken reply (**PASS**)
  - Zero `<think>` or XML leaks; `Hy-MT1.5-1.8B-1.25bit` (`STQ1_0`) in `Dockerfile.rk` remains untouched.
- **Operational conclusion for RK3588 CPU:** Usable as an **optional zero-NPU-card offline fallback** on 16 GB RK3588 (and 8 GB boards with `>3 GiB` free RAM) when run with **`cpuset: "0-7"` and `-t 4`** (avoids head-on contention with `Qwen3-ASR`'s 4 threads hard-pinned to `4–7`, while keeping solo decode on big A76 cores), warmed at startup, and paired with **`Q4_0`** + OVS server fast-path optimizations (detailed in §5E below).

### 5E. RK3588 End-to-End Voice Pipeline Optimization (`Q4_0` vs `Q4_K_M`, `0-7 -t 4`, Server Fast-Path, KleidiAI Disproof)

Follow-up real-device E2E optimization on `radxa` (RK3588 16 GB, `OVS_PROFILE=rk3588-default`: Qwen3-ASR true-streaming + Matcha ORT/RKNN + `llama-server 1e411d8f`, 600 ms client VAD hangover, ~3.0–3.6 s Chinese speech WAVs fed at 1× real-time over `WS /v2v/stream` with zero client hacks) verified four production improvements:

1. **`Q4_0` vs `Q4_K_M` under `Dockerfile.rk` `CPU_REPACK`:**
   - Standard `Q4_0` (`1,416.4 MiB`; F16-GGUF-sourced MD5 `701dd383c95963dac593170e53d4374c`, BF16-sourced MD5 `aff3ec50f4e512bd4f6e88e4a214e3e4`) activates ARMv8.2 `CPU_REPACK` kernels in `llama.cpp 1e411d8f`, accelerating prefill by **`1.78×–1.96×`** over `Q4_K_M` while scoring **`11/12`** (`0` XML/`<think>` leaks) on the 12-case tool-calling suite (vs `10/12` for `Q4_K_M`).
   - `MiniCPM5-2B-Q4_0.gguf` (`701dd383c95963dac593170e53d4374c`) is hosted at `harvestsu/seeed-local-voice-rk-artifacts` (`rk3588/minicpm5-2b/MiniCPM5-2B-Q4_0.gguf`) and set as the auto-download default for `MINICPM5_PLATFORM=rk` (`MINICPM5_PLATFORM=jetson` retains `Q4_K_M` from `openbmb/MiniCPM5-2B-GGUF`).
2. **KleidiAI `v1.32.0` disproved on RK3588:**
   - Enabling KleidiAI `v1.32.0` on Cortex-A76 (ARMv8.2, no `i8mm`) hit a GCC 12.2 `-O3` ICE and regressed inference speed by **`6%–23%`** vs stock `CPU_REPACK`. Keep KleidiAI disabled.
3. **CPU scheduling (`cpuset: 0-7`, `-t 4`):**
   - `Qwen3-ASR`'s 4 `librkllmrt` threads are hard-pinned to cores `4–7` (Matcha ORT runs on `0–5, 7`). Switching `deploy/docker-compose.minicpm5-rk.yml` default `MINICPM5_CPUSET` from `4-7` to `0-7` (keeping `-t 4`) eliminates head-on core collision during ASR/LLM transitions.
4. **Server-side `LowLatencyTTSBuffer` first-clause split (legacy `/v2v/stream` path) & ASR tail-skip boundary:**
   - `server/core/v2v.py` (`LowLatencyTTSBuffer`): first emitted clause per turn now uses CJK `first_min_chars=6` (soft punctuation) / `first_max_chars=22` (no-punctuation cap in `20–24` range, avoiding 15-char mid-word splits), restoring steady-state `15 / 24 / 40` from chunk #2 and resetting on `flush()` / `abort` (configurable via `OVS_TTS_LOW_LATENCY_FIRST_CLAUSE` and `OVS_TTS_LOW_LATENCY_{CJK,LATIN}_FIRST_{MIN,TARGET,MAX}_CHARS`).
   - *ASR tail-skip (`~110–150 ms`) & `voxedge` engine sync:* Both items are now synced — `third_party/rkvoice-stream` (`363a8fc`) implements energy-gated `prepare_finalize` trailing-silence skip inside the RK Qwen3 ASR backend (default strict zero-sample digital silence, preserving `<400 ms` utterances and low-amplitude tails without protocol changes; configurable via `QWEN3_ASR_SILENT_TAIL_RMS` / `QWEN3_ASR_SILENT_TAIL_PEAK`), and `voxedge 0.0.15a5` (`server/requirements.txt` + `server/main.py` `tts_buffer_options` passthrough) brings full first-clause `LowLatencyTTSBuffer` and turn-cancel parity to `OVS_V2V_ENGINE=voxedge` deployments (such as `deploy/docker-compose.rk3588.yml`).

#### Live Real-Device E2E Latency on `radxa` (600 ms Client VAD, ~3.0–3.6 s Chinese WAV, `MiniCPM5-2B-Q4_0` `0-7 -t 4` + First-Clause TTS*)

| Scenario (`radxa` RK3588, `WS /v2v/stream`) | Baseline (`Q4_K_M`, `4-7 -t 4`, old OVS) Proc / Perceived (ms) | Modified OVS + `Q4_0` + `0-7 -t 4` Proc / Perceived (ms) | Delta (Proc) | Stage Breakdown (Modified Live p50: ASR / LLM TTFT / LLM→TTS start / TTS TTFA) |
|---|---:|---:|---:|---|
| **Pure Chat (cold turn 1)** | — | **5,311.4 / 5,911.4** | — | `1,443.0 / 2,437.2 / 2,996.1 / 872.4 ms` |
| **Pure Chat (warm p50, n=5)** | `3,066.5 / 3,666.4` | **1,921.8 / 2,521.8** | **-37.3%** | `596.8 / 427.4 / 889.2 / 470.0 ms` |
| **7 Tools · Normal Reply (warm p50, n=5)** | `3,987.9 / 4,588.8` | **1,781.1 / 2,381.1** | **-55.3%** | `598.4 / 142.1 / 618.6 / 550.5 ms` |
| **7 Tools · Template Tool-Call (warm p50, n=5)** | `3,659.7 / 4,259.9` | **2,485.8 / 3,085.8** | **-32.1%** | `643.7 / 714.7 (llm_total 1,598.0) / 221.1 ms` (`5/5` exact `turn_on({"device":"客厅灯"})`) |

*First-clause verification (no client `\n` hack):* Server emitted natural Chinese first clauses (`'可以试试深呼吸、'`, `'可以做番茄炒蛋，'`, `'深圳周边有很多好去处，'`, `'我无法获取天气信息，'`); unpunctuated 26-char test cut cleanly at 22 chars; `abort` cleared partial buffer with 0 bleed into the next turn. *Note: the table above includes the ~110–150 ms ASR trailing-silence skip (now implemented in `third_party/rkvoice-stream` `363a8fc` via energy-gated `prepare_finalize`); with trailing-silence skip disabled, expected warm pure-chat p50 is ~2,050–2,080 ms proc (~2,650–2,680 ms perceived).*

### 5B. RKLLM NPU Conversion & ASR/TTS Coexistence (`cat-remote` RK3576 & `radxa` RK3588)

Follow-up conversion and on-device coexistence benchmarking (`openbmb/MiniCPM5-2B` pinned SHA `d51d4c66ed6602a87bb6db31e61f0517e04cac22`, `rkllm-toolkit 1.2.3` on an `x86_64` WSL2 host with RTX 3060 12 GB, matching on-device `librkllmrt.so v1.2.3` ABI) established that **`MiniCPM5-2B` converts cleanly in `37–55 s` (`normal` quantization, ~15.2 GiB host RAM)** and runs standalone with coherent Chinese output and exact JSON extraction, **but suffers severe NPU/IOMMU contention when run concurrently with `Qwen3-ASR (RKLLM) + Matcha (RKNN)`**.

- **Measurement contract:** Native C++ `librkllmrt.so v1.2.3` runner (`top_k=1`, `temperature=0.0`, `repeat_penalty=1.05`, `max_context=2048`, `max_new=80`, `embed_flash=1`, `enabled_cpus=4`, `base_domain_id=2` to isolate from OVS RKNN domain `0` and ASR RKLLM domain `1`); concurrent load overlapped 5× `/asr`, 5× `/tts`, and 5× `/tts/stream` requests against live `openvoicestream` (`127.0.0.1:8621`) while MiniCPM5-2B ran 12 back-to-back generations.

| Device / Scenario (RKLLM `v1.2.3`, `base_domain_id=2`) | Load / `VmHWM` | Min Sys `MemAvail` | LLM TTFT (median) | LLM Decode (solo / overlap) | ASR Latency / RTF (vs baseline) | TTS `/tts/stream` TTFA (vs baseline) | Contention Observation |
|---|---:|---:|---:|---:|---:|---:|---|
| **RK3576 (`cat-remote`)** · Baseline A (ASR+TTS only, `zh.wav` 5.59 s) | — | 3,929 MB | — | — | **1,750.8 ms / 0.313** (`enc` 666.7 / `llm` 1,054.7) | **720.4 ms** | Core0 24–40%, Core1 21–48%, 0 errors |
| **RK3576** · Solo `w4a16_g128` 2-core (1,951 MB) | 4.17 s / **1,701.6 MB** | 2,234 MB | **465.8 ms** | **6.06 tok/s** | — | — | Core0/1 56–64%, 0 errors |
| **RK3576** · Solo `w4a16_g128` 1-core (1,849 MB) | 3.80 s / 1,592.3 MB | 2,351 MB | 498.5 ms | 5.38 tok/s (-11.2%) | — | — | Core0 62–74%, Core1 0% |
| **RK3576** · Solo `w8a8` 2-core (2,717 MB) | 10.77 s / 2,468.1 MB | 1,460 MB | 516.7 ms | 4.11 tok/s (-32.2%) | — | — | DDR-bound; slower and +767 MB vs `w4a16_g128` |
| **RK3576** · Concurrent `w4a16_g128` 2-core | 4.08 s / **1,702.0 MB** | 2,181 MB | 665.7 ms (peak 1,150) | **4.45 tok/s** (-26.6%) | **6,129.8 ms / 1.096 (+250.1%)** (`llm` **5,168.1 ms, +390.0%**) | **1,912.8 ms (+165.5%)** | High-freq `dmesg` `switch iommu domain 0 ↔ 2`; 0 OOM |
| **RK3576** · Concurrent `w4a16_g128` 1-core | 3.86 s / 1,592.4 MB | 2,297 MB | 651.9 ms (peak 1,073) | 4.09 tok/s (-24.0%) | **6,464.6 ms / 1.156 (+269.2%)** (`llm` **5,569.1 ms, +428.0%**) | 1,284.5 ms (+78.3%) | Helps RKNN TTS/enc, worsens RKLLM ASR on Core0 |
| **RK3588 (`radxa`)** · Baseline A (ASR+TTS only, `case0.wav` 2.88 s) | — | 9,962 MB | — | — | **584.6 ms / 0.203** | **389.5 ms** | Core0–2 13–65% |
| **RK3588** · Solo `w8a8` 3-core (2,698 MB) | 3.33 s / **2,455.0 MB** | 4,534 MB* | **214.9 ms** | **8.21 tok/s** | — | — | Core0 72%, Core1/2 65% |
| **RK3588** · Solo `w8a8` 1-core (2,678 MB) | 3.33 s / 2,420.9 MB | 4,630 MB* | 412.0 ms | 4.04 tok/s (-50.8%) | — | — | Core0 78–82%, Core1/2 0% |
| **RK3588** · Concurrent `w8a8` 3-core | 3.34 s / 2,455.2 MB | 4,537 MB* | 255.3 ms (peak 555.6) | 6.44–7.62 tok/s (-7% to -22%) | **2,741.9 ms / 0.952 (+369.0%)** (worst 4,088 ms) | **945.7 ms (+142.8%)** | High-freq `switch iommu domain 0 ↔ 2`; 0 OOM |
| **RK3588** · Concurrent `w8a8` 1-core | 3.20 s / 2,421.0 MB | 4,582 MB* | 565.5 ms (peak 642.7) | 3.42–3.78 tok/s (-6% to -15%) | **5,747.2 ms / 1.996 (+883.1%)** (worst 7,131 ms) | 588.9 ms (+51.2%) | 1-core lengthens Core0 holds; ASR collapses |

\* `radxa` runs loaded the 2.70 GB `.rkllm` artifact from `/dev/shm` (`tmpfs`) to avoid touching `/` (4.5 GB free).

- **Root cause & operational boundary:**
  1. RKNPU `v0.9.8` performs global millisecond-rate IOMMU domain switches (`0 ↔ 2`) under concurrent RKNN + RKLLM workloads, and both `Qwen3-ASR` RKLLM and `MiniCPM5-2B` contend on **NPU Core0**. Capping LLM to `num_npu_core=1` frees Core1/2 for RKNN TTS/encoder (reducing TTS TTFA penalty from `+166% → +78%` on RK3576 and `+143% → +51%` on RK3588), but lengthens per-token Core0 occupancy and pushes RKLLM ASR even further past real-time (`RTF 1.156` / `1.996`).
  2. Therefore, RKLLM NPU co-residency is **viable only for strict half-duplex / serial turns (or explicit `rkllm_abort` before ASR on barge-in)**, and OpenVoiceStream does not yet ship a generic RKLLM OpenAI tool-call server.
  3. **Why RK3588 CPU `Q4_K_M` (`9.8–11.8 tok/s`) outpaces RK3588 NPU `w8a8` (`8.21 tok/s`):** 2.52B decode is DDR-bandwidth bound; 4-bit `Q4_K_M` (`1.49 GB`) transfers roughly half the weight bytes per token compared to 8-bit `w8a8` (`2.70 GB`). Upstream `rknn-llm v2.0.0` adds RK3588 W4A16/W4A8 support, which requires upgrading on-device `librkllmrt` ABI and separate live verification.

### 5C. RK3576 8 GB CPU `llama.cpp` vs RKLLM Coexistence (`cat-remote`, `ASR_ENABLED_CPUS=4`)

Direct on-device benchmarking on `cat-remote` (RK3576 8 GB, 4× Cortex-A72 `4–7` @ 2.21 GHz + 4× Cortex-A53 `0–3` @ 2.02 GHz, ARMv8.0 **without `dotprod`/`i8mm`**, `llama-server 1e411d8f`, `MiniCPM5-2B-Q4_K_M.gguf` MD5 `992b33f05c29648987c63e9376c88047`) **disqualifies CPU `llama.cpp` on RK3576**:

- **Core scaling on RK3576 (unlike RK3588):** Because A72 and A53 share baseline ARMv8.0 NEON, full 8 cores (`-t 8`) outperformed 4 big cores (`taskset -c 4-7 -t 4`) solo: `pp128` `9.09` vs `6.34 tok/s` (`+43.4%`), `pp512` `8.85` vs `6.13 tok/s` (`+44.4%`), `tg64` `5.18` vs `5.01 tok/s`.
- **Cold prefill hard blocker (`-t 8`):** Cold 157-tok chat TTFT = **`18.0 s`** (`8.77 tok/s`), estimated 463-tok tool prompt = **`~52.3 s`**, full 7-tool 961-tok prompt (827 new tok) = **`103.9 s`** (`8.09 tok/s`). Even with KV prefix cache hit, warm TTFT remained **`2.41 s`** (chat) to **`3.65 s`** (tool).
- **Coexistence comparison on `cat-remote` (same `zh.wav` 5.59 s ASR & 23-char TTS via `127.0.0.1:8621`, live OVS `ASR_ENABLED_CPUS=4`, `TTS_NUM_THREADS=4`):**

| Scenario (`cat-remote`, RK3576 8 GB) | LLM `VmHWM` / Min `MemAvail` | LLM TTFT (solo → overlap) | LLM Decode (solo → overlap) | ASR Latency / RTF (vs baseline) | ASR `enc` / `llm` Breakdown | TTS `/tts/stream` TTFA (vs baseline) | IOMMU Domain-2 & Contention |
|---|---:|---:|---:|---:|---:|---:|---|
| **Baseline A** (ASR+TTS only, CPU run) | — / 3,877 MB | — | — | **1,776.2 ms / 0.318** | 664.5 / 1,080.5 ms | **714.3 ms** | OVS internal `0↔1` only |
| **RKLLM `w4a16_g128` 2-core** (concurrent) | 1,702 / 2,181 MB | 465.8 → **665.7 ms** | 6.06 → **4.45 tok/s** (-26.6%) | **6,129.8 ms / 1.096 (+250.1%)** | 911.0 / 5,168.1 ms (+390.0%) | 1,912.8 ms (+165.5%) | High-freq `0↔2` IOMMU + Core0 |
| **CPU `llama.cpp` `-t 8`** (concurrent) | 1,731 / 3,648 MB* | 3,520 → **4,799 ms** (warm; cold 18–104 s) | 5.11 → **2.67 tok/s** (ASR, -47.7%) / **2.14 tok/s** (TTS, -58.1%) | **5,825.6 ms / 1.042 (+228.0%)** | 704.8 / **5,188.8 ms (+380.2%)** | **1,143.2 ms (+60.0%)** | 0 domain-2 switches; 100% CPU + DDR contention |
| **CPU `llama.cpp` `4-7` `-t 4`** (concurrent) | 1,731 / 3,641 MB* | **6,461–8,645 ms** (peak 10,795) | 5.01 → 4.33 / 3.54 tok/s | **19,681.7 ms / 3.520 (+1,008.1%)** | 994.8 / **18,769.0 ms (+1,637.1%)** | **2,451.3 ms (+243.2%)** | Direct collision with OVS `ASR_ENABLED_CPUS=4` threads pinned to `4–7` |

\* CPU `llama.cpp` `mmap`s the 1.49 GB GGUF file (Linux counts clean file pages in `MemAvailable`, so `MemAvailable` reads `~3.64 GB` while active working set `VmHWM` is `1.73–1.77 GB`, matching RKLLM's `1.70 GB`).

- **RK3576 8 GB final selection:** Default recommendation is **local ASR + TTS + external LLM** (LAN Orin / RK3588+RK1828 or cloud API). For strictly offline single-board fallback, choose **RKLLM `w4a16_g128` 2-core (`base_domain_id=2`, `max_context=2048`, `embed_flash=1`) + strict half-duplex / `rkllm_abort`** — **do not use CPU `llama.cpp`**.

### 5D. RK1828 PCIe NPU (`radxa`)

- **RK1828 PCIe NPU (`radxa`):** **Keep existing `Qwen3-4B`.** Verified against `deploy/rk1828-runtime/MANIFEST.json` and the on-device RKNN3 V1.0.4 model zoo: RKNN3/RKLLM3 V1.0.4 uses a closed model-zoo worker (`rknn_qwen3_demo`) with no `MiniCPM5` example or conversion recipe, and live `Qwen3-4B` already achieves `74.5 tok/s` / `11/12` tool-call accuracy (`~7.5×` faster than RK3588 CPU and `~9×` faster than RK3588 RKLLM `w8a8`).

---

## 6. Containerized Build & End-to-End Verification (Jetson & RK)

Both optional sidecar Docker builds and `docker compose up -d` E2E lifecycles were verified end-to-end:

| Sidecar Stack | Build Host / Image | Image Size / Build Time | Startup to `healthy` | `docker stats` / Footprint | Live Container E2E Smoke (`/health`, Streaming Chat, Grounded `turn_on`) | Graceful `down` |
|---|---|---|---|---|---|---|
| **Jetson Orin Nano** (`deploy/docker/Dockerfile.jetson.minicpm5` + `deploy/docker-compose.minicpm5-jetson.yml`) | `orin-nano` (JetPack 6.2 / SM87), `openvoicestream-minicpm5-jetson:local` (`5f0c84f0add4`) | **`482 MB`** (`48m22s` cold `-j4` on Orin Nano; `1m22s` cached runtime rebuild) | **`14s`** (`running/healthy`, `3.20s` CUDA0 load) | `594.9 MiB / 2.5 GiB` cgroup RSS (+ ~1.55 GiB Tegra unified GPU `nvmap`; `2.2 GiB` host RAM still available alongside HA + `edge-waste-app`) | `/health` 200; CUDA0 `847 tok/s` prompt eval; streaming Chinese reply (`134 ms` TTFT); grounded `turn_on({"device":"客厅灯"})` (`text=""`, `finish="tool_calls"`, `0` `<think>`/XML leaks) | **`1s`**, port `8000` released |
| **RK Sidecar** (`deploy/docker/Dockerfile.rk --target runtime-os` + `deploy/docker-compose.minicpm5-rk.yml`) | `spark` (ARM64 Linux), `openvoicestream:rk-minicpm5-test` (`7662166a7951`) | **`241 MB`** (`3.0s` using `llama-server-builder` `1e411d8f5a1e` cache; `curl`/`taskset`/`md5sum`/`libggml-cpu-armv8.*.so` verified) | **`12s`** (`running/healthy`, `MINICPM5_CPUSET=0-3`) | `2.045 GiB / 3.0 GiB` (68.15%) | `/health` 200; live `OpenAICompatBackend` (`agent-config.minicpm5-2b.yaml`) warmup (`4,217 ms`), streaming Chinese reply, grounded `turn_on({"device":"客厅灯"})` (`text=""`, `finish="tool_calls"`, `0` leaks) | **`0.3s`**, port `8000` released |

**Real defects caught and fixed during container verification:**
1. `.dockerignore` excluded `deploy/scripts/run-minicpm5-llama-server.sh` (`CopyIgnoredFile`) — added explicit `!deploy/scripts/` and `!deploy/scripts/run-minicpm5-llama-server.sh` allowlist entries.
2. `Dockerfile.jetson.minicpm5` originally pulled a 5.35 GB `l4t-jetpack` builder, had a mistyped `LLAMA_CPP_COMMIT` suffix, and lacked `cuda-nvml-dev-12-6` (`nvml.h` required by `ggml-cuda.cu`) — refactored to minimal `ubuntu:22.04` + CUDA 12.6 build packages (`482 MB` final image) with exact `b13681` SHA `1d113fe07aaf9ab8cd2348b386df10c6df711374` and `cuda-nvml-dev-12-6`.
3. Without `NVIDIA_VISIBLE_DEVICES=all` and `NVIDIA_DRIVER_CAPABILITIES=compute,utility` on a plain `ubuntu:22.04` runtime image, JetPack `nvidia-container-runtime` omitted `/dev/nvmap` (`NvRmMemInitNvmap failed`) and `llama-server` silently fell back to CPU — fixed in both `Dockerfile.jetson.minicpm5` and `deploy/docker-compose.minicpm5-jetson.yml`, verified `CUDA0: Orin` offload in container logs, and locked with a unit test in `agent/tests/test_minicpm5_preset.py`.

---

## 7. Reproduction

```bash
# 1. Start llama-server via the repo launcher (Jetson CUDA or RK3588 CPU)
MINICPM5_PLATFORM=jetson deploy/scripts/run-minicpm5-llama-server.sh
# or on RK3588 (all 8 cores with -t 4 to avoid Qwen3-ASR 4-7 contention; Q4_0 recommended):
# MINICPM5_PLATFORM=rk MINICPM5_QUANT=Q4_0 MINICPM5_THREADS=4 MINICPM5_CPU_AFFINITY=0-7 \
#   deploy/scripts/run-minicpm5-llama-server.sh

# 2. Run unified 5-metric voice LLM evaluation
python3 bench/perf/eval_minicpm5_voice_llm.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model MiniCPM5-2B \
  --label minicpm5-2b-q4km \
  --min-p 0.0 \
  --out results/minicpm5-2b-q4km.eval.json
```
