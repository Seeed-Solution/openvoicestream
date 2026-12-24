# Optional Local LLM: MiniCPM5-2B (`llama.cpp` CUDA)

This guide documents running **`openbmb/MiniCPM5-2B-GGUF` (`Q4_K_M`)** as an optional lightweight OpenAI-compatible LLM for OpenVoiceStream.

## Positioning

| Target Board | Recommended Local LLM | Role of `MiniCPM5-2B-Q4_K_M` |
|---|---|---|
| **Jetson Orin Nano 8 GB** | **`MiniCPM5-2B-Q4_K_M`** (`llama.cpp` CUDA) | **Recommended optional local preset** (`~1.72 GiB` total, `40 tok/s`, `53 ms` chat TTFT, co-resides with Qwen3-ASR + Matcha TTS) |
| **Jetson Orin NX 16 GB** | `Qwen3.5-4B` (TensorRT-Edge-LLM v0.9.1 W4A16 GDN+MTP) | Optional lightweight / zero-TRT-build alternative (`34–41 tok/s`, `1.51 GiB` CUDA0); does **not** replace the default `Qwen3.5-4B` TRT stack |
| **RK3588 + RK1828** | `Qwen3-4B` (RK1828 PCIe NPU, `74.5 tok/s`) | Not recommended (no RK1828 NPU build) |

> **Do not use `MiniCPM5-1B` with tool calling / MCP:** in no-think voice-assistant testing it passed only `2/9` positive tool calls (`5/12` overall). See [evaluation report](../perf/minicpm5-2b-edge-llm-evaluation-20261224.md).

## 1. Download Verified GGUF Weights

- Repository: `openbmb/MiniCPM5-2B-GGUF` (Apache-2.0, standard `LlamaForCausalLM`)
- Pinned revision: `8ad02b786ab81e33d465e1c80562640c55ab2877`
- Artifact: `MiniCPM5-2B-Q4_K_M.gguf` (`1,489.0 MiB`, MD5 `992b33f05c29648987c63e9376c88047`)

```bash
# On devices behind GFW, set HF_ENDPOINT=https://hf-mirror.com
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
huggingface-cli download openbmb/MiniCPM5-2B-GGUF MiniCPM5-2B-Q4_K_M.gguf \
  --revision 8ad02b786ab81e33d465e1c80562640c55ab2877 \
  --local-dir /opt/models/minicpm5-2b
```

## 2. Start `llama-server` (Requires `llama.cpp >= b13681`)

`llama.cpp >= b13681` includes the native MiniCPM5 XML tool-call dialect (`common/parsers/minicpm5.cpp`) with lazy grammar constraints.

```bash
# Build once on Jetson Orin (SM 87, CUDA 12.6):
# cmake -B build -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release
# cmake --build build --target llama-server -j4

llama-server \
  -m /opt/models/minicpm5-2b/MiniCPM5-2B-Q4_K_M.gguf \
  -a MiniCPM5-2B \
  --host 127.0.0.1 \
  --port 8000 \
  -ngl 99 \
  -c 4096 \
  -np 1 \
  --jinja \
  --flash-attn on \
  --reasoning off \
  --min-p 0.0
```

### Why Each Flag Matters

- **`--jinja`**: enables `common_chat_dialect_minicpm5` so `<function name="...">` XML tool calls are returned as standard OpenAI `tool_calls`.
- **`--reasoning off`**: **mandatory** for OpenVoiceStream. `ovs-agent` sends top-level `enable_thinking: false` (DashScope / `edge-llm` convention), which `llama-server` ignores unless `--reasoning off` is set on the server.
- **`--min-p 0.0`**: OpenBMB's recommended setting to prevent repetition loops caused by `llama.cpp`'s default `min_p=0.05`.
- **`-np 1 -c 4096`**: allocates a single 4K KV slot (`168 MiB`), keeping total CUDA0 allocation at `1,548 MiB` for 8 GB Orin Nano co-residency.

## 3. Point `ovs-agent` at MiniCPM5-2B

Use the optional preset `deploy/conversation/agent-config.minicpm5-2b.yaml` (leaves the default `agent-config.yaml` unchanged):

```bash
ovs-agent run conversation --config deploy/conversation/agent-config.minicpm5-2b.yaml
```

Or override the default conversation compose via environment variables:

```bash
LLM_BACKEND=openai_compat \
LLM_BASE_URL=http://127.0.0.1:8000/v1 \
LLM_API_KEY=EMPTY \
LLM_MODEL=MiniCPM5-2B
```

> **Known quirk for Chinese smart-home tool calls:** without prior device grounding, `MiniCPM5-2B` can emit an English device alias (e.g. `"living room light"` for `"客厅灯"`). In live multi-turn `OpenAICompatBackend` testing on `orin-nano`, once `list_devices()` returned the Chinese device list (`客厅灯`, `书房台灯`), `MiniCPM5-2B` emitted exact Chinese arguments (`turn_on({"device":"客厅灯"})`, `set_brightness({"device":"书房台灯","percent":60})`) verbatim. Pair with `list_devices()` grounding or bilingual alias matching in the downstream resolver.
