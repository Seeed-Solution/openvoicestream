# interpret-gateway

Simultaneous interpretation WebSocket gateway bridging streaming ASR (`/asr/stream`) and NLLB HTTP translation (`/translate`).

Protocol specification: [`docs/specs/simul-caption-overlay.md`](../../docs/specs/simul-caption-overlay.md).

## Run

```bash
cd services/interpret-gateway
uv sync
uv run python gateway.py
```

Or with Docker Compose on RK3576 (override alongside the base speech stack):

```bash
TRANSLATOR_IMAGE=<translator-image> \
  docker compose -f deploy/docker-compose.rk.yml -f deploy/docker-compose.rk.interpret.yml up -d
```

Run tests:

```bash
cd services/interpret-gateway
uv run pytest -q
```

Stream a WAV file to measure latency:

```bash
cd services/interpret-gateway
uv run python tools/stream_wav.py /path/to/sample.wav --url ws://127.0.0.1:8630/v1/interpret --src auto --tgt en
```

`tgt=other` translates each segment into the other language (zh→en, en→zh); every `caption` event carries `lang`, the language of the caption text.

## Device-Mic Mode (v0.2)

When a microphone is attached directly to the RK3576 host (onboard ES8311, USB mic, or wireless receiver), the gateway captures ALSA audio via `arecord`, runs a single `tgt=other` interpretation pipeline, and fans out events to multiple WebSocket subscribers on `/v1/captions`.

List available ALSA capture devices and check session status:

```bash
curl -s http://127.0.0.1:8630/v1/audio/devices
curl -s http://127.0.0.1:8630/v1/device-session
curl -s http://127.0.0.1:8630/health
```

Start, pause, resume, and stop the device session (pass `-H "X-Control-Token: $CONTROL_TOKEN"` when `CONTROL_TOKEN` is configured; read-only endpoints and `/v1/captions` do not require the token):

```bash
# Start capture (device: null uses system default; src defaults to "auto";
# optional channel & gain override built-in XVF3800 2ch/6ch mic profiles)
curl -s -X POST http://127.0.0.1:8630/v1/device-session/start \
  -H 'Content-Type: application/json' \
  -H "X-Control-Token: ${CONTROL_TOKEN:-}" \
  -d '{"device":"hw:0,0","src":"auto"}'

# Pause (stops feeding audio to ASR; seg numbering continues on resume)
curl -s -X POST http://127.0.0.1:8630/v1/device-session/pause \
  -H "X-Control-Token: ${CONTROL_TOKEN:-}"

# Resume
curl -s -X POST http://127.0.0.1:8630/v1/device-session/resume \
  -H "X-Control-Token: ${CONTROL_TOKEN:-}"

# Stop (flushes ASR final and returns to idle)
curl -s -X POST http://127.0.0.1:8630/v1/device-session/stop \
  -H "X-Control-Token: ${CONTROL_TOKEN:-}"
```

Subscribe to live captions, session transitions, and 200 ms RMS level events (on connect, subscribers receive the current `session` state plus the latest `source`/`caption` snapshot for the last 20 segments):

```bash
websocat ws://127.0.0.1:8630/v1/captions
```

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `ASR_WS_URL` | `ws://127.0.0.1:8621/asr/stream` | Upstream streaming ASR WebSocket URL (uses server-side VAD auto-finalize) |
| `ASR_VAD_SILENCE_MS` | `900` | Server-side VAD silence threshold query param (`""` to use ASR server default) |
| `TRANSLATOR_URL` | `http://127.0.0.1:9001` | Translator HTTP base URL (`/translate` contract; `""` disables translation, passthrough mode) |
| `TRANSLATOR_LABEL` | `mt-cpu` | Value reported as `translator` in the `ready` event |
| `TRANSLATE_TIMEOUT_S` | `3` | Per-request translator timeout in seconds (falls back to source text on timeout/error) |
| `TAIL_DEBOUNCE_MS` | `250` | Debounce window in milliseconds for volatile tail re-translation (latest request only) |
| `CONTROL_TOKEN` | `""` | Optional shared secret checked against `X-Control-Token` on device-session control endpoints (`start`/`pause`/`resume`/`stop`) only; unset or empty disables auth |
| `AUTO_START` | `0` | Set to `1` to wait for ASR `/readyz` + translator `/health` and auto-start the device session on startup |
| `AUTO_DEVICE_MATCH` | `4-Mic Array\|XVF3800` | Case-insensitive regex matched against `arecord -l` card names for `AUTO_START` and USB hot-plug re-resolution |
| `AUTO_SRC` | `auto` | Source language (`auto`/`zh`/`en`) used by `AUTO_START` |
| `PORT` | `8630` | Gateway HTTP/WebSocket listen port |

## Design Notes

- **Cumulative committed translation**: For each segment (`seg`), `caption.committed` is translated cumulatively from the full `committed_source` of that segment so far, rather than concatenating separate translations of short committed deltas. NLLB-200 produces poor output on isolated 1–3 word fragments; cumulative re-translation per segment keeps sentence coherence while `SegmentCommitter(strategy="retranslation")` locks the source prefix and exposes the volatile tail.
- **Ordered commits + debounced tail**: Committed segments are translated in strict FIFO order. Tail re-translations keep only the latest pending tail per segment after `TAIL_DEBOUNCE_MS` and are discarded once that segment finalizes.
- **Per-segment `rev`**: `rev` starts at `1` for each `seg` and increments monotonically on every `caption` event emitted for that segment.
- **Vendored `SegmentCommitter`**: `interpret_gateway/committer.py` is copied verbatim from `agent/ovs_agent/streaming_translate/committer.py` rather than depending on `openvoicestream-agent` (which pulls in `sounddevice`/PortAudio, `numpy`, `openai`, and the out-of-repo local `voxedge` path dependency).
