# Showroom Director Deployment

`showroom_director` is a standalone OpenVoiceStream voice + button director app that deterministically triggers arm actions over HTTP (`POST /api/trigger`, `POST /api/actions/stop`) and optionally coordinates a Reachy Mini companion (`reachy-mini-daemon`).

## Hardware Tiers & Ports

| Port | Service | J4012 (preferred) | R2100 / CM5 |
|---|---|---|---|
| `5000` | `arm` (`rebot-teleop-interact`, host `nice -10`) | Yes | Yes |
| `8000` | `reachy-mini-daemon` (Mode B only) | B2 local USB / B1 on Reachy | Same |
| `8621` | `speech` (OVS server) | GPU TensorRT | CPU ONNX (`2` ASR + `2` TTS threads) |
| `1828` | `llm` (`edge-llm`) | Optional (`--profile local-llm`) | Not deployed (external LLM optional) |
| `18000` | `director` (button API + dashboard) | Yes | Yes |

> R2000 (CM4) is **not** supported as a main control box.

## Deployment Modes (Config-Only Switch)

- **`mode-a.yaml`** (Mode A): Arm + voice director only (`reachy.enabled: false`; zero Reachy HTTP traffic).
- **`mode-b1.yaml`** (Mode B1): Wireless Reachy Mini (`reachy.enabled: true`, `transport: wireless`, `allow_daemon_restart: false`). Director runs on Reachy CM4 and reaches the main box over LAN (`OVS_SLV_URL`, `REBOT_BASE_URL`).
- **`mode-b2.yaml`** (Mode B2): Wired Reachy Mini connected via USB to the main box (`reachy.enabled: true`, `transport: wired`).

Switch modes by setting `SHOWROOM_CONFIG` in `.env` (no code or image changes).

## Quick Start

1. Copy `.env.example` to `.env` and fill real `REBOT_TRIGGER_TOKEN` (and `OVS_CONTROL_API_KEY` whenever `OVS_DEBUG_DASHBOARD_BIND` is non-loopback).
2. Validate compose configuration:
   ```bash
   docker compose -f deploy/showroom/docker-compose.j4012.yml --env-file deploy/showroom/.env.example config -q
   docker compose -f deploy/showroom/docker-compose.r2100.yml --env-file deploy/showroom/.env.example config -q
   ```
3. Launch on target hardware:
   - J4012 (without local LLM):
     ```bash
     docker compose -f deploy/showroom/docker-compose.j4012.yml up -d
     ```
   - J4012 (with optional local `edge-llm` on `:1828`):
     ```bash
     docker compose -f deploy/showroom/docker-compose.j4012.yml --profile local-llm up -d
     ```
   - R2100 / CM5 (CPU 2+2 threads, no local LLM):
     ```bash
     docker compose -f deploy/showroom/docker-compose.r2100.yml up -d
     ```

## Button Endpoints (`:18000`)

- `POST /api/showroom/action` with `{"action": "dance"}` (or `"lift"`)
- `POST /api/showroom/stop` (valid in every session state including `SLEEPING`, LLM turn, and `SPEAKING`)

Authentication follows `OVS_CONTROL_API_KEY` (`Authorization: Bearer <key>` or `X-OVS-Control-Token: <key>`). Binding `:18000` to any non-loopback address without `OVS_CONTROL_API_KEY` refuses startup.

## On-Site Safety Notice (Contract §9)

- Voice stop and HTTP/web stop buttons are **NOT** emergency stops. An independent physical hardware e-stop MUST be present on site.
- Cutting 24 V causes gravity-loaded joints to drop; select e-stop hardware and keep clearance under the arm accordingly.
- Transition and return paths have no collision detection; clear the workspace before triggering motion.
- **Hardware gates D1–D4 (real XVF3800 audio, R2100 30-min thread soak, offline image install, real arm start/end motion verification) have NOT been executed yet and remain mandatory before field deployment.**
