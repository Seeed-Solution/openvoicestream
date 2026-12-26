# 通用展厅 `showroom_director` 现场部署与从零启动手册（契约 v1.2）

首场默认形态为 **B2（有线 Reachy Mini + 主控盒 + 机械臂）**，音频使用 **Reachy Mini 自带 USB 麦克风与喇叭**。主控盒分 **J4012** 与 **RK3576（8 GB）** 两档（本期不做 R2100；R2000/CM4 不作主控盒）；形态 A（无 Reachy）与形态 B1（无线 Reachy）仅通过切换配置文件即可启用。

---

## 1. 端口规划与硬件分档（严禁端口冲突）

| 端口 | 服务 | 运行方式 | J4012 | RK3576（8 GB） |
|---|---|---|---|---|
| `5000` | `arm` (`rebot-teleop-interact`) | 宿主机（`nice -10`） | 有 | 有 |
| `8000` | `reachy-mini-daemon`（形态 B） | 宿主机（B2 本机 / B1 在 Reachy） | B2 本机 | 同左（**RK3576 本机运行尚未验证，见 §2.3 & D5**） |
| `8621` | `speech`（OVS 语音服务） | Docker (`host` 网络) | GPU TensorRT | NPU，`rk3576-default`（Qwen3-ASR + Matcha，中文 V2V p50 `1020 ms`），基于 `deploy/docker-compose.rk.yml` 覆盖 |
| `1828` | `llm` (`edge-llm`) | Docker（可选） | 可选 `--profile local-llm` | **不部署**（`docker-compose.minicpm5-rk.yml` 注明 RK3576 不可行）；可接外部 LLM 或留空走固定兜底话术 |
| `18000` | `director`（语音导演与按钮 API） | Docker (`host` 网络) | 有 | 有 |

> **关键端口铁律**：`:8000` 专供 `reachy-mini-daemon` 使用。J4012 启用本地 `edge-llm` 时**必须使用 `:1828`**（`docker-compose.j4012.yml` 已固定 `PORT: "1828"`）。切勿混用 `deploy/docker-compose.jetson-rebot.yml`（其 `EDGE_LLM_HOST_PORT` 默认是 `8000`，会与 Reachy 冲突）。

---

## 2. 现场开测前置：获取含 `showroom_director` 的 Agent 镜像（J4012 与 RK3576 通用）

仓库现有已发布镜像 `sensecraft-missionpack.seeed.cn/solution/ovs-agent:voiceagent-20260921-bargein.4`（见 `deploy/IMAGE-TAGS.md`，2026-09-21 构建）**不包含**本分支新增的 `agent/ovs_agent/apps/showroom_director/` 与 `debug_dashboard.py` 按钮路由扩展点，直接拉取旧镜像无法启动 `showroom_director`。

### 方式 A（推荐，J4012 与 RK3576 通用）：直接构建 arm64 Agent 镜像

`deploy/docker/Dockerfile.rk.agent` 是纯 Debian 12 + Python + PortAudio + ONNX/sherpa-onnx（含 Silero VAD 与 KWS 模型）镜像，**不含任何 RKNN 或 CUDA 依赖**，同一份 `linux/arm64` 镜像可在 **RK3576 与 J4012 上通用**。

在仓库根目录执行（J4012 / RK3576 本机或任意 arm64 构建机）：
```bash
docker build -f deploy/docker/Dockerfile.rk.agent -t ovs-agent:showroom-director .
```
若在构建机打包离线传到目标盒子：
```bash
docker save ovs-agent:showroom-director | gzip -1 > ovs-agent-showroom-director.tar.gz
# 在目标盒子导入：
gunzip -c ovs-agent-showroom-director.tar.gz | docker load
```
然后在 `deploy/showroom/.env` 中保持 `AGENT_IMAGE=ovs-agent:showroom-director`。

### 方式 B（临时快速验证）：热挂载本地源码（仅限基于 `Dockerfile.rk.agent` 的已有镜像）

`Dockerfile.rk.agent` 以 `pip install --no-deps -e /opt/slv/agent` 方式安装，若目标机已有基于 `Dockerfile.rk.agent` 构建的 `ovs-agent` 镜像（具备 `voxedge==0.0.15a4`、Silero VAD 与 KWS 模型），临时调试可在 `director.volumes` 中额外挂载本地 `agent/ovs_agent`：
```yaml
# J4012（相对 deploy/showroom/）:
- ../../agent/ovs_agent:/opt/slv/agent/ovs_agent:ro
# RK3576（以 -f deploy/docker-compose.rk.yml 为首文件，路径相对 deploy/）:
- ../agent/ovs_agent:/opt/slv/agent/ovs_agent:ro
```
> 注意：旧的 `voiceagent-20260921-bargein.4` 携带 `voxedge 0.0.15a0`，建议现场优先采用 **方式 A 重新构建**，避免依赖漂移。

---

## 3. 形态 B2 从零启动步骤（按现场执行顺序）

### 第 1 步：硬件接线与清场（上电前）

1. **物理急停就位**：确认独立硬件急停开关接在机械臂 24 V 供电回路且在操作员触手可及处；清空机械臂下方与运动包络内所有杂物（断 24 V 时重力关节会下坠，回零与过渡段无碰撞检测）。
2. **连接机械臂从臂**：从臂 USB 串口接入主控盒，记录稳定路径 `/dev/serial/by-id/...`（不要用会漂移的 `/dev/ttyUSB*`）。
3. **连接有线 Reachy Mini**：通过 USB 将 Reachy Mini 接入主控盒，确认串口/USB 权限 udev 规则（参考官方 `pollen-robotics/reachy_mini` `docs/source/SDK/installation.md`：`1a86:55d3` 与 `38fb:1001`）已配置。
4. **确认音频设备可见**：
   ```bash
   arecord -l
   aplay -l
   ```
   确认 Reachy Mini 自带 USB 麦克风与喇叭可见；默认 `AUDIO_INPUT_DEVICE=auto` / `AUDIO_OUTPUT_DEVICE=auto`，若宿主机接有多块声卡，在 `.env` 中写死对应设备名。

### 第 2 步：启动宿主机机械臂服务（`:5000`）

在 `rebot-teleop-interact` 侧按契约 v1.2 启动机械臂服务：
- 以 `nice -10` 运行；
- 固定 `SLAVE_PORT=/dev/serial/by-id/...`，设置 `MASTER_PORT=none`；
- 关闭开机自动循环播放（否则 `/api/trigger` 永远返回 `ARM_BUSY`）；
- 开启鉴权：`REBOT_REQUIRE_AUTH=1`，设置互不相等的 `REBOT_ADMIN_TOKEN` 与 `REBOT_TRIGGER_TOKEN`；
- 动作库配置 `dance`、`lift` 两个 key，并通过 `scripts/check_showcase_actions.py` 校验；
- 健康检查：`curl -fsS http://127.0.0.1:5000/api/health`。

### 第 3 步：启动有线 `reachy-mini-daemon`（`:8000`）

在主控盒上启动 `reachy-mini-daemon` 并验证：
```bash
curl -fsS http://127.0.0.1:8000/api/state/full
```
- **RK3576 特别提示（未验证项）**：官方 `pollen-robotics/reachy_mini` 文档仅注明通用 Linux（Python 3.10–3.12、手动安装 GStreamer + PyGObject、udev 规则）及 Raspberry Pi OS arm64（`reachy-mini-os`），**没有 RK3576（Debian 12 / Linux 6.1.99）上的官方验证记录**。选用 RK3576 跑形态 B2 前，必须先现场完成门禁 **D5**（确认 `reachy-mini-daemon`、其原生依赖轮子与 GStreamer/USB 在 RK3576 宿主机上能正常安装启动且拔插不掉线）。

### 第 4 步：准备 `.env`（严禁将 token 写入 YAML 或 compose）

```bash
cp deploy/showroom/.env.example deploy/showroom/.env
```
按实际环境填写：
- `AGENT_IMAGE=ovs-agent:showroom-director`
- `SHOWROOM_CONFIG=mode-b2.yaml`（首场默认）
- `REBOT_TRIGGER_TOKEN=<触发专用 token>`
- `ARM_AZIMUTH_DEG=<Reachy 看向机械臂的方位角，度>`
- 若开放局域网侧屏访问 `:18000`：设置 `OVS_DEBUG_DASHBOARD_BIND=0.0.0.0` **并设置** `OVS_CONTROL_API_KEY=<随机强密钥>`（未设 key 会拒绝启动）
- LLM 配置：
  - **J4012 开本地 LLM**：`LLM_BASE_URL=http://127.0.0.1:1828/v1`
  - **RK3576 或无 LLM**：`LLM_BASE_URL` 留空即可正常启动（闲聊自动播固定兜底话术，机械臂触发不受影响）；若接局域网/云端外部 LLM，填其 OpenAI 兼容 URL、key 与模型名。

### 第 5 步：按盒子型号启动 Docker Compose（二选一）

#### 档位一：J4012（Jetson Orin NX）
```bash
# 校验 compose 配置
docker compose -f deploy/showroom/docker-compose.j4012.yml --env-file deploy/showroom/.env config -q
# 仅语音 + 导演（无本地 LLM）
docker compose -f deploy/showroom/docker-compose.j4012.yml --env-file deploy/showroom/.env up -d
# 同时启用本地 edge-llm（固定端口 :1828，不占用 :8000）
docker compose -f deploy/showroom/docker-compose.j4012.yml --profile local-llm --env-file deploy/showroom/.env up -d
```

#### 档位二：RK3576（8 GB，基于 `deploy/docker-compose.rk.yml` 覆盖）

**RK3576 宿主机前置条件**：
1. 宿主机须已就绪 `/opt/rknn-matmul-parallel`（或通过 `RKNN_MATMUL_PARALLEL_DIR` 指定实际目录）与 RKNN NPU 驱动设备（`/dev/rknpu`）；语音容器需 `privileged: true` 并挂载 `/dev`。
2. 语音镜像沿用 `deploy/docker-compose.rk.yml` 默认值 `sensecraft-missionpack.seeed.cn/solution/seeed-local-voice:rk-20261209-asrfix`（`deploy/IMAGE-TAGS.md` 注明**禁止退回** `rk-20260803b`，旧标签会丢失 5 s 滑窗前文本并泄漏 prompt 词）。
3. **内存上限与风险说明**：基础文件 `deploy/docker-compose.rk.yml` 默认 `mem_limit: 7500m`（接近 8 GB 整机上限）。根据仓库 `docs/perf/minicpm5-2b-edge-llm-evaluation-20261224.md`（§5B/§5C `cat-remote` RK3576 8 GB 无 swap 实测 Baseline A），系统 + 活跃 `openvoicestream`（`rk3576-default`）剩余可用内存 `3,877–3,929 MB`（合计占用约 `4.0 GB`）。因此展厅覆盖文件将 `speech` 默认限制为 `RK3576_SPEECH_MEM_LIMIT=5000m`、`director` 限制为 `768m`，为宿主机 OS + `arm` + `reachy-mini-daemon` 预留约 `3 GB`；但**四服务同时长跑（含 `reachy-mini-daemon`）尚未在 8 GB RK3576 实测**，属于高优先风险项，须通过 **D2** 30 分钟压测确认无 OOM / 不降频。
4. **首次联网下载与离线预置（D3）**：
   - 首次联网启动默认 `RK_ARTIFACT_AUTO_DOWNLOAD=1`，会从 HuggingFace `harvestsu/seeed-local-voice-rk-artifacts`（集合 `rk3576-multilang-2026-05-17`，清单 `deploy/artifacts/rk_manifest.json`，国内可设 `HF_ENDPOINT=https://hf-mirror.com`）下载模型至 Docker 卷 `rk-asr-models` 与 `rk-tts-models`。
   - **断网/离线交付做法**：先在有网环境预热一次（或将校验通过的 `rk-asr-models`、`rk-tts-models` 卷数据导入目标盒），对照 `deploy/artifacts/rk_manifest.json` 核验校验和，再在 `.env` 中设置 **`RK_ARTIFACT_AUTO_DOWNLOAD=0`**，确保断网重启不访问任何外网即可 healthy。

校验并启动（在仓库根目录执行，通过多文件覆盖组合，不改动原 `deploy/docker-compose.rk.yml`）：
```bash
docker compose \
  -f deploy/docker-compose.rk.yml \
  -f deploy/showroom/docker-compose.rk3576.yml \
  --env-file deploy/showroom/.env config -q

docker compose \
  -f deploy/docker-compose.rk.yml \
  -f deploy/showroom/docker-compose.rk3576.yml \
  --env-file deploy/showroom/.env up -d
```

### 第 6 步：上电冒烟与首次受监护验证

1. 确认健康：`curl -fsS http://127.0.0.1:8621/readyz`（若 J4012 开了 `--profile local-llm`，再查 `http://127.0.0.1:1828/health`）。
2. 先验按钮停止（任何会话状态含休眠下应返回 200，且不触发唤醒）：
   ```bash
   curl -fsS -X POST http://127.0.0.1:18000/api/showroom/stop \
     -H "Authorization: Bearer ${OVS_CONTROL_API_KEY}"
   ```
3. **有人监护、手握物理急停**，在清场状态下先各触发 1 次 `dance`、`lift` 看清「起始回零 → 过渡 → 动作 → 结束回零」路径，确认 Reachy 转向 `ARM_AZIMUTH_DEG` 并保持至 `GET /api/runs/{id}` 终态（或被停止）后回中。

---

## 4. 切换形态 A / B1（仅改配置，不改代码）

| 形态 | 配置文件 | 适用场景 | 额外环境变量 |
|---|---|---|---|
| **B2（首场默认）** | `mode-b2.yaml` | 有线 Reachy Mini + 盒子 + 机械臂 | `SHOWROOM_CONFIG=mode-b2.yaml` |
| **A** | `mode-a.yaml` | 无 Reachy，盒子 + 机械臂 + XVF3800 麦 | `SHOWROOM_CONFIG=mode-a.yaml`（零 Reachy 请求） |
| **B1** | `mode-b1.yaml` | 无线 Reachy（director 跑在 Reachy CM4 跨网连盒子） | `SHOWROOM_CONFIG=mode-b1.yaml`、`OVS_SLV_URL=ws://<盒子IP>:8621/v2v/stream`、`REBOT_BASE_URL=http://<盒子IP>:5000`（`transport: wireless` 永不重启 daemon） |

---

## 5. 按钮入口（`:18000`）与安全须知（契约 v1.2 §9）

- 触发：`POST /api/showroom/action` JSON `{"action": "dance"}` / `{"action": "lift"}`
- 停止：`POST /api/showroom/stop`（全状态可用，先发机械臂停止，不等待 TTS/LLM/Reachy，不触发唤醒）
- **语音停止与网页/实体 HTTP 按钮都不是急停**，现场必须有独立物理急停。
- 切断 24 V 时重力关节会下坠；回零和过渡路径是关节空间直接插值、无碰撞检测，触发前须人工清场。
- 停止后机械臂**带力矩就地保持当前姿态，不会自动回零**（下次触发会自动先回零）。
- **真机未验证提示**：真机门禁 **D1–D5**（D5 仅 RK3576，含 `reachy-mini-daemon` 在 RK3576 宿主机上的可行性）均尚未在真机执行，正式布展前必须逐项验证。
