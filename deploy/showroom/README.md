# 通用展厅 `showroom_director` 现场从零启动手册（契约 v1.3）

**首场正式部署方案**：**J4012 + 有线 Reachy Mini（形态 B2）+ 机械臂，仅动作模式（`dialogue_enabled: false`，不接任何 LLM）**。音频使用 **Reachy Mini 自带 USB 麦克风与喇叭**。

> RK3576（8 GB）备选模板与形态 A / B1 切换见文档后半部分（§4、§5）。

---

## 1. 首场（J4012 + B2 + 仅动作模式）拓扑与端口

| 端口 | 服务 | 运行方式 | 说明 |
|---|---|---|---|
| `5000` | `arm` (`rebot-teleop-interact`) | 宿主机（`nice -10`） | 机械臂控制服务，开启鉴权（`REBOT_REQUIRE_AUTH=1`） |
| `8000` | `reachy-mini-daemon` | 宿主机（有线 USB） | Reachy Mini 守护进程（**:8000 专供 Reachy，严禁被任何其它服务占用**） |
| `8621` | `speech`（OVS 语音服务） | Docker (`host` 网络) | GPU TensorRT ASR + Matcha TTS（不含 `edge-llm`） |
| `18000` | `director`（`showroom_director`） | Docker (`host` 网络) | 确定性语音路由 + 按钮入口；默认 `dialogue_enabled: false` + `NoopLLM`，零 LLM 请求 |

> 仅动作模式与路由规则：
> - 启动时零 LLM 连接、零 warmup 请求、零可用性探测，不因无 LLM 报错或拖慢启动。
> - **动作路由采用白名单整句匹配**：规整并剥唤醒词后，整句须完整匹配 `[礼貌/祈使前缀]* + [可选对象] + 配置短语 + [语气/礼貌后缀]*`（无任何剩余字）才触发；抬举类可选对象通过 YAML 中 `actions.<key>.objects` 配置（如 `lift.objects: [把机械臂, 把手臂, 把它, 把盒子, 把箱子, 把东西]`）。
> - **停止路由采用宽松安全匹配**：含「停下/停止/停手/停机/放下来/别跳/不要跳/不要举/别动…」以及「否定 + 动作短语」（如「不要跳舞」「别举起来」）均幂等触发停止级联，绝不触发动作。
> - 疑问/叙述或未命中话语不进对话，改播可配置固定提示（默认「我可以跳舞，也可以举起来，直接跟我说就行。」），**每次唤醒最多提示一次**，同一唤醒周期内后续未命中保持安静。

---

## 2. 首场从零启动步骤（J4012 + B2 + 仅动作模式，按现场顺序执行）

### 第 1 步：硬件接线、清场与音频确认（上电前）

1. **物理急停就位**：独立硬件急停开关接在机械臂 24 V 供电回路且触手可及；清空机械臂下方与运动包络内的所有杂物（断 24 V 时重力关节下坠，回零与过渡段无碰撞检测）。
2. **连接机械臂从臂**：USB 串口接入 J4012，记录稳定路径 `/dev/serial/by-id/...`（不要用会漂移的 `/dev/ttyUSB*`）。
3. **连接有线 Reachy Mini**：USB 接入 J4012，确认 USB 权限 udev 规则（`1a86:55d3` 与 `38fb:1001`，见官方 `pollen-robotics/reachy_mini` `docs/source/SDK/installation.md`）。
4. **确认 Reachy USB 音频可见**：
   ```bash
   arecord -l
   aplay -l
   ```
   确认 Reachy Mini 的 USB 麦克风与喇叭已识别；默认 `AUDIO_INPUT_DEVICE=auto` / `AUDIO_OUTPUT_DEVICE=auto`，若机器接有多个 USB 声卡，记下设备名写入 `.env` 固定。

### 第 2 步：准备含 `showroom_director` 的 Agent 镜像（关键，周一开测前必做）

仓库现有已发布镜像 `sensecraft-missionpack.seeed.cn/solution/ovs-agent:voiceagent-20260921-bargein.4`（2026-09-21 构建）**不含** `showroom_director` 与 `debug_dashboard.py` 按钮路由扩展点，不能直接运行本应用。

#### 方式 A（推荐，J4012 与 RK3576 通用）：构建 arm64 镜像
`deploy/docker/Dockerfile.rk.agent` 是纯 Debian 12 + Python + PortAudio + ONNX/sherpa-onnx（内置 Silero VAD 与 KWS 模型）镜像，不含任何 RKNN 或 CUDA 依赖，在 J4012 与 RK3576（linux/arm64）上通用。

在仓库根目录执行：
```bash
docker build -f deploy/docker/Dockerfile.rk.agent -t ovs-agent:showroom-director .
```
若在构建机打包后离线传到 J4012：
```bash
docker save ovs-agent:showroom-director | gzip -1 > ovs-agent-showroom-director.tar.gz
# 在目标盒子导入：
gunzip -c ovs-agent-showroom-director.tar.gz | docker load
```

#### 方式 B（临时快速验证）：热挂载本地源码（仅限基于 `Dockerfile.rk.agent` 的已有镜像）
若目标机已有基于 `Dockerfile.rk.agent` 构建的 `ovs-agent` 镜像（具备 `voxedge==0.0.15a4`），临时调试可在 `director.volumes` 中额外挂载：
```yaml
# J4012（相对 deploy/showroom/）:
- ../../agent/ovs_agent:/opt/slv/agent/ovs_agent:ro
# RK3576（以 -f deploy/docker-compose.rk.yml 为首文件，相对 deploy/）:
- ../agent/ovs_agent:/opt/slv/agent/ovs_agent:ro
```
> 旧镜像 `voiceagent-20260921-bargein.4` 携带 `voxedge 0.0.15a0`，现场请优先使用方式 A 重新构建。

### 第 3 步：启动宿主机机械臂服务（`:5000`）

在 `rebot-teleop-interact` 侧启动机械臂服务：
- 以 `nice -10` 运行；
- 固定 `SLAVE_PORT=/dev/serial/by-id/...`，设置 `MASTER_PORT=none`；
- 关闭开机自动循环播放（否则触发永远返回 `ARM_BUSY`）；
- 开启鉴权：`REBOT_REQUIRE_AUTH=1`，设置互不相等的 `REBOT_ADMIN_TOKEN` 与 `REBOT_TRIGGER_TOKEN`；
- 确认动作库已配 `dance`、`lift` 两个 key，并通过 `scripts/check_showcase_actions.py` 校验；
- 健康检查：`curl -fsS http://127.0.0.1:5000/api/health`。

### 第 4 步：启动宿主机有线 `reachy-mini-daemon`（`:8000`）

启动后确认 `:8000` 仅归 Reachy 使用且状态正常：
```bash
curl -fsS http://127.0.0.1:8000/api/state/full
```

### 第 5 步：准备 `.env`（严禁把 token 写进 YAML 或 compose）

```bash
cp deploy/showroom/.env.example deploy/showroom/.env
```
编辑 `deploy/showroom/.env`，确认以下关键项：
- `AGENT_IMAGE=ovs-agent:showroom-director`
- `SHOWROOM_CONFIG=mode-b2.yaml`（默认 B2）
- `DIALOGUE_ENABLED=false`、`LLM_BACKEND=noop`（默认仅动作模式，零 LLM）
- `REBOT_TRIGGER_TOKEN=<触发专用 token>`
- `ARM_AZIMUTH_DEG=<Reachy 看向机械臂的方位角，度>`
- 如需局域网侧屏/按钮访问 `:18000`：设置 `OVS_DEBUG_DASHBOARD_BIND=0.0.0.0` **并设置** `OVS_CONTROL_API_KEY=<随机强密钥>`（非回环且缺 key 会拒绝启动）

### 第 6 步：校验并启动 J4012 Compose（不含 `edge-llm`）

```bash
docker compose -f deploy/showroom/docker-compose.j4012.yml --env-file deploy/showroom/.env config -q
docker compose -f deploy/showroom/docker-compose.j4012.yml --env-file deploy/showroom/.env up -d
```

### 第 7 步：上电冒烟与受监护首次验证

1. 语音服务健康检查：`curl -fsS http://127.0.0.1:8621/readyz`
2. 验证按钮停止（任何会话状态含休眠下应返回 200 且不触发唤醒）：
   ```bash
   curl -fsS -X POST http://127.0.0.1:18000/api/showroom/stop \
     -H "Authorization: Bearer ${OVS_CONTROL_API_KEY}"
   ```
3. **有人监护、手握物理急停**，在清场状态下先各触发 1 次 `dance`、`lift` 看清「起始回零 → 过渡 → 动作 → 结束回零」完整路径，确认 Reachy 转向 `ARM_AZIMUTH_DEG` 并保持至 `GET /api/runs/{id}` 进入终态（或被停止）后回中。
4. 验证仅动作提示：唤醒后说一句闲聊（如「今天天气怎么样」）应播报一次固定提示；同一唤醒内再说闲聊或否定句（「不要跳舞」「你会跳舞吗」）应保持安静且 0 次触发机械臂。

---

## 3. 按钮入口（`:18000`）与开启外部对话（可选）

- 触发：`POST /api/showroom/action` JSON `{"action": "dance"}` / `{"action": "lift"}`
- 停止：`POST /api/showroom/stop`（全状态可用，先发机械臂停止，不等待 TTS/LLM/Reachy，不触发唤醒）
- 鉴权沿用 `OVS_CONTROL_API_KEY`（`Authorization: Bearer <key>` 或 `X-OVS-Control-Token: <key>`）。
- **如需在未来启用外部对话**：在 `.env` 中改设 `DIALOGUE_ENABLED=true`、`LLM_BACKEND=openai_compat`、`LLM_BASE_URL=http://<外部LLM地址>:1828/v1`（**严禁使用 `:8000`**）、`LLM_API_KEY` 与 `LLM_MODEL` 并重启 `director` 即可，无需改代码。

---

## 4. 备选盒子：RK3576（8 GB）部署说明（基于 `deploy/docker-compose.rk.yml` 覆盖）

RK3576 档不改动原 `deploy/docker-compose.rk.yml`，通过多文件覆盖组合 `deploy/showroom/docker-compose.rk3576.yml`（默认同样为 B2 + 仅动作模式，无本地 LLM）：

1. **宿主机前置条件**：
   - 宿主机存在 `/opt/rknn-matmul-parallel`（或通过 `RKNN_MATMUL_PARALLEL_DIR` 指定）与 RKNN NPU 设备（`/dev/rknpu`）；`speech` 为 `privileged: true` 并挂载 `/dev`。
   - 语音镜像沿用 `deploy/docker-compose.rk.yml` 默认值 `sensecraft-missionpack.seeed.cn/solution/seeed-local-voice:rk-20261209-asrfix`（`deploy/IMAGE-TAGS.md` 注明禁止退回 `rk-20260803b`），profile 为 `rk3576-default`（Qwen3-ASR + Matcha，中文 V2V p50 `1020 ms`）。
2. **内存上限与风险**：
   - 原 `deploy/docker-compose.rk.yml` 设 `mem_limit: 7500m`。根据 `docs/perf/minicpm5-2b-edge-llm-evaluation-20261224.md`（§5B/§5C `cat-remote` RK3576 8 GB 无 swap 实测 Baseline A），系统 + 活跃 `openvoicestream` 剩余 `MemAvailable` `3,877–3,929 MB`（合计约 `4.0 GB`）。覆盖文件将 `speech` 设为 `RK3576_SPEECH_MEM_LIMIT=5000m`、`director` 设为 `768m`，为宿主机 OS + `arm` + `reachy-mini-daemon` 预留约 `3 GB`；四服务同时长跑仍须通过 **D2** 30 min 压测确认无 OOM。
3. **离线预置模型（D3）**：
   - 首次联网默认 `RK_ARTIFACT_AUTO_DOWNLOAD=1` 拉取 `rk3576-multilang-2026-05-17` 到 `rk-asr-models` / `rk-tts-models`；离线交付时预置两卷数据并对照 `deploy/artifacts/rk_manifest.json` 核验后，设 `RK_ARTIFACT_AUTO_DOWNLOAD=0`。
4. **`reachy-mini-daemon` 在 RK3576 上未验证（D5）**：
   - 官方 `pollen-robotics/reachy_mini` 无 RK3576（Debian 12 / Linux 6.1.99）验证记录；选用 RK3576 跑形态 B2 前必须先过门禁 **D5**。
5. **校验与启动（仓库根目录）**：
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

---

## 5. 切换形态 A / B1（仅改配置）

| 形态 | 配置文件 | 适用场景 | 额外环境变量 |
|---|---|---|---|
| **B2（首场默认）** | `mode-b2.yaml` | 有线 Reachy Mini + 盒子 + 机械臂 | `SHOWROOM_CONFIG=mode-b2.yaml` |
| **A** | `mode-a.yaml` | 无 Reachy，盒子 + 机械臂 + XVF3800 麦 | `SHOWROOM_CONFIG=mode-a.yaml`（零 Reachy 请求） |
| **B1** | `mode-b1.yaml` | 无线 Reachy（director 跑在 Reachy CM4 跨网连盒子） | `SHOWROOM_CONFIG=mode-b1.yaml`、`OVS_SLV_URL=ws://<盒子IP>:8621/v2v/stream`、`REBOT_BASE_URL=http://<盒子IP>:5000` |

---

## 6. 现场安全须知与未验证提示（契约 v1.3 §9）

- 语音停止与网页/实体 HTTP 按钮**都不是急停**，现场必须有独立物理急停。
- 切断 24 V 时重力关节会下坠；回零和过渡路径是关节空间直接插值、无碰撞检测，触发前必须人工清场。
- 停止后机械臂**带力矩就地保持当前姿态，不会自动回零**（下次触发自动先回零）。
- **真机未验证**：门禁 **D1–D5**（D5 仅 RK3576）尚未在真机执行，正式布展前必须逐项验证。
