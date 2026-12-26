# 通用展厅 `showroom_director` 现场部署与从零启动手册（契约 v1.1）

首场默认形态为 **B2（有线 Reachy Mini + 主控盒 + 机械臂）**，音频使用 **Reachy Mini 自带 USB 麦克风与喇叭**。主控盒同时支持 **J4012（首选）** 与 **R2100 / CM5** 两档；形态 A（无 Reachy）与形态 B1（无线 Reachy）仅通过切换配置文件即可启用。

---

## 1. 端口规划与硬件分档（严禁端口冲突）

| 端口 | 服务 | 运行方式 | J4012（首选） | R2100 / CM5 |
|---|---|---|---|---|
| `5000` | `arm` (`rebot-teleop-interact`) | 宿主机（`nice -10`） | 有 | 有 |
| `8000` | `reachy-mini-daemon`（形态 B） | 宿主机（B2 本机 / B1 在 Reachy） | B2 本机 | B2 本机 |
| `8621` | `speech`（OVS 语音服务） | Docker (`host` 网络) | GPU TensorRT | CPU ONNX（ASR `2` 线程 + TTS `2` 线程） |
| `1828` | `llm` (`edge-llm`) | Docker（可选） | 可选 `--profile local-llm` | **不部署**（可接外部 LLM 或无 LLM） |
| `18000` | `director`（语音导演与按钮 API） | Docker (`host` 网络) | 有 | 有 |

> **关键端口铁律**：`:8000` 专供 `reachy-mini-daemon` 使用。J4012 启用本地 `edge-llm` 时**必须使用 `:1828`**（`docker-compose.j4012.yml` 已固定 `PORT: "1828"`）。切勿混用 `deploy/docker-compose.jetson-rebot.yml`（其 `EDGE_LLM_HOST_PORT` 默认是 `8000`，会直接与 Reachy 冲突）。
>
> **不支持型号**：R2000（CM4）不作为主控盒使用。

---

## 2. 形态 B2 从零启动步骤（按现场执行顺序）

### 第 1 步：硬件接线与现场清场（上电前）

1. **物理急停就位**：确认独立硬件急停开关接在机械臂 24 V 供电回路且在操作员触手可及处；清空机械臂下方与运动包络内的所有杂物（断 24 V 时重力关节会下坠，回零与过渡段无碰撞检测）。
2. **连接机械臂从臂**：将从臂 USB 串口接入主控盒，记录稳定的 `/dev/serial/by-id/...` 路径（不要用会漂移的 `/dev/ttyUSB*`）。
3. **连接有线 Reachy Mini**：通过 USB 将 Reachy Mini 接入主控盒，使主控盒能同时访问 Reachy 电机控制与 Reachy 自带 USB 麦克风/喇叭。
4. **确认音频设备可见**：
   ```bash
   arecord -l
   aplay -l
   ```
   确认能看到 Reachy Mini 的 USB 音频设备（默认 `AUDIO_INPUT_DEVICE=auto` / `AUDIO_OUTPUT_DEVICE=auto` 会自动优先选中；如宿主机接有多个 USB 声卡，记下设备名写入 `.env` 固定）。

### 第 2 步：启动宿主机机械臂服务（`:5000`）

在 `rebot-teleop-interact` 仓库侧按契约 v1.1 启动机械臂服务：
- 以 `nice -10` 运行；
- 固定 `SLAVE_PORT=/dev/serial/by-id/...`，设置 `MASTER_PORT=none`；
- 关闭开机自动循环播放（否则触发接口永远返回 `ARM_BUSY`）；
- 开启鉴权：`REBOT_REQUIRE_AUTH=1`，并设置互不相等的 `REBOT_ADMIN_TOKEN` 与 `REBOT_TRIGGER_TOKEN`；
- 确认展厅动作库已配置 `dance`、`lift` 两个 key，并通过 `scripts/check_showcase_actions.py` 校验；
- 健康检查：
  ```bash
  curl -fsS http://127.0.0.1:5000/api/health
  ```

### 第 3 步：启动有线 `reachy-mini-daemon`（`:8000`）

在主控盒上启动 `reachy-mini-daemon` 并确认监听 `:8000`：
```bash
curl -fsS http://127.0.0.1:8000/api/state/full
```
如本机曾运行过旧的 `8000` 端口 LLM 服务，请先停掉并确认 `ss -tlnp | grep :8000` 仅归 `reachy-mini-daemon` 占用。

### 第 4 步：准备 `.env` 环境变量（严禁把 token 写进 YAML/compose）

```bash
cp deploy/showroom/.env.example deploy/showroom/.env
```
编辑 `deploy/showroom/.env`，至少填写：
- `SHOWROOM_CONFIG=mode-b2.yaml`（默认已是 B2）
- `REBOT_TRIGGER_TOKEN=<与 arm 侧一致的触发专用 token>`（不要填 admin token）
- `ARM_AZIMUTH_DEG=<Reachy 面向机械臂的方位角，单位度，如 30 或 -30>`
- 如需局域网侧屏/按钮访问 `:18000`：设置 `OVS_DEBUG_DASHBOARD_BIND=0.0.0.0` **并同时设置** `OVS_CONTROL_API_KEY=<随机强密钥>`（未设 key 时 `director` 会拒绝在非回环地址启动）
- 如需固定声卡：填写 `AUDIO_INPUT_DEVICE` / `AUDIO_OUTPUT_DEVICE`

### 第 5 步：校验并启动 Docker Compose（按盒子型号二选一）

先校验配置（不拉镜像、不启动容器）：
- **J4012（首选）**：
  ```bash
  docker compose -f deploy/showroom/docker-compose.j4012.yml --env-file deploy/showroom/.env config -q
  # 启动（仅语音 + 导演，无本地 LLM，可接外部 LLM 或无 LLM 兜底）：
  docker compose -f deploy/showroom/docker-compose.j4012.yml --env-file deploy/showroom/.env up -d
  # 如需同时启动本地 edge-llm（固定在 :1828，不占 :8000）：
  docker compose -f deploy/showroom/docker-compose.j4012.yml --profile local-llm --env-file deploy/showroom/.env up -d
  ```
- **R2100 / CM5（CPU 2+2 线程，无本地 edge-llm）**：
  ```bash
  docker compose -f deploy/showroom/docker-compose.r2100.yml --env-file deploy/showroom/.env config -q
  docker compose -f deploy/showroom/docker-compose.r2100.yml --env-file deploy/showroom/.env up -d
  ```

### 第 6 步：上电冒烟与首次受监护验证

1. 确认服务健康：
   ```bash
   curl -fsS http://127.0.0.1:8621/readyz
   # 若 J4012 开了 --profile local-llm：
   curl -fsS http://127.0.0.1:1828/health
   ```
2. **先验按钮停止**（任何会话状态含休眠下都应返回 200，且不触发唤醒）：
   ```bash
   curl -fsS -X POST http://127.0.0.1:18000/api/showroom/stop \
     -H "Authorization: Bearer ${OVS_CONTROL_API_KEY}"
   ```
3. **有人监护、手握物理急停**，在清场状态下先各触发 1 次 `dance`、`lift` 看清「起始回零 → 过渡 → 动作 → 结束回零」完整路径，确认 Reachy 在机械臂开始后转向 `ARM_AZIMUTH_DEG`，并一直保持到 `GET /api/runs/{id}` 进入终态（或被停止）后才回中。

---

## 3. 切换其它形态（仅改配置，不改代码）

| 形态 | 配置文件 | 适用场景 | 额外环境变量 |
|---|---|---|---|
| **B2（首场默认）** | `mode-b2.yaml` | 有线 Reachy Mini + 盒子 + 机械臂 | `SHOWROOM_CONFIG=mode-b2.yaml` |
| **A** | `mode-a.yaml` | 无 Reachy，仅盒子 + 机械臂 + XVF3800 麦 | `SHOWROOM_CONFIG=mode-a.yaml`（零 Reachy 请求） |
| **B1** | `mode-b1.yaml` | 无线 Reachy（director 跑在 Reachy CM4 跨网连盒子） | `SHOWROOM_CONFIG=mode-b1.yaml`、`OVS_SLV_URL=ws://<盒子IP>:8621/v2v/stream`、`REBOT_BASE_URL=http://<盒子IP>:5000`（`transport: wireless` 永不因丢包重启 daemon） |

---

## 4. 按钮入口（`:18000`）

- 触发动作：`POST /api/showroom/action` JSON `{"action": "dance"}`（或 `"lift"`）
- 立即停止：`POST /api/showroom/stop`（在 `SLEEPING`、LLM 回合中、`SPEAKING` 等所有状态下均立即发送机械臂停止，不等待 TTS/LLM/Reachy，也不调用 `wake()`）
- 鉴权沿用 `OVS_CONTROL_API_KEY`（`Authorization: Bearer <key>` 或 `X-OVS-Control-Token: <key>`）。

---

## 5. 现场安全须知（契约 v1.1 §9）

- **语音停止与网页/实体 HTTP 按钮都不是急停**。现场必须配备独立物理急停。
- 切断 24 V 电源时受重力关节会下坠；急停选型和机械臂下方净空必须按此留足。
- **回零和过渡路径是关节空间直接插值，没有碰撞检测，触发前必须人工清场。**
- 停止后机械臂**带力矩就地保持当前姿态，不会自动回零**（下一次触发会自动先回零再起步）。
- **真机未验证提示**：真机门禁 D1–D4（有线 Reachy 声卡共用与自播零误触发、R2100 30 min 2+2 线程压测、断网离线镜像安装重启、真臂自动回零 20 次+中途停后再触发）尚未在现场执行，正式布展前必须逐项完成。
