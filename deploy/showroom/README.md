# 通用展厅 `showroom_director` 现场从零启动手册（契约 v1.6）

**首场正式部署方案**：**J4012 + 有线 Reachy Mini（形态 B2）+ 机械臂，仅动作模式（`dialogue_enabled: false`，不接任何 LLM）**。

## 展厅三步部署（推荐，手工步骤见下文备用）

1. **机械臂端**：在 `rebot-teleop-interact` 仓运行 `deploy/showroom.sh setup` 与 `deploy/showroom.sh up`（生成 `600` 权限 `.env.showroom`，清场并确认物理急停触手可及；需用主臂录动作时先执行 `deploy/showroom.sh record` 并重新 `up`，录完执行 `deploy/showroom.sh exhibit` 并重新 `up`）。
2. **语音端**：在本仓运行 `deploy/showroom/showroom.sh setup --arm-env <机械臂 .env.showroom>`（自动识别 J4012 / RK3576，拒绝 RK3588 与未知芯片；`--reachy` 默认 `mode-b2.yaml` 与 `"Reachy Mini Audio"`，`--no-reachy` 为 `mode-a.yaml` 并提醒填写实际声卡）与 `deploy/showroom/showroom.sh up`（不碰 `reachy-mini-daemon`，`mode-b2.yaml` 下请另行启动 `reachy-mini-daemon --no-media`）。
3. **录制与联调**：在机械臂网页 `:5000` 录制动作、填好 `key` 和中英口令，约 10 秒后用 `deploy/showroom/showroom.sh status` 确认健康并测试触发与停止（语音停止不能替代物理急停）。

常用子命令：`deploy/showroom/showroom.sh setup | up | down | status | logs`（支持 `--target auto|j4012|rk3576`、`--build`；`down` 不带 `-v`，保留已下载模型与唤醒词状态）。

> **声卡接法（形态 B2）**：麦克风和喇叭只能由一个程序使用，二选一：
> - **接法一（首场默认）：用 Reachy 自带的麦克风和喇叭。** `reachy-mini-daemon` 必须加 `--no-media`，把声卡让给 `director`。代价：没有人脸追踪，唤醒时不会转向说话的人，情绪动作不出声；看向机械臂和回正不受影响。
> - **接法二：用独立的 USB 麦克风和喇叭。** daemon 不加 `--no-media`，保留人脸追踪，`director` 固定到独立声卡。
>
> RK3576（8 GB）备选模板与形态 A / B1 切换见文档后半部分（§4、§5）。

---

## 1. 首场（J4012 + B2 + 仅动作模式）拓扑与端口

| 端口 | 服务 | 运行方式 | 说明 |
|---|---|---|---|
| `5000` | `arm` (`rebot-teleop-interact`) | Docker（`bridge` 端口映射 `5000:8000`，`nice -10`） | 由 arm 仓 `docker-compose.yml` + `docker-compose.showroom.yml` 启动，内置鉴权与 `MASTER_PORT=none` |
| `8000` | `reachy-mini-daemon` | 宿主机（有线 USB，开启媒体管道） | Reachy Mini 守护进程（**:8000 专供 Reachy，严禁被任何其它服务占用**） |
| `8621` | `speech`（OVS 语音服务） | Docker (`host` 网络) | GPU TensorRT ASR + Matcha TTS（不含 `edge-llm`） |
| `18000` | `director`（`showroom_director`） | Docker (`host` 网络) | 确定性语音路由 + 按钮入口；默认 `dialogue_enabled: false` + `NoopLLM`，零 LLM 请求 |

> 仅动作模式与路由/防自触发规则：
> - **零 LLM 请求**：`dialogue_enabled: false` 时强制使用 `NoopLLM` 并关闭 `LLMAvailabilityPlugin`，启动时和运行期均对 `:1828` 零连接、零 warmup、零可用性探测。
> - **动作路由（白名单整句匹配，中英双语）**：规整并剥唤醒词后，中文整句须完整匹配 `[礼貌/祈使前缀]* + [可选对象] + 配置短语 + [语气/礼貌后缀]*`；英文整句支持 `please`、`can you` / `could you` / `would you` / `will you`、`for me` / `for us`、`now`、`please` 结尾等礼貌框架（如 `dance`、`Dance for me!`、`please dance`、`can you dance`、`Can you dance for me please?`、`lift it up`），叙述/第三人称/能力询问（`she can dance`、`she is dancing`、`I like to dance`、`do you know how to dance`、`is it dancing`）不触发。
> - **停止路由（宽松安全匹配 + 快速通道，中英双语）**：剔除已知非停止复合词（如「停车/停电/停留/停顿/不停/别停/不要停/暂停营业」）后，中文剩余文本只要含「停」（含「停不下来」「停不下」）即判停；同时覆盖「别转了/关掉/不许动/放下来/别跳/不要跳/不要举/别动…」、否定+动作短语（「不要跳舞」「别举起来」「不要 dance」）；英文覆盖整词边界 `stop`/`halt`/`freeze`/`cancel`/`quit`/`abort`/`enough`/`wait`/`hold on`/`no more`（`nonstop`/`stopwatch`/`waiter` 不误停）及否定+动作短语（`not`/`cannot`/所有 `n't` 缩写含弯引号与 `do n't` 分词/`never`/`no` 在 6 个词内跟活跃或历史动作词或其规则 `-ing` 形式，跨句末标点也拦截，如 `I don't want you to dance`、`You shouldn't dance`、`Don't. Dance.`、`don't be dancing`、`don't 跳舞`；`don't stop` 保持判停；`-ing` 绝不用于触发动作）；`on_user_utterance` 广播阶段即对停止词异步下发机械臂停止（仅在途合并、首次失败自动重试、绝不吞掉后续停止），即使 `slv.abort` 挂起也在 0.5 s 内直达机械臂。
> - **防自触发校验**：所有固定话术（开始语、提示语及中英两套 `replies` / `replies_zh`）启动时均对其全部前缀与后缀执行路由校验，凡命中 `ACTION` 或 `STOP`（含自定义停止词/动作短语）直接拒绝启动，防止扬声器播报被麦克风收回后自触发动作或自触发喊停。
> - **仅动作提示节流**：疑问/叙述或未命中话语不进对话，按本句语言（含汉字用中文，否则英文）播报 `action_only_hint`，**每次唤醒最多提示一次**，同一唤醒周期内后续未命中保持安静。

---

## 2. 首场从零启动步骤（J4012 + B2 + 仅动作模式，严格按顺序执行）

### 第 1 步：硬件接线、清场、系统版本与宿主机声卡初查（上电前）

1. **物理急停就位**：独立硬件急停开关接在机械臂 24 V 供电回路且触手可及；清空机械臂下方与运动包络内的所有杂物（断 24 V 时重力关节下坠，回零与过渡段无碰撞检测）。
2. **确认 J4012 系统版本（JetPack 6.2 / L4T R36）**：
   ```bash
   head -n 1 /etc/nv_tegra_release
   ```
   输出必须包含 **`R36`**（JetPack 6.2），且宿主机存在 `/usr/lib/aarch64-linux-gnu/nvidia` 与 `/usr/lib/python3.10/dist-packages/tensorrt`；JetPack 5（`R35`）无法运行 `docker-compose.j4012.yml` 中的 JP 6.2 / TensorRT 10.3 GPU 语音镜像（`deploy/showroom/showroom.sh setup` / `up` 会自动预检并在非 `R36` 或缺路径时直接报错拦截）。
3. **连接机械臂从臂**：USB 串口接入 J4012，记录稳定路径 `/dev/serial/by-id/...`（不要用会漂移的 `/dev/ttyUSB*`）。
4. **连接有线 Reachy Mini**：USB 接入 J4012，确认 USB 权限 udev 规则（`1a86:55d3` 与 `38fb:1001`，见官方 `pollen-robotics/reachy_mini` `docs/source/SDK/installation.md`）；若以非 root 或 `systemd --user` 运行 `reachy-mini-daemon`，须确认运行用户已加入 `dialout` 组或已配置对应串口 `udev` 规则。
5. **在宿主机列出声卡**（接法一找 `Reachy Mini Audio`；接法二先接好独立 USB 麦克风与扬声器）：
   ```bash
   arecord -l
   aplay -l
   ```
   > 录音和播放要选同一块声卡，它的回声消除才有参考信号。两项都要在 `.env` 中写明，不要长期使用 `auto`，以免选错设备或报 `Device or resource busy`。

### 第 2 步：创建并填写 `deploy/showroom/.env`（须在第一条 `docker compose` 命令之前完成）

```bash
cp deploy/showroom/.env.example deploy/showroom/.env
```
编辑 `deploy/showroom/.env`（**严禁把真实 token 写进 YAML、compose 或提交到 git**），确认以下关键项：
- `REBOT_BASE_URL` / `REBOT_TRIGGER_TOKEN`（**均可留空独立启动**）：
  - 留空 `REBOT_BASE_URL=` 时，`director` 以 `unpaired`（未配对）态独立启动——麦克风、唤醒词、ASR、`:18000` 实时状态全部正常可用，后续随时可在 `:18000` 网页配对/测试/修改/解绑机械臂（持久化到 `/var/lib/ovs-agent/arm_target.json`）。
  - 单装同机可直接设 `REBOT_BASE_URL=http://127.0.0.1:5000`；若机械臂开启免鉴权（`REBOT_REQUIRE_AUTH=0`）可将 `REBOT_TRIGGER_TOKEN=` 留空；若设置 token 仍**禁止使用 `replace-with-*` / `REPLACE_ME_*` 占位符**。
- `OVS_DEBUG_DASHBOARD_BIND` 与 `OVS_CONTROL_API_KEY`（`:18000` 浏览器首启设密 + CLI 重置）：
  - 需通过局域网浏览器访问 `:18000` 时可设 `OVS_DEBUG_DASHBOARD_BIND=0.0.0.0`。
  - **`OVS_CONTROL_API_KEY` 可留空**：留空启动时 `:18000` 除静态页面壳、`/health` 与 `/api/auth/*` 外全部 API 与 `/ws` 默认 401 锁定；首次打开浏览器会提示注册 8–128 位管理员密码（持久化至 `/var/lib/ovs-agent/auth.json`，`0600`）。
  - 如需兼容脚本/自动化调用，仍可设置真实的 `OVS_CONTROL_API_KEY`（支持 `Authorization: Bearer`、`X-OVS-Control-Token`、`X-API-Key` 或网页 Token 登录）；设置时严禁使用 `replace-with-*` / `REPLACE_ME_*` 占位符或纯逗号空密钥。
  - **忘记密码 / CLI 重置（热生效，无需重启容器）**：
    ```bash
    docker exec showroom-director python -m ovs_agent.apps.showroom_director.auth_cli reset
    # 也可直接重置为新密码或查看状态：
    docker exec -it showroom-director python -m ovs_agent.apps.showroom_director.auth_cli set-password
    docker exec showroom-director python -m ovs_agent.apps.showroom_director.auth_cli status
    ```
- `AGENT_IMAGE=ovs-agent:showroom-director`（本地构建镜像名）
- `SHOWROOM_CONFIG=mode-b2.yaml`（首场默认 B2）
- `DIALOGUE_ENABLED=false`、`LLM_BACKEND=noop`、`LLM_BASE_URL=`（默认仅动作模式，零 LLM）
- **语言配置（默认英文为主、中英自动识别）**：
  - `LANGUAGE=en`：仅用于 `speech` 前置的 `profile-init` 解析语音 profile（在 J4012 上 `en` 与 `zh` 均映射到 `jetson-edgellm-v091-matcha`，即 Qwen3-ASR + `matcha-icefall-zh-en`；注意 `orin_nx_v091` 英文状态仍为 `untested`，无真机英文 WER 数据）。
  - `ASR_LANGUAGE=auto`、`TTS_LANGUAGE=auto`：默认每句自动识别/合成中英文；如需现场退回固定单语，在 `.env` 单独改为 `en` 或 `zh` 并重建 `director` 容器即可（无需改 YAML 或重新构建镜像）。现场若固定 `ASR_LANGUAGE`，建议 `TTS_LANGUAGE` 保持 `auto`，否则中文开场白会用英文前端合成。
  - `SHOWROOM_PRIMARY_LANGUAGE=en`：无对应用户话语的播报（如按钮错误、后台 `stop_failed` 告警）使用的默认语言（`en` 或 `zh`）。
- **双唤醒词配置（默认英文 `HELLO ROBOT` + 中文 `你好小智`）**：
  - `WAKEWORD_PHRASE="HELLO ROBOT"`、`WAKEWORD_PHRASE_2=你好小智`（含空格的值须加双引号以兼容 `source deploy/showroom/.env`；留空 `WAKEWORD_PHRASE_2=` 可停用第二个唤醒词；英文填 `Hello Robot` 也会自动转大写查词典并保留显示标签）。
  - **优先级**：若曾通过 `PATCH /api/wakeword/runtime` 修改过唤醒词，结果会持久化到 `state_path`（默认容器卷 `/var/lib/ovs-agent/wakeword.json`），**重启后优先于 `.env`**；且运行时 `PATCH` 不会更新 `router` 构造时传入的 `wake_phrases`。要让 `.env` 新唤醒词生效并同步到路由器，需清理旧 `wakeword.json`（或未曾调用 PATCH）后执行 `docker compose -f deploy/showroom/docker-compose.j4012.yml --env-file deploy/showroom/.env up -d --force-recreate director`。
  - **不可用英文词（默认 `zh-en` `en.phone` 词典限制）**：默认模型 `sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20` 对英文依赖 CMUdict `en.phone`，已知 `HEY REACHY`、`HEY SEEED` 无法编译，启动/编译会直接报错并指明具体词（不再静默丢弃或错配标签）；已知可编译组合有 `HELLO ROBOT`、`HI ROBOT`、`HELLO JARVIS`、`HEY 小智`、`你好小智`。
  - **英文优先切换 GigaSpeech BPE 模型（预装于 `director` 镜像）**：若现场以英文唤醒为主或需自定义 `HEY REACHY` / `HELLO SEEED` / `HEY JARVIS` 等任意英文短语，可在 `.env` 中覆盖以下变量并重建 `director` 容器（默认不设置时保持 `zh-en` 行为不变）：
    ```bash
    WAKEWORD_MODEL_DIR=/opt/ovs/models/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01
    WAKEWORD_ENCODER_FILE=encoder-epoch-12-avg-2-chunk-16-left-64.onnx
    WAKEWORD_DECODER_FILE=decoder-epoch-12-avg-2-chunk-16-left-64.onnx
    WAKEWORD_JOINER_FILE=joiner-epoch-12-avg-2-chunk-16-left-64.onnx
    WAKEWORD_TOKENS_TYPE=bpe
    WAKEWORD_BPE_MODEL_FILE=bpe.model
    WAKEWORD_PHRASE="HEY REACHY"
    WAKEWORD_PHRASE_2=
    ```
- `OVS_AUTO_DOWNLOAD_ARTIFACTS=1`（**首次启动必须联网**以填充全新 `showroom-speech-models` 卷；离线预置见第 6 步）
- `SLEEP_TIMEOUT_S=90`（建议设 `90`–`120` 秒，须长于最长动作总时长；详见 §6 安全须知）
- `ARM_AZIMUTH_DEG=<Reachy 看向机械臂的方位角，度；正左负右：正值为 Reachy 左侧/逆时针，负值为 Reachy 右侧/顺时针，0 为正前方>`
- `AUDIO_INPUT_DEVICE` / `AUDIO_OUTPUT_DEVICE`：先按第 1 步记下设备名填入，待第 3 步构建完成后可在容器内用 `sounddevice` 进一步核实并固定。**格式注意**：设备名含空格或括号时**务必加双引号**（接法一两项都填 `"Reachy Mini Audio"`，当前版本已按连续子串无歧义匹配；若现场仍跑旧镜像则用 `"Reachy Mini Audio:"` 避开摄像头声卡；接法二如 `XVF3800`），否则第 7 步执行 `source deploy/showroom/.env` 会因 bash 语法报错。

### 第 3 步：在 J4012 上本地构建 `director` 镜像并核实 PortAudio 声卡名

仓库已发布镜像 `sensecraft-missionpack.seeed.cn/solution/ovs-agent:voiceagent-20260921-bargein.4` **不含** `showroom_director` 与按钮路由扩展点，且不存在预推送的 `ovs-agent:showroom-director` 远端镜像。`docker-compose.j4012.yml` 已为 `director` 配置好本地 `build:`（context 为仓库根目录，Dockerfile 为 `deploy/docker/Dockerfile.rk.agent`，纯 Debian arm64 + Python + PortAudio + torch-free `silero-vad` + `sherpa-onnx` KWS + `alsa-utils`，不含任何 RKNN/CUDA 依赖；注意 `agent/Dockerfile` 未安装 `silero-vad`，无法满足 `client_vad_backend: silero`）。

在 `openvoicestream` 仓库根目录执行（**不要 push 镜像**）：
```bash
# 推荐：直接通过 compose 构建并打上本地镜像名 ovs-agent:showroom-director
docker compose -f deploy/showroom/docker-compose.j4012.yml --env-file deploy/showroom/.env build director

# 等价单条 docker build 命令：
docker build -f deploy/docker/Dockerfile.rk.agent -t ovs-agent:showroom-director .
```
若在另一台 arm64 构建机打包后离线传到 J4012：
```bash
docker save ovs-agent:showroom-director | gzip -1 > ovs-agent-showroom-director.tar.gz
# 在目标 J4012 导入：
gunzip -c ovs-agent-showroom-director.tar.gz | docker load
```
构建完成后，列出容器内 PortAudio 识别到的完整设备名并核实回填至 `deploy/showroom/.env` 的 `AUDIO_INPUT_DEVICE` / `AUDIO_OUTPUT_DEVICE`（接法一应看到 `Reachy Mini Audio`，此时 daemon 不能占用声卡；接法二**勿选 Reachy 声卡**）：
```bash
docker compose -f deploy/showroom/docker-compose.j4012.yml --env-file deploy/showroom/.env \
  run --rm --no-deps director \
  python3 -c "import sounddevice as sd; print(sd.query_devices())"
```

### 第 4 步：启动机械臂服务（`:5000`，Docker 覆盖文件）

在 `rebot-teleop-interact` 仓库中：
1. 先按该仓库 README「展厅」一节完成前置准备：录制 `dance`、`lift` 动作并设置对应 `key`，通过 `scripts/check_showcase_actions.py` 校验，并在其 `.env` 中配置 `SLAVE_PORT=/dev/serial/by-id/...` 与互不相等的 `REBOT_ADMIN_TOKEN`、`REBOT_TRIGGER_TOKEN`（`REBOT_TRIGGER_TOKEN` 须与第 2 步一致）。
2. 使用 arm 仓展厅覆盖文件启动（`bridge` 网络并做端口映射 `5000:8000`，已内置 `nice -10`、鉴权、`MASTER_PORT=none`、关闭开机自动循环播放）：
   ```bash
   docker compose --env-file .env \
     -f deploy/docker-compose.yml \
     -f deploy/docker-compose.showroom.yml up -d --build
   ```
3. 健康检查：
   ```bash
   curl -fsS http://127.0.0.1:5000/api/health
   ```

### 第 5 步：启动宿主机有线 `reachy-mini-daemon`（`:8000`）并唤醒电机（启动 `director` 前必做）

1. **固定 Reachy 串口并在单独终端前台运行（避免误打开其它机械臂串口）**：启动前拔掉无关的 CH343 串口设备，确认 Reachy 的稳定串口路径 `/dev/serial/by-id/<reachy>`，并显式传入 `--serialport`（**不要依赖默认 `auto`**，默认会按 `1a86:55d3` 自动扫描，可能误打开其它 CH343 机械臂串口；接法一**必须加 `--no-media`**，接法二不加；建议同时加 **`--no-nfc`** 避免无 NFC 配件时报错；非 root / `systemd --user` 运行须先赋予串口权限，即加入 `dialout` 组或配置 `udev` 规则；并确认 `:8000` 未被占用）。**注意：`reachy-mini-daemon` 默认在前台阻塞运行，请保持该终端打开（或使用 `tmux`/systemd 托管），以下第 2、3 小步的 `curl` 命令请在另一个新终端执行**：
   ```bash
   # 接法一（用 Reachy 自带声卡）；接法二去掉 --no-media
   reachy-mini-daemon --serialport /dev/serial/by-id/<reachy> --no-media --no-nfc
   ```
2. **按官方顺序确认运行并唤醒电机**：
   1. 轮询 `GET /api/daemon/status` 直到 `"state": "running"`：
      ```bash
      curl -fsS http://127.0.0.1:8000/api/daemon/status
      ```
   2. 使能电机力矩并确认状态为 enabled：
      ```bash
      curl -fsS -X POST http://127.0.0.1:8000/api/motors/set_mode/enabled
      curl -fsS http://127.0.0.1:8000/api/motors/status
      ```
   3. 执行唤醒动作并确认完整状态就绪：
      ```bash
      curl -fsS -X POST http://127.0.0.1:8000/api/move/play/wake_up
      curl -fsS http://127.0.0.1:8000/api/state/full
      ```
3. **首次断网前预热 Reachy 情绪动作集缓存（离线必做）**：
   `reachy-mini-emotions-library` 首次播放时会联网拉取数据集缓存。在断外网前先联网触发一次安全情绪动作，让动作集缓存落盘：
   ```bash
   curl -fsS -X POST \
     http://127.0.0.1:8000/api/move/play/recorded-move-dataset/pollen-robotics/reachy-mini-emotions-library/attentive2
   ```

### 第 6 步：校验并启动 J4012 Compose（不含 `edge-llm`）

在 `openvoicestream` 仓库根目录执行：
```bash
docker compose -f deploy/showroom/docker-compose.j4012.yml --env-file deploy/showroom/.env config -q
docker compose -f deploy/showroom/docker-compose.j4012.yml --env-file deploy/showroom/.env up -d
```

> **首次联网与离线预置说明（门禁 D3）**：
> - `docker-compose.j4012.yml` 使用独立命名卷 `showroom-speech-models`（与 `deploy/docker-compose.conversation-orin-nx.yml` 一致，默认 `OVS_AUTO_DOWNLOAD_ARTIFACTS=1`），**首次启动需要外网（或 `HF_ENDPOINT=https://hf-mirror.com`）下载 ASR/TTS 模型**。
> - **离线交付预置步骤**：
>   1. 先在有网环境完成一次启动直至 `curl -fsS http://127.0.0.1:8621/health` 返回 200（且 `asr: true`、`tts: true`），确认模型写入 `showroom-speech-models` 与 `showroom-voice-data`。
>   2. 导出模型卷并记录校验和（或在目标机挂载同结构目录）：
>      ```bash
>      docker run --rm -v showroom_showroom-speech-models:/data:ro -v "$PWD":/out alpine \
>        tar -czf /out/showroom-speech-models.tar.gz -C /data .
>      sha256sum showroom-speech-models.tar.gz > showroom-speech-models.tar.gz.sha256
>      ```
>   3. 在离线 J4012 上校验 SHA256 并解压进对应 Docker 卷后，将 `.env` 改为 `OVS_AUTO_DOWNLOAD_ARTIFACTS=0`，再执行 `docker compose ... up -d` 即可零外网启动。

### 第 7 步：上电冒烟与受监护首次验证

1. 语音服务健康检查：`curl -fsS http://127.0.0.1:8621/health`（确认返回 200 且 `asr: true`、`tts: true`；`director` 连上唯一 `/v2v/stream` 会话后 `/readyz` 会因 `SessionLimiter=1` 返回 `503 sessions_full`，属正常占用态）
2. 先将 `deploy/showroom/.env` 导入当前 shell，再验证按钮停止（任何会话状态含休眠下应返回 200 且不触发唤醒）：
   ```bash
   set -a && source deploy/showroom/.env && set +a
   curl -fsS -X POST http://127.0.0.1:18000/api/showroom/stop \
     -H "Authorization: Bearer ${OVS_CONTROL_API_KEY}"
   ```
3. **有人监护、手握物理急停**，在清场状态下先各触发 1 次 `dance`、`lift` 看清「起始回零 → 过渡 → 动作 → 结束回零」完整路径，确认 Reachy 转向 `ARM_AZIMUTH_DEG` 并保持至 `GET /api/runs/{id}` 进入终态（或被停止）后回中。
4. 验证仅动作提示与防自触发：唤醒后说一句闲聊（如英文 `What is the weather today?` 或中文「今天天气怎么样」）应按本句语言播报一次固定提示（英文 `To see a demo, try one of the phrases on the sign.` / 中文「想看表演，请照着提示牌上的话跟我说。」）；同一唤醒内再说闲聊或叙述句（`she can dance`、`she is dancing`、「她在跳舞」）保持安静且 0 次触发；播报提示语与开始语（`Watch me go.`、`Here we go.`）不得引起任何自触发。
   > **未在真机验证**：英文 WER、`auto` 语言在 J4012 `speech` 镜像上的真实中英切换、双唤醒词实际唤醒率、英文 TTS 听感均未在真机验证。

---

## 3. `:18000` 控制台（密码认证、实时链路、机械臂运行时配对与按钮入口）

- **认证方式**：首次访问浏览器注册管理员密码（Cookie `HttpOnly; SameSite=Strict`），同时 100% 兼容 `OVS_CONTROL_API_KEY`（`Authorization: Bearer <key>` / `X-OVS-Control-Token` / `X-API-Key`）。忘记密码可执行 `docker exec showroom-director python -m ovs_agent.apps.showroom_director.auth_cli reset` 立即热生效。
- **实时状态与运行时配对**：
  - `GET /api/showroom/status`：返回当前语音状态、配对状态、最新 ASR 原文、路由结果、机械臂触发回执与目录摘要。
  - `POST /api/showroom/arm/test`：只读探测目标机械臂 `GET /api/catalog`（不修改当前配对）。
  - `PUT /api/showroom/arm`：热切换并持久化机械臂地址与可选接入码（`/var/lib/ovs-agent/arm_target.json`），立即刷新动作目录。
  - `DELETE /api/showroom/arm`：立即解绑机械臂并持久化 `{"unpaired": true}`。
- **按钮入口**：
  - 触发：`POST /api/showroom/action` JSON `{"action": "dance"}` / `{"action": "lift"}`
  - 停止：`POST /api/showroom/stop`（全状态可用，先发机械臂停止，不等待 TTS/LLM/Reachy，不触发唤醒）
- **如需在未来启用外部对话**：在 `.env` 中改设 `DIALOGUE_ENABLED=true`、`LLM_BACKEND=openai_compat`、`LLM_BASE_URL=http://<外部LLM地址>:1828/v1`（**严禁使用 `:8000`**）、`LLM_API_KEY` 与 `LLM_MODEL` 并重启 `director` 即可，无需改代码。

### 3.1 新增动作（动作目录自动同步，契约 v1.6 §10）

三份场景配置（`mode-a.yaml` / `mode-b1.yaml` / `mode-b2.yaml`）均已开启 `arm.catalog_sync: true`、`arm.catalog_poll_s: 10`，并保留 YAML 中的 `dance`、`lift` 作为备用口令（启动首次同步前、或目录项 `invocation: null` 时回退同名 YAML 项）。`catalog_sync` 默认关闭；关闭时行为与旧版一致，不会请求 `/api/catalog`。

**新增或重录动作后怎么做（无需改 director 配置、无需重启）：**

1. 在机械臂网页/接口完成录制，给动作设置唯一 `key`（`^[a-z][a-z0-9_-]{0,31}$`）与 `invocation`（`phrases`、可选 `objects`、`start` 开场白）；也可以在 `PATCH /api/actions/{id}` 时用 `take_over: true` 重录同名 `key`。
2. 等待 `director` 下一轮轮询（最长 `catalog_poll_s` 秒，默认 10 秒）。同步成功后会一次性原子替换动作集与路由器，正在执行的动作不受影响，停止始终可用。
3. 确认新动作已生效（把 `${OVS_CONTROL_API_KEY}` 换成现场密钥）：
   ```bash
   curl -fsS http://127.0.0.1:18000/api/showroom/actions \
     -H "Authorization: Bearer ${OVS_CONTROL_API_KEY}"
   ```
   返回示例字段：`source`（`yaml` 或 `catalog`）、`revision`、`last_sync_ok`、`last_sync_age_s`、`active`（生效动作 `key`/`phrases`/`start`）、`rejected`（被拒动作 `key`/`reason`）、`warnings`（当前目录版本的历史口令自触发提示）。
4. 注意：目录同步生效后，**不在机械臂目录中的 `key` 即使写在 YAML 里也不再可触发**；目录项被拒时也不会回退到 YAML 旧口令。目录项 `invocation: null` 时用 YAML 同名项，没有同名项则仅按钮可触发、不响应语音。 已删除、改名或被拒的旧口令不再触发动作，但本进程仍保留「否定 + 旧口令 = 停止」判断（如动作执行中删除后说「不要挥手」仍会立即停止）。 若开场白或固定话术因历史口令可能被听成停止，动作仍会保留，每个目录版本会记一条警告（`may self-trigger STOP via historical phrase`，指出话术与口令），此时现场可能误停，建议修改开场白或固定话术措辞。
5. 机械臂临时离线、401、超时、返回超 256 KB/超过 100 个动作或非 JSON/结构错误时，`director` 保留最后一份有效动作集并在恢复后自动继续，日志只在状态变化时记录，不含 token。

**口令被拒时如何查看原因：**

1. 调用上面的 `GET /api/showroom/actions`，查看 `rejected` 数组里对应 `key` 的 `reason`（例如「字长不足 2 字」「命中停止规则 STOP」「与其它动作口令重复」「开场白含动作口令/自触发」「与固定话术冲突」等）。
2. 被拒的只是该动作，其它动作正常；两个目录动作互相冲突时两个都会被拒（与顺序无关），修正其中一个口令后下一轮轮询自动恢复。
3. 若 `last_sync_ok` 为 `false` 且 `active` 仍是上一版，检查 `last_sync_age_s` 与 `director` 日志中的 `catalog sync failed (...)`（只记录错误类型/HTTP 状态，不打印 token），并确认 `REBOT_TRIGGER_TOKEN`、`REBOT_BASE_URL` 与机械臂 `/api/catalog` 可达。
4. 停止规则不会为任何目录口令放宽：含停止词（如「停下」）、否定动作（如「不要跳舞」）、单字口令都会被拒；请修改机械臂里的口令或开场白后等待下一轮同步。

---

## 4. 备选盒子：RK3576（8 GB）部署说明（基于 `deploy/docker-compose.rk.yml` 覆盖）

RK3576 档不改动原 `deploy/docker-compose.rk.yml`，通过多文件覆盖组合 `deploy/showroom/docker-compose.rk3576.yml`（默认同样为 B2 + 仅动作模式，无本地 LLM；请先按 §2 第 2 步建好 `deploy/showroom/.env`）：

1. **宿主机前置条件**：
   - 需要 RKNN NPU 设备（`/dev/rknpu`）；`speech` 为 `privileged: true` 并挂载 `/dev`。
   - **关于 `/opt/rknn-matmul-parallel`**：仅在 `decoder_type="matmul"` 时才用到（`rkvoice-stream` 子模块 `engine.py:224-229`）；默认 `rk3576-default` 使用 `rkllm`，缺失该目录**不会阻止默认配置启动**（以上为读代码结论，未上板验证）。
   - **双语 `auto` 行为**：`language="auto"` 在 `rkvoice-stream` 中会转为 `lang_hint=None` 即自动识别（`qwen3_rk.py:330,375`），Matcha 具备英文前端（以上为读代码结论，未上板验证）。
   - **冷启动健康检查**：覆盖文件已仅将 `speech.healthcheck.start_period` 调为 `1800s`（保留原 `test`/`interval`/`timeout`/`retries`），以覆盖首次约 `3.35 GB` 模型下载，不改动原 `deploy/docker-compose.rk.yml`。
   - 语音镜像沿用 `deploy/docker-compose.rk.yml` 默认值 `sensecraft-missionpack.seeed.cn/solution/seeed-local-voice:rk-20261209-asrfix`（`deploy/IMAGE-TAGS.md` 注明禁止退回 `rk-20260803b`），profile 为 `rk3576-default`（Qwen3-ASR + Matcha，中文 V2V p50 `1020 ms`）。
   - `director` 已配置 `build:`（context 为仓库根，Dockerfile 为 `deploy/docker/Dockerfile.rk.agent`），本地构建命令：
     ```bash
     docker compose -f deploy/docker-compose.rk.yml -f deploy/showroom/docker-compose.rk3576.yml \
       --env-file deploy/showroom/.env build director
     ```
2. **内存上限与风险**：
   - 原 `deploy/docker-compose.rk.yml` 设 `mem_limit: 7500m`。根据 `docs/perf/minicpm5-2b-edge-llm-evaluation-20261224.md`（§5B/§5C `cat-remote` RK3576 8 GB 无 swap 实测 Baseline A），系统 + 活跃 `openvoicestream` 剩余 `MemAvailable` `3,877–3,929 MB`（合计约 `4.0 GB`）。覆盖文件将 `speech` 设为 `RK3576_SPEECH_MEM_LIMIT=5000m`、`director` 设为 `768m`，为宿主机 OS + arm 容器 + `reachy-mini-daemon` 预留约 `3 GB`；四服务同时长跑仍须通过 **D2** 30 min 压测确认无 OOM。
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
| **B2（首场默认）** | `mode-b2.yaml` | 有线 Reachy Mini + 盒子 + 机械臂 + 独立 USB 麦/喇叭 | `SHOWROOM_CONFIG=mode-b2.yaml`、`AUDIO_INPUT_DEVICE`、`AUDIO_OUTPUT_DEVICE` |
| **A** | `mode-a.yaml` | 无 Reachy，盒子 + 机械臂 + XVF3800 麦 | `SHOWROOM_CONFIG=mode-a.yaml`（零 Reachy 请求） |
| **B1** | `mode-b1.yaml` | 无线 Reachy（director 跑在 Reachy CM4 跨网连盒子） | `SHOWROOM_CONFIG=mode-b1.yaml`、`OVS_SLV_URL=ws://<盒子IP>:8621/v2v/stream`、`REBOT_BASE_URL=http://<盒子IP>:5000` |

---

## 6. 现场安全须知与未验证提示（契约 v1.5 §9）

- **语音停止与 HTTP 按钮都不是急停**：现场必须配备独立物理急停开关并触手可及。当机械臂停止请求失败时，语音按本句语言或 `SHOWROOM_PRIMARY_LANGUAGE`（默认英文）播报：`The arm did not respond. Please press the red physical emergency button right away.` / 「机械臂没有响应，请马上按下现场红色紧急按钮。」——**其中红色物理紧急按钮即接入机械臂 24 V 供电回路的独立物理急停开关**（措辞刻意避开 `stop`/「停」字以防播报回声触发循环）。
- **休眠超时（`sleep_timeout_s`）与兜底停止**：
  - `ovs_agent` 代码默认空闲自动休眠时长为 **`sleep_timeout_s: 30.0` 秒**（见 `agent/ovs_agent/config.py` 与 `agent/ovs_agent/app_base.py` `_reset_sleep_timer`，在 `wake_word` 模式下生效）。
  - 一旦进入休眠（`SLEEPING`），麦克风仅监听唤醒词，访客**只喊「停」「停下」不会被 ASR 识别**，必须先说唤醒词再说停（例如「你好小智，停下」）。
  - **兜底手段**：现场人员应随时可用 **HTTP 按钮停止**（`POST /api/showroom/stop`，休眠态也直接生效、不先等唤醒），遇到危险立即按**物理急停**。
  - **展厅配置调大理由**：本展厅所有场景 YAML 将 `sleep_timeout_s` 调大为 `${SLEEP_TIMEOUT_S:-90}`（建议按现场录制的最长动作总时长设 **`90`–`120` 秒**），确保空闲休眠倒计时**长于最长机械臂动作总时长**（起始回零 + 过渡 + 动作 + 结束回零），防止机械臂仍在运动时语音助手提前进入休眠、导致访客无法直接语音叫停。
- 切断 24 V 时重力关节会下坠；回零和过渡路径是关节空间直接插值、无碰撞检测，触发前必须人工清场。
- 停止后机械臂**带力矩就地保持当前姿态，不会自动回零**（下次触发自动先回零）。
- **真机未验证**：门禁 **D1–D5**（D5 仅 RK3576）尚未在真机执行，正式布展前必须逐项验证。

---

## 7. 常见故障排查

| 现象 | 原因与处理 |
|---|---|
| `showroom.sh setup` / `up` 报 `unsupported Jetson L4T release` 或缺 NVIDIA/TensorRT 路径 | J4012 GPU 语音镜像要求 **JetPack 6.2（L4T R36）** 及 `/usr/lib/aarch64-linux-gnu/nvidia`、`/usr/lib/python3.10/dist-packages/tensorrt`；执行 `head -n 1 /etc/nv_tegra_release` 确认是否为 `R36`，若为 `R35`（JetPack 5）须先重刷 JetPack 6.2。 |
| Ubuntu 22.04（JP 6.2）升级/安装 `docker.io` 28+/29.x 后，桥接网络建容器失败（报错含 `iptable_raw` / `iptables` 表不可用） | Jetson L4T 5.15 内核不含 `iptable_raw` 模块。在 systemd drop-in（如 `/etc/systemd/system/docker.service.d/override.conf`）中为 `dockerd` 增加 `Environment="DOCKER_INSECURE_NO_IPTABLES_RAW=1"`，随后执行 `sudo systemctl daemon-reload && sudo systemctl restart docker`。 |
| `reComputer J4012 Classic`（J401 载板）供电异常或开启高功耗档风险 | **严禁开启 `MAXN_SUPER` / `40W` 档**（仅适用于 Super 载板散热与供电规格）。现场须用 `sudo nvpmodel -q` 确认运行在 **`25W`** 档（切勿开启 40W/MAXN_SUPER）。 |
| `ValueError: Multiple input devices found for 'Reachy Mini Audio'` 或反复 `mic 'Reachy Mini Audio' still absent` | USB Reachy Mini Lite 在 PortAudio 中同时暴露 `Reachy Mini Camera: USB Audio` 与 `Reachy Mini Audio: USB Audio`，旧版 `sounddevice` 按空格分词会同时命中两张卡。当前代码已改为优先按完整名称 / 连续子串匹配，重新构建 `director` 镜像后 `"Reachy Mini Audio"` 即可无歧义匹配；若现场临时仍使用旧镜像，可在 `.env` 中改填带尾部冒号的 `"Reachy Mini Audio:"` 规避碰撞。 |
| `reachy-mini-daemon` 启动报串口权限拒绝或 NFC 相关报错 | 非 root / `systemd --user` 运行须确认用户已加入 `dialout` 组或已安装串口 `udev` 规则；无 NFC 配件时在启动命令中加 `--no-nfc`。 |
| 声卡报 `Device or resource busy` | 用 Reachy 自带声卡（接法一）时，确认 `reachy-mini-daemon` 已加 `--no-media`，且宿主机 `audio` 组 GID 与 compose 中 `group_add` 一致。 |
