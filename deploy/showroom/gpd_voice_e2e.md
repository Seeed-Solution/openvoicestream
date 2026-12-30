# GPD 外放验收

使用已部署本分支的 Showroom Director，开启 ASR 唤醒和本地 AI 对话端点。普通 USB 麦克风也可使用，XVF3800 可选。把 GPD 扬声器放在访客位置，保持方向稳定。测试期间独占 Director，避免其他操作员修改配置或控制机械臂。使用可信局域网。脚本会切换识别语种、唤醒词和对话开关。

## 准备

GPD 需要 Python 3.10+、aiohttp、PulseAudio 或 PipeWire 的 pactl 和 paplay。通过环境变量 `OVS_CONTROL_API_KEY` 提供单个有效的控制密钥。WAV 缓存齐全时可以离线运行。缺少片段时需要 edge-tts 联网合成固定测试短句，再用 ffmpeg 转为 16 kHz 单声道。自备录音请按脚本 `CLIPS` 中的键命名，例如 `wake.wav`、`inline.wav`、`question_zh.wav`。ASR 按语料关键词和意图判定，允许冠词、助词及标点变化。例如 `What about a sunset?` 和 `天空为什么是蓝色` 均可通过。动作、急停还需匹配对应路由和新的 HTTP 结果。

在 GPD 上进入仓库根目录，把示例地址换成 Director 和 GPD 的实际地址。用 `uv run` 临时加载 Python 依赖。找不到 `edge-tts` 可执行文件时，脚本会用当前 Python 解释器运行 `-m edge_tts`。

```bash
export DIRECTOR=http://192.0.2.10:18000
uv run --with edge-tts --with aiohttp python deploy/showroom/gpd_voice_e2e.py --director-url "$DIRECTOR" --dry-run
uv run --with edge-tts --with aiohttp python deploy/showroom/gpd_voice_e2e.py --director-url "$DIRECTOR" \
  --volume 85 --clips-dir ./gpd-clips --json-out observe.json
```

`--dry-run` 只读检查 REST、WS、工具和配置，不合成、不放音、不切换配对。正式测试会将 GPD 默认输出设备的音量设为 85% 并解除静音，可用 `--volume 1` 到 `--volume 100` 调整。GPD 外放到 Reachy Mini 时，现场在 0.038 能量门限下使用约 85%。正常退出、失败或首次 Ctrl-C 时尝试恢复原设备的逐通道音量和静音、Director 设置及休眠状态。断网、断电和强制结束可能使恢复无法完成。若报告恢复失败，请先核对配对和现场状态。

## 单独复测

默认 `--scenario all` 按原顺序跑对话和当前安全模式允许的动作。脚本只准备所选场景用到的 WAV。

- `--scenario dialogue` 验证非唤醒拒识、双语多轮对话、播报干扰、自动休眠和关闭对话后的固定提示。始终使用观察保护，要求原配对目录同步正常，不切换配对、不发 STOP。
- `--scenario actions` 临时关闭对话，无需配置 LLM。默认观察模式只测中文唤醒和「停下」。搭配 `--arm-mode mock` 可再测挥手、英文内联唤醒动作、跳舞及逐次急停。使用真实动作仍须满足下方 live 安全要求。

在下文的反向隧道已建立时，可单独复测模拟动作。

```bash
uv run --with edge-tts --with aiohttp python deploy/showroom/gpd_voice_e2e.py \
  --director-url "$DIRECTOR" --scenario actions --arm-mode mock \
  --mock-arm-url http://127.0.0.1:18555 --json-out actions.json
```

## 安全模式

- 默认 `observe` 要求已配对且目录同步成功。服务端在观察连接存续期间拒绝新动作，包括按钮触发和重试。脚本先确认该保护已生效，再播放非动作语料。它会向原配对发送真实 STOP，不会更改配对，也无法撤销已经开始的运动。
- `mock` 在 GPD 启动内嵌 HTTP 模拟臂。`--mock-arm-url` 是 Director 访问模拟臂的地址，默认使用该 URL 的主机和端口在 GPD 上监听。可以用 `--mock-arm-bind HOST:PORT` 单独指定本地监听地址。回环地址适用于同机部署或反向隧道。原配对含令牌时需预先通过 `REBOT_TRIGGER_TOKEN` 提供原值，Director 不回传密钥。脚本临时切换配对，核验模拟目录的随机版本后才放音，最后恢复原地址与令牌或未配对状态。请勿把真实机械臂地址用作模拟地址。
- `live` 会实际启动目录中的动作。**清空桌面，确保有人守在物理急停旁**，再同时指定 `--arm-mode live --confirm-clear-table`。缺少确认会以 2 退出。语音 STOP 无法替代物理急停。动作前先核对当前目录中 say hi、dance 和挥挥手对应的动作。

```bash
uv run --with edge-tts --with aiohttp python deploy/showroom/gpd_voice_e2e.py --director-url "$DIRECTOR" \
  --arm-mode mock --mock-arm-url http://192.0.2.20:18555 \
  --clips-dir ./gpd-clips --json-out mock.json
```

## GPD 防火墙阻止回连时

在 GPD 的第一个终端建立 SSH 反向隧道。将 `<target>` 替换为目标机的 SSH 登录地址，保持终端打开。

```bash
ssh -N -R 127.0.0.1:18555:127.0.0.1:18555 <target>
```

在 GPD 的第二个终端运行模拟臂验收。Director 访问目标机回环端口 18555，SSH 将请求转发至 GPD 的回环端口，无需开放 GPD 入站端口。

```bash
export DIRECTOR=http://192.0.2.10:18000
uv run --with edge-tts --with aiohttp python deploy/showroom/gpd_voice_e2e.py \
  --director-url "$DIRECTOR" --arm-mode mock \
  --mock-arm-url http://127.0.0.1:18555 --mock-arm-bind 127.0.0.1:18555 \
  --clips-dir ./gpd-clips --json-out mock-tunnel.json
```

目标机需允许 SSH 端口转发，且 Director 必须能访问 SSH 服务所在主机的回环地址。如果 GPD 端口被占用，可将隧道最后一个端口和 `--mock-arm-bind` 端口一起改为 18556，保留 `--mock-arm-url` 的 18555。脚本完成配对恢复后再关闭隧道。

## 判读

- 只接受新的 ASR、路由、状态和播报事件。英文首答开始播放 550 ms 后注入干扰；若回复已经结束，本次未覆盖干扰窗口，验收失败。检查双语输出、对话关闭后的固定提示、自动休眠和新访客历史清零。延迟从 ASR final 到首句 TTS，绝对上限为 6 秒，追问上限为首轮的 3 倍或 2 秒，取较大者。
- 默认在 DOA 可用时检查唤醒锁定、锁时长覆盖休眠超时及休眠释放。需要验证 XVF3800 时加 `--expect-doa`，预检和唤醒后均要求硬件可用且采样年龄小于 2 秒。单台固定扬声器不能模拟来自另一方向的说话人。离线测试用 30° 和 120° 的采样验证旁人拒识。
- 动作模式还要求路由对应当前目录，启动结果为新的 HTTP 202，STOP 为新的 HTTP 200，内联唤醒只播动作提示。模拟模式额外核对实际收到的 HTTP 请求。
- 全通过返回 0，断言、连通或恢复失败返回 1。JSON 包含检查结果、错误和 WS 时间线，可能含访客语音转写，请按现场隐私要求保存。
