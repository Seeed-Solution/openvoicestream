# GPD 外放验收

使用已部署本分支的 Showroom Director，开启 ASR 唤醒、XVF3800 锁向和本地 AI 对话端点。把 GPD 扬声器放在访客位置，保持方向稳定。测试期间独占 Director，避免其他操作员修改配置或控制机械臂。使用可信局域网。脚本会切换识别语种、唤醒词和对话开关。

## 准备

GPD 需要 Python 3.10+、aiohttp、PulseAudio 或 PipeWire 的 pactl 和 paplay。通过环境变量 `OVS_CONTROL_API_KEY` 提供单个有效的控制密钥。WAV 缓存齐全时可以离线运行。缺少片段时需要 edge-tts 联网合成固定测试短句，再用 ffmpeg 转为 16 kHz 单声道。自备录音请按脚本 `CLIPS` 中的键命名，例如 `wake.wav`、`inline.wav`、`question_zh.wav`。文本须匹配，忽略大小写、空白和标点。

在仓库根目录运行。把示例中的地址换成 Director 和 GPD 的实际地址。

```bash
export DIRECTOR=http://192.0.2.10:18000
python deploy/showroom/gpd_voice_e2e.py --director-url "$DIRECTOR" --dry-run
python deploy/showroom/gpd_voice_e2e.py --director-url "$DIRECTOR" \
  --clips-dir ./gpd-clips --json-out observe.json
```

`--dry-run` 只读检查 REST、WS、工具和配置，不合成、不放音、不切换配对。正式测试会将 GPD 默认输出设备的音量设为 50% 并解除静音。正常退出、失败或首次 Ctrl-C 时尝试恢复原设备的逐通道音量和静音、Director 设置及休眠状态。断网、断电和强制结束可能使恢复无法完成。若报告恢复失败，请先核对配对和现场状态。

## 安全模式

- 默认 `observe` 要求已配对且目录同步成功。服务端在观察连接存续期间拒绝新动作，包括按钮触发和重试。脚本先确认该保护已生效，再播放非动作语料。它会向原配对发送真实 STOP，不会更改配对，也无法撤销已经开始的运动。
- `mock` 在 GPD 启动内嵌 HTTP 模拟臂。指定一个可绑定且 Director 能访问的 **GPD 本机地址**。默认回环地址仅适合同机部署。原配对含令牌时需预先通过 `REBOT_TRIGGER_TOKEN` 提供原值，Director 不回传密钥。脚本临时切换配对，核验模拟目录的随机版本后才放音，最后恢复原地址与令牌或未配对状态。请勿把真实机械臂地址用作模拟地址。
- `live` 会实际启动目录中的动作。**清空桌面，确保有人守在物理急停旁**，再同时指定 `--arm-mode live --confirm-clear-table`。缺少确认会以 2 退出。语音 STOP 无法替代物理急停。动作前先核对当前目录中 say hi、dance 和挥挥手对应的动作。

```bash
python deploy/showroom/gpd_voice_e2e.py --director-url "$DIRECTOR" \
  --arm-mode mock --mock-arm-url http://192.0.2.20:18555 \
  --clips-dir ./gpd-clips --json-out mock.json
```

## 判读

- 只接受新的 ASR、路由、状态和播报事件。英文首答开始播放 550 ms 后注入干扰；若回复已经结束，本次未覆盖干扰窗口，验收失败。检查双语输出、对话关闭后的固定提示、自动休眠和新访客历史清零。延迟从 ASR final 到首句 TTS，绝对上限为 6 秒，追问上限为首轮的 3 倍或 2 秒，取较大者。
- 现场检查 DOA 数据新鲜度、唤醒锁定、锁时长和休眠释放。单台固定扬声器不能模拟来自另一方向的说话人。离线测试用 30° 和 120° 的采样验证旁人拒识。
- 动作模式还要求路由对应当前目录，启动结果为新的 HTTP 202，STOP 为新的 HTTP 200，内联唤醒只播动作提示。模拟模式额外核对实际收到的 HTTP 请求。
- 全通过返回 0，断言、连通或恢复失败返回 1。JSON 包含检查结果、错误和 WS 时间线，可能含访客语音转写，请按现场隐私要求保存。
