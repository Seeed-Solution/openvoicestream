// Seeed Local Voice — Generic Product Console (ES Module, zero framework deps)

const THEME_KEY = "ovs.console.theme";
const LANG_KEY = "ovs.console.lang";
const MAX_TIMELINE = 20;

const I18N = {
  zh: {
    settings: "设置",
    wakeHint: "唤醒词",
    connecting: "连接中…",
    connected: "引擎在线",
    disconnected: "引擎离线",
    roleUser: "识别",
    roleAssistant: "回复",
    roleSystem: "系统",
    waitingSpeech: "等待语音输入…",
    outcomeReady: "就绪",
    outcomeReadyDetail: "语音通道已准备就绪",
    wake: "手动唤醒",
    sleep: "休眠",
    ptt: "按住说话",
    pttHold: "松开发送",
    abort: "中止播报",
    textSim: "调试注入",
    simPlaceholder: "输入要模拟的用户语音文本…",
    simPlaceholderAsr: "输入要模拟的用户语音文本…",
    simPlaceholderTts: "输入要直接播报的文本（仅调试扬声器）…",
    send: "发送",
    injectAsrTab: "注入识别文本",
    injectTtsTab: "仅扬声器试播 (直出 TTS)",
    injectSend: "模拟执行",
    injectSendTts: "直接试播",
    injectNoticeAsr: "跳过麦克风与语音识别，将文本作为识别结果交给路由，可能触发真实动作。",
    injectNoticeTts: "警告：此通道绕过 ASR 与意图路由，直接从扬声器出声，可能被麦克风拾入产生回声或干扰当前会话状态。",
    injectNoticeServerLoop: "当前为服务端回环模式 (server_loop)，仅支持扬声器试播；语音路由测试请使用真实麦克风或音频注入。",
    busyTurn: "上一轮对话尚未结束，请稍后重试。",
    defaultVoice: "默认音色",
    closeDrawer: "关闭",
    pipelineTitle: "实时信号链路拓扑",
    pipelineLegend: "拾音唤醒 → 识别分流 → 语音引擎/播报 → 输出与扩展，节点即状态与快捷控制",
    nodeEar: "拾音与唤醒",
    nodeRouter: "识别与意图分流",
    nodeMouth: "语音引擎与播报",
    nodeOut: "输出与扩展通道",
    micLevel: "电平",
    forkAction: "A · 路由/扩展",
    forkActionSub: "指令优先匹配",
    forkChat: "B · AI 对话",
    forkChatSubOn: "兜底语义问答",
    forkChatSubOff: "已关闭",
    rttTarget: "阈值 <600ms",
    testToneShort: "试听",
    epSpeaker: "扬声器播报",
    epSpeakerIdle: "待命",
    epSpeakerBusy: "播报中",
    earListening: "拾音中",
    earStandby: "待唤醒",
    rttNormal: "正常",
    rttWarn: "偏高",
    rttDanger: "告急",
    outReady: "通道就绪",
    outExtMounted: (n) => `已挂载 ${n} 个扩展`,
    sumOk: "全链路正常",
    sumWarn: "引擎响应偏慢",
    sumDanger: "引擎延迟告警",
    sumOffline: "引擎离线",
    filterAll: "全部",
    fsmHintSleep: "待唤醒",
    fsmHintListen: "拾音识别",
    fsmHintThink: "路由/推理",
    fsmHintSpeak: "TTS 输出",
    timeline: "最近交互",
    clear: "清空",
    noInteractions: "暂无交互记录",
    selfCheck: "音频与引擎自检",
    inputAudio: "输入声卡",
    outputAudio: "输出声卡",
    speakerVolume: "扬声器音量",
    mute: "静音",
    unmute: "取消静音",
    selectOutputDevice: "切换输出设备",
    systemDefault: "系统默认 (auto)",
    availableInputs: "可用输入设备",
    noDevices: "未检测到音频设备",
    outputSwitched: "输出设备已切换",
    kwsModel: "唤醒底模",
    engineState: "语音引擎",
    testTone: "试听提示音",
    openDiag: "设备与诊断 →",
    drawerTitle: "控制台设置",
    tabVoice: "语音与唤醒",
    tabLlm: "模型与提示词",
    tabDevice: "设备与诊断",
    interactionMode: "交互方式",
    pmWakeWord: "唤醒词",
    pmAlwaysOn: "常开监听",
    pmPtt: "按住说话",
    wakePhrase: "唤醒短语",
    wakePlaceholder: "输入短语后按回车或逗号添加",
    wakeEnWarn: "当前底模偏向中文识别，纯英文短语灵敏度可能偏低，建议搭配中文短语或切换英文底模。",
    validate: "验证",
    apply: "应用",
    wakeReply: "唤醒应答语",
    wakeReplyPlaceholder: "例如：我在，请讲",
    sleepTimeout: "休眠超时（秒，0 表示不自动休眠）",
    saveSettings: "保存设置",
    instantSection: "即时切换",
    instantSectionHint: "修改后立即生效",
    wakeSection: "唤醒与交互规则",
    wakeSectionHint: "保存后统一生效",
    unsavedChanges: "有未保存的更改",
    pipelineRestartHint: "交互方式已保存，需在「设备与诊断」中重启服务后生效。",
    ttsVoice: "TTS 音色",
    ttsVoiceUpdated: "音色已切换",
    systemPrompt: "当前模式系统提示词",
    savePrompt: "保存提示词",
    resetDefault: "恢复默认",
    llmBackend: "LLM 后端",
    llmBaseUrl: "API 地址",
    llmModel: "模型名称",
    testConn: "测试连接",
    saveEndpoint: "保存端点",
    audioDevices: "音频设备",
    inputConfigured: "输入配置",
    inputResolved: "输入实机",
    inputRate: "输入采样率",
    outputConfigured: "输出配置",
    outputResolved: "输出实机",
    outputRate: "输出采样率",
    engineDiag: "引擎与唤醒状态",
    reconnects: "重连次数",
    langProfile: "语种倾向",
    maintenance: "维护操作",
    reconnect: "重连引擎",
    restartMic: "重启麦克风",
    restartAgent: "重启服务",
    openDebug: "打开工程诊断视图 (/debug)",
    kwsDisabled: "未启用",
    online: "在线",
    offline: "离线",
    saved: "已保存",
    applied: "已应用",
    validated: "校验通过",
    failed: "操作失败",
    extLoadFailed: "扩展加载失败，已隔离降级",
    restartConfirm: "确认重启语音服务进程？",
    state_idle: "待机",
    state_listening: "倾听中",
    state_thinking: "思考中",
    state_speaking: "播报中",
    state_sleeping: "休眠中",
    state_barged_in: "已打断",
    lang_zh_en_zh_primary: "中英混合（中文优先）",
    lang_en_only: "英文专用",
    lang_zh_only: "中文专用",
    lang_multilingual: "多语种（ASR 唤醒）",
    asrConflict: "唤醒词与所选语言冲突，唤醒和指令识别已自动切换为自动检测。回复语言仍按所选设置。",
    asrLanguage: "语音识别语言",
    asrLang_auto: "自动 (Auto)",
    asrLang_zh: "中文 (ZH)",
    asrLang_en: "English (EN)",
    asrLang_short_auto: "自动",
    asrLang_short_zh: "中文",
    asrLang_short_en: "English",
    asrLangHint: "中英双语唤醒时，指令和唤醒词共用自动识别。",
    asrLangUpdated: "识别语言已切换",
    acousticProfile: "环境拾音档位",
    acoustic_quiet: "安静室内",
    acoustic_normal: "标准展厅",
    acoustic_noisy: "嘈杂展会",
    acousticUpdated: "环境拾音档位已切换",
    acousticGate: "门控",
    dialogueCardTitle: "AI 对话",
    dialogueEnable: "开启对话",
    dialogueBaseUrl: "Base URL",
    dialogueModel: "Model",
    dialogueApiKey: "API Key",
    runtimeOnly: "已生效，重启后失效（无法写入配置）",
    dialogueKeyPlaceholder: "sk-...",
    dialogueKeySaved: "已保存，留空保持不变",
    dialogueClearKey: "清除已保存密钥",
    dialogueSystemPrompt: "System Prompt",
    save: "保存",
    dialogueModeActionOnly: "纯动作模式",
    dialogueModeChatOn: "动作 + AI 对话",
    routeAction: "动作执行",
    routeChat: "AI 对话",
    toggleTheme: "切换浅色/深色主题",
    toggleLang: "切换语言 (中 / EN)",
  },
  en: {
    settings: "Settings",
    wakeHint: "Wake phrase",
    connecting: "Connecting…",
    connected: "Engine online",
    disconnected: "Engine offline",
    roleUser: "ASR",
    roleAssistant: "Reply",
    roleSystem: "System",
    waitingSpeech: "Waiting for speech…",
    outcomeReady: "Ready",
    outcomeReadyDetail: "Voice channel is ready",
    wake: "Wake",
    sleep: "Sleep",
    ptt: "Hold to Talk",
    pttHold: "Release to Send",
    abort: "Stop Audio",
    textSim: "Dev Inject",
    simPlaceholder: "Type simulated user speech text…",
    simPlaceholderAsr: "Type simulated user speech text…",
    simPlaceholderTts: "Type text for direct speaker TTS test…",
    send: "Send",
    injectAsrTab: "Inject ASR Text",
    injectTtsTab: "Speaker TTS Only (Direct)",
    injectSend: "Simulate",
    injectSendTts: "Speak Now",
    injectNoticeAsr: "Bypasses the mic and ASR. Routes text as a final transcript and may trigger real actions.",
    injectNoticeTts: "Warning: Bypasses ASR & Intent Router and plays straight through the speaker; may cause mic echo or disrupt current turn state.",
    injectNoticeServerLoop: "Server-loop mode is active; ASR text injection is disabled—only direct speaker TTS test is available here.",
    busyTurn: "The previous turn is still running. Try again shortly.",
    defaultVoice: "Default voice",
    closeDrawer: "Close",
    pipelineTitle: "Live Signal Pipeline",
    pipelineLegend: "Ear/Wake → ASR/Router → Voice Engine/Out → Output & Extensions",
    nodeEar: "Audio In & Wake",
    nodeRouter: "ASR & Intent Router",
    nodeMouth: "Voice Engine & Out",
    nodeOut: "Output & Extensions",
    micLevel: "Level",
    forkAction: "A · Router/Ext",
    forkActionSub: "Command Match Priority",
    forkChat: "B · AI Dialogue",
    forkChatSubOn: "Fallback LLM Chat",
    forkChatSubOff: "Disabled",
    rttTarget: "Target <600ms",
    testToneShort: "Tone",
    epSpeaker: "Speaker TTS",
    epSpeakerIdle: "Standby",
    epSpeakerBusy: "Speaking",
    earListening: "Capturing",
    earStandby: "Standby",
    rttNormal: "Normal",
    rttWarn: "High",
    rttDanger: "Critical",
    outReady: "Ready",
    outExtMounted: (n) => `${n} ext mounted`,
    sumOk: "All Systems Normal",
    sumWarn: "Engine Latency High",
    sumDanger: "Engine Latency Critical",
    sumOffline: "Engine Offline",
    filterAll: "All",
    fsmHintSleep: "Standby",
    fsmHintListen: "VAD / ASR",
    fsmHintThink: "Route / LLM",
    fsmHintSpeak: "TTS Output",
    timeline: "Recent Activity",
    clear: "Clear",
    noInteractions: "No recent interactions",
    selfCheck: "Audio & Engine Check",
    inputAudio: "Input Device",
    outputAudio: "Output Device",
    speakerVolume: "Speaker Volume",
    mute: "Mute",
    unmute: "Unmute",
    selectOutputDevice: "Output Device",
    systemDefault: "System default (auto)",
    availableInputs: "Available Input Devices",
    noDevices: "No audio devices detected",
    outputSwitched: "Output device updated",
    kwsModel: "Wake Model",
    engineState: "Voice Engine",
    testTone: "Test Tone",
    openDiag: "Devices & Diag →",
    drawerTitle: "Console Settings",
    tabVoice: "Voice & Wake",
    tabLlm: "Model & Prompt",
    tabDevice: "Devices & Diag",
    interactionMode: "Interaction Mode",
    pmWakeWord: "Wake Word",
    pmAlwaysOn: "Always On",
    pmPtt: "Push to Talk",
    wakePhrase: "Wake Phrases",
    wakePlaceholder: "Type a phrase and press Enter or comma",
    wakeEnWarn: "Current model is tuned for Chinese; English-only phrases may have lower sensitivity. Consider adding a Chinese phrase or switching to an English model.",
    validate: "Validate",
    apply: "Apply",
    wakeReply: "Wake Reply",
    wakeReplyPlaceholder: "e.g. I'm listening",
    sleepTimeout: "Sleep Timeout (seconds, 0 disables auto-sleep)",
    saveSettings: "Save Settings",
    instantSection: "Instant Controls",
    instantSectionHint: "Applied immediately",
    wakeSection: "Wake & Interaction",
    wakeSectionHint: "Saved together",
    unsavedChanges: "Unsaved changes",
    pipelineRestartHint: "Interaction mode saved; restart service in Devices & Diag to take effect.",
    ttsVoice: "TTS Voice",
    ttsVoiceUpdated: "TTS voice updated",
    systemPrompt: "Active Mode System Prompt",
    savePrompt: "Save Prompt",
    resetDefault: "Reset Default",
    llmBackend: "LLM Backend",
    llmBaseUrl: "API Base URL",
    llmModel: "Model Name",
    testConn: "Test Connection",
    saveEndpoint: "Save Endpoint",
    audioDevices: "Audio Devices",
    inputConfigured: "Input Config",
    inputResolved: "Input Active",
    inputRate: "Input Rate",
    outputConfigured: "Output Config",
    outputResolved: "Output Active",
    outputRate: "Output Rate",
    engineDiag: "Engine & Wakeword",
    reconnects: "Reconnects",
    langProfile: "Language Profile",
    maintenance: "Maintenance",
    reconnect: "Reconnect Engine",
    restartMic: "Restart Mic",
    restartAgent: "Restart Service",
    openDebug: "Open Engineering Diagnostics (/debug)",
    kwsDisabled: "Disabled",
    online: "Online",
    offline: "Offline",
    saved: "Saved",
    applied: "Applied",
    validated: "Valid",
    failed: "Request failed",
    extLoadFailed: "Extension failed and was isolated",
    restartConfirm: "Restart the voice service process?",
    state_idle: "Idle",
    state_listening: "Listening",
    state_thinking: "Thinking",
    state_speaking: "Speaking",
    state_sleeping: "Sleeping",
    state_barged_in: "Interrupted",
    lang_zh_en_zh_primary: "ZH/EN (ZH primary)",
    lang_en_only: "EN only",
    lang_zh_only: "ZH only",
    lang_multilingual: "Multilingual (ASR Wake)",
    asrConflict: "Wake phrases conflict with the selected language. Wake and command recognition use Auto. Replies keep the selected language.",
    asrLanguage: "ASR Language",
    asrLang_auto: "Auto",
    asrLang_zh: "Chinese (ZH)",
    asrLang_en: "English (EN)",
    asrLang_short_auto: "Auto",
    asrLang_short_zh: "Chinese",
    asrLang_short_en: "English",
    asrLangHint: "Bilingual wake phrases use Auto for both wake and commands.",
    asrLangUpdated: "ASR language updated",
    acousticProfile: "Acoustic Preset",
    acoustic_quiet: "Quiet",
    acoustic_normal: "Normal",
    acoustic_noisy: "Noisy",
    acousticUpdated: "Acoustic preset updated",
    acousticGate: "Gate",
    dialogueCardTitle: "AI Dialogue",
    dialogueEnable: "Enable AI Dialogue",
    dialogueBaseUrl: "Base URL",
    dialogueModel: "Model",
    dialogueApiKey: "API Key",
    runtimeOnly: "Applied until restart. Settings could not be saved.",
    dialogueKeyPlaceholder: "sk-...",
    dialogueKeySaved: "Saved; leave blank to keep",
    dialogueClearKey: "Clear saved API key",
    dialogueSystemPrompt: "System Prompt",
    save: "Save",
    dialogueModeActionOnly: "Action Only",
    dialogueModeChatOn: "Action + AI Chat",
    routeAction: "Action",
    routeChat: "AI Chat",
    toggleTheme: "Toggle light/dark theme",
    toggleLang: "Switch language (中 / EN)",
  },
};

const $ = (id) => document.getElementById(id);

function resolveInitialLang() {
  try {
    const q = new URLSearchParams(window.location.search).get("lang");
    if (q) return String(q).trim().toLowerCase().startsWith("en") ? "en" : "zh";
  } catch {
    // ignore URL parse issues
  }
  return readStorage(LANG_KEY) === "en" ? "en" : "zh";
}

const state = {
  theme: document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light",
  lang: resolveInitialLang(),
  caps: null,
  convState: "idle",
  wsConnected: false,
  slvWsState: "unknown",
  reconnectCount: 0,
  lastLatencyMs: null,
  currentMode: null,
  modes: [],
  rmsLevel: 0,
  targetRms: 0,
  phase: 0,
  assistantStream: "",
  outcomeOverridden: false,
  timeline: [],
  timelineFilter: "all",
  injectMode: "asr",
  injectPending: false,
  extSummaries: new Map(),
  themeListeners: new Set(),
  langListeners: new Set(),
  wsListeners: new Map(),
  extensionTabIds: new Set(),
  pttActive: false,
  outputVolume: 100,
  outputMuted: false,
  draggingVolume: false,
  asrLanguage: "auto",
  acousticProfile: "normal",
  acousticData: null,
  wakeDirty: false,
  loadedWakePhrases: [],
  loadedVoiceSettings: null,
  dialogueEnabled: false,
  lastRouteKind: null,
  lastSpeakerId: "",
  audioDevices: { inputs: [], outputs: [] },
  ws: null,
  wsRetryTimer: null,
};

function readStorage(key) {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

function writeStorage(key, value) {
  try {
    localStorage.setItem(key, value);
  } catch {
    // ignore storage errors
  }
}

function t(key) {
  const dict = I18N[state.lang] || I18N.zh;
  return dict[key] ?? I18N.en[key] ?? key;
}

function toast(message, kind = "info") {
  const stack = $("toastStack");
  if (!stack) return;
  const el = document.createElement("div");
  el.className = `toast ${kind}`;
  el.textContent = String(message || "");
  stack.appendChild(el);
  window.setTimeout(() => el.remove(), 3400);
}

function getAdminToken() {
  const meta = document.querySelector('meta[name="ovs-admin-token"]');
  return meta ? String(meta.getAttribute("content") || "").trim() : "";
}

function formatLanguageProfile(profile) {
  const key = String(profile || "").trim();
  if (!key) return "";
  const i18nKey = `lang_${key}`;
  const dict = I18N[state.lang] || I18N.zh;
  return dict[i18nKey] ?? I18N.en[i18nKey] ?? key;
}

const pageRequests = new AbortController();
const extensionCleanups = new Set();
let waveFrame = null;

window.addEventListener("pagehide", () => {
  pageRequests.abort();
  window.clearTimeout(state.wsRetryTimer);
  window.clearTimeout(wakeValidateTimer);
  window.cancelAnimationFrame(waveFrame);
  state.ws?.close();
  for (const unmount of extensionCleanups) unmount();
  extensionCleanups.clear();
}, { once: true });

window.addEventListener("pageshow", (event) => {
  if (event.persisted) location.reload();
});

function apiFetch(url, options = {}) {
  const { admin = false, ...fetchOpts } = options;
  if (typeof url === "string" && (url.startsWith("/api/llm/") || url.startsWith("/api/dialogue/"))) {
    fetchOpts.cache = "no-store";
  }
  const headers = new Headers(fetchOpts.headers || {});
  if (typeof fetchOpts.body === "string" && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const needsAdmin =
    admin ||
    (typeof url === "string" &&
      (url.startsWith("/api/control/restart_agent") || url.startsWith("/api/mcp/")));
  if (needsAdmin && !headers.has("X-Admin-Token")) {
    const token = getAdminToken();
    if (token) headers.set("X-Admin-Token", token);
  }
  return fetch(url, { credentials: "same-origin", signal: pageRequests.signal, ...fetchOpts, headers });
}

async function readJsonSafe(resp) {
  try {
    return await resp.json();
  } catch {
    return null;
  }
}

async function postControl(path, body = undefined, { admin = false } = {}) {
  try {
    const opts = { method: "POST", admin };
    if (body !== undefined) opts.body = JSON.stringify(body);
    const resp = await apiFetch(path, opts);
    const data = await readJsonSafe(resp);
    if (!resp.ok || data?.ok === false) {
      const reason = data?.status === "busy" ? t("busyTurn")
        : data?.status === "unsupported" ? t("injectNoticeServerLoop")
        : data?.message || data?.error || t("failed");
      toast(`HTTP ${resp.status} · ${reason}`, "error");
      return null;
    }
    return data ?? { ok: true };
  } catch (err) {
    toast(`${t("failed")}: ${err.message || err}`, "error");
    return null;
  }
}

// ── Theme & Language ───────────────────────────────────────────────

function applyTheme(theme, persist = true) {
  const next = theme === "dark" ? "dark" : "light";
  state.theme = next;
  document.documentElement.setAttribute("data-theme", next);
  document.documentElement.dataset.theme = next;
  if (persist) writeStorage(THEME_KEY, next);
  const icon = $("themeIcon");
  if (icon) icon.textContent = next === "dark" ? "☀" : "☾";
  const btn = $("btnTheme");
  if (btn) btn.setAttribute("title", t("toggleTheme"));
  drawWaveform(true);
  for (const cb of state.themeListeners) {
    try { cb(next); } catch (err) { console.warn("[console] theme listener error:", err); }
  }
}

function applyLang(lang, persist = true) {
  const next = lang === "en" ? "en" : "zh";
  state.lang = next;
  document.documentElement.lang = next === "zh" ? "zh-CN" : "en";
  if (persist) {
    writeStorage(LANG_KEY, next);
    const url = new URL(location.href);
    if (url.searchParams.has("lang")) {
      url.searchParams.set("lang", next);
      history.replaceState(history.state, "", url);
    }
  }

  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.getAttribute("data-i18n");
    if (key) el.textContent = t(key);
  });
  document.querySelectorAll("[data-i18n-placeholder]").forEach((el) => {
    const key = el.getAttribute("data-i18n-placeholder");
    if (key) el.setAttribute("placeholder", t(key));
  });
  for (const [id, key] of Object.entries({
    btnLang: "toggleLang", btnTheme: "toggleTheme", btnDrawerClose: "closeDrawer",
    volumeSlider: "speakerVolume", signalPipeline: "pipelineTitle",
    asrLangGroupBtns: "asrLanguage", acousticProfileBtns: "acousticProfile",
  })) {
    const el = $(id);
    el?.setAttribute("aria-label", t(key));
    if (el?.hasAttribute("title")) el.title = t(key);
  }

  renderConvState(state.convState);
  renderEngineStatus();
  if (state.caps) renderCapabilities(state.caps);
  renderAsrLanguage(state.asrLanguage);
  if (state.acousticData) renderAcousticProfile(state.acousticData);
  renderDialogueModeBadge(state.dialogueEnabled);
  renderRouteSourceBadge(state.lastRouteKind);
  renderTimeline();
  syncInjectModeUI();
  renderSignalPipeline();
  if ($("captionUser")?.classList.contains("placeholder")) {
    $("captionUser").textContent = t("waitingSpeech");
  }
  if (!state.outcomeOverridden) {
    setStageOutcome(null);
  }
  updateWakeLangWarning();
  for (const cb of state.langListeners) {
    try { cb(next); } catch (err) { console.warn("[console] lang listener error:", err); }
  }
}

// ── Waveform Canvas ────────────────────────────────────────────────

const waveCanvas = $("waveCanvas");
const waveCtx = waveCanvas ? waveCanvas.getContext("2d") : null;
let waveWidth = 600;
let waveHeight = 60;
let waveDpr = 1;

function resizeWaveform() {
  if (!waveCanvas || !waveCtx) return;
  const rect = waveCanvas.parentElement?.getBoundingClientRect();
  waveWidth = Math.max(200, Math.round(rect?.width || 600));
  waveHeight = Math.max(48, Math.round(rect?.height || 60));
  waveDpr = Math.min(window.devicePixelRatio || 1, 2);
  waveCanvas.width = Math.round(waveWidth * waveDpr);
  waveCanvas.height = Math.round(waveHeight * waveDpr);
  waveCanvas.style.width = `${waveWidth}px`;
  waveCanvas.style.height = `${waveHeight}px`;
  waveCtx.setTransform(waveDpr, 0, 0, waveDpr, 0, 0);
  drawWaveform(true);
}

function drawWaveform(force = false) {
  if (!waveCtx) return;
  const cs = getComputedStyle(document.documentElement);
  const bg = cs.getPropertyValue("--wave-bg").trim() || "#f8fafc";
  const grid = cs.getPropertyValue("--wave-grid").trim() || "#e2e8f0";
  const cPrimary = cs.getPropertyValue("--wave-primary").trim() || "#3b8211";
  const cSecondary = cs.getPropertyValue("--wave-secondary").trim() || "#8cc020";
  const cIdle = cs.getPropertyValue("--wave-idle").trim() || "#94a3b8";

  waveCtx.fillStyle = bg;
  waveCtx.fillRect(0, 0, waveWidth, waveHeight);

  const midY = waveHeight / 2;
  waveCtx.strokeStyle = grid;
  waveCtx.lineWidth = 1;
  waveCtx.beginPath();
  waveCtx.moveTo(0, midY);
  waveCtx.lineTo(waveWidth, midY);
  waveCtx.stroke();

  const active = state.convState === "listening" || state.convState === "speaking";
  const baseAmp = state.convState === "speaking" ? 0.56 : state.convState === "listening" ? 0.34 : 0.08;
  const amp = Math.max(baseAmp, state.rmsLevel);
  const bars = Math.max(36, Math.min(72, Math.floor(waveWidth / 12)));
  const step = waveWidth / (bars + 1);
  const barW = Math.max(2.5, Math.min(5, step * 0.44));

  const grad = waveCtx.createLinearGradient(0, 0, waveWidth, 0);
  grad.addColorStop(0, active ? cSecondary : cIdle);
  grad.addColorStop(0.5, active ? cPrimary : cIdle);
  grad.addColorStop(1, active ? cSecondary : cIdle);
  waveCtx.fillStyle = grad;

  for (let i = 0; i < bars; i++) {
    const x = step * (i + 1);
    const norm = (i / (bars - 1)) * 2 - 1;
    const envelope = Math.pow(Math.max(0, 1 - norm * norm), 0.72);
    const ripple =
      0.55 +
      0.45 * Math.sin(state.phase * 1.9 + i * 0.38) * Math.cos(state.phase * 0.8 - i * 0.16);
    const halfH = Math.max(
      3,
      envelope * (waveHeight * 0.42) * Math.min(1, amp * 1.25) * ripple
    );
    const yTop = midY - halfH;
    const r = Math.min(barW / 2, halfH);
    waveCtx.beginPath();
    if (typeof waveCtx.roundRect === "function") {
      waveCtx.roundRect(x - barW / 2, yTop, barW, halfH * 2, r);
    } else {
      waveCtx.rect(x - barW / 2, yTop, barW, halfH * 2);
    }
    waveCtx.fill();
  }

  if (force) return;
}

function startWaveLoop() {
  const tick = () => {
    const floor = state.convState === "speaking" ? 0.46 : state.convState === "listening" ? 0.22 : 0.06;
    state.targetRms = Math.max(floor, state.targetRms * 0.92);
    state.rmsLevel += (state.targetRms - state.rmsLevel) * 0.18;
    state.phase += state.convState === "speaking" ? 0.14 : state.convState === "listening" ? 0.09 : 0.03;
    drawWaveform(false);
    waveFrame = window.requestAnimationFrame(tick);
  };
  waveFrame = window.requestAnimationFrame(tick);
}

// ── State & Stage Rendering ────────────────────────────────────────

function renderFsmFlow(val) {
  const first = document.querySelector('#fsmFlow [data-fsm="sleeping"]');
  if (first) {
    first.querySelector(".fsm-step-name").textContent = t(val === "idle" ? "state_idle" : "state_sleeping");
    first.querySelector(".fsm-step-hint").textContent = t(val === "idle" ? "outReady" : "fsmHintSleep");
  }
  const stepMap = {
    idle: "sleeping",
    sleeping: "sleeping",
    listening: "listening",
    barged_in: "listening",
    thinking: "thinking",
    speaking: "speaking",
  };
  const activeStep = stepMap[val] || "sleeping";
  document.querySelectorAll("#fsmFlow .fsm-step").forEach((el) => {
    el.classList.toggle("is-current", el.dataset.fsm === activeStep);
  });
}

function renderVuBars(rms) {
  const host = $("pipeVuBars");
  if (!host) return;
  if (host.childElementCount !== 12) {
    host.textContent = "";
    for (let i = 0; i < 12; i++) {
      const bar = document.createElement("span");
      bar.className = "vu-bar";
      host.appendChild(bar);
    }
  }
  const db = rms > 0 ? Math.round(20 * Math.log10(Math.min(1, rms))) : null;
  const level = db === null ? 0 : Math.max(0, (db + 60) / 60);
  const litCount = Math.round(level * 12);
  const children = host.children;
  for (let i = 0; i < children.length; i++) {
    const cls = i < litCount ? (i >= 9 ? "vu-bar lit-high" : "vu-bar lit") : "vu-bar";
    if (children[i].className !== cls) children[i].className = cls;
  }
  const dbEl = $("pipeVuDb");
  if (dbEl) {
    dbEl.textContent = db === null ? "–" : `${db} dBFS`;
  }
}

function renderSignalPipeline() {
  const online = state.wsConnected && state.slvWsState === "open";
  const st = state.convState || "idle";
  const isListening = st === "listening" || st === "barged_in";
  const isSpeaking = st === "speaking";
  const isThinking = st === "thinking";

  // Node 1: Ear & Wake
  const nodeEar = $("nodeEar");
  if (nodeEar) nodeEar.className = `pipe-node${isListening ? " is-active" : ""}`;
  const earBadge = $("earBadge");
  if (earBadge) earBadge.className = `sc-status-badge ${isListening ? "sc-status-normal" : "sc-status-disabled"}`;
  if ($("earBadgeText")) $("earBadgeText").textContent = isListening ? t("earListening") : t("earStandby");

  const kwCount = state.loadedWakePhrases?.length || 0;
  const kwChip = $("pipeWakeCountChip");
  if (kwChip) {
    kwChip.classList.toggle("hidden", !(state.caps?.has_kws || state.caps?.wakeword?.enabled) || kwCount === 0);
    kwChip.textContent = `${t("wakeHint")} · ${kwCount}`;
  }

  // Node 2: Router & ASR
  const nodeRouter = $("nodeRouter");
  if (nodeRouter) {
    nodeRouter.className = `pipe-node${isThinking || state.lastRouteKind ? " is-active" : ""}`;
  }
  const forkAction = $("forkAction");
  if (forkAction) forkAction.className = `fork-box${state.lastRouteKind === "action" ? " lit-action" : ""}`;
  const forkChat = $("forkChat");
  if (forkChat) {
    forkChat.className = `fork-box${!state.dialogueEnabled ? " is-off" : state.lastRouteKind === "chat" ? " lit-chat" : ""}`;
  }
  if ($("forkChatSub")) {
    $("forkChatSub").textContent = state.dialogueEnabled ? t("forkChatSubOn") : t("forkChatSubOff");
  }
  if ($("pipeRouterLang")) {
    $("pipeRouterLang").textContent = String(state.caps?.effective_asr_language || state.asrLanguage || "auto").toUpperCase();
  }

  // Node 3: Engine RTT 4-state health
  const ms = state.lastLatencyMs;
  let rttState = "disabled";
  let rttText = online ? t("online") : t("offline");
  let fillPct = online ? 18 : 0;
  let fillColor = "var(--accent)";
  if (!online) {
    rttState = "disabled";
  } else if (ms != null) {
    if (ms >= 1200) {
      rttState = "danger";
      rttText = t("rttDanger");
      fillColor = "var(--err)";
    } else if (ms >= 600) {
      rttState = "warning";
      rttText = t("rttWarn");
      fillColor = "var(--warn-border)";
    } else {
      rttState = "normal";
      rttText = t("rttNormal");
      fillColor = "var(--accent)";
    }
    fillPct = Math.min(100, Math.max(8, Math.round((ms / 1600) * 100)));
  } else {
    rttState = "normal";
    rttText = t("rttNormal");
  }
  const nodeMouth = $("nodeMouth");
  if (nodeMouth) {
    nodeMouth.className = `pipe-node${rttState === "danger" ? " is-danger" : rttState === "warning" ? " is-warn" : isSpeaking ? " is-active" : ""}`;
  }
  const rttBadge = $("pipeRttBadge");
  if (rttBadge) rttBadge.className = `sc-status-badge sc-status-${rttState}`;
  if ($("pipeRttBadgeText")) $("pipeRttBadgeText").textContent = rttText;
  if ($("pipeRttVal")) $("pipeRttVal").textContent = ms != null ? `${ms} ms` : (online ? t("online") : "–");
  const rttFill = $("pipeRttFill");
  if (rttFill) {
    rttFill.style.width = `${fillPct}%`;
    rttFill.style.background = fillColor;
  }

  // Node 4: Output & Extensions (generic unless extension reports summary)
  const spkBadge = $("pipeSpeakerBadge");
  if (spkBadge) {
    spkBadge.className = `sc-status-badge ${isSpeaking ? "sc-status-normal" : "sc-status-disabled"}`;
    spkBadge.textContent = isSpeaking ? t("epSpeakerBusy") : t("epSpeakerIdle");
  }

  const exts = Array.isArray(state.caps?.extensions) ? state.caps.extensions.filter(ext => ext?.id) : [];
  const extRow = $("pipeExtRow");
  let extHasAlert = false;
  if (extRow) {
    if (exts.length === 0) {
      extRow.classList.add("hidden");
    } else {
      extRow.classList.remove("hidden");
      const firstExt = exts.find(ext => ["danger", "warning"].includes(state.extSummaries.get(ext.id)?.status))
        || exts.find(ext => state.extSummaries.has(ext.id)) || exts[0];
      const summary = state.extSummaries.get(firstExt.id);
      if ($("pipeExtTitle")) $("pipeExtTitle").textContent = summary?.title || firstExt.title || firstExt.id;
      const extBadge = $("pipeExtBadge");
      if (extBadge) {
        const lvl = summary?.status || "normal";
        if (lvl === "danger" || lvl === "warning") extHasAlert = true;
        extBadge.className = `sc-status-badge sc-status-${lvl}`;
        extBadge.textContent = (summary?.failed ? t("extLoadFailed") : summary?.label) || t("outReady");
      }
    }
  }

  const outBadge = $("pipeOutBadge");
  const outStatus = !online ? "disabled" : extHasAlert ? "warning" : "normal";
  if (outBadge) outBadge.className = `sc-status-badge sc-status-${outStatus}`;
  if ($("pipeOutBadgeText")) {
    $("pipeOutBadgeText").textContent = exts.length > 0 ? t("outExtMounted")(exts.length) : t("outReady");
  }

  const sumBadge = $("pipelineSummaryBadge");
  const sumText = $("pipelineSummaryText");
  if (sumBadge && sumText) {
    if (!online) {
      sumBadge.className = "sc-status-badge sc-status-danger";
      sumText.textContent = t("sumOffline");
    } else if (rttState === "danger") {
      sumBadge.className = "sc-status-badge sc-status-danger";
      sumText.textContent = t("sumDanger");
    } else if (rttState === "warning" || extHasAlert) {
      sumBadge.className = "sc-status-badge sc-status-warning";
      sumText.textContent = extHasAlert ? $("pipeExtBadge").textContent : t("sumWarn");
    } else {
      sumBadge.className = "sc-status-badge sc-status-normal";
      sumText.textContent = t("sumOk");
    }
  }

  $("arrow12")?.classList.toggle("is-flowing", isListening || isThinking || isSpeaking);
  $("arrow23")?.classList.toggle("is-flowing", isThinking || isSpeaking);
  $("arrow34")?.classList.toggle("is-flowing", isSpeaking);
}

function renderConvState(raw) {
  const val = String(raw || "idle").toLowerCase();
  state.convState = val;
  const pill = $("statePill");
  const text = $("stateText");
  if (pill) pill.className = `state-pill state-${val}`;
  if (text) text.textContent = t(`state_${val}`) || val.toUpperCase();
  renderFsmFlow(val);
  renderSignalPipeline();
}

function setStageOutcome(payload) {
  const box = $("stageOutcome");
  const tag = $("outcomeTag");
  const detail = $("outcomeDetail");
  const reply = $("outcomeReply");
  if (!box || !tag || !detail || !reply) return;

  if (!payload) {
    state.outcomeOverridden = false;
    box.className = "stage-outcome outcome-idle";
    tag.textContent = t("outcomeReady");
    detail.textContent = t("outcomeReadyDetail");
    reply.textContent = "";
    reply.classList.add("hidden");
    return;
  }

  state.outcomeOverridden = true;
  const kind = ["ok", "warn", "error", "idle"].includes(payload.kind) ? payload.kind : "idle";
  box.className = `stage-outcome outcome-${kind}`;
  tag.textContent = String(payload.tag ?? t("outcomeReady"));
  detail.textContent = String(payload.detail ?? "");
  if (payload.reply) {
    reply.textContent = String(payload.reply);
    reply.classList.remove("hidden");
  } else {
    reply.textContent = "";
    reply.classList.add("hidden");
  }
}

function pushTimeline(role, text) {
  const clean = String(text || "").trim();
  if (!clean) return;
  const now = new Date();
  const time = now.toTimeString().slice(0, 8);
  state.timeline.unshift({ time, role, text: clean });
  if (state.timeline.length > MAX_TIMELINE) state.timeline.length = MAX_TIMELINE;
  renderTimeline();
}

function renderTimeline() {
  const list = $("timeline");
  if (!list) return;
  list.textContent = "";
  const filtered = state.timeline.filter(
    (item) => state.timelineFilter === "all" || item.role === state.timelineFilter
  );
  if (filtered.length === 0) {
    const empty = document.createElement("li");
    empty.className = "timeline-empty";
    empty.textContent = t("noInteractions");
    list.appendChild(empty);
    return;
  }
  for (const item of filtered) {
    const li = document.createElement("li");
    li.className = "timeline-item";
    const tm = document.createElement("span");
    tm.className = "timeline-time";
    tm.textContent = item.time;
    const rl = document.createElement("span");
    const statusCls = item.role === "user" ? "normal" : item.role === "assistant" ? "warning" : "disabled";
    rl.className = `timeline-role sc-status-badge sc-status-${statusCls}`;
    rl.textContent = item.role === "user" ? t("roleUser") : item.role === "assistant" ? t("roleAssistant") : t("roleSystem");
    const tx = document.createElement("span");
    tx.className = "timeline-text";
    tx.textContent = item.text;
    li.append(tm, rl, tx);
    list.appendChild(li);
  }
}

function renderPipelineControls(pipelineMode) {
  const pm = String(pipelineMode || "always_on");
  $("btnWake")?.classList.toggle("hidden", pm !== "wake_word");
  $("btnSleep")?.classList.toggle("hidden", pm !== "wake_word" && pm !== "push_to_talk");
  $("btnPtt")?.classList.toggle("hidden", pm !== "push_to_talk");
  const select = $("pipelineModeSelect");
  if (select && [...select.options].some((o) => o.value === pm)) {
    select.value = pm;
  }
}

function renderEngineStatus() {
  const online = state.wsConnected && state.slvWsState === "open";
  const wsDot = $("stageWsDot");
  const wsLabel = $("stageWsLabel");
  const scDot = $("scEngineDot");
  const scState = $("scEngineState");
  const scBadge = $("selfCheckBadge");

  const cls = online ? "ok" : state.wsConnected ? "warn" : "err";
  if (wsDot) wsDot.className = `dot ${cls}`;
  if (scDot) scDot.className = `dot ${cls}`;
  if (wsLabel) wsLabel.textContent = state.wsConnected ? (online ? t("connected") : t("connecting")) : t("disconnected");
  if (scState) scState.textContent = online ? t("online") : t("offline");
  if (scBadge) {
    scBadge.textContent = online ? t("online") : t("offline");
    scBadge.className = `mini-badge ${online ? "ok" : "err"}`;
  }
  const lat = $("scLatency");
  if (lat) lat.textContent = state.lastLatencyMs != null ? ` ${state.lastLatencyMs}ms` : "";
  if ($("diagWs")) $("diagWs").textContent = `${state.wsConnected ? "connected" : "closed"} / SLV: ${state.slvWsState}`;
  if ($("diagReconnects")) $("diagReconnects").textContent = String(state.reconnectCount || 0);
  renderSignalPipeline();
}

function syncInjectModeUI() {
  const asrTab = $("tabInjectAsr");
  const ttsTab = $("tabInjectTts");
  const notice = $("injectNotice");
  const hint = $("injectEndpointHint");
  const input = $("simInput");
  const sendBtn = $("btnSimSend");
  const serverLoop = Boolean(state.caps?.server_loop);
  if (asrTab) asrTab.disabled = !state.caps || serverLoop;
  if (sendBtn) sendBtn.disabled = !state.caps || state.injectPending;
  if (serverLoop && state.injectMode === "asr") {
    state.injectMode = "tts";
  }
  const isTts = state.injectMode === "tts";
  asrTab?.setAttribute("aria-selected", String(!isTts));
  ttsTab?.setAttribute("aria-selected", String(isTts));
  asrTab?.classList.toggle("active", !isTts);
  ttsTab?.classList.toggle("active", isTts);
  if (notice) {
    notice.className = `sim-notice${isTts ? " is-tts" : ""}`;
    notice.textContent = serverLoop ? t("injectNoticeServerLoop") : (isTts ? t("injectNoticeTts") : t("injectNoticeAsr"));
  }
  if (hint) hint.textContent = isTts ? "POST /api/control/send_text" : "POST /api/control/inject_user_text";
  if (input) input.placeholder = isTts ? t("simPlaceholderTts") : t("simPlaceholderAsr");
  if (sendBtn) sendBtn.textContent = isTts ? t("injectSendTts") : t("injectSend");
}

function renderCapabilities(caps) {
  state.caps = caps;
  if ($("appNameLabel") && caps.app_name) {
    $("appNameLabel").textContent = caps.app_name;
  }
  renderPipelineControls(caps.pipeline_mode);

  // Audio self-check
  const audioIn = caps.audio?.input || {};
  const audioOut = caps.audio?.output || {};
  const inName = audioIn.resolved_name || audioIn.configured || "auto";
  if ($("stageInputDevice")) $("stageInputDevice").textContent = inName;
  if ($("pipeInDevice")) {
    $("pipeInDevice").textContent = inName;
    $("pipeInDevice").title = inName;
  }
  if ($("stageMicDot")) $("stageMicDot").className = `dot ${audioIn.active ? "ok" : "warn"}`;
  if ($("scInDot")) $("scInDot").className = `dot ${audioIn.active ? "ok" : "warn"}`;
  if ($("scInName")) {
    $("scInName").textContent = inName;
    $("scInName").title = `${inName} (${audioIn.sample_rate || 16000} Hz · ${audioIn.resolution_source || audioIn.configured || "auto"})`;
  }
  if ($("diagInCfg")) $("diagInCfg").textContent = audioIn.configured || "auto";
  if ($("diagInName")) {
    $("diagInName").textContent = inName;
    $("diagInName").title = inName;
  }
  if ($("diagInRate")) $("diagInRate").textContent = `${audioIn.sample_rate || 16000} Hz`;
  renderAudioOutput(audioOut);

  // KWS self-check
  const kw = caps.wakeword || {};
  const kwEnabled = Boolean(caps.has_kws || kw.enabled);
  const kwModelRaw = kw.model_name || (kwEnabled ? "runtime_kws" : t("kwsDisabled"));
  const kwLangLabel = kwEnabled ? formatLanguageProfile(kw.language_profile) : "";
  const kwShortLabel = kwEnabled ? (kwLangLabel || kwModelRaw) : t("kwsDisabled");
  if ($("scKwsModel")) {
    $("scKwsModel").textContent = kwShortLabel;
    $("scKwsModel").title = kwEnabled ? kwModelRaw : "";
  }
  if ($("pipeKwsChip")) {
    $("pipeKwsChip").textContent = kwShortLabel;
    $("pipeKwsChip").title = kwEnabled ? kwModelRaw : "";
  }
  const kwChip = $("scKwsLang");
  if (kwChip) {
    kwChip.textContent = kwLangLabel;
    kwChip.classList.toggle("hidden", !kwEnabled || !kwLangLabel || kwShortLabel === kwLangLabel);
  }
  if ($("diagKwsModel")) {
    $("diagKwsModel").textContent = kwEnabled ? kwModelRaw : t("kwsDisabled");
    $("diagKwsModel").title = kwEnabled ? kwModelRaw : "";
  }
  if ($("diagKwsType")) $("diagKwsType").textContent = kw.tokens_type || "–";
  if ($("diagKwsLang")) $("diagKwsLang").textContent = kwLangLabel || "–";
  if ($("kwsMetaText")) {
    $("kwsMetaText").textContent = kwEnabled
      ? [kwLangLabel, kw.tokens_type].filter(Boolean).join(" · ")
      : t("kwsDisabled");
    $("kwsMetaText").title = kwEnabled ? kwModelRaw : "";
  }
  const phrases = Array.isArray(kw.phrases) ? kw.phrases : [];
  if ($("stageWakeWrap")) {
    $("stageWakeWrap").classList.toggle("hidden", !(kwEnabled && phrases.length > 0));
  }
  renderWakeHint(phrases);
  state.loadedWakePhrases = phrases.slice();
  if (wakeTagInput && !state.wakeDirty) {
    wakeTagInput.setTags(phrases);
  }

  // LLM tab visibility
  $("tabBtn-llm")?.classList.toggle("hidden", !caps.has_llm || caps.runtime_dialogue);

  // Modes visibility
  $("modeWrap")?.classList.toggle("hidden", !caps.has_modes);

  // TTS group visibility
  $("ttsGroup")?.classList.toggle("hidden", caps.has_tts === false);

  // KWS controls enable/disable
  wakeTagInput?.setDisabled(!kwEnabled);
  syncVoiceFormDirty();

  updateWakeLangWarning();
  renderRecognitionStatus(caps);
  renderAsrLanguage(caps.asr_language || state.asrLanguage);
  if (caps.acoustic_profile) renderAcousticProfile(caps.acoustic_profile);
  renderDialogueModeBadge(Boolean(caps.dialogue?.enabled));
  syncInjectModeUI();
  renderEngineStatus();
}

function renderRecognitionStatus(data) {
  if (state.caps) {
    state.caps.asr_language_conflict = Boolean(data?.asr_language_conflict);
    state.caps.effective_asr_language = data?.effective_asr_language;
  }
  renderSignalPipeline();
  if ($("asrConflict")) $("asrConflict").hidden = !data?.asr_language_conflict;
}

function renderAsrLanguage(lang) {
  const val = ["auto", "zh", "en"].includes(lang) ? lang : "auto";
  state.asrLanguage = val;
  renderSignalPipeline();
  document.querySelectorAll(".seg-btn[data-asr-lang]").forEach((btn) => {
    const active = btn.dataset.asrLang === val;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-checked", String(active));
  });
  if ($("scAsrLang")) $("scAsrLang").textContent = t(`asrLang_short_${val}`);
}

function formatAcousticSummary(data) {
  const preset = data?.presets?.[data?.profile] || {};
  const active = data?.active || {};
  const gate = active.energy_gate_open_rms ?? active.min_rms ?? preset.energy_gate_open_rms;
  const agc = active.agc_max_gain ?? preset.agc_max_gain;
  const tol = active.doa_tolerance_deg ?? preset.doa_tolerance_deg;
  const parts = [];
  if (typeof gate === "number" && Number.isFinite(gate)) parts.push(`${t("acousticGate")} ${gate.toFixed(3)}`);
  if (typeof agc === "number" && Number.isFinite(agc)) parts.push(`AGC ${Math.round(agc)}x`);
  if (typeof tol === "number" && Number.isFinite(tol)) parts.push(`DOA ±${Math.round(tol)}°`);
  return parts.join(" · ");
}

function renderAcousticProfile(data) {
  if (!data) return;
  const val = ["quiet", "normal", "noisy"].includes(data.profile) ? data.profile : "normal";
  state.acousticProfile = val;
  state.acousticData = { ...data, profile: val };
  document.querySelectorAll(".seg-btn[data-acoustic-profile]").forEach((btn) => {
    const active = btn.dataset.acousticProfile === val;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-checked", String(active));
  });
  const summaryEl = $("acousticProfileSummary");
  if (summaryEl) summaryEl.textContent = formatAcousticSummary(state.acousticData);
  const pipeChip = $("pipeAcousticChip");
  if (pipeChip) {
    pipeChip.textContent = t(`acoustic_${val}`);
    pipeChip.classList.remove("hidden");
  }
}

// ── Audio Output Control & Device Enumeration ──────────────────────

function renderAudioOutput(out = {}) {
  const cfgName = out.configured || "auto";
  const resolved = out.resolved_name || cfgName;
  const sr = out.sample_rate || 24000;
  const src = out.resolution_source || "";
  const tip = `${resolved}${src ? ` · ${src}` : ""} · cfg=${cfgName} · ${sr} Hz`;

  if ($("scOutDot")) $("scOutDot").className = `dot ${out.active ? "ok" : "warn"}`;
  if ($("scOutName")) {
    $("scOutName").textContent = resolved;
    $("scOutName").title = tip;
  }
  if ($("pipeOutDevice")) {
    $("pipeOutDevice").textContent = resolved;
    $("pipeOutDevice").title = tip;
  }
  if ($("diagOutCfg")) $("diagOutCfg").textContent = cfgName;
  if ($("diagOutName")) {
    $("diagOutName").textContent = resolved;
    $("diagOutName").title = tip;
  }
  if ($("diagOutRate")) $("diagOutRate").textContent = `${sr} Hz`;

  if (typeof out.volume === "number" && Number.isFinite(out.volume)) {
    state.outputVolume = Math.max(0, Math.min(100, Math.round(out.volume)));
  }
  if (typeof out.muted === "boolean") {
    state.outputMuted = out.muted;
  }
  const slider = $("volumeSlider");
  if (slider && !state.draggingVolume) {
    slider.value = String(state.outputVolume);
  }
  const valEl = $("volumeValue");
  if (valEl && !state.draggingVolume) {
    valEl.textContent = `${state.outputVolume}%`;
  }
  const muteBtn = $("btnMuteToggle");
  if (muteBtn) {
    muteBtn.classList.toggle("muted", state.outputMuted);
    muteBtn.setAttribute("aria-pressed", String(state.outputMuted));
    muteBtn.textContent = state.outputMuted ? "🔇" : "🔊";
    const label = state.outputMuted ? t("unmute") : t("mute");
    muteBtn.setAttribute("title", label);
    muteBtn.setAttribute("aria-label", label);
  }
  const sel = $("diagOutSelect");
  if (sel) {
    const targetVal = cfgName === "auto" ? "auto" : cfgName;
    if ([...sel.options].some((o) => o.value === targetVal)) {
      sel.value = targetVal;
    }
  }
}

function renderAudioDeviceLists(data) {
  const inputs = Array.isArray(data?.inputs) ? data.inputs : [];
  const outputs = Array.isArray(data?.outputs) ? data.outputs : [];
  state.audioDevices = { inputs, outputs };

  const sel = $("diagOutSelect");
  if (sel) {
    const curCfg = data?.status?.output?.configured || state.caps?.audio?.output?.configured || "auto";
    sel.textContent = "";
    const defOpt = document.createElement("option");
    defOpt.value = "auto";
    defOpt.dataset.i18n = "systemDefault";
    defOpt.textContent = t("systemDefault");
    sel.appendChild(defOpt);
    for (const dev of outputs) {
      const opt = document.createElement("option");
      opt.value = dev.name;
      opt.textContent = `${dev.name}${dev.is_default ? " ★" : ""}`;
      sel.appendChild(opt);
    }
    if (curCfg !== "auto" && ![...sel.options].some((o) => o.value === curCfg)) {
      const custom = document.createElement("option");
      custom.value = curCfg;
      custom.textContent = curCfg;
      sel.appendChild(custom);
    }
    sel.value = curCfg || "auto";
  }

  const list = $("diagInputList");
  if (list) {
    list.textContent = "";
    if (inputs.length === 0) {
      const li = document.createElement("li");
      li.className = "dev-empty";
      li.dataset.i18n = "noDevices";
      li.textContent = t("noDevices");
      list.appendChild(li);
    } else {
      for (const dev of inputs) {
        const li = document.createElement("li");
        const nm = document.createElement("span");
        nm.className = "ellipsis";
        nm.textContent = `${dev.name}${dev.is_default ? " ★" : ""}`;
        nm.title = dev.name;
        const meta = document.createElement("span");
        meta.className = "dev-meta";
        meta.textContent = `${dev.channels}ch · ${dev.default_samplerate || 0}Hz`;
        li.append(nm, meta);
        list.appendChild(li);
      }
    }
  }
}

async function loadAudioDevices() {
  try {
    const resp = await apiFetch("/api/audio/devices", { cache: "no-store" });
    if (!resp.ok) return;
    const data = await resp.json();
    renderAudioDeviceLists(data);
    if (data?.status?.output) {
      if (state.caps?.audio) state.caps.audio.output = data.status.output;
      renderAudioOutput(data.status.output);
    }
  } catch {
    // offline / standalone fallback
  }
}

async function patchAudioOutput(payload, { silent = false } = {}) {
  try {
    const resp = await apiFetch("/api/audio/output", {
      method: "PATCH",
      body: JSON.stringify(payload),
    });
    const data = await readJsonSafe(resp);
    if (!resp.ok || data?.ok === false) {
      toast(data?.error || t("failed"), "error");
      renderAudioOutput(state.caps?.audio?.output || {});
      return null;
    }
    if (state.caps?.audio) state.caps.audio.output = { ...state.caps.audio.output, ...data };
    renderAudioOutput(state.caps?.audio?.output || data);
    if (!silent && "device" in payload) toast(t("outputSwitched"), "ok");
    return data;
  } catch (err) {
    toast(`${t("failed")}: ${err.message || err}`, "error");
    return null;
  }
}

// ── KWS Chinese-primary English phrase warning ─────────────────────

function updateCharCount(inputId, countId) {
  const input = $(inputId);
  const count = $(countId);
  if (!input || !count) return;
  count.textContent = `${input.value.length}/200`;
}

function isEnglishOnlyPhrase(text) {
  const parts = String(text || "")
    .split(/[,，\n]+/)
    .map((s) => s.trim())
    .filter(Boolean);
  if (parts.length === 0) return false;
  return parts.some((p) => /[A-Za-z]/.test(p) && !/[\u4e00-\u9fff]/.test(p));
}

// ── Tag Chip Input (GitHub Topics style) ───────────────────────────

const TAG_DELIM_RE = /[,，;；\r\n]+/;

function normaliseSingleTag(raw, maxLen) {
  return String(raw || "").trim().replace(/\s+/g, " ").slice(0, maxLen).trim();
}

function createTagInput({ boxEl, listEl, inputEl, countEl, maxItems = 8, maxLen = 64, onChange }) {
  let tags = [];
  let disabled = false;

  const notify = () => {
    if (typeof onChange === "function") onChange(tags.slice());
  };

  const render = () => {
    if (listEl) {
      listEl.textContent = "";
      for (let i = 0; i < tags.length; i++) {
        const phrase = tags[i];
        const chip = document.createElement("span");
        chip.className = "wake-chip";
        const label = document.createElement("span");
        label.className = "wake-chip-text";
        label.textContent = phrase;
        label.title = phrase;
        const rm = document.createElement("button");
        rm.type = "button";
        rm.className = "wake-chip-remove";
        rm.textContent = "×";
        rm.disabled = disabled;
        rm.setAttribute("aria-label", `Remove ${phrase}`);
        rm.addEventListener("click", (e) => {
          e.stopPropagation();
          if (disabled) return;
          tags.splice(i, 1);
          render();
          notify();
          inputEl?.focus();
        });
        chip.append(label, rm);
        listEl.appendChild(chip);
      }
    }
    if (countEl) countEl.textContent = `${tags.length}/${maxItems}`;
    if (boxEl) boxEl.classList.toggle("disabled", disabled);
    if (inputEl) inputEl.disabled = disabled;
  };

  const addFromText = (raw) => {
    const parts = String(raw || "").split(TAG_DELIM_RE);
    let added = false;
    for (const part of parts) {
      const clean = normaliseSingleTag(part, maxLen);
      if (!clean || tags.includes(clean)) continue;
      if (tags.length >= maxItems) break;
      tags.push(clean);
      added = true;
    }
    return added;
  };

  const commitInput = () => {
    if (!inputEl) return tags.slice();
    const raw = inputEl.value;
    if (raw && raw.trim()) {
      addFromText(raw);
      inputEl.value = "";
      render();
      notify();
    }
    return tags.slice();
  };

  const setTags = (list) => {
    const next = [];
    for (const item of Array.isArray(list) ? list : []) {
      const clean = normaliseSingleTag(item, maxLen);
      if (!clean || next.includes(clean)) continue;
      if (next.length >= maxItems) break;
      next.push(clean);
    }
    tags = next;
    render();
  };

  const setDisabled = (flag) => {
    disabled = Boolean(flag);
    render();
  };

  if (boxEl && inputEl) {
    boxEl.addEventListener("click", (e) => {
      if (!disabled && (e.target === boxEl || e.target === listEl)) {
        inputEl.focus();
      }
    });
  }

  if (inputEl) {
    inputEl.addEventListener("keydown", (e) => {
      if (disabled) return;
      if (e.key === "Enter" || e.key === "," || e.key === "，" || e.key === ";" || e.key === "；") {
        e.preventDefault();
        commitInput();
      } else if (e.key === "Backspace" && inputEl.value === "" && tags.length > 0) {
        tags.pop();
        render();
        notify();
      }
    });
    inputEl.addEventListener("input", () => {
      if (disabled) return;
      if (TAG_DELIM_RE.test(inputEl.value)) {
        const parts = inputEl.value.split(TAG_DELIM_RE);
        const tail = parts.pop() || "";
        addFromText(parts.join(","));
        inputEl.value = tail;
        render();
      }
      notify();
    });
    inputEl.addEventListener("paste", (e) => {
      if (disabled) return;
      const pasted = e.clipboardData?.getData("text") || "";
      if (TAG_DELIM_RE.test(pasted)) {
        e.preventDefault();
        addFromText(pasted);
        render();
        notify();
      }
    });
  }

  render();
  return { getTags: () => tags.slice(), setTags, commitInput, setDisabled };
}

let wakeTagInput = null;

function renderWakeHint(phrases) {
  const host = $("stageWakeHint");
  if (!host) return;
  host.textContent = "";
  for (const phrase of Array.isArray(phrases) ? phrases : []) {
    const clean = String(phrase || "").trim();
    if (!clean) continue;
    const chip = document.createElement("span");
    chip.className = "stage-wake-chip";
    chip.textContent = clean;
    host.appendChild(chip);
  }
}

function updateWakeLangWarning() {
  const warn = $("wakeLangWarn");
  const input = $("wakePhraseInput");
  if (!warn) return;
  const profile = state.caps?.wakeword?.language_profile || "";
  const all = [
    ...(wakeTagInput ? wakeTagInput.getTags() : []),
    ...(input && input.value.trim() ? [input.value.trim()] : []),
  ];
  const shouldWarn = profile === "zh_en_zh_primary" && all.some((p) => isEnglishOnlyPhrase(p));
  warn.classList.toggle("hidden", !shouldWarn);
}

// ── Modes ──────────────────────────────────────────────────────────

function renderModeMenu() {
  const menu = $("modeMenu");
  const label = $("modeLabel");
  const icon = $("modeIcon");
  if (!menu) return;
  menu.textContent = "";
  const cur = state.modes.find((m) => m.name === state.currentMode) || state.modes[0];
  if (cur) {
    if (label) label.textContent = cur.display_name || cur.name;
    if (icon) icon.textContent = cur.icon || "●";
  }
  for (const m of state.modes) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `mode-item${m.name === state.currentMode ? " current" : ""}`;
    const title = document.createElement("span");
    title.textContent = `${m.icon || "●"} ${m.display_name || m.name}`;
    btn.appendChild(title);
    if (m.description) {
      const desc = document.createElement("span");
      desc.className = "desc";
      desc.textContent = m.description;
      btn.appendChild(desc);
    }
    btn.addEventListener("click", async () => {
      menu.classList.add("hidden");
      $("modeBtn")?.setAttribute("aria-expanded", "false");
      const res = await postControl("/api/control/mode", { name: m.name });
      if (res) {
        state.currentMode = res.current || m.name;
        renderModeMenu();
        loadModeOverrides();
      }
    });
    menu.appendChild(btn);
  }
}

async function loadModes() {
  if (!state.caps?.has_modes) return;
  try {
    const resp = await apiFetch("/api/modes");
    if (!resp.ok) return;
    const list = await resp.json();
    if (Array.isArray(list)) {
      state.modes = list;
      state.currentMode = list.find(m => m.current)?.name || list[0]?.name || null;
      renderModeMenu();
    }
  } catch {
    // ignore
  }
}

async function loadModeOverrides() {
  const group = $("promptOverrideGroup");
  if (!group) return;
  if (!state.caps?.has_modes || !state.currentMode) {
    group.classList.add("hidden");
    return;
  }
  group.classList.remove("hidden");
  try {
    const mode = state.currentMode;
    const resp = await apiFetch(`/api/modes/${encodeURIComponent(mode)}/overrides`);
    if (!resp.ok) return;
    const data = await resp.json();
    if (mode !== state.currentMode) return;
    const input = $("systemPromptInput");
    if (input) input.value = data?.effective?.system_prompt || "";
  } catch {
    // ignore
  }
}

// ── Drawer & Tabs ──────────────────────────────────────────────────

function openDrawer(tabId = "voice") {
  $("drawerBackdrop")?.classList.remove("hidden");
  $("settingsDrawer")?.classList.remove("hidden");
  switchTab(tabId);
}

function closeDrawer() {
  $("drawerBackdrop")?.classList.add("hidden");
  $("settingsDrawer")?.classList.add("hidden");
}

function switchTab(tabId) {
  const tabs = document.querySelectorAll(".drawer-tab");
  const panes = document.querySelectorAll(".drawer-pane");
  let targetBtn = $(`tabBtn-${tabId}`);
  if (!targetBtn || targetBtn.classList.contains("hidden")) {
    targetBtn = $("tabBtn-voice");
    tabId = "voice";
  }
  tabs.forEach((btn) => {
    const active = btn.dataset.tab === tabId;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  });
  panes.forEach((pane) => {
    pane.classList.toggle("active", pane.id === `pane-${tabId}`);
  });
}

// ── Settings Load / Save ───────────────────────────────────────────

async function loadAgentSettings() {
  try {
    const resp = await apiFetch("/api/agent/settings");
    if (!resp.ok) return;
    const data = await resp.json();
    if (data?.pipeline_mode) renderPipelineControls(data.pipeline_mode);
    if ($("wakeReplyInput")) {
      $("wakeReplyInput").value = data?.wake_reply_text || "";
      updateCharCount("wakeReplyInput", "wakeReplyCount");
    }
    if ($("sleepTimeoutInput") && data?.sleep_timeout_s != null) {
      $("sleepTimeoutInput").value = String(data.sleep_timeout_s);
    }
    if (data?.asr_language) {
      renderAsrLanguage(data.asr_language);
      renderRecognitionStatus(data);
    }
    state.loadedVoiceSettings = {
      pipeline_mode: $("pipelineModeSelect")?.value || "always_on",
      wake_reply_text: ($("wakeReplyInput")?.value || "").trim(),
      sleep_timeout_s: Number($("sleepTimeoutInput")?.value ?? 30),
    };
    const pendingRestart = Boolean(
      data?.pending_restart ||
      (data?.pipeline_mode_active && data?.pipeline_mode && data.pipeline_mode_active !== data.pipeline_mode)
    );
    $("pipelineRestartHint")?.classList.toggle("hidden", !pendingRestart);
    syncVoiceFormDirty();
  } catch {
    // ignore
  }
}

function setWakeError(msg) {
  const el = $("wakeErrorBanner");
  if (!el) return;
  const text = String(msg || "").trim();
  el.textContent = text;
  el.classList.toggle("hidden", !text);
}

function arraysEqual(a, b) {
  if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

function isVoiceSettingsDirty() {
  const kwEnabled = Boolean(state.caps?.wakeword?.enabled);
  const pendingInput = ($("wakePhraseInput")?.value || "").trim();
  const currentPhrases = wakeTagInput ? wakeTagInput.getTags() : [];
  const wakeChanged = kwEnabled && (
    Boolean(pendingInput) ||
    !arraysEqual(currentPhrases, state.loadedWakePhrases)
  );
  if (wakeChanged) return true;
  if (!state.loadedVoiceSettings) return false;
  const curMode = $("pipelineModeSelect")?.value || "always_on";
  const curReply = ($("wakeReplyInput")?.value || "").trim();
  const curSleep = Number($("sleepTimeoutInput")?.value ?? 30);
  return (
    curMode !== state.loadedVoiceSettings.pipeline_mode ||
    curReply !== state.loadedVoiceSettings.wake_reply_text ||
    curSleep !== state.loadedVoiceSettings.sleep_timeout_s
  );
}

function syncVoiceFormDirty() {
  const dirty = isVoiceSettingsDirty();
  const btn = $("btnSaveVoiceSettings");
  if (btn) btn.disabled = !dirty;
  $("voiceDirtyHint")?.classList.toggle("hidden", !dirty);
}

let wakeValidateTimer = null;
function scheduleWakeValidate() {
  if (wakeValidateTimer) clearTimeout(wakeValidateTimer);
  if (!state.caps?.wakeword?.enabled) {
    setWakeError("");
    return;
  }
  const phrases = wakeTagInput ? wakeTagInput.getTags() : [];
  if (phrases.length === 0) {
    setWakeError("");
    return;
  }
  wakeValidateTimer = setTimeout(async () => {
    try {
      const resp = await apiFetch("/api/wakeword/validate", {
        method: "POST",
        body: JSON.stringify({ phrases }),
      });
      const data = await readJsonSafe(resp);
      if (resp.ok && data?.ok !== false) setWakeError("");
      else setWakeError(data?.error || t("failed"));
    } catch {
      // ignore transient network failure during inline check
    }
  }, 260);
}

async function loadTtsSettings() {
  if (state.caps?.has_tts === false) return;
  const select = $("ttsSpeakerSelect");
  if (!select) return;
  try {
    const [spResp, rtResp] = await Promise.all([
      apiFetch("/api/tts/speakers"),
      apiFetch("/api/tts/runtime"),
    ]);
    if (spResp.ok) {
      const spData = await spResp.json();
      const items = Array.isArray(spData) ? spData : (spData?.speakers || []);
      select.textContent = "";
      const def = document.createElement("option");
      def.value = "";
      def.dataset.i18n = "defaultVoice";
      def.textContent = t("defaultVoice");
      select.appendChild(def);
      for (const sp of items) {
        const opt = document.createElement("option");
        opt.value = String(sp.id ?? sp.speaker_id ?? "");
        opt.textContent = sp.name || sp.label || `#${opt.value}`;
        select.appendChild(opt);
      }
    }
    if (rtResp.ok) {
      const rt = await rtResp.json();
      if (rt?.speaker_id != null) select.value = String(rt.speaker_id);
      state.lastSpeakerId = select.value;
    }
  } catch {
    // TTS backend offline in standalone console mode
  }
}

async function loadLlmConfig() {
  if (!state.caps?.has_llm || state.caps.runtime_dialogue) return;
  try {
    const resp = await apiFetch("/api/llm/config", { cache: "no-store" });
    if (!resp.ok) return;
    const data = await resp.json();
    if ($("llmBackendSelect") && data.llm_backend) $("llmBackendSelect").value = data.llm_backend;
    if ($("llmBaseUrlInput")) $("llmBaseUrlInput").value = data.llm_base_url || "";
    if ($("llmModelInput")) $("llmModelInput").value = data.llm_model || "";
    if ($("llmNotice")) {
      $("llmNotice").textContent = data.pending_restart ? (state.lang === "en" ? "Restart required to apply changes." : "变更将在重启服务后生效。") : "";
    }
  } catch {
    // ignore
  }
}

function renderDialogueModeBadge(enabled) {
  state.dialogueEnabled = Boolean(enabled);
  if (state.caps) {
    state.caps.dialogue = { ...(state.caps.dialogue || {}), enabled: state.dialogueEnabled };
  }
  const badge = $("stageDialogueModeBadge");
  if (!badge) return;
  badge.classList.toggle("mode-chat-on", state.dialogueEnabled);
  badge.classList.toggle("mode-action-only", !state.dialogueEnabled);
  badge.textContent = state.dialogueEnabled ? t("dialogueModeChatOn") : t("dialogueModeActionOnly");
  renderSignalPipeline();
}

function renderRouteSourceBadge(routeKind) {
  state.lastRouteKind = routeKind === "action" || routeKind === "chat" ? routeKind : null;
  const badge = $("routeSourceBadge");
  if (badge) {
    if (!state.lastRouteKind) {
      badge.classList.add("hidden");
      badge.textContent = "";
    } else {
      badge.classList.remove("hidden");
      badge.classList.toggle("route-action", state.lastRouteKind === "action");
      badge.classList.toggle("route-chat", state.lastRouteKind === "chat");
      badge.textContent = state.lastRouteKind === "action" ? t("routeAction") : t("routeChat");
    }
  }
  renderSignalPipeline();
}

function applyDialogueConfigForm(data) {
  if (!data) return;
  renderDialogueModeBadge(Boolean(data.enabled));
  if ($("dialogueEnabledToggle")) $("dialogueEnabledToggle").checked = Boolean(data.enabled);
  if ($("dialogueBaseUrlInput")) $("dialogueBaseUrlInput").value = data.base_url || "";
  if ($("dialogueModelInput")) $("dialogueModelInput").value = data.model || "";
  if ($("dialogueSystemPromptInput")) $("dialogueSystemPromptInput").value = data.system_prompt || "";
  if ($("dialogueApiKeyInput")) $("dialogueApiKeyInput").value = "";
  if ($("dialogueClearKeyCheck")) $("dialogueClearKeyCheck").checked = false;
  const hasKey = Boolean(data.has_api_key);
  $("dialogueKeyHint")?.classList.toggle("hidden", !hasKey);
  $("dialogueClearKeyWrap")?.classList.toggle("hidden", !hasKey);
  const supported = data.supported !== false;
  if ($("btnDialogueSave")) $("btnDialogueSave").disabled = !supported;
  if ($("dialogueEnabledToggle")) $("dialogueEnabledToggle").disabled = !supported;
}

async function loadDialogueConfig() {
  try {
    const resp = await apiFetch("/api/dialogue/config", { cache: "no-store" });
    if (!resp.ok) return;
    applyDialogueConfigForm(await resp.json());
  } catch {
    // ignore
  }
}

// ── WebSocket Stream ───────────────────────────────────────────────

function emitWsEvent(eventName, data, msg) {
  const set = state.wsListeners.get(eventName);
  if (set) {
    for (const cb of set) {
      try { cb(data, msg); } catch (err) { console.warn("[console] ws listener error:", err); }
    }
  }
  const wild = state.wsListeners.get("*");
  if (wild) {
    for (const cb of wild) {
      try { cb(eventName, data, msg); } catch (err) { console.warn("[console] ws wildcard error:", err); }
    }
  }
}

function setAssistantCaption(text) {
  const row = $("captionAssistantRow");
  const el = $("captionAssistant");
  const val = String(text || "");
  if (el) el.textContent = val;
  if (row) row.classList.toggle("hidden", !val.trim());
}

function handleWsMessage(msg) {
  const ev = msg?.event;
  const data = msg?.data;
  if (!ev) return;

  if (ev === "snapshot" && data) {
    renderConvState(data.state);
    renderRouteSourceBadge(data.last_route_kind);
    if (state.caps?.runtime_dialogue && data.dialogue_enabled !== state.dialogueEnabled) {
      renderDialogueModeBadge(data.dialogue_enabled);
      loadDialogueConfig();
    }
    state.reconnectCount = data.reconnect_count ?? 0;
    if (data.pipeline_mode) renderPipelineControls(data.pipeline_mode);
    if (Array.isArray(data.modes) && data.modes.length > 0) {
      state.modes = data.modes;
      const next = data.mode || data.modes[0].name;
      if (next !== state.currentMode) {
        state.currentMode = next;
        loadModeOverrides();
      }
      renderModeMenu();
    }
    renderEngineStatus();
  } else if (ev === "on_state_change") {
    renderConvState(data?.state);
  } else if (ev === "on_slv_reconnect" && Number.isInteger(data?.count)) {
    state.reconnectCount = data.count;
    state.lastLatencyMs = null;
    renderEngineStatus();
  } else if (ev === "stats" && data) {
    state.slvWsState = data.slv_ws_state || "unknown";
    if (state.slvWsState !== "open") state.lastLatencyMs = null;
    renderEngineStatus();
  } else if (ev === "latency" && data && data.kind === "rtt" && Number.isFinite(data.ms) && data.ms >= 0) {
    state.lastLatencyMs = data.ms;
    renderEngineStatus();
  } else if (ev === "on_mic_rms" && data) {
    if (Number.isFinite(data.rms)) {
      state.targetRms = Math.min(1, Math.max(0, data.rms * 3.5));
      renderVuBars(data.rms);
    }
  } else if (ev === "on_user_partial") {
    const u = $("captionUser");
    if (u && data) {
      u.classList.remove("placeholder");
      u.textContent = String(data);
    }
  } else if (ev === "on_user_utterance") {
    const text = String(data || "");
    const u = $("captionUser");
    if (u && text) {
      u.classList.remove("placeholder");
      u.textContent = text;
    }
    state.assistantStream = "";
    setAssistantCaption("");
    pushTimeline("user", text);
  } else if (ev === "on_assistant_token") {
    state.assistantStream += String(data || "");
    setAssistantCaption(state.assistantStream);
  } else if (ev === "on_assistant_done") {
    if (state.assistantStream.trim()) pushTimeline("assistant", state.assistantStream);
  } else if (ev === "on_mode_change" && data?.name && data.name !== state.currentMode) {
    state.currentMode = data.name;
    renderModeMenu();
    loadModeOverrides();
  } else if (ev === "on_dialogue_config_change" && data) {
    applyDialogueConfigForm(data);
  } else if (ev === "on_audio_output_change" && data) {
    if (state.caps?.audio) state.caps.audio.output = { ...state.caps.audio.output, ...data };
    renderAudioOutput(state.caps?.audio?.output || data);
  } else if (ev === "on_acoustic_profile_change" && data) {
    if (state.caps) state.caps.acoustic_profile = data;
    renderAcousticProfile(data);
  } else if (ev === "on_error" && data) {
    toast(data.message || "Error", "error");
    pushTimeline("system", data.message || "Error");
  }

  emitWsEvent(ev, data, msg);
}

function connectWs() {
  if (pageRequests.signal.aborted) return;
  if (state.wsRetryTimer) {
    window.clearTimeout(state.wsRetryTimer);
    state.wsRetryTimer = null;
  }
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  let ws;
  try {
    ws = new WebSocket(`${proto}//${location.host}/ws`);
  } catch {
    state.wsConnected = false;
    renderVuBars(0);
    state.slvWsState = "unknown";
    state.lastLatencyMs = null;
    renderEngineStatus();
    state.wsRetryTimer = window.setTimeout(connectWs, 2500);
    return;
  }
  state.ws = ws;
  ws.addEventListener("open", () => {
    state.wsConnected = true;
    renderEngineStatus();
  });
  ws.addEventListener("message", (evt) => {
    try {
      handleWsMessage(JSON.parse(evt.data));
    } catch {
      // ignore malformed frame
    }
  });
  ws.addEventListener("close", () => {
    if (pageRequests.signal.aborted || ws !== state.ws) return;
    state.wsConnected = false;
    renderVuBars(0);
    state.slvWsState = "unknown";
    state.lastLatencyMs = null;
    renderEngineStatus();
    state.wsRetryTimer = window.setTimeout(connectWs, 2500);
  });
  ws.addEventListener("error", () => {
    state.wsConnected = false;
    renderVuBars(0);
    state.slvWsState = "unknown";
    state.lastLatencyMs = null;
    renderEngineStatus();
  });
}

// ── Extension Host (3 slots + strict fault isolation) ──────────────

function renderDegraded(container, ext, err) {
  if (!container) return;
  container.textContent = "";
  const box = document.createElement("div");
  box.className = "ext-degraded";
  box.textContent = `${ext.title || ext.id}: ${t("extLoadFailed")} (${err?.message || err})`;
  container.appendChild(box);
}

async function loadExtensions(extensions) {
  if (!Array.isArray(extensions) || extensions.length === 0) return;

  const badgeHost = $("slotHeaderBadge");
  const sideHost = $("slotSidePanel");
  const tabsBar = $("drawerTabs");
  const drawerBody = $("drawerBody");
  const deviceTabBtn = $("tabBtn-device");
  const devicePane = $("pane-device");

  for (const ext of extensions) {
    if (!ext || !ext.id || !ext.script_url) continue;
    const extSlots = Array.isArray(ext.slots) ? ext.slots : [];
    const slotEls = {};

    if (extSlots.includes("header_badge") && badgeHost) {
      badgeHost.classList.remove("hidden");
      const el = document.createElement("div");
      el.dataset.extensionId = ext.id;
      badgeHost.appendChild(el);
      slotEls.header_badge = el;
    }

    if (extSlots.includes("side_panel") && sideHost) {
      sideHost.classList.remove("hidden");
      const el = document.createElement("div");
      el.dataset.extensionId = ext.id;
      sideHost.appendChild(el);
      slotEls.side_panel = el;
    }

    let ownTabId = null;
    if (extSlots.includes("settings_tab") && tabsBar && drawerBody) {
      ownTabId = `ext-${ext.id}`;
      state.extensionTabIds.add(ownTabId);
      const tabBtn = document.createElement("button");
      tabBtn.type = "button";
      tabBtn.className = "drawer-tab";
      tabBtn.role = "tab";
      tabBtn.id = `tabBtn-${ownTabId}`;
      tabBtn.dataset.tab = ownTabId;
      tabBtn.setAttribute("aria-controls", `pane-${ownTabId}`);
      tabBtn.setAttribute("aria-selected", "false");
      tabBtn.textContent = ext.title || ext.id;
      tabBtn.addEventListener("click", () => switchTab(ownTabId));
      tabsBar.insertBefore(tabBtn, deviceTabBtn || null);

      const pane = document.createElement("section");
      pane.className = "drawer-pane";
      pane.role = "tabpanel";
      pane.id = `pane-${ownTabId}`;
      pane.setAttribute("aria-labelledby", tabBtn.id);
      drawerBody.insertBefore(pane, devicePane || null);
      slotEls.settings_tab = pane;
    }

    if (ext.style_url) {
      const link = document.createElement("link");
      link.rel = "stylesheet";
      link.href = ext.style_url;
      document.head.appendChild(link);
    }

    const ctx = {
      slots: slotEls,
      config: ext.config && typeof ext.config === "object" ? { ...ext.config } : {},
      apiFetch,
      onWsEvent(eventName, handler) {
        if (typeof handler !== "function") return () => {};
        if (!state.wsListeners.has(eventName)) state.wsListeners.set(eventName, new Set());
        state.wsListeners.get(eventName).add(handler);
        return () => state.wsListeners.get(eventName)?.delete(handler);
      },
      setStageOutcome,
      setRouteSource: renderRouteSourceBadge,
      openSettingsTab(tabId) {
        openDrawer(tabId || ownTabId || "voice");
      },
      toast,
      getTheme() {
        return state.theme;
      },
      onThemeChange(cb) {
        if (typeof cb !== "function") return () => {};
        state.themeListeners.add(cb);
        return () => state.themeListeners.delete(cb);
      },
      getLang() {
        return state.lang;
      },
      onLangChange(cb) {
        if (typeof cb !== "function") return () => {};
        state.langListeners.add(cb);
        return () => state.langListeners.delete(cb);
      },
      setExtensionSummary(summary) {
        if (summary && typeof summary === "object") {
          state.extSummaries.set(ext.id, summary);
          renderSignalPipeline();
        }
      },
    };

    try {
      const mod = await import(ext.script_url);
      if (typeof mod?.mount !== "function") {
        throw new Error("missing mount() export");
      }
      if (pageRequests.signal.aborted) return;
      await mod.mount(ctx);
      if (typeof mod.unmount === "function") {
        if (pageRequests.signal.aborted) mod.unmount();
        else extensionCleanups.add(mod.unmount);
      }
    } catch (err) {
      console.warn(`[console] extension "${ext.id}" failed to mount:`, err);
      const fallbackEl = slotEls.side_panel || slotEls.settings_tab || slotEls.header_badge;
      ctx.setExtensionSummary({ status: "danger", failed: true });
      renderDegraded(fallbackEl, ext, err);
    }
  }
}

// ── Event Binding ──────────────────────────────────────────────────

function bindEvents() {
  $("btnTheme")?.addEventListener("click", () => {
    applyTheme(state.theme === "dark" ? "light" : "dark");
  });
  $("btnLang")?.addEventListener("click", () => {
    applyLang(state.lang === "en" ? "zh" : "en");
  });
  $("btnSettings")?.addEventListener("click", () => openDrawer("voice"));
  $("btnOpenDiag")?.addEventListener("click", () => {
    openDrawer("device");
    loadAudioDevices();
  });
  $("btnDrawerClose")?.addEventListener("click", closeDrawer);
  $("drawerBackdrop")?.addEventListener("click", closeDrawer);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeDrawer();
  });

  document.querySelectorAll(".drawer-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  $("modeBtn")?.addEventListener("click", () => {
    const menu = $("modeMenu");
    if (!menu) return;
    const willOpen = menu.classList.contains("hidden");
    menu.classList.toggle("hidden", !willOpen);
    $("modeBtn")?.setAttribute("aria-expanded", String(willOpen));
  });

  // Pipeline controls
  $("btnWake")?.addEventListener("click", () => postControl("/api/control/wake"));
  $("btnSleep")?.addEventListener("click", () => postControl("/api/control/sleep"));
  $("btnAbort")?.addEventListener("click", () => postControl("/api/control/abort"));

  const pttBtn = $("btnPtt");
  if (pttBtn) {
    const endPtt = () => {
      if (!state.pttActive) return;
      state.pttActive = false;
      pttBtn.classList.remove("ptt-active");
      pttBtn.textContent = t("ptt");
      postControl("/api/control/ptt/end");
    };
    pttBtn.addEventListener("pointerdown", () => {
      state.pttActive = true;
      pttBtn.classList.add("ptt-active");
      pttBtn.textContent = t("pttHold");
      postControl("/api/control/ptt/start");
    });
    pttBtn.addEventListener("pointerup", endPtt);
    pttBtn.addEventListener("pointercancel", endPtt);
    pttBtn.addEventListener("pointerleave", endPtt);
  }

  $("btnToggleSim")?.addEventListener("click", () => {
    const bar = $("simBar");
    if (!bar) return;
    const open = bar.classList.contains("hidden");
    bar.classList.toggle("hidden", !open);
    $("btnToggleSim")?.setAttribute("aria-expanded", String(open));
    if (open) {
      syncInjectModeUI();
      $("simInput")?.focus();
    }
  });

  document.querySelectorAll("[data-inject-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (btn.disabled) return;
      state.injectMode = btn.dataset.injectMode === "tts" ? "tts" : "asr";
      syncInjectModeUI();
      $("simInput")?.focus();
    });
  });

  $("simBar")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const input = $("simInput");
    const text = (input?.value || "").trim();
    if (!text || state.injectPending || !state.caps || (state.caps.server_loop && state.injectMode === "asr")) return;
    state.injectPending = true;
    syncInjectModeUI();
    const original = input.value;
    const endpoint = state.injectMode === "tts" ? "/api/control/send_text" : "/api/control/inject_user_text";
    const res = await postControl(endpoint, { text });
    state.injectPending = false;
    syncInjectModeUI();
    if (res?.ok && input.value === original) input.value = "";
  });

  $("tlFilterTabs")?.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-tl-filter]");
    if (!btn) return;
    state.timelineFilter = btn.dataset.tlFilter || "all";
    $("tlFilterTabs").querySelectorAll("button").forEach((b) => {
      b.classList.toggle("active", b === btn);
    });
    renderTimeline();
  });

  $("btnClearTimeline")?.addEventListener("click", () => {
    state.timeline = [];
    renderTimeline();
  });

  // Wakeword & voice settings
  wakeTagInput = createTagInput({
    boxEl: $("wakeTagBox"),
    listEl: $("wakeTagList"),
    inputEl: $("wakePhraseInput"),
    countEl: $("wakePhraseCount"),
    maxItems: 8,
    maxLen: 64,
    onChange: () => {
      state.wakeDirty = true;
      setWakeError("");
      updateWakeLangWarning();
      syncVoiceFormDirty();
      scheduleWakeValidate();
    },
  });
  $("wakePhraseInput")?.addEventListener("input", () => {
    setWakeError("");
    syncVoiceFormDirty();
  });
  $("pipelineModeSelect")?.addEventListener("change", syncVoiceFormDirty);
  $("wakeReplyInput")?.addEventListener("input", () => {
    updateCharCount("wakeReplyInput", "wakeReplyCount");
    syncVoiceFormDirty();
  });
  $("sleepTimeoutInput")?.addEventListener("input", syncVoiceFormDirty);

  const playTestTone = async () => {
    const resp = await apiFetch("/api/wakeword/test-tone", { method: "POST" });
    if (resp.ok) toast(t("applied"), "ok");
    else toast(t("failed"), "warn");
  };
  $("btnTestTone")?.addEventListener("click", playTestTone);
  $("btnDiagTone")?.addEventListener("click", playTestTone);

  const volSlider = $("volumeSlider");
  if (volSlider) {
    volSlider.addEventListener("pointerdown", () => { state.draggingVolume = true; });
    volSlider.addEventListener("mousedown", () => { state.draggingVolume = true; });
    volSlider.addEventListener("pointerup", () => { state.draggingVolume = false; });
    volSlider.addEventListener("mouseup", () => { state.draggingVolume = false; });
    volSlider.addEventListener("blur", () => { state.draggingVolume = false; });
    volSlider.addEventListener("input", () => {
      if ($("volumeValue")) $("volumeValue").textContent = `${volSlider.value}%`;
    });
    volSlider.addEventListener("change", () => {
      state.draggingVolume = false;
      patchAudioOutput({ volume: Number(volSlider.value) }, { silent: true });
    });
  }
  $("btnMuteToggle")?.addEventListener("click", () => {
    patchAudioOutput({ muted: !state.outputMuted }, { silent: true });
  });
  $("diagOutSelect")?.addEventListener("change", (e) => {
    patchAudioOutput({ device: e.target.value });
  });

  document.querySelectorAll(".seg-btn[data-asr-lang]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const next = btn.dataset.asrLang;
      if (!next) return;
      const prev = state.asrLanguage;
      renderAsrLanguage(next);
      const resp = await apiFetch("/api/agent/settings", {
        method: "POST",
        body: JSON.stringify({ asr_language: next }),
      });
      const data = await readJsonSafe(resp);
      if (resp.ok && data?.ok !== false) {
        if (state.caps) state.caps.asr_language = data?.asr_language || next;
        renderAsrLanguage(data?.asr_language || next);
        renderRecognitionStatus(data);
        if (data?.slv_reconnected === false || (data?.changed?.length && data.persisted === false)) {
          toast(data.persist_error || t("failed"), "error");
        } else {
          toast(t("asrLangUpdated"), "ok");
        }
      } else {
        renderAsrLanguage(prev);
        toast(data?.error || t("failed"), "error");
      }
    });
  });

  document.querySelectorAll(".seg-btn[data-acoustic-profile]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const next = btn.dataset.acousticProfile;
      if (!next) return;
      const prevData = state.acousticData || { profile: state.acousticProfile };
      renderAcousticProfile({ ...prevData, profile: next });
      const resp = await apiFetch("/api/audio/acoustic-profile", {
        method: "PATCH",
        body: JSON.stringify({ profile: next }),
      });
      const data = await readJsonSafe(resp);
      if (resp.ok && data?.ok !== false) {
        if (state.caps) state.caps.acoustic_profile = data;
        renderAcousticProfile(data);
        toast(data.persisted === false ? t("runtimeOnly") : t("acousticUpdated"),
          data.persisted === false ? "warn" : "ok");
      } else {
        renderAcousticProfile(prevData);
        toast(data?.error || t("failed"), "error");
      }
    });
  });

  $("btnSaveVoiceSettings")?.addEventListener("click", async () => {
    const btn = $("btnSaveVoiceSettings");
    if (btn) btn.disabled = true;
    try {
      const kwEnabled = Boolean(state.caps?.wakeword?.enabled);
      const phrases = kwEnabled && wakeTagInput ? wakeTagInput.commitInput() : [];
      const wakeChanged = kwEnabled && !arraysEqual(phrases, state.loadedWakePhrases);

      if (wakeChanged) {
        const valResp = await apiFetch("/api/wakeword/validate", {
          method: "POST",
          body: JSON.stringify({ phrases }),
        });
        const valData = await readJsonSafe(valResp);
        if (!valResp.ok || valData?.ok === false) {
          const msg = valData?.error || t("failed");
          setWakeError(msg);
          toast(msg, "error");
          return;
        }
        setWakeError("");

        const kwResp = await apiFetch("/api/wakeword/runtime", {
          method: "PATCH",
          body: JSON.stringify({ phrases }),
        });
        const kwData = await readJsonSafe(kwResp);
        if (!kwResp.ok || kwData?.ok === false) {
          const msg = kwData?.error || t("failed");
          setWakeError(msg);
          toast(msg, "error");
          return;
        }
        renderRecognitionStatus(kwData);
        if (kwData?.persisted === false) {
          toast(kwData.persist_error || t("failed"), "error");
          return;
        }
        const applied = kwData?.phrases || phrases;
        state.wakeDirty = false;
        state.loadedWakePhrases = applied.slice();
        wakeTagInput?.setTags(applied);
        renderWakeHint(applied);
        if ($("stageWakeWrap")) $("stageWakeWrap").classList.toggle("hidden", applied.length === 0);
      }

      const sleepRaw = Number($("sleepTimeoutInput")?.value ?? 30);
      const body = {
        pipeline_mode: $("pipelineModeSelect")?.value || "always_on",
        wake_reply_text: ($("wakeReplyInput")?.value || "").trim(),
        sleep_timeout_s: Number.isFinite(sleepRaw) ? Math.min(86400, Math.max(0, sleepRaw)) : 30,
      };
      const resp = await apiFetch("/api/agent/settings", {
        method: "POST",
        body: JSON.stringify(body),
      });
      const data = await readJsonSafe(resp);
      if (resp.ok && data?.ok !== false) {
        if (data?.changed?.length && data.persisted === false) {
          toast(data.persist_error || t("failed"), "error");
          return;
        }
        const savedMode = data?.pipeline_mode || body.pipeline_mode;
        renderPipelineControls(savedMode);
        state.loadedVoiceSettings = {
          pipeline_mode: savedMode,
          wake_reply_text: body.wake_reply_text,
          sleep_timeout_s: body.sleep_timeout_s,
        };
        const pendingRestart = Boolean(
          data?.pending_restart ||
          (data?.pipeline_mode_active && data.pipeline_mode_active !== savedMode)
        );
        $("pipelineRestartHint")?.classList.toggle("hidden", !pendingRestart);
        toast(t("saved"), "ok");
      } else {
        toast(data?.error || t("failed"), "error");
      }
    } finally {
      syncVoiceFormDirty();
    }
  });

  $("ttsSpeakerSelect")?.addEventListener("change", async (e) => {
    const select = e.target;
    const prev = state.lastSpeakerId;
    const raw = select.value;
    const speakerId = raw === "" ? null : Number(raw);
    const resp = await apiFetch("/api/tts/runtime", {
      method: "PATCH",
      body: JSON.stringify({ speaker_id: speakerId }),
    });
    const data = await readJsonSafe(resp);
    if (resp.ok && data?.ok !== false) {
      state.lastSpeakerId = raw;
      toast(t("ttsVoiceUpdated"), "ok");
    } else {
      select.value = prev;
      toast(data?.error || t("failed"), "error");
    }
  });

  // LLM / prompt settings
  $("btnSavePrompt")?.addEventListener("click", async () => {
    if (!state.currentMode) return;
    const prompt = $("systemPromptInput")?.value || "";
    const resp = await apiFetch(`/api/modes/${encodeURIComponent(state.currentMode)}/overrides`, {
      method: "POST",
      body: JSON.stringify({ system_prompt: prompt }),
    });
    if (resp.ok) toast(t("saved"), "ok");
    else toast(t("failed"), "error");
  });
  $("btnResetPrompt")?.addEventListener("click", async () => {
    if (!state.currentMode) return;
    const resp = await apiFetch(`/api/modes/${encodeURIComponent(state.currentMode)}/overrides`, {
      method: "POST",
      body: JSON.stringify({ system_prompt: null }),
    });
    if (resp.ok) {
      const data = await readJsonSafe(resp);
      if ($("systemPromptInput")) $("systemPromptInput").value = data?.effective?.system_prompt || "";
      toast(t("applied"), "ok");
    }
  });
  $("btnLlmTest")?.addEventListener("click", async () => {
    const resp = await apiFetch("/api/llm/test", {
      method: "POST",
      body: JSON.stringify({
        llm_backend: $("llmBackendSelect")?.value,
        llm_base_url: $("llmBaseUrlInput")?.value,
        llm_model: $("llmModelInput")?.value,
      }),
    });
    const data = await readJsonSafe(resp);
    if (resp.ok && data?.ok !== false) toast(t("validated"), "ok");
    else toast(data?.error || t("failed"), "error");
  });
  $("btnLlmSave")?.addEventListener("click", async () => {
    const resp = await apiFetch("/api/llm/config", {
      method: "POST",
      body: JSON.stringify({
        llm_backend: $("llmBackendSelect")?.value,
        llm_base_url: $("llmBaseUrlInput")?.value,
        llm_model: $("llmModelInput")?.value,
      }),
    });
    const data = await readJsonSafe(resp);
    if (resp.ok) {
      toast(t("saved"), "ok");
      loadLlmConfig();
    } else {
      toast(data?.error || t("failed"), "error");
    }
  });

  // Hot-configurable AI Dialogue controls
  async function dialogueRequest(path, options) {
    const buttons = [$("btnDialogueTest"), $("btnDialogueSave")].filter(Boolean);
    const disabled = buttons.map((button) => button.disabled);
    buttons.forEach((button) => { button.disabled = true; });
    try {
      const response = await apiFetch(path, options);
      const data = await readJsonSafe(response);
      return { ok: response.ok && Boolean(data), status: response.status, data };
    } catch {
      return { ok: false, status: 503, data: null };
    } finally {
      buttons.forEach((button, i) => { button.disabled = disabled[i]; });
    }
  }

  $("dialogueApiKeyInput")?.addEventListener("input", () => {
    if ($("dialogueApiKeyInput").value) $("dialogueClearKeyCheck").checked = false;
  });
  $("dialogueClearKeyCheck")?.addEventListener("change", () => {
    if ($("dialogueClearKeyCheck").checked) $("dialogueApiKeyInput").value = "";
  });
  $("btnDialogueTest")?.addEventListener("click", async () => {
    const status = $("dialogueStatusText");
    if (status) status.textContent = "…";
    const resp = await dialogueRequest("/api/dialogue/test", {
      method: "POST",
      body: JSON.stringify({
        base_url: ($("dialogueBaseUrlInput")?.value || "").trim(),
        model: ($("dialogueModelInput")?.value || "").trim(),
        api_key: ($("dialogueApiKeyInput")?.value || "").trim(),
        clear_api_key: Boolean($("dialogueClearKeyCheck")?.checked),
      }),
    });
    const data = resp.data;
    if (resp.ok && data?.ok) {
      if (status) status.textContent = `OK (${data.http_status}) · ${data.latency_ms}ms`;
      toast(t("validated"), "ok");
    } else {
      const msg = data?.error || `HTTP ${resp.status}`;
      if (status) status.textContent = msg;
      toast(msg, "error");
    }
  });
  $("btnDialogueSave")?.addEventListener("click", async () => {
    const status = $("dialogueStatusText");
    const resp = await dialogueRequest("/api/dialogue/config", {
      method: "PATCH",
      body: JSON.stringify({
        enabled: Boolean($("dialogueEnabledToggle")?.checked),
        base_url: ($("dialogueBaseUrlInput")?.value || "").trim(),
        model: ($("dialogueModelInput")?.value || "").trim(),
        api_key: ($("dialogueApiKeyInput")?.value || "").trim(),
        clear_api_key: Boolean($("dialogueClearKeyCheck")?.checked),
        system_prompt: $("dialogueSystemPromptInput")?.value || "",
      }),
    });
    const data = resp.data;
    if (resp.ok && data?.ok !== false) {
      applyDialogueConfigForm(data);
      const message = data.persisted === false ? t("runtimeOnly") : t("saved");
      if (status) status.textContent = message;
      toast(message, data.persisted === false ? "warn" : "ok");
    } else {
      const msg = data?.error || t("failed");
      if (status) status.textContent = msg;
      toast(msg, "error");
    }
  });

  // Device maintenance
  $("btnReconnect")?.addEventListener("click", () => postControl("/api/control/reconnect"));
  $("btnRestartMic")?.addEventListener("click", () => postControl("/api/control/restart_mic"));
  $("btnRestartAgent")?.addEventListener("click", () => {
    if (window.confirm(t("restartConfirm"))) postControl("/api/control/restart_agent", undefined, { admin: true });
  });

  window.addEventListener("resize", resizeWaveform);
}

// ── Boot ───────────────────────────────────────────────────────────

async function boot() {
  applyTheme(state.theme, false);
  applyLang(state.lang, false);
  bindEvents();
  resizeWaveform();
  renderVuBars(0);
  startWaveLoop();

  // Mark caption placeholder initially
  const capUser = $("captionUser");
  if (capUser) {
    capUser.classList.add("placeholder");
    capUser.textContent = t("waitingSpeech");
  }

  let caps = null;
  try {
    const resp = await apiFetch("/api/console/capabilities", { cache: "no-store" });
    if (resp.ok) caps = await resp.json();
  } catch (err) {
    console.warn("[console] failed to fetch capabilities:", err);
  }

  if (caps) {
    renderCapabilities(caps);
    await Promise.all([
      loadModes().then(() => loadModeOverrides()),
      loadAgentSettings(),
      loadTtsSettings(),
      loadLlmConfig(),
      loadDialogueConfig(),
      loadAudioDevices(),
    ]);
    await loadExtensions(caps.extensions);
  }

  connectWs();
}

boot();
