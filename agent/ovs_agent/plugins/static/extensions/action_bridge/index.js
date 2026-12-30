// Generic Action Bridge console extension (3 slots: header_badge, side_panel, settings_tab).
// Talks to any service implementing the Action Bridge HTTP contract via ctx.config.api_base.

const POLL_INTERVAL_MS = 4000;
const REFRESH_DEBOUNCE_MS = 250;

const I18N = {
  zh: {
    panelTitle: "外部动作服务",
    settingsTitle: "外部动作配对",
    stopBtn: "■ 停止动作",
    stopSent: "已发送停止指令",
    stopFailed: "停止失败，请立即确认现场安全或使用物理急停！",
    stopError: "停止请求异常，请立即确认现场安全或使用物理急停！",
    authNeededBtn: "需要控制密钥鉴权 (HTTP 401)",
    statusUnpaired: "未配对",
    statusAuth: "需填接入码",
    statusOffline: "离线",
    statusPending: "已配对 · 待同步",
    statusConnected: "已连接",
    badgeConnected: (n) => `已连接 · ${n} 个动作`,
    badgeTooltip: "点击打开外部动作服务配对设置",
    onboardTitle: "接入外部动作服务",
    step1: "由本语音端 (:18000) 主动连接外部动作服务（HTTP 目录与触发接口）。",
    step2: "前往目标服务管理页，复制服务地址与可选的外部接入码。",
    step3: "填入并保存配对后，约 10 秒内自动同步可用动作目录。",
    goToPairing: "前往配对",
    noActions: "暂无可用动作",
    targetLabel: "目标地址",
    syncLabel: "同步状态",
    syncOk: "同步正常",
    syncOkAge: (s) => `同步正常 · ${s}s 前`,
    syncFail: "同步失败",
    syncAuth: "需要接入码",
    syncPending: "等待同步",
    syncUnpaired: "未配对",
    dirSelf: "本语音端 (:18000)",
    dirArrow: "── 主动连接 ──▶",
    dirTarget: "外部动作服务",
    urlLabel: "服务地址",
    urlPlaceholder: "http://127.0.0.1:5000",
    tokenLabel: "外部接入码（可选，留空直连免鉴权服务）",
    tokenPlaceholderOpen: "可选；若目标服务未开启鉴权可留空",
    tokenPlaceholderSaved: "已保存接入码，留空保持不变",
    tokenSavedNote: "已保存接入码，留空保持不变；输入新值可替换。",
    clearTokenLabel: "清除已保存接入码（改为免鉴权直连）",
    btnTest: "测试连接",
    btnSave: "保存配对",
    btnDisconnect: "断开配对",
    errNeedUrl: "请先填写合法的服务地址（http:// 或 https://）",
    testingMsg: "正在探测目标服务 /api/catalog …",
    testOk: (httpStatus, count, names) =>
      `连接成功（HTTP ${httpStatus}），发现 ${count} 个动作${names ? `：${names}` : ""}`,
    testAuthWarn: "目标服务已开启鉴权，请填入外部接入码",
    testFail: (msg) => `测试失败：${msg}`,
    testErr: (msg) => `请求异常：${msg}`,
    saveOk: "配对配置已保存并触发动作目录同步",
    saveToast: "外部动作服务配对已保存",
    saveFail: (msg) => `保存失败：${msg}`,
    disconnectOk: "已断开外部动作服务配对（语音端继续独立运行）",
    disconnectToast: "已断开配对",
    disconnectFail: (msg) => `断开配对失败：${msg}`,
    syncBoxTitle: "同步状态",
    syncCountLabel: "当前动作数",
    syncHealthLabel: "同步健康",
    syncTargetLabel: "当前地址",
    rejectedTitle: (n) => `被拒动作 (${n})`,
    triggerOkToast: (key) => `已触发动作：${key}`,
    triggerFailToast: (msg) => `未开始：${msg}`,
    triggerErrToast: (msg) => `触发失败：${msg}`,
    stageTagHit: (key) => `命中 · ${key}`,
    stageTagOk: (key) => `动作已启动 · ${key}`,
    stageTagErr: (key) => `动作未启动 · ${key}`,
    stageTagStop: "已停止",
    stageDetailBtn: "面板快捷触发",
    stageDetailStop: "面板发送停止指令",
    stageDetailVoice: (text) => `语音命中：${text}`,
    actionTitle: (key) => `触发动作 ${key}`,
    defaultAuthHint: "外部动作服务已开启鉴权，请在配对设置中填入外部接入码。",
    defaultOfflineErr: (err) => `外部动作服务离线或目录同步失败：${err}`,
    notSyncedUrl: "—",
    execUnknown: "执行状态未知，请确认现场情况",
    execIdle: "当前状态：空闲待命（由语音指令自动触发）",
    execRunning: (key) => `正在执行：${key}（可随时语音打断）`,
    searchPlaceholder: "筛选动作名或语音口令…",
    manualUnlockLabel: "允许点按测试",
    manualTriggerBtn: "试触发",
    manualLockHint: "需先勾选「允许点按测试」防止误触",
    noMatchedActions: "没有匹配的动作",
  },
  en: {
    panelTitle: "Action Bridge",
    settingsTitle: "Action Bridge Pairing",
    stopBtn: "■ Stop Action",
    stopSent: "Stop command sent",
    stopFailed: "Stop failed! Verify safety or press the physical e-stop.",
    stopError: "Stop request failed! Verify safety or press the physical e-stop.",
    authNeededBtn: "Control API key required (HTTP 401)",
    statusUnpaired: "Unpaired",
    statusAuth: "Token Required",
    statusOffline: "Offline",
    statusPending: "Paired · Syncing",
    statusConnected: "Connected",
    badgeConnected: (n) => `Connected · ${n} action${n === 1 ? "" : "s"}`,
    badgeTooltip: "Open Action Bridge pairing settings",
    onboardTitle: "Connect an Action Service",
    step1: "This voice agent (:18000) actively connects to an external action service over HTTP.",
    step2: "Copy the service base URL and optional access token from the target service settings.",
    step3: "Save pairing below; the action catalog syncs automatically within ~10 seconds.",
    goToPairing: "Configure Pairing",
    noActions: "No synced actions available",
    targetLabel: "Target",
    syncLabel: "Sync",
    syncOk: "Healthy",
    syncOkAge: (s) => `Healthy · ${s}s ago`,
    syncFail: "Sync failed",
    syncAuth: "Token required",
    syncPending: "Awaiting sync",
    syncUnpaired: "Unpaired",
    dirSelf: "Voice Agent (:18000)",
    dirArrow: "── Connects to ──▶",
    dirTarget: "Action Service",
    urlLabel: "Service URL",
    urlPlaceholder: "http://127.0.0.1:5000",
    tokenLabel: "Access Token (optional; leave blank for auth-free services)",
    tokenPlaceholderOpen: "Optional; leave blank if service requires no token",
    tokenPlaceholderSaved: "Token saved; leave blank to keep",
    tokenSavedNote: "Access token saved. Leave blank to keep, or enter a new value to replace.",
    clearTokenLabel: "Clear saved access token (switch to auth-free)",
    btnTest: "Test Connection",
    btnSave: "Save Pairing",
    btnDisconnect: "Disconnect",
    errNeedUrl: "Enter a valid HTTP/HTTPS service URL first.",
    testingMsg: "Probing target /api/catalog …",
    testOk: (httpStatus, count, names) =>
      `Connected (HTTP ${httpStatus}), discovered ${count} action${count === 1 ? "" : "s"}${names ? `: ${names}` : ""}`,
    testAuthWarn: "Target service requires authentication. Enter an access token.",
    testFail: (msg) => `Test failed: ${msg}`,
    testErr: (msg) => `Request error: ${msg}`,
    saveOk: "Pairing saved; catalog sync triggered.",
    saveToast: "Action Bridge pairing saved",
    saveFail: (msg) => `Save failed: ${msg}`,
    disconnectOk: "Disconnected from action service (voice agent keeps running independently).",
    disconnectToast: "Disconnected",
    disconnectFail: (msg) => `Disconnect failed: ${msg}`,
    syncBoxTitle: "Sync Status",
    syncCountLabel: "Active Actions",
    syncHealthLabel: "Sync Health",
    syncTargetLabel: "Current URL",
    rejectedTitle: (n) => `Rejected Actions (${n})`,
    triggerOkToast: (key) => `Triggered: ${key}`,
    triggerFailToast: (msg) => `Not started: ${msg}`,
    triggerErrToast: (msg) => `Trigger failed: ${msg}`,
    stageTagHit: (key) => `Matched · ${key}`,
    stageTagOk: (key) => `Started · ${key}`,
    stageTagErr: (key) => `Failed · ${key}`,
    stageTagStop: "Stopped",
    stageDetailBtn: "Quick panel trigger",
    stageDetailStop: "Stop sent from panel",
    stageDetailVoice: (text) => `Voice match: ${text}`,
    actionTitle: (key) => `Trigger action ${key}`,
    defaultAuthHint: "The external action service requires an access token. Enter it in pairing settings.",
    defaultOfflineErr: (err) => `External action service offline or sync failed: ${err}`,
    notSyncedUrl: "—",
    execUnknown: "Execution status unknown. Check the device.",
    execIdle: "Idle — triggered automatically by voice commands",
    execRunning: (key) => `Running: ${key} (voice stop anytime)`,
    searchPlaceholder: "Filter action name or phrase…",
    manualUnlockLabel: "Unlock Test Click",
    manualTriggerBtn: "Trigger",
    manualLockHint: "Enable 'Unlock Test Click' first to prevent accidental motion",
    noMatchedActions: "No matching action",
  },
};

let activeInstance = null;

function makeEl(tag, className, text) {
  const el = document.createElement(tag);
  if (className) el.className = className;
  if (text !== undefined && text !== null) el.textContent = String(text);
  return el;
}

function createInstance(ctx) {
  const apiBase = String(ctx?.config?.api_base || "/api/showroom").replace(/\/+$/, "");
  const cleanups = [];
  let destroyed = false;
  let pollTimer = null;
  let refreshTimer = null;
  let status = null;
  let urlDirty = false;
  let hasToken = false;
  let triggerPending = false;
  let catalogKey = "";
  let statusUnavailable = false;
  let manualUnlocked = false;
  let searchQuery = "";
  let lastProjectedKey = "";
  let feedbackState = null; // { kind: "ok"|"warn"|"err"|"info", text: string }

  const dict = () => I18N[ctx.getLang() === "en" ? "en" : "zh"];

  // ── Slot 1: header_badge ─────────────────────────────────────────
  let badgeBtn = null;
  let badgeTextEl = null;
  if (ctx.slots?.header_badge) {
    badgeBtn = makeEl("button", "ab-badge ab-badge--unpaired");
    badgeBtn.type = "button";
    badgeBtn.dataset.testid = "ab-header-badge";
    const dot = makeEl("span", "ab-badge-dot");
    badgeTextEl = makeEl("span", "ab-badge-text", dict().statusUnpaired);
    badgeBtn.append(dot, badgeTextEl);
    badgeBtn.addEventListener("click", () => ctx.openSettingsTab());
    ctx.slots.header_badge.textContent = "";
    ctx.slots.header_badge.appendChild(badgeBtn);
  }

  // ── Slot 2: side_panel ───────────────────────────────────────────
  const sideRefs = {};
  if (ctx.slots?.side_panel) {
    const card = makeEl("section", "card ab-panel");
    card.dataset.testid = "ab-side-panel";

    const head = makeEl("div", "ab-panel-head");
    sideRefs.title = makeEl("h2", "", dict().panelTitle);
    sideRefs.badge = makeEl("span", "mini-badge", dict().statusUnpaired);
    head.append(sideRefs.title, sideRefs.badge);

    sideRefs.stopBtn = makeEl("button", "ab-stop-btn", dict().stopBtn);
    sideRefs.stopBtn.type = "button";
    sideRefs.stopBtn.dataset.testid = "ab-stop-btn";
    sideRefs.stopBtn.addEventListener("click", handleStop);

    sideRefs.alert = makeEl("div", "ab-alert hidden");
    sideRefs.alert.setAttribute("role", "alert");

    sideRefs.body = makeEl("div", "ab-panel-body");

    sideRefs.foot = makeEl("div", "ab-panel-foot hidden");
    const urlRow = makeEl("div", "ab-foot-row");
    sideRefs.footUrlLabel = makeEl("span", "", dict().targetLabel);
    sideRefs.footUrlVal = makeEl("span", "ab-foot-url", dict().notSyncedUrl);
    urlRow.append(sideRefs.footUrlLabel, sideRefs.footUrlVal);

    const syncRow = makeEl("div", "ab-foot-row");
    sideRefs.footSyncLabel = makeEl("span", "", dict().syncLabel);
    sideRefs.footSyncVal = makeEl("span", "", dict().syncPending);
    syncRow.append(sideRefs.footSyncLabel, sideRefs.footSyncVal);
    sideRefs.foot.append(urlRow, syncRow);

    card.append(head, sideRefs.stopBtn, sideRefs.alert, sideRefs.body, sideRefs.foot);
    ctx.slots.side_panel.textContent = "";
    ctx.slots.side_panel.appendChild(card);
  }

  // ── Slot 3: settings_tab ─────────────────────────────────────────
  const setRefs = {};
  if (ctx.slots?.settings_tab) {
    const wrap = makeEl("div", "ab-settings");
    wrap.dataset.testid = "ab-settings-pane";

    setRefs.title = makeEl("h3", "ab-settings-title", dict().settingsTitle);

    const dir = makeEl("div", "ab-direction");
    dir.setAttribute("role", "note");
    setRefs.dirSelf = makeEl("span", "ab-dir-node", dict().dirSelf);
    setRefs.dirArrow = makeEl("span", "ab-dir-arrow", dict().dirArrow);
    setRefs.dirTarget = makeEl("span", "ab-dir-node", dict().dirTarget);
    dir.append(setRefs.dirSelf, setRefs.dirArrow, setRefs.dirTarget);

    const form = makeEl("form", "ab-form");
    form.noValidate = true;

    // Service URL
    const urlGroup = makeEl("div", "field-group");
    setRefs.urlLabel = makeEl("label", "field-label", dict().urlLabel);
    setRefs.urlLabel.htmlFor = "abServiceUrl";
    setRefs.urlInput = makeEl("input", "input mono");
    setRefs.urlInput.id = "abServiceUrl";
    setRefs.urlInput.type = "url";
    setRefs.urlInput.maxLength = 256;
    setRefs.urlInput.autocomplete = "off";
    setRefs.urlInput.spellcheck = false;
    setRefs.urlInput.placeholder = dict().urlPlaceholder;
    setRefs.urlInput.addEventListener("input", () => {
      urlDirty = true;
    });
    urlGroup.append(setRefs.urlLabel, setRefs.urlInput);

    // Optional token
    const tokGroup = makeEl("div", "field-group");
    setRefs.tokLabel = makeEl("label", "field-label", dict().tokenLabel);
    setRefs.tokLabel.htmlFor = "abServiceToken";
    setRefs.tokInput = makeEl("input", "input mono");
    setRefs.tokInput.id = "abServiceToken";
    setRefs.tokInput.type = "password";
    setRefs.tokInput.maxLength = 256;
    setRefs.tokInput.autocomplete = "off";
    setRefs.tokInput.spellcheck = false;
    setRefs.tokInput.placeholder = dict().tokenPlaceholderOpen;

    setRefs.tokSavedHint = makeEl("p", "field-hint muted hidden", dict().tokenSavedNote);

    setRefs.clearTokWrap = makeEl("label", "ab-check hidden");
    setRefs.clearTok = makeEl("input");
    setRefs.clearTok.id = "abClearToken";
    setRefs.clearTok.type = "checkbox";
    setRefs.clearTokText = makeEl("span", "", dict().clearTokenLabel);
    setRefs.clearTokWrap.append(setRefs.clearTok, setRefs.clearTokText);

    tokGroup.append(setRefs.tokLabel, setRefs.tokInput, setRefs.tokSavedHint, setRefs.clearTokWrap);

    // Action buttons
    const btnRow = makeEl("div", "btn-row wrap");
    setRefs.btnTest = makeEl("button", "btn btn-sm", dict().btnTest);
    setRefs.btnTest.type = "button";
    setRefs.btnTest.dataset.testid = "ab-btn-test";
    setRefs.btnTest.addEventListener("click", handleTest);

    setRefs.btnSave = makeEl("button", "btn btn-sm btn-primary", dict().btnSave);
    setRefs.btnSave.type = "submit";
    setRefs.btnSave.dataset.testid = "ab-btn-save";

    setRefs.btnDisconnect = makeEl("button", "btn btn-sm btn-danger ab-btn-disconnect", dict().btnDisconnect);
    setRefs.btnDisconnect.type = "button";
    setRefs.btnDisconnect.dataset.testid = "ab-btn-disconnect";
    setRefs.btnDisconnect.addEventListener("click", handleDisconnect);

    btnRow.append(setRefs.btnTest, setRefs.btnSave, setRefs.btnDisconnect);

    setRefs.feedback = makeEl("div", "ab-feedback hidden");
    setRefs.feedback.setAttribute("role", "status");
    setRefs.feedback.setAttribute("aria-live", "polite");

    form.addEventListener("submit", handleSave);
    form.append(urlGroup, tokGroup, btnRow, setRefs.feedback);

    // Bottom real-time sync status box
    const syncBox = makeEl("div", "ab-sync-box");
    setRefs.syncTitle = makeEl("h3", "", dict().syncBoxTitle);
    const kv = makeEl("dl", "kv-list");

    const rTarget = makeEl("div", "kv-row");
    setRefs.syncTargetLabel = makeEl("dt", "", dict().syncTargetLabel);
    setRefs.syncTargetVal = makeEl("dd", "mono ellipsis", dict().notSyncedUrl);
    rTarget.append(setRefs.syncTargetLabel, setRefs.syncTargetVal);

    const rCount = makeEl("div", "kv-row");
    setRefs.syncCountLabel = makeEl("dt", "", dict().syncCountLabel);
    setRefs.syncCountVal = makeEl("dd", "mono", "0");
    rCount.append(setRefs.syncCountLabel, setRefs.syncCountVal);

    const rHealth = makeEl("div", "kv-row");
    setRefs.syncHealthLabel = makeEl("dt", "", dict().syncHealthLabel);
    setRefs.syncHealthVal = makeEl("dd", "", dict().syncUnpaired);
    rHealth.append(setRefs.syncHealthLabel, setRefs.syncHealthVal);

    kv.append(rTarget, rCount, rHealth);

    setRefs.rejectedWrap = makeEl("div", "ab-rejected hidden");
    setRefs.rejectedTitle = makeEl("div", "ab-rejected-title", "");
    setRefs.rejectedList = makeEl("ul", "ab-rejected-list");
    setRefs.rejectedWrap.append(setRefs.rejectedTitle, setRefs.rejectedList);

    syncBox.append(setRefs.syncTitle, kv, setRefs.rejectedWrap);

    wrap.append(setRefs.title, dir, form, syncBox);
    ctx.slots.settings_tab.textContent = "";
    ctx.slots.settings_tab.appendChild(wrap);
  }

  // ── Status Helpers ───────────────────────────────────────────────

  function computeStatusSummary(st) {
    const t = dict();
    if (!st || !st.paired) {
      return {
        kind: "unpaired",
        badgeText: t.statusUnpaired,
        shortText: t.statusUnpaired,
        syncText: t.syncUnpaired,
      };
    }
    const cat = st.catalog || {};
    const activeCount = Array.isArray(cat.active) ? cat.active.length : 0;
    if (st.auth_required) {
      return {
        kind: "auth",
        badgeText: t.statusAuth,
        shortText: t.statusAuth,
        syncText: t.syncAuth,
      };
    }
    if (cat.last_sync_ok === true) {
      const age = Number.isFinite(cat.last_sync_age_s) ? Math.round(cat.last_sync_age_s) : null;
      return {
        kind: "connected",
        badgeText: t.badgeConnected(activeCount),
        shortText: t.statusConnected,
        syncText: age !== null ? t.syncOkAge(age) : t.syncOk,
      };
    }
    if (cat.last_sync_ok === false) {
      return {
        kind: "offline",
        badgeText: t.statusOffline,
        shortText: t.statusOffline,
        syncText: cat.last_error ? `${t.syncFail}: ${cat.last_error}` : t.syncFail,
      };
    }
    return {
      kind: "pending",
      badgeText: t.statusPending,
      shortText: t.statusPending,
      syncText: t.syncPending,
    };
  }

  function setFeedback(kind, text) {
    if (!text) {
      feedbackState = null;
      if (setRefs.feedback) {
        setRefs.feedback.className = "ab-feedback hidden";
        setRefs.feedback.textContent = "";
      }
      return;
    }
    feedbackState = { kind, text };
    if (setRefs.feedback) {
      const cls = kind === "ok" ? "is-ok" : kind === "warn" ? "is-warn" : kind === "err" ? "is-err" : "";
      setRefs.feedback.className = `ab-feedback${cls ? ` ${cls}` : ""}`;
      setRefs.feedback.textContent = text;
    }
  }

  function projectOutcomeFromStatus(st) {
    const t = dict();
    const res = st?.last_arm_result;
    const route = st?.last_route;
    if (!res && !route) return;
    const key = JSON.stringify({
      r: res ? [res.ts, res.action, res.started, res.code, res.source, res.spoken_text] : null,
      rt: route ? [route.kind, route.action, route.text] : null,
    });
    if (key === lastProjectedKey) return;
    lastProjectedKey = key;

    if (route?.kind === "STOP" && (!res || route.ts >= res.ts)) {
      ctx.setStageOutcome({
        kind: "idle", tag: t.stopSent,
        detail: route.text ? t.stageDetailVoice(route.text) : t.stageDetailStop,
      });
    } else if (res) {
      const actName = res.action || (route && route.action) || "action";
      if (res.started) {
        ctx.setStageOutcome({
          kind: "ok",
          tag: t.stageTagOk(actName),
          detail:
            res.source === "button"
              ? t.stageDetailBtn
              : route?.text
                ? t.stageDetailVoice(route.text)
                : actName,
          reply: res.spoken_text || "",
        });
      } else {
        ctx.setStageOutcome({
          kind: "warn",
          tag: t.stageTagErr(actName),
          detail: res.code || res.error_kind || "FAILED",
          reply: res.spoken_text || "",
        });
      }
    } else if (route && route.action) {
      ctx.setStageOutcome({
        kind: "ok",
        tag: t.stageTagHit(route.action),
        detail: route.text ? t.stageDetailVoice(route.text) : route.kind,
        reply: "",
      });
    }
  }

  function renderStaticTexts() {
    const t = dict();
    if (badgeBtn) badgeBtn.title = t.badgeTooltip;
    if (sideRefs.title) sideRefs.title.textContent = t.panelTitle;
    if (sideRefs.stopBtn) sideRefs.stopBtn.textContent = t.stopBtn;
    if (sideRefs.footUrlLabel) sideRefs.footUrlLabel.textContent = t.targetLabel;
    if (sideRefs.footSyncLabel) sideRefs.footSyncLabel.textContent = t.syncLabel;

    if (setRefs.title) setRefs.title.textContent = t.settingsTitle;
    if (setRefs.dirSelf) setRefs.dirSelf.textContent = t.dirSelf;
    if (setRefs.dirArrow) setRefs.dirArrow.textContent = t.dirArrow;
    if (setRefs.dirTarget) setRefs.dirTarget.textContent = t.dirTarget;
    if (setRefs.urlLabel) setRefs.urlLabel.textContent = t.urlLabel;
    if (setRefs.urlInput) setRefs.urlInput.placeholder = t.urlPlaceholder;
    if (setRefs.tokLabel) setRefs.tokLabel.textContent = t.tokenLabel;
    if (setRefs.tokSavedHint) setRefs.tokSavedHint.textContent = t.tokenSavedNote;
    if (setRefs.clearTokText) setRefs.clearTokText.textContent = t.clearTokenLabel;
    if (setRefs.btnTest) setRefs.btnTest.textContent = t.btnTest;
    if (setRefs.btnSave) setRefs.btnSave.textContent = t.btnSave;
    if (setRefs.btnDisconnect) setRefs.btnDisconnect.textContent = t.btnDisconnect;
    if (setRefs.syncTitle) setRefs.syncTitle.textContent = t.syncBoxTitle;
    if (setRefs.syncTargetLabel) setRefs.syncTargetLabel.textContent = t.syncTargetLabel;
    if (setRefs.syncCountLabel) setRefs.syncCountLabel.textContent = t.syncCountLabel;
    if (setRefs.syncHealthLabel) setRefs.syncHealthLabel.textContent = t.syncHealthLabel;
  }

  function renderAll() {
    if (destroyed) return;
    renderStaticTexts();
    const t = dict();
    const st = status || { paired: false, has_token: false, catalog: {} };
    const cat = st.catalog || {};
    const summary = computeStatusSummary(st);
    const active = Array.isArray(cat.active) ? cat.active : [];
    const execution = statusUnavailable ? null : st.execution;
    const activeRunningAction = execution?.status === "running" ? execution.action : null;
    if (statusUnavailable) {
      summary.kind = "offline";
      summary.badgeText = summary.shortText = t.statusOffline;
      summary.syncText = t.syncFail;
    }
    if (!st.paired || summary.kind !== "connected" || !active.length) manualUnlocked = false;

    // 1. Header badge & top pipeline summary
    if (badgeBtn && badgeTextEl) {
      badgeBtn.className = `ab-badge ab-badge--${summary.kind}`;
      badgeTextEl.textContent = summary.badgeText;
    }
    if (typeof ctx.setExtensionSummary === "function") {
      const scKind =
        summary.kind === "connected"
          ? "normal"
          : summary.kind === "auth" || summary.kind === "pending"
            ? "warning"
            : summary.kind === "offline"
              ? "danger"
              : "disabled";
      ctx.setExtensionSummary({
        title: t.panelTitle,
        status: scKind,
        label: summary.badgeText,
      });
    }

    // 2. Side panel
    if (sideRefs.badge) {
      const miniCls =
        summary.kind === "connected" ? "ok" : summary.kind === "offline" ? "err" : "";
      sideRefs.badge.className = `mini-badge${miniCls ? ` ${miniCls}` : ""}`;
      sideRefs.badge.textContent = summary.shortText;
    }

    if (sideRefs.alert) {
      if (st.paired && st.auth_required) {
        sideRefs.alert.className = "ab-alert";
        sideRefs.alert.textContent = t.defaultAuthHint;
      } else if (st.paired && cat.last_sync_ok === false && cat.last_error) {
        sideRefs.alert.className = "ab-alert ab-alert--err";
        sideRefs.alert.textContent = t.defaultOfflineErr(cat.last_error);
      } else {
        sideRefs.alert.className = "ab-alert hidden";
        sideRefs.alert.textContent = "";
      }
    }

    // Keep controls and the scrolled list mounted across status-only updates.
    const nextKey = JSON.stringify([st.paired, st.base_url, active, active.length ? null : ctx.getLang()]);
    if (sideRefs.body && nextKey !== catalogKey) {
      catalogKey = nextKey;
      sideRefs.body.textContent = "";
      if (!st.paired) {
        const onboard = makeEl("div", "ab-onboard");
        onboard.dataset.testid = "ab-onboarding";
        onboard.appendChild(makeEl("p", "ab-onboard-title", t.onboardTitle));
        const list = makeEl("ol", "ab-steps");
        [t.step1, t.step2, t.step3].forEach((stepText, idx) => {
          const li = makeEl("li", "ab-step");
          li.append(makeEl("span", "ab-step-num", String(idx + 1)), makeEl("span", "", stepText));
          list.appendChild(li);
        });
        const cta = makeEl("button", "btn btn-primary ab-onboard-cta", t.goToPairing);
        cta.type = "button";
        cta.dataset.testid = "ab-go-pairing";
        cta.addEventListener("click", () => ctx.openSettingsTab());
        onboard.append(list, cta);
        sideRefs.body.appendChild(onboard);
        sideRefs.foot?.classList.add("hidden");
      } else {
        if (active.length === 0) {
          sideRefs.body.appendChild(makeEl("div", "ab-empty-actions", t.noActions));
        } else {
          const execBar = makeEl("div", "ab-exec-bar");
          execBar.dataset.testid = "ab-exec-bar";
          execBar.setAttribute("role", "status");

          const controls = makeEl("div", "ab-catalog-controls");
          const searchInput = makeEl("input", "ab-search-input");
          searchInput.id = "abSearchInput";
          searchInput.type = "search";
          searchInput.placeholder = t.searchPlaceholder;
          searchInput.value = searchQuery;
          searchInput.dataset.testid = "ab-search-input";

          const unlockLabel = makeEl("label", "ab-manual-toggle");
          unlockLabel.title = t.manualLockHint;
          const unlockCb = makeEl("input");
          unlockCb.id = "abUnlockManual";
          unlockCb.type = "checkbox";
          unlockCb.checked = manualUnlocked;
          unlockCb.dataset.testid = "ab-manual-unlock";
          unlockLabel.append(unlockCb, makeEl("span", "", t.manualUnlockLabel));
          controls.append(searchInput, unlockLabel);

          const grid = makeEl("div", "ab-actions-grid");
          grid.dataset.testid = "ab-actions-grid";

          const renderCatalogList = (items) => {
            const t = dict();
            grid.textContent = "";
            const q = searchQuery.trim().toLowerCase();
            const filtered = items.filter((act) => {
              if (!q) return true;
              const keyHit = String(act.key || "").toLowerCase().includes(q);
              const phraseHit = Array.isArray(act.phrases) && act.phrases.some((p) => String(p).toLowerCase().includes(q));
              return keyHit || phraseHit;
            });
            if (filtered.length === 0) {
              grid.appendChild(makeEl("div", "ab-empty-actions", t.noMatchedActions));
              return;
            }
            filtered.forEach((act) => {
              const btn = makeEl("button", "ab-action-card");
              btn.type = "button";
              btn.dataset.actionKey = act.key;
              btn.disabled = !manualUnlocked || triggerPending;
              btn.title = manualUnlocked ? t.actionTitle(act.key) : t.manualLockHint;
              if (!statusUnavailable && status?.execution?.status === "running" && status.execution.action === act.key) btn.classList.add("is-running");

              const info = makeEl("div", "ab-action-info");
              info.appendChild(makeEl("span", "ab-action-key", act.key));
              const phrases = Array.isArray(act.phrases) ? act.phrases.slice(0, 3) : [];
              if (phrases.length > 0) {
                const phWrap = makeEl("div", "ab-action-phrases");
                phrases.forEach((p) => phWrap.appendChild(makeEl("span", "ab-action-phrase", p)));
                info.appendChild(phWrap);
              }
              const cta = makeEl("span", "ab-action-cta", t.manualTriggerBtn);
              btn.append(info, cta);
              btn.addEventListener("click", () => handleTriggerAction(act));
              grid.appendChild(btn);
            });
          };

          searchInput.addEventListener("input", () => {
            searchQuery = searchInput.value;
            renderCatalogList(active);
          });
          unlockCb.addEventListener("change", () => {
            manualUnlocked = unlockCb.checked;
            renderCatalogList(active);
          });

          renderCatalogList(active);
          sideRefs.body.append(execBar, controls, grid);
          Object.assign(sideRefs, { execBar, searchInput, unlockLabel, unlockCb, grid });
        }
      }
    }
    if (sideRefs.foot && st.paired) {
      sideRefs.foot.classList.remove("hidden");
      sideRefs.footUrlVal.textContent = st.base_url || t.notSyncedUrl;
      sideRefs.footSyncVal.textContent = summary.syncText;
    }
    if (sideRefs.grid?.isConnected) {
      const { execBar, searchInput, unlockLabel, unlockCb, grid } = sideRefs;
      execBar.classList.toggle("is-running", Boolean(activeRunningAction));
      execBar.textContent = activeRunningAction ? t.execRunning(activeRunningAction)
        : execution?.status === "idle" ? t.execIdle : t.execUnknown;
      searchInput.placeholder = t.searchPlaceholder;
      unlockLabel.title = t.manualLockHint;
      unlockLabel.lastElementChild.textContent = t.manualUnlockLabel;
      unlockCb.checked = manualUnlocked;
      unlockCb.disabled = summary.kind !== "connected";
      const empty = grid.querySelector(".ab-empty-actions");
      if (empty) empty.textContent = t.noMatchedActions;
      for (const btn of grid.querySelectorAll(".ab-action-card")) {
        btn.disabled = !manualUnlocked || triggerPending;
        btn.title = manualUnlocked ? t.actionTitle(btn.dataset.actionKey) : t.manualLockHint;
        btn.classList.toggle("is-running", btn.dataset.actionKey === activeRunningAction);
        btn.querySelector(".ab-action-cta").textContent = t.manualTriggerBtn;
      }
    }

    // 3. Settings tab
    hasToken = Boolean(st.has_token);
    if (setRefs.urlInput && !urlDirty) {
      setRefs.urlInput.value = st.base_url || "";
    }
    if (setRefs.tokInput) {
      setRefs.tokInput.placeholder = hasToken ? t.tokenPlaceholderSaved : t.tokenPlaceholderOpen;
    }
    setRefs.tokSavedHint?.classList.toggle("hidden", !hasToken);
    setRefs.clearTokWrap?.classList.toggle("hidden", !hasToken);
    if (!hasToken && setRefs.clearTok) setRefs.clearTok.checked = false;
    if (setRefs.btnDisconnect) setRefs.btnDisconnect.disabled = !st.paired;

    if (setRefs.syncTargetVal) setRefs.syncTargetVal.textContent = st.base_url || t.notSyncedUrl;
    const activeList = Array.isArray(cat.active) ? cat.active : [];
    if (setRefs.syncCountVal) setRefs.syncCountVal.textContent = String(activeList.length);
    if (setRefs.syncHealthVal) setRefs.syncHealthVal.textContent = summary.syncText;

    if (setRefs.rejectedWrap && setRefs.rejectedList && setRefs.rejectedTitle) {
      const rejected = Array.isArray(cat.rejected) ? cat.rejected : [];
      setRefs.rejectedList.textContent = "";
      if (rejected.length > 0) {
        setRefs.rejectedTitle.textContent = t.rejectedTitle(rejected.length);
        rejected.forEach((item) => {
          const li = makeEl("li", "ab-rejected-item");
          li.append(
            makeEl("span", "ab-rejected-key", item.key || "?"),
            makeEl("span", "", item.reason || "")
          );
          setRefs.rejectedList.appendChild(li);
        });
        setRefs.rejectedWrap.classList.remove("hidden");
      } else {
        setRefs.rejectedWrap.classList.add("hidden");
      }
    }
  }

  // ── Network Actions ──────────────────────────────────────────────

  async function readJson(resp) {
    try {
      return await resp.json();
    } catch {
      return {};
    }
  }

  let statusRequest = null;
  let statusController = null;
  let refreshPending = false;

  async function refreshStatus({ silent = true } = {}) {
    if (destroyed) return false;
    if (statusRequest) {
      // Coalesce bursts. A post-action refresh must observe the new state.
      refreshPending = true;
      return statusRequest;
    }
    statusRequest = (async () => {
      try {
        let ok;
        do {
          refreshPending = false;
          ok = await readStatus(silent);
          if (!ok && !refreshPending && !destroyed) {
            statusUnavailable = true;
            renderAll();
          }
        } while (refreshPending && !destroyed);
        return ok;
      } finally {
        statusRequest = null;
      }
    })();
    return statusRequest;
  }

  async function readStatus(silent) {
    if (destroyed) return false;
    try {
      statusController = new AbortController();
      const resp = await ctx.apiFetch(`${apiBase}/status`, {
        cache: "no-store", signal: statusController.signal,
      });
      if (resp.status === 404) return false;
      if (resp.status === 401) {
        if (!silent) ctx.toast(dict().authNeededBtn, "error");
        return false;
      }
      if (!resp.ok) return false;
      const data = await readJson(resp);
      if (!data || !data.ok) return false;
      if (destroyed || refreshPending) return false;
      if (status?.base_url !== data.base_url) {
        manualUnlocked = false;
        searchQuery = "";
      }
      statusUnavailable = false;
      status = data;
      if (data.paired) projectOutcomeFromStatus(data);
      renderAll();
      return true;
    } catch (err) {
      if (!silent) ctx.toast(`${dict().testErr(err?.message || err)}`, "error");
      return false;
    }
  }

  function scheduleRefresh() {
    if (destroyed) return;
    if (refreshTimer) window.clearTimeout(refreshTimer);
    refreshTimer = window.setTimeout(() => {
      refreshTimer = null;
      refreshStatus({ silent: true });
    }, REFRESH_DEBOUNCE_MS);
  }

  async function handleStop() {
    const t = dict();
    if (sideRefs.stopBtn) sideRefs.stopBtn.disabled = true;
    try {
      const resp = await ctx.apiFetch(`${apiBase}/stop`, { method: "POST" });
      const data = await readJson(resp);
      if (resp.status === 401) {
        ctx.toast(t.authNeededBtn, "error");
        return;
      }
      if (resp.ok && data.ok) {
        if (status) status.execution = { status: "idle" };
        renderAll();
        ctx.toast(t.stopSent, "ok");
        // Consume the last action snapshot before publishing the stop result.
        // A slow button refresh must not replace the stop with stale success.
        await refreshStatus({ silent: true });
        ctx.setStageOutcome({
          kind: "idle",
          tag: t.stageTagStop,
          detail: t.stageDetailStop,
          reply: data.spoken_text || "",
        });
      } else {
        ctx.toast(t.stopFailed, "error");
      }
    } catch {
      ctx.toast(t.stopError, "error");
    } finally {
      if (sideRefs.stopBtn) sideRefs.stopBtn.disabled = false;
    }
  }

  async function handleTriggerAction(act) {
    if (!manualUnlocked || triggerPending || destroyed) return;
    const t = dict();
    triggerPending = true;
    renderAll();
    ctx.setStageOutcome({
      kind: "ok",
      tag: t.stageTagHit(act.key),
      detail: t.stageDetailBtn,
      reply: "",
    });
    try {
      const resp = await ctx.apiFetch(`${apiBase}/action`, {
        method: "POST",
        body: JSON.stringify({ action: act.key }),
      });
      const data = await readJson(resp);
      if (resp.status === 401) {
        ctx.toast(t.authNeededBtn, "error");
        return;
      }
      if (resp.ok && data.started) {
        ctx.toast(t.triggerOkToast(act.key), "ok");
        ctx.setStageOutcome({
          kind: "ok",
          tag: t.stageTagOk(act.key),
          detail: t.stageDetailBtn,
          reply: data.spoken_text || "",
        });
      } else {
        const msg = data.spoken_text || data.code || `HTTP ${resp.status}`;
        ctx.toast(t.triggerFailToast(msg), "error");
        ctx.setStageOutcome({
          kind: "warn",
          tag: t.stageTagErr(act.key),
          detail: data.code || `HTTP ${resp.status}`,
          reply: data.spoken_text || "",
        });
      }
      await refreshStatus({ silent: true });
    } catch (err) {
      ctx.toast(t.triggerErrToast(err?.message || err), "error");
    } finally {
      triggerPending = false;
      renderAll();
    }
  }

  function buildPairingPayload() {
    const url = (setRefs.urlInput?.value || "").trim();
    if (!url) return null;
    const payload = { base_url: url };
    const rawTok = (setRefs.tokInput?.value || "").trim();
    if (setRefs.clearTok?.checked) {
      payload.token = "";
    } else if (rawTok) {
      payload.token = rawTok;
    }
    return payload;
  }

  async function handleTest() {
    const t = dict();
    const payload = buildPairingPayload();
    if (!payload) {
      setFeedback("err", t.errNeedUrl);
      return;
    }
    if (setRefs.btnTest) setRefs.btnTest.disabled = true;
    setFeedback("info", t.testingMsg);
    try {
      const resp = await ctx.apiFetch(`${apiBase}/arm/test`, {
        method: "POST",
        body: JSON.stringify(payload),
      });
      const data = await readJson(resp);
      if (resp.status === 401) {
        setFeedback("err", t.authNeededBtn);
        return;
      }
      if (data.ok) {
        const names = Array.isArray(data.actions) ? data.actions.map((a) => a.key).join(", ") : "";
        setFeedback("ok", t.testOk(data.http_status, data.action_count ?? 0, names));
      } else if (data.auth_required) {
        setFeedback("warn", t.testAuthWarn);
      } else {
        setFeedback("err", t.testFail(data.error || data.message || `HTTP ${resp.status}`));
      }
    } catch (err) {
      setFeedback("err", t.testErr(err?.message || err));
    } finally {
      if (setRefs.btnTest) setRefs.btnTest.disabled = false;
    }
  }

  async function handleSave(ev) {
    ev.preventDefault();
    const t = dict();
    const payload = buildPairingPayload();
    if (!payload) {
      setFeedback("err", t.errNeedUrl);
      return;
    }
    if (setRefs.btnSave) setRefs.btnSave.disabled = true;
    try {
      const resp = await ctx.apiFetch(`${apiBase}/arm`, {
        method: "PUT",
        body: JSON.stringify(payload),
      });
      const data = await readJson(resp);
      if (resp.status === 401) {
        setFeedback("err", t.authNeededBtn);
        return;
      }
      if (!resp.ok) {
        setFeedback("err", t.saveFail(data.message || data.error || `HTTP ${resp.status}`));
        return;
      }
      urlDirty = false;
      manualUnlocked = false;
      searchQuery = "";
      catalogKey = "";
      statusUnavailable = false;
      if (statusRequest) refreshPending = true;
      if (setRefs.tokInput) setRefs.tokInput.value = "";
      if (setRefs.clearTok) setRefs.clearTok.checked = false;
      status = data;
      renderAll();
      scheduleRefresh();
      setFeedback("ok", t.saveOk);
      ctx.toast(t.saveToast, "ok");
    } catch (err) {
      setFeedback("err", t.saveFail(err?.message || err));
    } finally {
      if (setRefs.btnSave) setRefs.btnSave.disabled = false;
    }
  }

  async function handleDisconnect() {
    const t = dict();
    if (setRefs.btnDisconnect) setRefs.btnDisconnect.disabled = true;
    try {
      const resp = await ctx.apiFetch(`${apiBase}/arm`, { method: "DELETE" });
      const data = await readJson(resp);
      if (resp.status === 401) {
        ctx.toast(t.authNeededBtn, "error");
        return;
      }
      if (!resp.ok) {
        ctx.toast(t.disconnectFail(`HTTP ${resp.status}`), "error");
        return;
      }
      urlDirty = false;
      manualUnlocked = false;
      searchQuery = "";
      catalogKey = "";
      statusUnavailable = false;
      if (statusRequest) refreshPending = true;
      if (setRefs.tokInput) setRefs.tokInput.value = "";
      if (setRefs.clearTok) setRefs.clearTok.checked = false;
      status = data;
      renderAll();
      setFeedback("info", t.disconnectOk);
      ctx.toast(t.disconnectToast, "ok");
    } catch (err) {
      ctx.toast(t.disconnectFail(err?.message || err), "error");
    } finally {
      if (setRefs.btnDisconnect) setRefs.btnDisconnect.disabled = !status?.paired;
    }
  }

  // Subscribe to language & WS events
  if (typeof ctx.onLangChange === "function") {
    cleanups.push(
      ctx.onLangChange(() => {
        if (feedbackState) setFeedback(null, "");
        lastProjectedKey = "";
        if (status?.paired) projectOutcomeFromStatus(status);
        renderAll();
      })
    );
  }
  if (typeof ctx.onWsEvent === "function") {
    cleanups.push(ctx.onWsEvent("on_showroom_route", (data) => {
      ctx.setRouteSource?.(data?.route_kind);
      scheduleRefresh();
    }));
    cleanups.push(ctx.onWsEvent("on_user_stop_intent", scheduleRefresh));
    cleanups.push(ctx.onWsEvent("on_user_utterance", scheduleRefresh));
    cleanups.push(ctx.onWsEvent("on_state_change", scheduleRefresh));
  }

  // Initial render + poll
  renderAll();
  async function poll() {
    await refreshStatus();
    if (!destroyed) pollTimer = window.setTimeout(poll, POLL_INTERVAL_MS);
  }
  poll();

  return {
    destroy() {
      destroyed = true;
      statusController?.abort();
      if (pollTimer) {
        window.clearTimeout(pollTimer);
        pollTimer = null;
      }
      if (refreshTimer) {
        window.clearTimeout(refreshTimer);
        refreshTimer = null;
      }
      while (cleanups.length) {
        const fn = cleanups.pop();
        try {
          if (typeof fn === "function") fn();
        } catch {
          // ignore cleanup errors
        }
      }
      if (ctx.slots?.header_badge) ctx.slots.header_badge.textContent = "";
      if (ctx.slots?.side_panel) ctx.slots.side_panel.textContent = "";
      if (ctx.slots?.settings_tab) ctx.slots.settings_tab.textContent = "";
    },
  };
}

export async function mount(ctx) {
  if (activeInstance) {
    activeInstance.destroy();
    activeInstance = null;
  }
  activeInstance = createInstance(ctx);
}

export function unmount() {
  if (activeInstance) {
    activeInstance.destroy();
    activeInstance = null;
  }
}
