"""Configuration, runtime guards, mode A/B construction, and compose tests (B08, B20, B21, B22, B40)."""
from __future__ import annotations

import copy
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from ovs_agent.apps.showroom_director.app import ShowroomDirectorApp
from ovs_agent.apps.showroom_director.config import (
    parse_showroom_config,
    validate_dashboard_bind_security,
    validate_runtime_guards,
)
from ovs_agent.config import Config, load_config

REPO_ROOT = Path(__file__).resolve().parents[2]
DEPLOY_DIR = REPO_ROOT / "deploy" / "showroom"
DEFAULT_APP_CONFIG = (
    REPO_ROOT / "agent" / "ovs_agent" / "apps" / "showroom_director" / "config.yaml"
)


def _valid_raw_showroom() -> dict[str, Any]:
    return {
        "arm": {
            "base_url": "http://127.0.0.1:5000",
            "token_env": "REBOT_TRIGGER_TOKEN",
            "connect_timeout_s": 1.0,
            "request_timeout_s": 3.0,
            "azimuth_deg": 0,
        },
        "actions": {
            "dance": {"phrases": ["跳个舞", "跳舞"], "start": "好，看我跳。"},
            "lift": {"phrases": ["举起来", "抬起来"], "start": "好，看我的。"},
        },
        "stop_phrases": ["别跳了", "不要动了"],
        "replies": {
            "ARM_BUSY": "机械臂正忙。",
            "ARM_IN_TELEOP": "机械臂正在遥操作。",
            "ARM_OFFLINE": "机械臂离线。",
            "ARM_ESTOP": "机械臂已锁定。",
            "unknown": "机械臂暂时没有开始。",
        },
        "reachy": {
            "enabled": False,
            "base_url": "http://127.0.0.1:8000",
            "transport": "wired",
            "allow_daemon_restart": False,
        },
    }


def _valid_config(reachy_enabled: bool = False) -> Config:
    raw = _valid_raw_showroom()
    raw["reachy"]["enabled"] = reachy_enabled
    return Config(
        server_loop=False,
        tools_enabled=False,
        pipeline_mode="always_on",
        default_mode="showroom",
        metadata={"dashboard_port": 18000, "showroom": raw},
    )


# ── B08: OVS_AGENT_SERVER_LOOP=1 拒绝启动；LLM 工具列表中没有机械臂 ─────────

def test_B08_server_loop_env_refuses_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    """B08: OVS_AGENT_SERVER_LOOP=1 或 server_loop=True 时拒绝启动。"""
    monkeypatch.setenv("REBOT_TRIGGER_TOKEN", "test-trigger-tok")
    monkeypatch.setenv("OVS_AGENT_SERVER_LOOP", "1")
    monkeypatch.delenv("OVS_DEBUG_DASHBOARD_BIND", raising=False)
    cfg = _valid_config()
    with pytest.raises(ValueError, match="server-loop"):
        ShowroomDirectorApp(cfg)


def test_B08_yaml_server_loop_and_tools_enabled_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """B08: YAML server_loop=true 或 tools_enabled=true 均拒绝启动。"""
    monkeypatch.setenv("REBOT_TRIGGER_TOKEN", "test-trigger-tok")
    monkeypatch.setenv("OVS_AGENT_SERVER_LOOP", "0")
    cfg_sl = _valid_config()
    cfg_sl.server_loop = True
    with pytest.raises(ValueError, match="server_loop"):
        validate_runtime_guards(cfg_sl, env={"OVS_AGENT_SERVER_LOOP": ""})

    cfg_tools = _valid_config()
    cfg_tools.tools_enabled = True
    with pytest.raises(ValueError, match="tools_enabled"):
        ShowroomDirectorApp(cfg_tools)


def test_B08_no_arm_in_llm_tool_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """B08: ShowroomDirectorApp 的 LLM 工具列表为空，绝不包含机械臂工具。"""
    monkeypatch.setenv("REBOT_TRIGGER_TOKEN", "test-trigger-tok")
    monkeypatch.setenv("OVS_AGENT_SERVER_LOOP", "0")
    monkeypatch.setenv("OVS_CONTROL_API_KEY", "test-control-api-key")
    monkeypatch.delenv("OVS_DEBUG_DASHBOARD_BIND", raising=False)
    app = ShowroomDirectorApp(_valid_config())
    assert app.config.tools_enabled is False
    assert app.tool_registry.list_openai_tools() == []


# ── B20: YAML 校验每条失败路径 ────────────────────────────────────────────

def _mutate_and_expect_error(
    mutator,
    *,
    env: dict[str, str] | None = None,
    match: str | None = None,
) -> None:
    raw = _valid_raw_showroom()
    mutator(raw)
    eff_env = {"REBOT_TRIGGER_TOKEN": "tok-123"} if env is None else env
    with pytest.raises(ValueError, match=match):
        parse_showroom_config(raw, env=eff_env)


def test_B20_yaml_validation_all_failure_paths() -> None:
    """B20: 覆盖未知字段、空短语、动作间重复短语、非法 key、缺 token 等所有失败路径。"""
    # 1. showroom missing / not mapping
    with pytest.raises(ValueError, match="mapping"):
        parse_showroom_config(None, env={"REBOT_TRIGGER_TOKEN": "tok"})

    # 2. Unknown fields at every level
    _mutate_and_expect_error(lambda r: r.__setitem__("extra_top", 1), match="unknown field")
    _mutate_and_expect_error(lambda r: r["arm"].__setitem__("token", "leaked"), match="unknown field")
    _mutate_and_expect_error(
        lambda r: r["actions"]["dance"].__setitem__("extra", True), match="unknown field"
    )
    _mutate_and_expect_error(
        lambda r: r["replies"].__setitem__("EXTRA_CODE", "x"), match="unknown field"
    )
    _mutate_and_expect_error(
        lambda r: r["reachy"].__setitem__("unknown_opt", 1), match="unknown field"
    )

    # 3. Missing / blank token_env value is allowed (auth-free arm), while bad token_env name is rejected
    parsed_no_tok = parse_showroom_config(_valid_raw_showroom(), env={})
    assert parsed_no_tok.arm.token is None
    parsed_blank_tok = parse_showroom_config(_valid_raw_showroom(), env={"REBOT_TRIGGER_TOKEN": "   "})
    assert parsed_blank_tok.arm.token is None
    _mutate_and_expect_error(
        lambda r: r["arm"].__setitem__("token_env", "bad-var-name!"),
        match="environment variable name",
    )
    _mutate_and_expect_error(
        lambda r: r["arm"].__setitem__("token_env", "${REBOT_TRIGGER_TOKEN}"),
        match="environment variable name",
    )

    # 4. Invalid URL / embedded creds / bad timeouts / bad azimuth
    _mutate_and_expect_error(
        lambda r: r["arm"].__setitem__("base_url", "ftp://127.0.0.1:5000"), match="http"
    )
    _mutate_and_expect_error(
        lambda r: r["arm"].__setitem__("base_url", "http://user:pass@127.0.0.1:5000"),
        match="credentials",
    )
    _mutate_and_expect_error(
        lambda r: r["arm"].__setitem__("connect_timeout_s", 0), match="connect_timeout_s"
    )
    _mutate_and_expect_error(
        lambda r: r["arm"].__setitem__("request_timeout_s", -1), match="request_timeout_s"
    )
    _mutate_and_expect_error(
        lambda r: r["arm"].__setitem__("stop_timeout_s", 2.5), match="stop_timeout_s"
    )
    _mutate_and_expect_error(
        lambda r: r["arm"].__setitem__("azimuth_deg", 200), match="azimuth_deg"
    )

    # 5. Invalid action keys (contract §3: ^[a-z][a-z0-9_-]{0,31}$)
    for bad_key in ("Dance", "1dance", "跳个舞", "a" * 33, "bad key", ""):
        def _set_bad(r: dict[str, Any], k: str = bad_key) -> None:
            r["actions"][k] = {"phrases": ["新动作"], "start": "好。"}

        _mutate_and_expect_error(_set_bad, match="invalid action key")

    # 6. Empty actions / empty phrases / punctuation-only phrase / empty start
    _mutate_and_expect_error(lambda r: r.__setitem__("actions", {}), match="non-empty")
    _mutate_and_expect_error(
        lambda r: r["actions"]["dance"].__setitem__("phrases", []), match="non-empty"
    )
    _mutate_and_expect_error(
        lambda r: r["actions"]["dance"].__setitem__("phrases", ["  "]), match="empty"
    )
    _mutate_and_expect_error(
        lambda r: r["actions"]["dance"].__setitem__("phrases", ["！？。"]), match="empty"
    )
    _mutate_and_expect_error(
        lambda r: r["actions"]["dance"].__setitem__("start", "  "), match="start"
    )
    _mutate_and_expect_error(
        lambda r: r["actions"]["lift"].__setitem__("objects", "not-a-list"), match="objects"
    )
    _mutate_and_expect_error(
        lambda r: r["actions"]["lift"].__setitem__("objects", ["   "]), match="empty"
    )

    # 7. Duplicate phrases within same action silently dedupe (keep first);
    #    duplicates across actions are still rejected.
    raw_dedup = _valid_raw_showroom()
    raw_dedup["actions"]["dance"]["phrases"] = ["跳个舞", "跳個舞", "跳个舞~", "跳个舞！"]
    parsed_dedup = parse_showroom_config(raw_dedup, env={"REBOT_TRIGGER_TOKEN": "tok-123"})
    assert parsed_dedup.actions["dance"].phrases == ("跳个舞",)

    raw_ascii_dedup = _valid_raw_showroom()
    raw_ascii_dedup["actions"]["lift"]["phrases"] = ["举起来", "举+起=来$|^<>"]
    parsed_ascii = parse_showroom_config(raw_ascii_dedup, env={"REBOT_TRIGGER_TOKEN": "tok-123"})
    assert parsed_ascii.actions["lift"].phrases == ("举起来",)

    _mutate_and_expect_error(
        lambda r: r["actions"]["lift"]["phrases"].append("跳舞"),
        match="duplicate action phrase",
    )

    # 8. Stop phrases empty / duplicate / overlapping action phrase
    _mutate_and_expect_error(
        lambda r: r.__setitem__("stop_phrases", [""]), match="empty"
    )
    _mutate_and_expect_error(
        lambda r: r.__setitem__("stop_phrases", ["别跳了", "别跳了！"]), match="duplicate"
    )
    _mutate_and_expect_error(
        lambda r: r.__setitem__("stop_phrases", ["跳舞"]), match="duplicates action phrase"
    )

    # 9. Replies missing required key / empty string
    _mutate_and_expect_error(
        lambda r: r["replies"].pop("ARM_ESTOP"), match="missing required key"
    )
    _mutate_and_expect_error(
        lambda r: r["replies"].__setitem__("ARM_BUSY", ""), match="non-empty"
    )

    # 10. Reachy invalid transport / invalid bool / bad url / bad dialogue_enabled
    _mutate_and_expect_error(
        lambda r: r["reachy"].__setitem__("transport", "bluetooth"), match="wired.*wireless"
    )
    _mutate_and_expect_error(
        lambda r: r["reachy"].__setitem__("enabled", "maybe"), match="boolean"
    )
    _mutate_and_expect_error(
        lambda r: r.__setitem__("dialogue_enabled", "maybe"), match="boolean"
    )
    _mutate_and_expect_error(
        lambda r: r["replies"].__setitem__("action_only_hint", "   "), match="non-empty"
    )
    _mutate_and_expect_error(
        lambda r: r["reachy"].update({"enabled": True, "base_url": "not-a-url"}),
        match="http",
    )

    # 11. Token never appears in repr(ArmConfig)
    parsed = parse_showroom_config(_valid_raw_showroom(), env={"REBOT_TRIGGER_TOKEN": "SUPER-SECRET-TOKEN"})
    assert "SUPER-SECRET-TOKEN" not in repr(parsed)
    assert "SUPER-SECRET-TOKEN" not in repr(parsed.arm)

    # 12. YAML control_api_key forbidden
    cfg_bad_meta = _valid_config()
    cfg_bad_meta.metadata["control_api_key"] = "yaml-secret"
    with pytest.raises(ValueError, match="control_api_key"):
        validate_runtime_guards(cfg_bad_meta, env={"OVS_AGENT_SERVER_LOOP": "0"})


# ── B08b (Review A): 防自触发 —— 所有固定话术不得包含任何动作短语 ─────────

def test_B08b_anti_self_trigger_rejects_action_phrases_in_spoken_texts() -> None:
    """B08b: 开始语、提示语及全部 replies（含默认值）不得包含任何动作短语，违反则启动报错。"""
    # 1. Start text containing own action phrase (previously "好，我举起来。")
    _mutate_and_expect_error(
        lambda r: r["actions"]["lift"].__setitem__("start", "好，我举起来。"),
        match="self-trigger",
    )
    # 2. Start text containing traditional/punctuated variant of action phrase
    _mutate_and_expect_error(
        lambda r: r["actions"]["lift"].__setitem__("start", "好，我舉起來！"),
        match="self-trigger",
    )
    # 3. Start text containing ANOTHER action's phrase
    _mutate_and_expect_error(
        lambda r: r["actions"]["dance"].__setitem__("start", "好，先抬起来看看。"),
        match="self-trigger",
    )
    # 4. action_only_hint containing action phrase (previously "我可以跳舞，也可以举起来...")
    _mutate_and_expect_error(
        lambda r: r["replies"].__setitem__(
            "action_only_hint", "我可以跳舞，也可以举起来，直接跟我说就行。"
        ),
        match="self-trigger",
    )
    # 5. Any required/optional reply containing an action phrase
    for reply_key, bad_text in [
        ("ARM_BUSY", "机械臂正在跳舞，请稍等。"),
        ("ARM_IN_TELEOP", "遥操作中，不能举起来。"),
        ("ARM_OFFLINE", "离线了，没法抬起来。"),
        ("ARM_ESTOP", "急停了，先别跳个舞。"),
        ("unknown", "暂时不能跳舞。"),
        ("llm_unavailable", "你可以让我跳舞。"),
        ("stop_failed", "跳舞没能停下来，请按急停。"),
    ]:
        _mutate_and_expect_error(
            lambda r, k=reply_key, t=bad_text: r["replies"].__setitem__(k, t),
            match="self-trigger",
        )
    # 6. Default reply colliding with a custom action phrase ("故障" in DEFAULT_REPLIES["ARM_FAULT"])
    _mutate_and_expect_error(
        lambda r: r["actions"].__setitem__(
            "wave", {"phrases": ["故障"], "start": "好的。"}
        ),
        match="self-trigger",
    )
    # 7. Clean defaults pass and have expected safe wording
    parsed = parse_showroom_config(_valid_raw_showroom(), env={"REBOT_TRIGGER_TOKEN": "tok"})
    assert parsed.actions["lift"].start == "好，看我的。"
    assert parsed.replies.action_only_hint == "想看表演，请照着提示牌上的话跟我说。"

    # 8. Bilingual EN + ZH anti-self-trigger checks (both replies and replies_zh checked)
    def _set_bilingual(r):
        r["replies"] = {
            "ARM_BUSY": "The arm is busy right now. Please try again shortly.",
            "ARM_IN_TELEOP": "The arm is in teleoperation mode. Switch back to standby first.",
            "ARM_OFFLINE": "The arm is offline right now and cannot run demos.",
            "ARM_ESTOP": "The arm is locked. Please have staff check safety before unlocking.",
            "unknown": "The arm did not begin that motion. Please try again later.",
        }
        r["replies_zh"] = {
            "ARM_BUSY": "机械臂正在忙，请稍等一下。",
            "ARM_IN_TELEOP": "机械臂正在遥操作模式中，请先切回待机。",
            "ARM_OFFLINE": "机械臂目前离线，暂时无法演示。",
            "ARM_ESTOP": "机械臂已锁定，请工作人员现场确认安全后再解除。",
            "unknown": "机械臂暂时没有开始动作，请稍后再试。",
        }
        r["actions"]["dance"]["start"] = "Watch me go."
        r["actions"]["lift"]["start"] = "Here we go."

    def _en_collide(r):
        _set_bilingual(r)
        r["actions"]["wave"] = {"phrases": ["standby"], "start": "Look here."}

    def _zh_collide(r):
        _set_bilingual(r)
        r["actions"]["wave"] = {"phrases": ["待机"], "start": "Look here."}

    _mutate_and_expect_error(_en_collide, match="self-trigger")
    _mutate_and_expect_error(_zh_collide, match="self-trigger")


def test_B16_non_loopback_bind_requires_control_api_key() -> None:
    """B16 & password-setup auth: 未设 OVS_CONTROL_API_KEY 允许进入首次设密保护态，显式设置时仍拒绝占位符与纯逗号。"""
    for host in ("0.0.0.0", "::", "192.168.1.50", "example.local"):
        # Unset/empty enters browser password-setup protected mode (all API/WS 401)
        validate_dashboard_bind_security(env={"OVS_DEBUG_DASHBOARD_BIND": host})
        # With real key set -> allowed
        validate_dashboard_bind_security(
            env={"OVS_DEBUG_DASHBOARD_BIND": host, "OVS_CONTROL_API_KEY": "k-1"}
        )

    for loopback in ("127.0.0.1", "::1", "[::1]", "localhost", ""):
        validate_dashboard_bind_security(env={"OVS_DEBUG_DASHBOARD_BIND": loopback})
        validate_dashboard_bind_security(
            env={"OVS_DEBUG_DASHBOARD_BIND": loopback, "OVS_CONTROL_API_KEY": "k-loopback"}
        )


def test_B20_v18_placeholder_secrets_rejected_without_echoing_value() -> None:
    """B20/B16 (v1-8 三): 以 replace-with- 开头的 REBOT_TRIGGER_TOKEN 及非回环 OVS_CONTROL_API_KEY 拒绝启动且不回显密钥值。"""
    # 1. REBOT_TRIGGER_TOKEN starting with replace-with- (any case) -> rejected, value never echoed!
    for bad_token in ("replace-with-arm-trigger-token", "REPLACE-WITH-SECRET-999"):
        with pytest.raises(ValueError, match="placeholder") as exc_info:
            parse_showroom_config(_valid_raw_showroom(), env={"REBOT_TRIGGER_TOKEN": bad_token})
        assert bad_token not in str(exc_info.value)

    # 2. Non-loopback bind + OVS_CONTROL_API_KEY starting with replace-with- -> rejected, value never echoed!
    bad_key = "replace-with-director-control-api-key"
    for host in ("0.0.0.0", "::", "192.168.1.50"):
        with pytest.raises(ValueError, match="placeholder") as exc_info:
            validate_dashboard_bind_security(
                env={"OVS_DEBUG_DASHBOARD_BIND": host, "OVS_CONTROL_API_KEY": bad_key}
            )
        assert bad_key not in str(exc_info.value)

    # 3. Loopback bind ALSO rejects placeholder control key (P1 #8: placeholders always refused).
    with pytest.raises(ValueError, match="placeholder") as exc_loop:
        validate_dashboard_bind_security(
            env={"OVS_DEBUG_DASHBOARD_BIND": "127.0.0.1", "OVS_CONTROL_API_KEY": bad_key}
        )
    assert bad_key not in str(exc_loop.value)


# ── B21 & B22: A/B 配置完整构造应用 + 形态 A 零次 Reachy 请求 ─────────────

@pytest.mark.parametrize(
    "config_path,expect_reachy,expect_transport",
    [
        (DEFAULT_APP_CONFIG, False, "wired"),
        (DEPLOY_DIR / "mode-a.yaml", False, "wired"),
        (DEPLOY_DIR / "mode-b1.yaml", True, "wireless"),
        (DEPLOY_DIR / "mode-b2.yaml", True, "wired"),
    ],
)
def test_B22_all_scenario_configs_construct_app(
    monkeypatch: pytest.MonkeyPatch,
    config_path: Path,
    expect_reachy: bool,
    expect_transport: str,
) -> None:
    """B22: 默认配置与 A/B1/B2 三份场景配置均能完整加载并构造 ShowroomDirectorApp。"""
    monkeypatch.setenv("REBOT_TRIGGER_TOKEN", "placeholder-token")
    monkeypatch.setenv("OVS_AGENT_SERVER_LOOP", "0")
    monkeypatch.setenv("OVS_DEBUG_DASHBOARD_BIND", "127.0.0.1")
    monkeypatch.setenv("OVS_CONTROL_API_KEY", "test-control-api-key")
    monkeypatch.setenv("WAKEWORD_BACKEND", "disabled")
    monkeypatch.setenv("AUDIO_INPUT_DEVICE", "reSpeaker-test-in")
    monkeypatch.setenv("AUDIO_OUTPUT_DEVICE", "usb-speaker-test-out")

    from ovs_agent.llm.noop import NoopLLM
    from ovs_agent.plugins.llm_availability import LLMAvailabilityPlugin

    cfg = load_config(config_path)
    assert cfg.audio_input_device == "reSpeaker-test-in"
    assert cfg.audio_output_device == "usb-speaker-test-out"
    app = ShowroomDirectorApp(cfg)
    assert app.showroom_config.dialogue_enabled is False
    assert isinstance(app.llm, NoopLLM)
    assert app.config.llm_availability_enabled is False
    assert not any(isinstance(p, LLMAvailabilityPlugin) for p in app.plugins)
    assert app.showroom_config.reachy.enabled is expect_reachy
    assert app.showroom_config.reachy.transport == expect_transport
    assert (app.reachy_plugin is not None) is expect_reachy
    assert app.modes.get("showroom") is not None
    assert app.tool_registry.list_openai_tools() == []
    assert app.showroom_config.actions["lift"].start == "Here we go."
    assert app.showroom_config.replies.action_only_hint == "To see a demo, try one of the phrases on the sign."
    assert app.showroom_config.replies_zh is not None
    assert app.showroom_config.replies_zh.action_only_hint == "想看表演，请照着提示牌上的话跟我说。"
    assert app.showroom_config.reply_text("ARM_BUSY", utterance="please dance") == app.showroom_config.replies.ARM_BUSY
    assert app.showroom_config.reply_text("ARM_BUSY", utterance="跳舞") == app.showroom_config.replies_zh.ARM_BUSY
    assert app.showroom_config.reply_text("stop_failed", utterance=None) == app.showroom_config.replies.stop_failed
    assert "red physical emergency button" in app.showroom_config.replies.stop_failed.lower()
    assert app.config.slv_config["asr_language"] == "auto"
    assert app.config.slv_config["tts_language"] == "auto"
    assert app.config.metadata["wakeword"]["phrases"] == ["HELLO ROBOT", "你好小智"]
    assert isinstance(app.config.sleep_timeout_s, float)
    assert 10.0 <= float(app.config.sleep_timeout_s) <= 120.0
    assert str(app.config.energy_gate_enabled).lower() == "true"
    assert 0.005 <= float(app.config.energy_gate_open_rms) <= 0.20
    assert 0.005 <= float(app.config.metadata["wakeword"]["min_rms"]) <= 0.20

    # Contract v1.1: stop holds pose in place (no homing on stop), so no reply may claim "回到原位".
    replies_dump = repr(app.showroom_config.replies)
    assert "原位" not in replies_dump
    assert "回零" not in replies_dump


@pytest.mark.asyncio
async def test_B21_mode_a_zero_reachy_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    """B21: 形态 A（reachy.enabled=false）在唤醒、状态切换、动作与停止期间零次 Reachy 请求。"""
    from aiohttp import web

    reachy_hits: list[str] = []

    async def _any_reachy(request: web.Request) -> web.Response:
        reachy_hits.append(f"{request.method} {request.path}")
        return web.json_response({"ok": True})

    arm_hits: list[str] = []

    async def _arm_trigger(request: web.Request) -> web.Response:
        arm_hits.append("trigger")
        return web.json_response(
            {"run_id": "run-a", "status": "running", "expected_duration_s": 5.0, "deduplicated": False},
            status=202,
        )

    async def _arm_stop(request: web.Request) -> web.Response:
        arm_hits.append("stop")
        return web.json_response({"ok": True})

    reachy_web = web.Application()
    reachy_web.router.add_route("*", "/{tail:.*}", _any_reachy)
    reachy_runner = web.AppRunner(reachy_web)
    await reachy_runner.setup()
    reachy_site = web.TCPSite(reachy_runner, "127.0.0.1", 0)
    await reachy_site.start()
    reachy_port = reachy_site._server.sockets[0].getsockname()[1]

    arm_web = web.Application()
    arm_web.router.add_post("/api/trigger", _arm_trigger)
    arm_web.router.add_post("/api/actions/stop", _arm_stop)
    arm_runner = web.AppRunner(arm_web)
    await arm_runner.setup()
    arm_site = web.TCPSite(arm_runner, "127.0.0.1", 0)
    await arm_site.start()
    arm_port = arm_site._server.sockets[0].getsockname()[1]

    try:
        monkeypatch.setenv("REBOT_TRIGGER_TOKEN", "mode-a-tok")
        monkeypatch.setenv("REBOT_BASE_URL", f"http://127.0.0.1:{arm_port}")
        monkeypatch.setenv("REACHY_BASE_URL", f"http://127.0.0.1:{reachy_port}")
        monkeypatch.setenv("OVS_AGENT_SERVER_LOOP", "0")
        monkeypatch.setenv("OVS_DEBUG_DASHBOARD_BIND", "127.0.0.1")
        monkeypatch.setenv("OVS_CONTROL_API_KEY", "test-control-api-key")
        monkeypatch.setenv("WAKEWORD_BACKEND", "disabled")

        cfg = load_config(DEPLOY_DIR / "mode-a.yaml")
        app = ShowroomDirectorApp(cfg)
        assert app.reachy_plugin is None

        await app.broadcast("on_wake", {"source": "test"})
        for st in ("listening", "thinking", "speaking", "idle"):
            await app.broadcast("on_state_change", {"state": st, "prev": "idle"})
        res = await app.showroom_service.trigger("dance", speak=False)
        assert res.started is True
        stop_res = await app.showroom_service.stop(cancel_dialogue=False)
        assert stop_res.ok is True
        await app.showroom_service.close()

        assert arm_hits == ["trigger", "stop"]
        assert reachy_hits == []
    finally:
        await reachy_runner.cleanup()
        await arm_runner.cleanup()


# ── B40: 两档 compose config 校验通过；J4012+B2 无 edge-llm；RK3576 为 rk3576-default、无 edge-llm ──

def test_B40_compose_files_valid_j4012_and_rk3576(monkeypatch: pytest.MonkeyPatch) -> None:
    """B40 (v1.3): J4012 与 RK3576 两档 compose 均通过 config 校验；均无 edge-llm，默认 B2 + 仅动作模式。"""
    from ovs_agent.llm.noop import NoopLLM

    j4012_path = DEPLOY_DIR / "docker-compose.j4012.yml"
    rk_base_path = REPO_ROOT / "deploy" / "docker-compose.rk.yml"
    rk3576_override_path = DEPLOY_DIR / "docker-compose.rk3576.yml"
    r2100_removed_path = DEPLOY_DIR / "docker-compose.r2100.yml"
    env_example = DEPLOY_DIR / ".env.example"

    assert j4012_path.is_file()
    assert rk_base_path.is_file()
    assert rk3576_override_path.is_file()
    assert not r2100_removed_path.exists(), "R2100 compose must be removed per contract v1.2+"
    assert env_example.is_file()

    # No residual R2100 references anywhere in deploy/showroom/ (Review B.7).
    for p in DEPLOY_DIR.iterdir():
        if p.is_file():
            assert "r2100" not in p.read_text(encoding="utf-8").lower(), (
                f"residual R2100 mention in {p}"
            )

    j4012_raw = yaml.safe_load(j4012_path.read_text(encoding="utf-8"))
    rk3576_raw = yaml.safe_load(rk3576_override_path.read_text(encoding="utf-8"))
    force_acc = j4012_raw["services"]["speech"]["environment"].get("OVS_ASR_FORCE_ACCUMULATE")
    assert isinstance(force_acc, str) and force_acc.startswith("${OVS_ASR_FORCE_ACCUMULATE")

    # J4012 (v1.5 first-field default): NO edge-llm service, B2 + action-only default,
    # OVS_AUTO_DOWNLOAD_ARTIFACTS defaults to 1, director has local build:.
    j4012_services = j4012_raw["services"]
    assert set(j4012_services.keys()) == {"profile-init", "speech", "director"}
    assert "llm" not in j4012_services
    assert all("edge-llm-chat-service" not in str(v) for v in j4012_services.values())
    assert j4012_services["speech"]["environment"]["OVS_AUTO_DOWNLOAD_ARTIFACTS"] == "${OVS_AUTO_DOWNLOAD_ARTIFACTS:-1}"
    assert "build" in j4012_services["director"]
    assert j4012_services["director"]["environment"]["OVS_AGENT_SERVER_LOOP"] == "0"
    assert j4012_services["director"]["environment"]["DIALOGUE_ENABLED"] == "${DIALOGUE_ENABLED:-false}"
    assert j4012_services["director"]["environment"]["LLM_BACKEND"] == "${LLM_BACKEND:-noop}"
    assert "/dev/bus/usb:/dev/bus/usb" in j4012_services["director"]["devices"]
    assert "/sys/bus/usb:/sys/bus/usb:ro" in j4012_services["director"]["volumes"]
    assert any("mode-b2.yaml" in str(x) for x in j4012_services["director"]["command"])

    # RK3576 override: NO local edge-llm / minicpm5 service; B2 + action-only default; build: present.
    rk_services = rk3576_raw["services"]
    assert "llm" not in rk_services
    assert all("edge-llm" not in str(v) and "minicpm5" not in str(v) for v in rk_services.values())
    assert "build" in rk_services["director"]
    assert rk_services["director"]["environment"]["OVS_AGENT_SERVER_LOOP"] == "0"
    assert rk_services["director"]["environment"]["DIALOGUE_ENABLED"] == "${DIALOGUE_ENABLED:-false}"
    assert rk_services["director"]["environment"]["LLM_BACKEND"] == "${LLM_BACKEND:-noop}"
    assert rk_services["director"]["environment"]["LLM_BASE_URL"] == "${LLM_BASE_URL:-}"
    assert any("mode-b2.yaml" in str(x) for x in rk_services["director"]["command"])

    # Verify action-only default (no LLM configured) constructs cleanly!
    monkeypatch.setenv("REBOT_TRIGGER_TOKEN", "showroom-tok")
    monkeypatch.setenv("OVS_AGENT_SERVER_LOOP", "0")
    monkeypatch.setenv("OVS_DEBUG_DASHBOARD_BIND", "127.0.0.1")
    monkeypatch.setenv("OVS_CONTROL_API_KEY", "test-control-api-key")
    monkeypatch.setenv("WAKEWORD_BACKEND", "disabled")
    monkeypatch.setenv("LLM_BASE_URL", "")
    monkeypatch.setenv("LLM_API_KEY", "")
    cfg_no_llm = load_config(DEPLOY_DIR / "mode-b2.yaml")
    app_no_llm = ShowroomDirectorApp(cfg_no_llm)
    assert app_no_llm.showroom_config.dialogue_enabled is False
    assert isinstance(app_no_llm.llm, NoopLLM)
    assert app_no_llm.config.llm_availability_enabled is False

    # Verify docker compose config passes for BOTH templates x ALL 3 modes (6 combos).
    docker_bin = shutil.which("docker")
    if docker_bin is not None:
        import os

        for mode_file in ("mode-a.yaml", "mode-b1.yaml", "mode-b2.yaml"):
            env_override = dict(os.environ, SHOWROOM_CONFIG=mode_file)
            j_q = subprocess.run(
                [docker_bin, "compose", "-f", str(j4012_path), "--env-file", str(env_example), "config", "-q"],
                capture_output=True,
                text=True,
                env=env_override,
                check=False,
            )
            assert j_q.returncode == 0, f"j4012 {mode_file} config -q failed: {j_q.stderr}"

            rk_q = subprocess.run(
                [
                    docker_bin,
                    "compose",
                    "-f",
                    str(rk_base_path),
                    "-f",
                    str(rk3576_override_path),
                    "--env-file",
                    str(env_example),
                    "config",
                    "-q",
                ],
                capture_output=True,
                text=True,
                env=env_override,
                check=False,
            )
            assert rk_q.returncode == 0, f"rk3576 {mode_file} config -q failed: {rk_q.stderr}"

        j_cmd = [docker_bin, "compose", "-f", str(j4012_path), "--env-file", str(env_example), "config"]
        j_proc = subprocess.run(j_cmd, capture_output=True, text=True, check=False)
        assert j_proc.returncode == 0, f"{j_cmd} failed: {j_proc.stderr}"
        j_merged = yaml.safe_load(j_proc.stdout)
        assert set(j_merged["services"].keys()) == {"profile-init", "speech", "director"}
        assert j_merged["services"]["speech"]["environment"]["OVS_AUTO_DOWNLOAD_ARTIFACTS"] == "1"
        assert Path(j_merged["services"]["director"]["build"]["context"]).resolve() == REPO_ROOT.resolve()
        assert j_merged["services"]["director"]["build"]["dockerfile"] == "deploy/docker/Dockerfile.rk.agent"

        rk_cmd = [
            docker_bin,
            "compose",
            "-f",
            str(rk_base_path),
            "-f",
            str(rk3576_override_path),
            "--env-file",
            str(env_example),
            "config",
        ]
        rk_proc = subprocess.run(rk_cmd, capture_output=True, text=True, check=False)
        assert rk_proc.returncode == 0, f"{rk_cmd} failed: {rk_proc.stderr}"
        merged = yaml.safe_load(rk_proc.stdout)
        merged_services = merged["services"]
        assert set(merged_services.keys()) == {"speech", "director"}
        speech = merged_services["speech"]
        assert "rk-20261209-asrfix" in speech["image"]
        assert "rk-20260803b" not in speech["image"]
        assert speech["environment"]["OVS_PROFILE_DEFAULT"] == "rk3576-default"
        assert int(speech["mem_limit"]) == 5000 * 1024 * 1024
        director = merged_services["director"]
        assert Path(director["build"]["context"]).resolve() == REPO_ROOT.resolve()
        assert director["build"]["dockerfile"] == "deploy/docker/Dockerfile.rk.agent"
        assert director["environment"]["DIALOGUE_ENABLED"] == "false"
        assert director["environment"]["LLM_BACKEND"] == "noop"
        assert director["environment"]["LLM_BASE_URL"] == ""
        config_mount = next(v for v in director["volumes"] if v["target"] == "/opt/voice/config")
        assert Path(config_mount["source"]).resolve() == DEPLOY_DIR.resolve()


@pytest.mark.asyncio
async def test_on_raw_asr_partial_joins_english_and_chinese_segments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Item 3: real _on_raw_asr_partial joins English with a space and Chinese without."""
    monkeypatch.setenv("REBOT_TRIGGER_TOKEN", "test-trigger-tok")
    monkeypatch.setenv("OVS_AGENT_SERVER_LOOP", "0")
    monkeypatch.setenv("OVS_CONTROL_API_KEY", "test-control-api-key")
    monkeypatch.delenv("OVS_DEBUG_DASHBOARD_BIND", raising=False)

    raw = _valid_raw_showroom()
    raw["actions"] = {
        "dance": {"phrases": ["dance", "跳舞"], "start": "Watch me go."},
    }
    raw["replies"] = {
        "ARM_BUSY": "The arm is busy right now.",
        "ARM_IN_TELEOP": "The arm is in teleoperation mode.",
        "ARM_OFFLINE": "The arm is offline.",
        "ARM_ESTOP": "The arm is locked.",
        "unknown": "Could not start the motion.",
    }
    cfg = Config(
        server_loop=False,
        tools_enabled=False,
        pipeline_mode="always_on",
        default_mode="showroom",
        metadata={"dashboard_port": 18000, "showroom": raw},
    )
    app = ShowroomDirectorApp(cfg)
    dispatched: list[tuple[str, str]] = []

    class _SpyService:
        def dispatch_early_stop(self, text: str, source: str = "") -> Any:
            import asyncio

            dispatched.append((text, source))
            return asyncio.create_task(asyncio.sleep(0))

        def is_stop_failed_alert_playing(self) -> bool:
            return False

        def cancel_dialogue_best_effort(self) -> None:
            pass

    app.showroom_service = _SpyService()
    app._llm_turn_task = None
    try:
        cases = [
            ("do not", "dance", "do not dance"),
            ("please", "stop", "stop"),
            ("hold", "on", "hold on"),
            ("no", "more", "no more"),
            ("不要", "跳舞", "不要跳舞"),
        ]
        for pending, partial, expected_joined in cases:
            dispatched.clear()
            app._pending_asr_utterance_text = pending
            handled = await app._on_raw_asr_partial(partial)
            assert handled is True, f"pending={pending!r}, partial={partial!r} missed STOP"
            assert dispatched == [(expected_joined, "partial_stop")]
    finally:
        await app.catalog_sync.stop()


def test_default_replies_zh_complete_and_eager_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Item 4: DEFAULT_REPLIES_ZH has all 15 keys; EN-only YAML serves full ZH bundle & validates both."""
    from dataclasses import fields as dataclass_fields

    from ovs_agent.apps.showroom_director.catalog import build_catalog_snapshot
    from ovs_agent.apps.showroom_director.config import (
        DEFAULT_REPLIES_ZH,
        RepliesConfig,
    )

    expected_keys = {f.name for f in dataclass_fields(RepliesConfig)}
    assert expected_keys == set(DEFAULT_REPLIES_ZH.keys())
    assert len(expected_keys) == 16

    # English-only replies YAML: Chinese utterances get all 15 keys without TypeError.
    monkeypatch.setenv("REBOT_TRIGGER_TOKEN", "test-trigger-tok")
    en_required_replies = {
        "ARM_BUSY": "Busy right now.",
        "ARM_IN_TELEOP": "In teleoperation mode.",
        "ARM_OFFLINE": "Arm is offline.",
        "ARM_ESTOP": "Arm is locked.",
        "unknown": "Could not start.",
    }
    raw = {
        "arm": {"base_url": "http://127.0.0.1:5000", "token_env": "REBOT_TRIGGER_TOKEN"},
        "actions": {"dance": {"phrases": ["dance", "跳舞"], "start": "Watch me go."}},
        "stop_phrases": [],
        "replies": en_required_replies,
    }
    sc = parse_showroom_config(raw, wake_phrases=("HELLO ROBOT", "你好小智"))
    assert sc.replies_zh is not None
    assert sc.replies_en is not None
    for key in ("ARM_BUSY", "ARM_IN_TELEOP", "ARM_OFFLINE", "ARM_ESTOP", "unknown", "stop_failed"):
        zh_text = sc.reply_text(key, utterance="停下")
        assert isinstance(zh_text, str) and zh_text.strip()
        assert any("\u4e00" <= ch <= "\u9fff" for ch in zh_text), f"{key}={zh_text!r} not Chinese"
    assert sc.reply_text("ARM_BUSY", utterance="please dance") == "Busy right now."
    # Eagerly built: same object identity across calls (no runtime construction).
    assert sc.replies_for_utterance("停下") is sc.replies_zh
    assert sc.replies_for_utterance("please dance") is sc.replies_en

    # Startup validation rejects action phrase colliding with eager EN or ZH defaults.
    raw_zh_collision = {
        "arm": {"base_url": "http://127.0.0.1:5000", "token_env": "REBOT_TRIGGER_TOKEN"},
        "actions": {"demo": {"phrases": ["机械臂正在忙"], "start": "Watch me go."}},
        "stop_phrases": [],
        "replies": en_required_replies,
    }
    with pytest.raises(ValueError, match="replies_zh\\.ARM_BUSY"):
        parse_showroom_config(raw_zh_collision, wake_phrases=("HELLO ROBOT",))

    # Catalog self-trigger check also rejects action phrase colliding with eager replies_zh.
    snap = build_catalog_snapshot(
        sc,
        {
            "revision": "rev-1",
            "actions": [
                {
                    "key": "busy_act",
                    "invocation": {"phrases": ["机械臂正在忙"], "start": "Watch me go.", "objects": []},
                }
            ],
        },
        wake_phrases=("HELLO ROBOT", "你好小智"),
    )
    assert "busy_act" not in snap.actions
    assert "replies_zh.ARM_BUSY" in dict(snap.rejected).get("busy_act", "")

    # Chinese-only replies YAML still eagerly builds & validates DEFAULT_REPLIES_EN.
    zh_required_replies = {
        "ARM_BUSY": "机械臂正忙。",
        "ARM_IN_TELEOP": "机械臂正在遥操作。",
        "ARM_OFFLINE": "机械臂离线。",
        "ARM_ESTOP": "机械臂已锁定。",
        "unknown": "暂时无法启动。",
    }
    raw_en_collision = {
        "arm": {"base_url": "http://127.0.0.1:5000", "token_env": "REBOT_TRIGGER_TOKEN"},
        "actions": {"demo": {"phrases": ["the arm is busy right now"], "start": "好，开始。"}},
        "stop_phrases": [],
        "replies": zh_required_replies,
    }
    with pytest.raises(ValueError, match="replies_en\\.ARM_BUSY"):
        parse_showroom_config(raw_en_collision, wake_phrases=("HELLO ROBOT", "你好小智"))


def test_showroom_kws_fallback_bad_env_good_and_missing_assets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Item 5: bad persisted falls back untouched; bad .env exits naming word; missing assets raise RuntimeError."""
    import json
    import logging

    from ovs_agent.apps.showroom_director import app as app_mod
    from ovs_agent.kws.compiler import CompiledKeywords

    monkeypatch.setenv("REBOT_TRIGGER_TOKEN", "test-trigger-tok")
    monkeypatch.setenv("OVS_AGENT_SERVER_LOOP", "0")
    monkeypatch.setenv("OVS_CONTROL_API_KEY", "test-control-api-key")
    monkeypatch.delenv("OVS_DEBUG_DASHBOARD_BIND", raising=False)

    from ovs_agent.wake_sources.asr_wake import AsrWakeSource

    def _make_wake_cfg(
        state_path: Path,
        phrases: list[str],
        *,
        backend: str = "asr",
    ) -> Config:
        raw = _valid_raw_showroom()
        raw["actions"] = {"dance": {"phrases": ["dance", "跳舞"], "start": "Watch me go."}}
        raw["replies"] = {
            "ARM_BUSY": "Busy right now.",
            "ARM_IN_TELEOP": "In teleoperation mode.",
            "ARM_OFFLINE": "Arm is offline.",
            "ARM_ESTOP": "Arm is locked.",
            "unknown": "Could not start.",
        }
        return Config(
            server_loop=False,
            tools_enabled=False,
            pipeline_mode="wake_word",
            wake_sources=[],
            wake_phrases=[],
            default_mode="showroom",
            metadata={
                "dashboard_port": 18000,
                "showroom": raw,
                "wakeword": {
                    "backend": backend,
                    "model_name": "Qwen3-ASR-0.6B",
                    "phrases": phrases,
                    "state_path": str(state_path),
                    "min_rms": "0.055",
                    "silence_ms": "450",
                    "max_speech_ms": "3000",
                    "cooldown_s": "2.0",
                },
            },
        )

    # 1) Invalid persisted wakeword.json -> WARNING + fallback to YAML phrases + file untouched.
    state_file = tmp_path / "wakeword.json"
    original_content = json.dumps({"phrases": ["X" * 300]}, ensure_ascii=False)
    state_file.write_text(original_content, encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="ovs_agent.apps.showroom_director.app"):
        app_fb = ShowroomDirectorApp(_make_wake_cfg(state_file, ["HELLO ROBOT", "你好小智"]))
    assert state_file.read_text(encoding="utf-8") == original_content
    assert "falling back" in caplog.text
    assert app_fb.config.wake_phrases == ["HELLO ROBOT", "你好小智"]
    wake_plugin = next(p for p in app_fb.plugins if isinstance(p, AsrWakeSource))
    assert wake_plugin.phrases == ("HELLO ROBOT", "你好小智")
    assert wake_plugin.status()["backend"] == "asr"
    assert wake_plugin.status()["model_name"] == "Qwen3-ASR-0.6B"
    assert wake_plugin.status()["language_profile"] == "multilingual"
    # Router received effective wake phrases (strips "HELLO ROBOT" prefix).
    assert app_fb.showroom_router.route("HELLO ROBOT dance").kind.value == "action"

    # 2) Valid persisted wakeword.json overrides YAML default phrases.
    state_file.write_text(json.dumps({"phrases": ["HEY REACHY"]}, ensure_ascii=False), encoding="utf-8")
    app_persisted = ShowroomDirectorApp(_make_wake_cfg(state_file, ["HELLO ROBOT", "你好小智"]))
    persisted_plugin = next(p for p in app_persisted.plugins if isinstance(p, AsrWakeSource))
    assert persisted_plugin.phrases == ("HEY REACHY",)
    assert app_persisted.showroom_router.route("HEY REACHY dance").kind.value == "action"

    # 3) Legacy backend="sherpa_onnx" warns deprecation and falls back to AsrWakeSource.
    missing_state = tmp_path / "no-state.json"
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="ovs_agent.apps.showroom_director.app"):
        app_legacy = ShowroomDirectorApp(
            _make_wake_cfg(missing_state, ["HEY REACHY", "你好小智"], backend="sherpa_onnx")
        )
    assert "deprecated" in caplog.text
    assert any(isinstance(p, AsrWakeSource) for p in app_legacy.plugins)

    # 4) Explicit backend="disabled" mounts NO AsrWakeSource.
    app_disabled = ShowroomDirectorApp(
        _make_wake_cfg(missing_state, ["HELLO ROBOT", "你好小智"], backend="disabled")
    )
    assert not any(isinstance(p, AsrWakeSource) for p in app_disabled.plugins)


@pytest.mark.asyncio
async def test_showroom_asr_language_locking_replies_and_slv_payload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import re
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from ovs_agent.apps.showroom_director.config import parse_showroom_config
    from ovs_agent.apps.showroom_director.mode import ShowroomMode
    from ovs_agent.apps.showroom_director.router import ShowroomRouter
    from ovs_agent.slv_client import SLVClient

    cjk_re = re.compile(r"[\u4e00-\u9fff]")
    raw = _valid_raw_showroom()
    raw["primary_language"] = "zh"
    raw["dialogue_enabled"] = False
    raw["actions"] = {"dance": {"phrases": ["dance", "跳舞"], "start": "Watch me go."}}
    raw["replies"] = {
        "ARM_BUSY": "The arm is busy right now.",
        "ARM_IN_TELEOP": "The arm is in teleoperation mode.",
        "ARM_OFFLINE": "The arm is offline right now.",
        "ARM_ESTOP": "The arm is locked.",
        "action_only_hint": "To see a demo, try one of the phrases on the sign.",
        "unknown": "The arm did not begin that motion.",
    }
    raw["replies_zh"] = {
        "ARM_BUSY": "机械臂正在忙，请稍等一下。",
        "ARM_IN_TELEOP": "机械臂正在遥操作模式中。",
        "ARM_OFFLINE": "机械臂目前离线。",
        "ARM_ESTOP": "机械臂已锁定。",
        "action_only_hint": "想看表演，请照着提示牌上的话跟我说。",
        "unknown": "机械臂暂时没有开始动作。",
    }
    sr_cfg = parse_showroom_config(raw)

    # 1) asr_language == "en": SLVClient sends language="en", and Chinese noise replies strictly in English.
    slv = SLVClient("ws://127.0.0.1:8621/v2v/stream", config={"asr_language": "en", "sample_rate": 16000})
    payload = slv._session_update_payload()
    assert payload["session"]["audio"]["input"]["transcription"]["language"] == "en"

    en_direct = sr_cfg.reply_text("action_only_hint", utterance="四閪人。", locked_language="en")
    assert not cjk_re.search(en_direct)
    assert "demo" in en_direct.lower()

    # Empty utterance with locked_language="en" must also ignore primary_language="zh".
    assert not cjk_re.search(sr_cfg.reply_text("ARM_OFFLINE", utterance=None, locked_language="en"))

    async def _run_mode(asr_lang: str, utterance: str) -> str:
        spoken: list[str] = []
        service = SimpleNamespace(
            record_asr=lambda *a, **k: None,
            record_route=lambda *a, **k: None,
            record_spoken_text=lambda *a, **k: None,
            clear_active_early_stop=lambda: None,
            is_own_tts_echo=lambda _t: False,
        )
        mode = ShowroomMode(
            ShowroomRouter(sr_cfg.actions, stop_phrases=sr_cfg.stop_phrases),
            service,  # type: ignore[arg-type]
            sr_cfg,
        )
        ctx = SimpleNamespace(
            config=SimpleNamespace(slv_config={"asr_language": asr_lang}),
            speak=AsyncMock(side_effect=lambda txt: spoken.append(txt)),
        )
        await mode.on_user_utterance(ctx, utterance)
        assert len(spoken) == 1
        return spoken[0]

    reply_en_locked = await _run_mode("en", "四閪人。")
    assert not cjk_re.search(reply_en_locked)
    assert "demo" in reply_en_locked.lower()

    # 2) asr_language == "zh": English utterance is forced to reply in Chinese.
    reply_zh_locked = await _run_mode("zh", "hello random background chatter")
    assert cjk_re.search(reply_zh_locked)

    # 3) asr_language == "auto": detects utterance language automatically.
    assert cjk_re.search(await _run_mode("auto", "你好请问你在吗"))
    auto_en = await _run_mode("auto", "hello random background chatter")
    assert not cjk_re.search(auto_en)
    assert "demo" in auto_en.lower()


def test_showroom_doa_lock_and_max_speech_yaml_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All 4 showroom YAMLs load sane client_vad_max_speech_s and doa_lock bounds."""
    for key in (
        "CLIENT_VAD_MAX_SPEECH_S",
        "DOA_LOCK_ENABLED",
        "DOA_LOCK_TOLERANCE_DEG",
        "DOA_LOCK_DURATION_S",
        "XVF3800_AGC_MAX_GAIN",
    ):
        monkeypatch.delenv(key, raising=False)

    for cfg_path in (
        REPO_ROOT / "agent" / "ovs_agent" / "apps" / "showroom_director" / "config.yaml",
        DEPLOY_DIR / "mode-a.yaml",
        DEPLOY_DIR / "mode-b1.yaml",
        DEPLOY_DIR / "mode-b2.yaml",
    ):
        cfg = load_config(cfg_path)
        meta = cfg.metadata
        assert 3.0 <= float(meta["client_vad_max_speech_s"]) <= 30.0
        doa = meta["doa_lock"]
        assert str(doa["enabled"]).lower() == "true"
        assert 5.0 <= float(doa["tolerance_deg"]) <= 60.0
        assert 5.0 <= float(doa["lock_duration_s"]) <= 60.0
        assert 1.0 <= float(doa["agc_max_gain"]) <= 64.0


@pytest.mark.parametrize("name", ["mode-a.yaml", "mode-b1.yaml", "mode-b2.yaml"])
def test_all_showroom_profile_onset_and_max_duration_contract(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ovs_agent.plugins.doa_lock import DoaLockPlugin

    for var in (
        "WAKEWORD_MIN_RMS",
        "ENERGY_GATE_OPEN_RMS",
        "ENERGY_GATE_ENABLED",
        "CLIENT_VAD_MAX_SPEECH_S",
        "DOA_LOCK_DURATION_S",
        "DOA_LOCK_TOLERANCE_DEG",
        "XVF3800_AGC_MAX_GAIN",
    ):
        monkeypatch.delenv(var, raising=False)
    cfg = load_config(DEPLOY_DIR / name)
    assert cfg.client_vad_backend == "silero" and cfg.client_vad_drive_eos
    assert str(cfg.energy_gate_enabled).lower() == "true"
    meta = cfg.metadata
    min_rms = float(meta["wakeword"]["min_rms"])
    assert min_rms == float(cfg.energy_gate_open_rms)
    assert 0.005 <= min_rms <= 0.20
    assert 3.0 <= float(meta["client_vad_max_speech_s"]) <= 30.0
    plugin = DoaLockPlugin(None, **meta["doa_lock"])
    assert 1.0 <= plugin.agc_max_gain <= 64.0
    assert 5.0 <= plugin.tolerance_deg <= 60.0
    assert 5.0 <= plugin.lock_duration_s <= 60.0
    assert plugin.enabled

@pytest.mark.asyncio
async def test_first_boot_local_dialogue_and_custom_audio(monkeypatch, tmp_path):
    from ovs_agent.llm.openai_compat import OpenAICompatBackend
    from ovs_agent.plugins.acoustic_profile import get_acoustic_profile_snapshot
    from ovs_agent.plugins.dialogue_config_api import dialogue_capabilities

    for name, value in {
        "COMPOSE_PROFILES": "reachy,local-llm",
        "DIALOGUE_ENABLED": "true", "LLM_BACKEND": "openai",
        "LLM_BASE_URL": "http://127.0.0.1:8622/v1", "LLM_MODEL": "Qwen/Qwen3.5-4B",
        "LLM_API_KEY": "${LLM_API_KEY:-EMPTY}",
        "ENERGY_GATE_OPEN_RMS": "0.047", "WAKEWORD_MIN_RMS": "0.042",
        "XVF3800_AGC_MAX_GAIN": "7.5", "OVS_DEBUG_DASHBOARD_BIND": "127.0.0.1",
        "OVS_DIALOGUE_CONFIG_STATE_PATH": str(tmp_path / "dialogue.json"),
        "OVS_ACOUSTIC_PROFILE_STATE_PATH": str(tmp_path / "profile.json"),
        "OVS_AGENT_SERVER_LOOP": "0", "DOA_LOCK_ENABLED": "false",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("ACOUSTIC_PROFILE", raising=False)
    cfg = load_config(DEPLOY_DIR / "mode-b2.yaml")
    cfg.metadata["showroom"]["arm"]["catalog_sync"] = False
    cfg.metadata["showroom"]["reachy"]["enabled"] = False
    app = ShowroomDirectorApp(cfg)
    try:
        assert isinstance(app.llm, OpenAICompatBackend)
        assert not app.llm.api_key
        assert dialogue_capabilities(app) == {
            "enabled": True, "configured": True, "model": "Qwen/Qwen3.5-4B",
            "base_url": "http://127.0.0.1:8622/v1",
        }
        active = get_acoustic_profile_snapshot(app)["active"]
        assert active["energy_gate_open_rms"] == 0.047
        assert active["min_rms"] == 0.042
        assert active["agc_max_gain"] == 7.5
        assert not (tmp_path / "profile.json").exists()
    finally:
        await app.llm.aclose()
