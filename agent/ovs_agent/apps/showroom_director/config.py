"""Strict configuration schema and runtime security validation for showroom_director."""
from __future__ import annotations

import ipaddress
import math
import os
import re
from dataclasses import dataclass, field, fields as dataclass_fields
from typing import Any, Iterable, Iterator, Mapping
from urllib.parse import urlsplit

ACTION_KEY_RE = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")
ENV_VAR_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_PLACEHOLDER_SECRET_PREFIXES = ("replace-with-", "replace_me_", "replace_me")
DEFAULT_ARM_STATE_PATH = "/var/lib/ovs-agent/arm_target.json"
DEFAULT_AUTH_STATE_PATH = "/var/lib/ovs-agent/auth.json"


def _is_placeholder_secret(value: str) -> bool:
    v = value.strip().lower()
    return (
        v.startswith("replace-with-")
        or v.startswith("replace_me_")
        or v == "replace_me"
    )


def parse_control_api_keys(raw: str) -> list[str]:
    """Split comma-separated OVS_CONTROL_API_KEY string into stripped non-empty keys."""
    return [part.strip() for part in raw.split(",") if part.strip()]

_TRAD_TO_SIMP = str.maketrans(
    {
        "別": "别",
        "說": "说",
        "見": "见",
        "聽": "听",
        "閉": "闭",
        "靜": "静",
        "結": "结",
        "束": "束",
        "後": "后",
        "幹": "干",
        "動": "动",
        "舉": "举",
        "擡": "抬",
        "個": "个",
        "嗎": "吗",
        "麼": "么",
        "為": "为",
        "這": "这",
        "裡": "里",
        "會": "会",
        "給": "给",
        "讓": "让",
        "請": "请",
        "來": "来",
        "關": "关",
        "問": "问",
        "寫": "写",
        "誰": "谁",
        "點": "点",
        "過": "过",
        "還": "还",
        "該": "该",
        "實": "实",
        "試": "试",
        "們": "们",
        "機": "机",
        "暫": "暂",
        "對": "对",
    }
)
_PUNCT_AND_SPACE_RE = re.compile(
    r"[\s\u3000.,!?;:'\"`~@#$%^&*()_+\-=\[\]{}|\\/<>，。！？；：、‘’“”（）【】《》—…·]+"
)

_SHOWROOM_KEYS = frozenset(
    {
        "arm",
        "actions",
        "stop_phrases",
        "replies",
        "replies_zh",
        "primary_language",
        "reachy",
        "dialogue_enabled",
        "auth_state_path",
    }
)
_ARM_KEYS = frozenset(
    {
        "base_url",
        "token_env",
        "connect_timeout_s",
        "request_timeout_s",
        "stop_timeout_s",
        "azimuth_deg",
        "catalog_sync",
        "catalog_poll_s",
        "state_path",
    }
)
_ACTION_ITEM_KEYS = frozenset({"phrases", "objects", "start"})
_REACHY_KEYS = frozenset(
    {
        "enabled",
        "base_url",
        "transport",
        "allow_daemon_restart",
        "doa_enabled",
    }
)
_REQUIRED_REPLY_KEYS = frozenset(
    {"ARM_BUSY", "ARM_IN_TELEOP", "ARM_OFFLINE", "ARM_ESTOP", "unknown"}
)
_ALL_REPLY_KEYS = _REQUIRED_REPLY_KEYS | frozenset(
    {
        "ARM_FAULT",
        "UNKNOWN_ACTION",
        "REQUEST_ID_CONFLICT",
        "auth_error",
        "timeout",
        "stopped",
        "ambiguous",
        "llm_unavailable",
        "action_only_hint",
        "stop_failed",
        "arm_unpaired",
    }
)

_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")

DEFAULT_REPLIES: dict[str, str] = {
    "ARM_FAULT": "机械臂出现故障，请现场工作人员检查。",
    "UNKNOWN_ACTION": "我现在还不会这个动作。",
    "REQUEST_ID_CONFLICT": "请求出现冲突，请再说一次。",
    "auth_error": "机械臂暂时用不了。",
    "timeout": "机械臂没有及时回应，我现在不能确认是否开始，请稍后再试。",
    "stopped": "好的，这个动作不再执行。",
    "ambiguous": "你一次提到了好几个动作，请告诉我先做哪一个。",
    "llm_unavailable": "我现在聊不了天，不过你可以让我控制机械臂演示。",
    "action_only_hint": "想看表演，请照着提示牌上的话跟我说。",
    "stop_failed": "机械臂没有响应，请马上按下现场红色紧急按钮。",
    "arm_unpaired": "尚未连接机械臂，请在控制台完成配对。",
}

DEFAULT_REPLIES_ZH: dict[str, str] = {
    "ARM_BUSY": "机械臂正在忙，请稍等一下。",
    "ARM_IN_TELEOP": "机械臂正在遥操作模式中，请先切回待机。",
    "ARM_OFFLINE": "机械臂目前离线，暂时无法演示。",
    "ARM_ESTOP": "机械臂已锁定，请工作人员现场确认安全后再解除。",
    "unknown": "机械臂暂时没有开始动作，请稍后再试。",
    **DEFAULT_REPLIES,
}

DEFAULT_REPLIES_EN: dict[str, str] = {
    "ARM_BUSY": "The arm is busy right now. Please try again shortly.",
    "ARM_IN_TELEOP": "The arm is in teleoperation mode. Switch back to standby first.",
    "ARM_OFFLINE": "The arm is offline right now and cannot run demos.",
    "ARM_ESTOP": "The arm is locked. Please have staff check safety before unlocking.",
    "ARM_FAULT": "The arm reported a fault. Please have staff inspect it.",
    "UNKNOWN_ACTION": "That demo is unavailable right now.",
    "REQUEST_ID_CONFLICT": "There was a request conflict. Please say that again.",
    "auth_error": "The arm is unavailable right now.",
    "timeout": "The arm did not respond in time. I cannot confirm whether it began. Please try again later.",
    "stopped": "Okay, ending that motion now.",
    "ambiguous": "You mentioned multiple demos at once. Tell me which one to run first.",
    "llm_unavailable": "Chat is unavailable right now, though you can still ask for an arm demo.",
    "action_only_hint": "To see a demo, try one of the phrases on the sign.",
    "unknown": "The arm did not begin that motion. Please try again later.",
    "stop_failed": "The arm did not respond. Please press the red physical emergency button right away.",
    "arm_unpaired": "Arm is not connected yet. Please pair it in the dashboard.",
}


def detect_reply_language(text: str | None, fallback: str = "en") -> str:
    """Return 'zh' if *text* contains CJK ideographs, 'en' if non-empty Latin, else *fallback*."""
    if text and text.strip():
        return "zh" if _CJK_CHAR_RE.search(text) else "en"
    return "zh" if (fallback or "").strip().lower().startswith("zh") else "en"


def normalize_phrase(text: str) -> str:
    """Normalize Chinese/ASCII text by mapping common traditional chars and stripping punctuation/space."""
    if not text:
        return ""
    s = text.strip().lower().translate(_TRAD_TO_SIMP)
    return _PUNCT_AND_SPACE_RE.sub("", s)


def is_loopback_host(host: str | None) -> bool:
    """Return True iff *host* resolves syntactically to a loopback interface."""
    if host is None:
        return True
    cleaned = host.strip()
    if not cleaned:
        return True
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1].strip()
    if cleaned.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def _reject_unknown_keys(mapping: Mapping[str, Any], allowed: frozenset[str], path: str) -> None:
    unknown = sorted(set(mapping.keys()) - allowed)
    if unknown:
        raise ValueError(f"{path}: unknown field(s): {', '.join(unknown)}")


def _parse_bool(value: Any, path: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("1", "true", "yes", "on"):
            return True
        if v in ("0", "false", "no", "off"):
            return False
    raise ValueError(f"{path} must be a boolean; got {value!r}")


def _parse_finite_float(value: Any, path: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{path} must be a number; got bool {value!r}")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path} must be a number; got {value!r}") from exc
    if not math.isfinite(num):
        raise ValueError(f"{path} must be finite; got {value!r}")
    return num


def _validate_http_url(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{path} must be a non-empty HTTP(S) URL")
    url = value.strip().rstrip("/")
    parsed = urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"{path} must be a valid http(s) URL; got {value!r}")
    if parsed.username or parsed.password:
        raise ValueError(f"{path} must not embed credentials in URL")
    return url


@dataclass(frozen=True)
class ArmConfig:
    base_url: str | None = None
    token_env: str = "REBOT_TRIGGER_TOKEN"
    token: str | None = field(default=None, repr=False)
    connect_timeout_s: float = 1.0
    request_timeout_s: float = 3.0
    stop_timeout_s: float = 2.0
    azimuth_deg: float = 0.0
    catalog_sync: bool = False
    catalog_poll_s: float = 10.0
    state_path: str = DEFAULT_ARM_STATE_PATH

    @property
    def is_paired(self) -> bool:
        return bool(self.base_url)


@dataclass(frozen=True)
class ActionConfig:
    key: str
    phrases: tuple[str, ...]
    start: str
    objects: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReachyConfig:
    enabled: bool = False
    base_url: str = "http://127.0.0.1:8000"
    transport: str = "wired"
    allow_daemon_restart: bool = False
    doa_enabled: bool = True


@dataclass(frozen=True)
class RepliesConfig:
    ARM_BUSY: str
    ARM_IN_TELEOP: str
    ARM_OFFLINE: str
    ARM_ESTOP: str
    unknown: str
    ARM_FAULT: str = DEFAULT_REPLIES["ARM_FAULT"]
    UNKNOWN_ACTION: str = DEFAULT_REPLIES["UNKNOWN_ACTION"]
    REQUEST_ID_CONFLICT: str = DEFAULT_REPLIES["REQUEST_ID_CONFLICT"]
    auth_error: str = DEFAULT_REPLIES["auth_error"]
    timeout: str = DEFAULT_REPLIES["timeout"]
    stopped: str = DEFAULT_REPLIES["stopped"]
    ambiguous: str = DEFAULT_REPLIES["ambiguous"]
    llm_unavailable: str = DEFAULT_REPLIES["llm_unavailable"]
    action_only_hint: str = DEFAULT_REPLIES["action_only_hint"]
    stop_failed: str = DEFAULT_REPLIES["stop_failed"]
    arm_unpaired: str = DEFAULT_REPLIES["arm_unpaired"]

    def for_error_code(self, code: str | None) -> str:
        if not code:
            return self.unknown
        mapping = {
            "ARM_BUSY": self.ARM_BUSY,
            "ARM_IN_TELEOP": self.ARM_IN_TELEOP,
            "ARM_OFFLINE": self.ARM_OFFLINE,
            "ARM_ESTOP": self.ARM_ESTOP,
            "ARM_FAULT": self.ARM_FAULT,
            "UNKNOWN_ACTION": self.UNKNOWN_ACTION,
            "REQUEST_ID_CONFLICT": self.REQUEST_ID_CONFLICT,
        }
        return mapping.get(code, self.unknown)


    def _has_cjk(self) -> bool:
        return any(
            _CJK_CHAR_RE.search(getattr(self, f.name))
            for f in dataclass_fields(self)
        )


@dataclass(frozen=True)
class ShowroomConfig:
    arm: ArmConfig
    actions: dict[str, ActionConfig]
    stop_phrases: tuple[str, ...]
    replies: RepliesConfig
    reachy: ReachyConfig
    dialogue_enabled: bool = False
    primary_language: str = "en"
    replies_zh: RepliesConfig | None = None
    replies_en: RepliesConfig | None = None
    auth_state_path: str = DEFAULT_AUTH_STATE_PATH

    def replies_for_utterance(
        self,
        utterance: str | None = None,
        *,
        locked_language: str | None = None,
    ) -> RepliesConfig:
        """Select pre-built English or Chinese reply bundle from locked_language, utterance, or primary_language."""
        locked = locked_language.strip().lower() if isinstance(locked_language, str) else ""
        if locked in ("en", "zh"):
            lang = locked
        else:
            lang = detect_reply_language(utterance, fallback=self.primary_language)
        if lang == "zh":
            return self.replies_zh if self.replies_zh is not None else self.replies
        # lang == "en"
        if (locked == "en") or (utterance and utterance.strip()):
            return self.replies_en if self.replies_en is not None else self.replies
        return self.replies

    def reply_text(
        self,
        key: str,
        *,
        utterance: str | None = None,
        locked_language: str | None = None,
    ) -> str:
        return getattr(
            self.replies_for_utterance(utterance, locked_language=locked_language),
            key,
        )

    def error_reply(
        self,
        code: str | None,
        *,
        utterance: str | None = None,
        locked_language: str | None = None,
    ) -> str:
        return self.replies_for_utterance(
            utterance, locked_language=locked_language
        ).for_error_code(code)


def locked_reply_language(config_obj: Any) -> str | None:
    """Return ``'en'`` or ``'zh'`` when ``config_obj.slv_config['asr_language']`` is locked, else ``None``."""
    slv_cfg = getattr(config_obj, "slv_config", None)
    raw = slv_cfg.get("asr_language") if isinstance(slv_cfg, Mapping) else None
    val = raw.strip().lower() if isinstance(raw, str) else ""
    return val if val in ("en", "zh") else None


def validate_runtime_guards(config: Any, *, env: Mapping[str, str] | None = None) -> None:
    """Enforce hard security and architecture invariants before app startup."""
    environ = os.environ if env is None else env

    # 1. Server-loop must NEVER be active (checked via env override + YAML).
    raw_sl = environ.get("OVS_AGENT_SERVER_LOOP")
    if raw_sl is not None and raw_sl.strip():
        v = raw_sl.strip().lower()
        if v in ("1", "true", "yes", "on"):
            raise ValueError(
                "showroom_director forbids server-loop mode (OVS_AGENT_SERVER_LOOP is enabled)"
            )
        if v not in ("0", "false", "no", "off"):
            if bool(getattr(config, "server_loop", False)):
                raise ValueError("showroom_director requires server_loop: false")
    else:
        server_loop_fn = getattr(config, "server_loop_enabled", None)
        if callable(server_loop_fn) and env is None:
            if server_loop_fn():
                raise ValueError("showroom_director forbids server-loop mode")
        elif bool(getattr(config, "server_loop", False)):
            raise ValueError("showroom_director requires server_loop: false")

    # 2. LLM tools must NEVER be enabled (arm must never be an LLM tool).
    if bool(getattr(config, "tools_enabled", False)):
        raise ValueError(
            "showroom_director requires tools_enabled: false; arm actions must not be exposed as LLM tools"
        )

    # 3. Never embed control_api_key directly in YAML metadata.
    meta = getattr(config, "metadata", None) or {}
    if isinstance(meta, Mapping) and meta.get("control_api_key"):
        raise ValueError(
            "metadata.control_api_key must not be set in YAML; use OVS_CONTROL_API_KEY env var"
        )

    # 4. Non-loopback dashboard bind requires OVS_CONTROL_API_KEY.
    validate_dashboard_bind_security(env=environ)


def validate_dashboard_bind_security(*, env: Mapping[str, str] | None = None) -> None:
    """Validate OVS_CONTROL_API_KEY and dashboard bind security.

    Showroom enforces authentication on ALL protected :18000 routes (API/WS)
    either via first-run browser password auth (`auth.json`) or via
    `OVS_CONTROL_API_KEY`:
      * Unset or empty `OVS_CONTROL_API_KEY` is allowed on both loopback and
        `0.0.0.0` — the dashboard boots in first-run password setup mode while
        keeping every API and WebSocket route locked with 401.
      * When `OVS_CONTROL_API_KEY` IS explicitly set (non-whitespace), it must
        parse to at least one real key (comma-only values are rejected) and
        must NOT contain placeholder values (`replace-with-*` / `REPLACE_ME_*`),
        without echoing the secret value in the error message.
    """
    environ = os.environ if env is None else env
    raw_key = environ.get("OVS_CONTROL_API_KEY")

    if raw_key is None or not raw_key.strip():
        return

    parsed_keys = parse_control_api_keys(raw_key)
    if not parsed_keys:
        raise ValueError(
            "OVS_CONTROL_API_KEY is set but contains no usable key after splitting on ','"
        )
    for key in parsed_keys:
        if _is_placeholder_secret(key):
            raise ValueError(
                "OVS_CONTROL_API_KEY must not contain a placeholder secret value; "
                "set a real secret or leave unset"
            )


def parse_action_config(
    raw_key: Any,
    raw_item: Any,
    *,
    path: str = "metadata.showroom.actions",
    allow_empty_start: bool = False,
) -> ActionConfig:
    """Strictly validate and parse a single action entry.

    Shared by the YAML config path (raises ValueError at startup) and the arm
    catalog sync path (catches ValueError and rejects just that action).
    """
    if not isinstance(raw_key, str) or not ACTION_KEY_RE.match(raw_key):
        raise ValueError(
            f"invalid action key {raw_key!r}: must match {ACTION_KEY_RE.pattern}"
        )
    if not isinstance(raw_item, Mapping):
        raise ValueError(f"{path}.{raw_key} must be a mapping")
    _reject_unknown_keys(raw_item, _ACTION_ITEM_KEYS, f"{path}.{raw_key}")

    raw_phrases = raw_item.get("phrases")
    if not isinstance(raw_phrases, list) or not raw_phrases:
        raise ValueError(f"{path}.{raw_key}.phrases must be a non-empty list")
    clean_phrases: list[str] = []
    seen_local: dict[str, str] = {}
    for idx, p in enumerate(raw_phrases):
        if not isinstance(p, str):
            raise ValueError(f"{path}.{raw_key}.phrases[{idx}] must be a string")
        norm = normalize_phrase(p)
        if not norm:
            raise ValueError(
                f"{path}.{raw_key}.phrases[{idx}] is empty after normalization: {p!r}"
            )
        if norm in seen_local:
            continue
        seen_local[norm] = raw_key
        clean_phrases.append(p.strip())

    raw_objects = raw_item.get("objects", [])
    if raw_objects is None:
        raw_objects = []
    if not isinstance(raw_objects, list):
        raise ValueError(f"{path}.{raw_key}.objects must be a list")
    clean_objects: list[str] = []
    seen_objs: set[str] = set()
    for idx, obj in enumerate(raw_objects):
        if not isinstance(obj, str):
            raise ValueError(f"{path}.{raw_key}.objects[{idx}] must be a string")
        norm_obj = normalize_phrase(obj)
        if not norm_obj:
            raise ValueError(
                f"{path}.{raw_key}.objects[{idx}] is empty after normalization: {obj!r}"
            )
        if norm_obj not in seen_objs:
            seen_objs.add(norm_obj)
            clean_objects.append(obj.strip())

    start_text = raw_item.get("start")
    if allow_empty_start and start_text is None:
        clean_start = ""
    elif not isinstance(start_text, str):
        msg = "must be a string" if allow_empty_start else "must be a non-empty string"
        raise ValueError(f"{path}.{raw_key}.start {msg}")
    else:
        clean_start = start_text.strip()
        if not allow_empty_start and not clean_start:
            raise ValueError(f"{path}.{raw_key}.start must be a non-empty string")
    return ActionConfig(
        key=raw_key,
        phrases=tuple(clean_phrases),
        start=clean_start,
        objects=tuple(clean_objects),
    )


def spoken_text_entries(
    actions: Mapping[str, ActionConfig],
    replies_cfg: RepliesConfig,
    replies_zh_cfg: RepliesConfig | None = None,
    replies_en_cfg: RepliesConfig | None = None,
    *,
    path: str = "metadata.showroom.actions",
) -> list[tuple[str, str]]:
    """All fixed spoken texts (action start lines + every actually-spoken EN/ZH reply)."""
    entries: list[tuple[str, str]] = [
        (f"{path}.{a_key}.start", a_cfg.start)
        for a_key, a_cfg in actions.items()
        if a_cfg.start
    ]
    for reply_field in dataclass_fields(RepliesConfig):
        entries.append(
            (f"metadata.showroom.replies.{reply_field.name}", getattr(replies_cfg, reply_field.name))
        )
    if replies_zh_cfg is not None and replies_zh_cfg is not replies_cfg:
        for reply_field in dataclass_fields(RepliesConfig):
            entries.append(
                (f"metadata.showroom.replies_zh.{reply_field.name}", getattr(replies_zh_cfg, reply_field.name))
            )
    if replies_en_cfg is not None and replies_en_cfg is not replies_cfg:
        for reply_field in dataclass_fields(RepliesConfig):
            entries.append(
                (f"metadata.showroom.replies_en.{reply_field.name}", getattr(replies_en_cfg, reply_field.name))
            )
    return entries


def iter_spoken_fragments(text: str) -> Iterator[tuple[str, str]]:
    """Yield all non-empty prefixes (incl. full text) then suffixes (excl. full)."""
    text_len = len(text)
    for i in range(1, text_len + 1):
        yield ("prefix", text[:i])
    for i in range(1, text_len):
        yield ("suffix", text[i:])


def parse_showroom_config(
    raw_showroom: Any,
    *,
    env: Mapping[str, str] | None = None,
    wake_phrases: Iterable[str] = (),
) -> ShowroomConfig:
    """Strictly validate and parse `metadata.showroom` into typed dataclasses."""
    environ = os.environ if env is None else env

    if not isinstance(raw_showroom, Mapping):
        raise ValueError("metadata.showroom must be a mapping")
    _reject_unknown_keys(raw_showroom, _SHOWROOM_KEYS, "metadata.showroom")

    # ── arm (optional; omitting arm or leaving base_url empty starts unpaired) ──
    raw_arm = raw_showroom.get("arm")
    if raw_arm is None:
        raw_arm_map: Mapping[str, Any] = {}
    else:
        if not isinstance(raw_arm, Mapping):
            raise ValueError("metadata.showroom.arm must be a mapping")
        _reject_unknown_keys(raw_arm, _ARM_KEYS, "metadata.showroom.arm")
        raw_arm_map = raw_arm

    raw_base_url = raw_arm_map.get("base_url")
    if raw_base_url is None or (isinstance(raw_base_url, str) and not raw_base_url.strip()):
        base_url: str | None = None
    else:
        base_url = _validate_http_url(raw_base_url, "metadata.showroom.arm.base_url")

    raw_token_env = raw_arm_map.get("token_env")
    if raw_token_env is None:
        token_env = "REBOT_TRIGGER_TOKEN"
    elif not isinstance(raw_token_env, str) or not ENV_VAR_NAME_RE.match(raw_token_env.strip()):
        raise ValueError(
            "metadata.showroom.arm.token_env must be a valid environment variable name"
        )
    else:
        token_env = raw_token_env.strip()

    raw_token = (environ.get(token_env) or "").strip()
    if raw_token:
        if _is_placeholder_secret(raw_token):
            raise ValueError(
                f"invalid arm trigger token: environment variable {token_env!r} still uses a "
                "placeholder secret value; set a real secret or leave unset for auth-free arm"
            )
        token: str | None = raw_token
    else:
        token = None

    connect_timeout_s = _parse_finite_float(
        raw_arm_map.get("connect_timeout_s", 1.0), "metadata.showroom.arm.connect_timeout_s"
    )
    if connect_timeout_s <= 0:
        raise ValueError("metadata.showroom.arm.connect_timeout_s must be > 0")

    request_timeout_s = _parse_finite_float(
        raw_arm_map.get("request_timeout_s", 3.0), "metadata.showroom.arm.request_timeout_s"
    )
    if request_timeout_s <= 0:
        raise ValueError("metadata.showroom.arm.request_timeout_s must be > 0")

    stop_timeout_s = _parse_finite_float(
        raw_arm_map.get("stop_timeout_s", 2.0), "metadata.showroom.arm.stop_timeout_s"
    )
    if stop_timeout_s <= 0 or stop_timeout_s > 2.0:
        raise ValueError("metadata.showroom.arm.stop_timeout_s must be in (0, 2.0]")

    azimuth_deg = _parse_finite_float(
        raw_arm_map.get("azimuth_deg", 0.0), "metadata.showroom.arm.azimuth_deg"
    )
    if azimuth_deg < -180.0 or azimuth_deg > 180.0:
        raise ValueError("metadata.showroom.arm.azimuth_deg must be within [-180, 180]")

    catalog_sync = _parse_bool(
        raw_arm_map.get("catalog_sync", False), "metadata.showroom.arm.catalog_sync"
    )
    catalog_poll_s = _parse_finite_float(
        raw_arm_map.get("catalog_poll_s", 10.0), "metadata.showroom.arm.catalog_poll_s"
    )
    if catalog_poll_s < 5.0 or catalog_poll_s > 300.0:
        raise ValueError("metadata.showroom.arm.catalog_poll_s must be within [5, 300]")

    raw_state_path = raw_arm_map.get("state_path")
    if raw_state_path is None:
        arm_state_path = (environ.get("OVS_ARM_STATE_PATH") or "").strip() or DEFAULT_ARM_STATE_PATH
    elif not isinstance(raw_state_path, str) or not raw_state_path.strip():
        raise ValueError("metadata.showroom.arm.state_path must be a non-empty string")
    else:
        arm_state_path = raw_state_path.strip()

    arm_cfg = ArmConfig(
        base_url=base_url,
        token_env=token_env,
        token=token,
        connect_timeout_s=connect_timeout_s,
        request_timeout_s=request_timeout_s,
        stop_timeout_s=stop_timeout_s,
        azimuth_deg=azimuth_deg,
        catalog_sync=catalog_sync,
        catalog_poll_s=catalog_poll_s,
        state_path=arm_state_path,
    )

    # ── actions ──
    raw_actions = raw_showroom.get("actions")
    if not isinstance(raw_actions, Mapping) or not raw_actions:
        raise ValueError("metadata.showroom.actions must be a non-empty mapping")

    actions: dict[str, ActionConfig] = {}
    seen_phrases: dict[str, str] = {}  # normalized_phrase -> action_key

    for raw_key, raw_item in raw_actions.items():
        action_cfg = parse_action_config(raw_key, raw_item)
        for raw_p in action_cfg.phrases:
            norm = normalize_phrase(raw_p)
            if norm in seen_phrases:
                prev_key = seen_phrases[norm]
                raise ValueError(
                    f"duplicate action phrase {raw_p!r} (normalized {norm!r}) in actions {prev_key!r} and {raw_key!r}"
                )
            seen_phrases[norm] = raw_key
        actions[raw_key] = action_cfg

    # ── stop_phrases ──
    raw_stop_phrases = raw_showroom.get("stop_phrases")
    if not isinstance(raw_stop_phrases, list):
        raise ValueError("metadata.showroom.stop_phrases must be a list")
    stop_phrases: list[str] = []
    seen_stop: set[str] = set()
    for idx, sp in enumerate(raw_stop_phrases):
        if not isinstance(sp, str):
            raise ValueError(f"metadata.showroom.stop_phrases[{idx}] must be a string")
        norm = normalize_phrase(sp)
        if not norm:
            raise ValueError(
                f"metadata.showroom.stop_phrases[{idx}] is empty after normalization: {sp!r}"
            )
        if norm in seen_phrases:
            raise ValueError(
                f"stop_phrase {sp!r} duplicates action phrase in action {seen_phrases[norm]!r}"
            )
        if norm in seen_stop:
            raise ValueError(f"duplicate stop_phrase {sp!r}")
        seen_stop.add(norm)
        stop_phrases.append(sp.strip())

    # ── primary_language ──
    raw_primary_lang = raw_showroom.get("primary_language", "en")
    if not isinstance(raw_primary_lang, str) or raw_primary_lang.strip().lower() not in ("en", "zh"):
        raise ValueError(
            f"metadata.showroom.primary_language must be 'en' or 'zh'; got {raw_primary_lang!r}"
        )
    primary_language = raw_primary_lang.strip().lower()

    # ── replies ──
    def _parse_replies_block(raw_block: Any, path_name: str, defaults: dict[str, str]) -> RepliesConfig:
        if not isinstance(raw_block, Mapping):
            raise ValueError(f"{path_name} must be a mapping")
        _reject_unknown_keys(raw_block, _ALL_REPLY_KEYS, path_name)
        missing_keys = sorted(_REQUIRED_REPLY_KEYS - set(raw_block.keys()))
        if missing_keys:
            raise ValueError(
                f"{path_name} missing required key(s): {', '.join(missing_keys)}"
            )
        kwargs: dict[str, str] = {}
        for k, v in raw_block.items():
            if not isinstance(v, str) or not v.strip():
                raise ValueError(f"{path_name}.{k} must be a non-empty string")
            kwargs[k] = v.strip()
        for k, dv in defaults.items():
            kwargs.setdefault(k, dv)
        return RepliesConfig(**kwargs)

    raw_replies = raw_showroom.get("replies")
    raw_replies_zh = raw_showroom.get("replies_zh")
    has_zh_in_replies = isinstance(raw_replies, Mapping) and any(
        isinstance(v, str) and _CJK_CHAR_RE.search(v) for v in raw_replies.values()
    )
    replies_defaults = DEFAULT_REPLIES_ZH if has_zh_in_replies else DEFAULT_REPLIES_EN
    replies_cfg = _parse_replies_block(raw_replies, "metadata.showroom.replies", replies_defaults)
    if raw_replies_zh is not None:
        replies_zh_cfg = _parse_replies_block(
            raw_replies_zh, "metadata.showroom.replies_zh", DEFAULT_REPLIES_ZH
        )
    elif has_zh_in_replies:
        replies_zh_cfg = replies_cfg
    else:
        replies_zh_cfg = RepliesConfig(**DEFAULT_REPLIES_ZH)
    replies_en_cfg = RepliesConfig(**DEFAULT_REPLIES_EN) if has_zh_in_replies else replies_cfg

    # ── anti-self-trigger validation (contract v1.4+ §8.2 / B08b + echo safety) ──
    # Unconditionally validate BOTH resolved EN and ZH reply bundles (plus
    # action start lines) so neither language can self-trigger STOP or ACTION.
    action_phrase_norms: list[tuple[str, str, str]] = [
        (a_key, raw_p, normalize_phrase(raw_p))
        for a_key, a_cfg in actions.items()
        for raw_p in a_cfg.phrases
    ]
    spoken_entries = spoken_text_entries(actions, replies_cfg, replies_zh_cfg, replies_en_cfg)
    for field_path, spoken_text in spoken_entries:
        norm_spoken = normalize_phrase(spoken_text)
        for a_key, raw_p, norm_p in action_phrase_norms:
            if norm_p and norm_p in norm_spoken:
                raise ValueError(
                    f"{field_path} ({spoken_text!r}) must not contain action phrase "
                    f"{raw_p!r} from action {a_key!r} (self-trigger risk)"
                )

    from .router import RouteKind, ShowroomRouter

    validation_router = ShowroomRouter(
        actions,
        stop_phrases=stop_phrases,
        wake_phrases=wake_phrases,
    )
    for field_path, spoken_text in spoken_entries:
        for slice_kind, fragment in iter_spoken_fragments(spoken_text):
            decision = validation_router.route(fragment)
            if decision.kind in (RouteKind.STOP, RouteKind.ACTION):
                raise ValueError(
                    f"{field_path} ({spoken_text!r}) self-trigger risk: "
                    f"{slice_kind} {fragment!r} routes to {decision.kind.value.upper()} "
                    f"(matched={decision.matched_phrase!r})"
                )

    # ── reachy ──
    raw_reachy = raw_showroom.get("reachy")
    if raw_reachy is None:
        reachy_cfg = ReachyConfig()
    else:
        if not isinstance(raw_reachy, Mapping):
            raise ValueError("metadata.showroom.reachy must be a mapping")
        _reject_unknown_keys(raw_reachy, _REACHY_KEYS, "metadata.showroom.reachy")
        enabled = _parse_bool(raw_reachy.get("enabled", False), "metadata.showroom.reachy.enabled")
        transport = raw_reachy.get("transport", "wired")
        if not isinstance(transport, str) or transport.strip().lower() not in ("wired", "wireless"):
            raise ValueError(
                f"metadata.showroom.reachy.transport must be 'wired' or 'wireless'; got {transport!r}"
            )
        transport = transport.strip().lower()
        allow_restart = _parse_bool(
            raw_reachy.get("allow_daemon_restart", False),
            "metadata.showroom.reachy.allow_daemon_restart",
        )
        doa_enabled = _parse_bool(
            raw_reachy.get("doa_enabled", True),
            "metadata.showroom.reachy.doa_enabled",
        )
        raw_reachy_url = raw_reachy.get("base_url", "http://127.0.0.1:8000")
        if enabled or raw_reachy_url:
            reachy_url = _validate_http_url(
                raw_reachy_url, "metadata.showroom.reachy.base_url"
            )
        else:
            reachy_url = "http://127.0.0.1:8000"
        reachy_cfg = ReachyConfig(
            enabled=enabled,
            base_url=reachy_url,
            transport=transport,
            allow_daemon_restart=allow_restart,
            doa_enabled=doa_enabled,
        )

    dialogue_enabled = _parse_bool(
        raw_showroom.get("dialogue_enabled", False),
        "metadata.showroom.dialogue_enabled",
    )

    raw_auth_state_path = raw_showroom.get("auth_state_path")
    if raw_auth_state_path is None:
        auth_state_path = (environ.get("OVS_AUTH_STATE_PATH") or "").strip() or DEFAULT_AUTH_STATE_PATH
    elif not isinstance(raw_auth_state_path, str) or not raw_auth_state_path.strip():
        raise ValueError("metadata.showroom.auth_state_path must be a non-empty string")
    else:
        auth_state_path = raw_auth_state_path.strip()

    return ShowroomConfig(
        arm=arm_cfg,
        actions=actions,
        stop_phrases=tuple(stop_phrases),
        replies=replies_cfg,
        reachy=reachy_cfg,
        dialogue_enabled=dialogue_enabled,
        primary_language=primary_language,
        replies_zh=replies_zh_cfg,
        replies_en=replies_en_cfg,
        auth_state_path=auth_state_path,
    )


__all__ = [
    "ACTION_KEY_RE",
    "ActionConfig",
    "ArmConfig",
    "DEFAULT_ARM_STATE_PATH",
    "DEFAULT_AUTH_STATE_PATH",
    "DEFAULT_REPLIES",
    "DEFAULT_REPLIES_EN",
    "DEFAULT_REPLIES_ZH",
    "ReachyConfig",
    "RepliesConfig",
    "ShowroomConfig",
    "_is_placeholder_secret",
    "_validate_http_url",
    "detect_reply_language",
    "is_loopback_host",
    "iter_spoken_fragments",
    "normalize_phrase",
    "parse_action_config",
    "parse_control_api_keys",
    "parse_showroom_config",
    "spoken_text_entries",
    "validate_dashboard_bind_security",
    "validate_runtime_guards",
]
