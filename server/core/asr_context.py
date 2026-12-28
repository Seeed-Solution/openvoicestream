"""Generic, domain-agnostic ASR hotword / context bias resolution and forwarding.

Design boundaries
-----------------
- ``openvoicestream`` is a pure speech engine: this module NEVER hardcodes any
  application or domain vocabulary. Callers supply per-request or per-session
  ``context`` text (e.g. hotwords / prompt bias), or operators configure
  language-isolated default files via environment variables.
- **Language-auto safety invariant**: when ``language`` is ``"auto"`` (or
  empty / ``"detect"`` / ``"default"``), server-configured default hotword
  files or prompts are NEVER injected. Monolingual hotwords under
  ``language="auto"`` bias language detection (e.g. Chinese hotwords force
  English utterances to decode as Chinese).
- **Per-language isolation**: Chinese (``zh``) and English (``en``) default
  hotwords are resolved from separate language-keyed variables or files
  (``OVS_ASR_CONTEXT_FILE_ZH`` / ``OVS_ASR_CONTEXT_FILE_EN`` or
  ``OVS_ASR_CONTEXT_DIR/<lang>.txt``) and never cross-pollinate.
- **Backward-compatible forwarding**: backends pinned to older ``voxedge``
  builds whose ``transcribe()`` or ``create_stream()`` do not yet declare
  ``context`` / ``stream_options`` continue to work without ``TypeError``;
  dropping a non-empty context logs a single warning per backend.

Environment variables
---------------------
- ``OVS_ASR_CONTEXT_FILE_<LANG>``    Language-specific hotword file (mtime-cached)
- ``OVS_ASR_CONTEXT_PROMPT_<LANG>``  Language-specific inline hotword text
- ``OVS_ASR_CONTEXT_DIR``            Directory containing ``<lang>.txt`` files
- ``OVS_ASR_CONTEXT_FILE``           Fallback file for explicit-language deployments
                                     when no per-language vars/dir are set (ignored
                                     when ``language="auto"``)
- ``OVS_ASR_CONTEXT_PROMPT``         Fallback inline prompt (same isolation rule)
- ``OVS_ASR_CONTEXT_MAX_CHARS``      Maximum allowed context length (default 4096)
"""

from __future__ import annotations

import inspect
import logging
import os
import re
import threading
from pathlib import Path
from typing import Any, Mapping, Optional

from server.core.env_helpers import env_int
from server.core.language import normalize_auto_language

logger = logging.getLogger(__name__)

ENV_CONTEXT_DIR = "OVS_ASR_CONTEXT_DIR"
ENV_CONTEXT_FILE = "OVS_ASR_CONTEXT_FILE"
ENV_CONTEXT_PROMPT = "OVS_ASR_CONTEXT_PROMPT"
ENV_CONTEXT_FILE_PREFIX = "OVS_ASR_CONTEXT_FILE_"
ENV_CONTEXT_PROMPT_PREFIX = "OVS_ASR_CONTEXT_PROMPT_"
ENV_CONTEXT_MAX_CHARS = "OVS_ASR_CONTEXT_MAX_CHARS"
ENV_MIN_SINGLE_SEGMENT_S = "OVS_ASR_MIN_SINGLE_SEGMENT_S"

DEFAULT_MAX_CONTEXT_CHARS = 4096

_LANG_ALIASES: dict[str, str] = {
    "zh": "zh",
    "zh-cn": "zh",
    "zh_cn": "zh",
    "zh-hans": "zh",
    "zh_hans": "zh",
    "zh-tw": "zh",
    "zh_tw": "zh",
    "chinese": "zh",
    "mandarin": "zh",
    "cn": "zh",
    "en": "en",
    "en-us": "en",
    "en_us": "en",
    "en-gb": "en",
    "en_gb": "en",
    "english": "en",
    "us": "en",
    "yue": "yue",
    "cantonese": "yue",
    "ja": "ja",
    "jp": "ja",
    "japanese": "ja",
    "ko": "ko",
    "kr": "ko",
    "korean": "ko",
    "fr": "fr",
    "french": "fr",
    "de": "de",
    "german": "de",
    "es": "es",
    "spanish": "es",
    "it": "it",
    "italian": "it",
    "pt": "pt",
    "portuguese": "pt",
    "ru": "ru",
    "russian": "ru",
    "ar": "ar",
    "arabic": "ar",
    "vi": "vi",
    "vietnamese": "vi",
    "th": "th",
    "thai": "th",
    "id": "id",
    "indonesian": "id",
}

_SAFE_LANG_KEY_RE = re.compile(r"^[a-z0-9_]+$")

_FILE_CACHE_LOCK = threading.Lock()
_FILE_CACHE: dict[str, tuple[int, int, str]] = {}

_UNSUPPORTED_WARN_LOCK = threading.Lock()
_UNSUPPORTED_WARNED: set[tuple[str, str]] = set()


def normalize_context_language(language: Optional[str]) -> Optional[str]:
    """Normalize an ASR language tag for context lookup.

    Returns ``None`` whenever the request asks for automatic language detection
    (``None``, ``""``, ``"auto"``, ``"detect"``, ``"default"``).
    """
    explicit = normalize_auto_language(language)
    if explicit is None:
        return None
    lowered = explicit.strip().lower()
    if lowered in _LANG_ALIASES:
        return _LANG_ALIASES[lowered]
    normalized = lowered.replace("-", "_")
    return normalized or None


def resolve_max_context_chars(env: Optional[Mapping[str, str]] = None) -> int:
    """Maximum permitted ASR context character count (clamped >= 1)."""
    src = env if env is not None else os.environ
    value = env_int(ENV_CONTEXT_MAX_CHARS, DEFAULT_MAX_CONTEXT_CHARS, env=src)
    return max(1, int(value))


def sanitize_asr_context(
    raw: Optional[str],
    *,
    max_chars: Optional[int] = None,
    strict: bool = False,
    env: Optional[Mapping[str, str]] = None,
) -> Optional[str]:
    """Normalize and bound an ASR context string.

    Distinguishes ``None`` (unspecified -> allow server default fallback) from
    ``""`` (explicitly empty -> disable server default for this request/session).
    """
    if raw is None:
        return None
    if not isinstance(raw, str):
        raw = str(raw)
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(ch for ch in text if ord(ch) >= 32 or ch in ("\n", "\t"))
    text = text.strip()
    if not text:
        return ""
    limit = max_chars if max_chars is not None else resolve_max_context_chars(env)
    limit = max(1, int(limit))
    if len(text) > limit:
        if strict:
            raise ValueError(
                f"ASR context exceeds maximum length of {limit} characters "
                f"(got {len(text)})"
            )
        logger.warning(
            "ASR default context length %d exceeds limit %d; truncating",
            len(text),
            limit,
        )
        text = text[:limit].rstrip()
    return text


def _read_context_file(path: str) -> str:
    """Read a UTF-8 context file with mtime+size caching (hot-reloadable)."""
    try:
        st = os.stat(path)
    except OSError as exc:
        logger.warning("ASR context file unreadable (%s): %s", path, exc)
        return ""

    mtime_ns = getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9))
    size = st.st_size
    with _FILE_CACHE_LOCK:
        cached = _FILE_CACHE.get(path)
        if cached is not None and cached[0] == mtime_ns and cached[1] == size:
            return cached[2]

    try:
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
    except OSError as exc:
        logger.warning("ASR context file read failed (%s): %s", path, exc)
        return ""

    with _FILE_CACHE_LOCK:
        _FILE_CACHE[path] = (mtime_ns, size, text)
    return text


def clear_context_file_cache() -> None:
    """Clear the mtime file cache (intended for unit tests)."""
    with _FILE_CACHE_LOCK:
        _FILE_CACHE.clear()


def _has_any_language_scoped_config(env: Mapping[str, str]) -> bool:
    if (env.get(ENV_CONTEXT_DIR) or "").strip():
        return True
    for key, value in env.items():
        if not (value or "").strip():
            continue
        if key.startswith(ENV_CONTEXT_FILE_PREFIX) or key.startswith(
            ENV_CONTEXT_PROMPT_PREFIX
        ):
            return True
    return False


def resolve_default_asr_context(
    language: Optional[str],
    *,
    env: Optional[Mapping[str, str]] = None,
) -> Optional[str]:
    """Resolve the server-configured default ASR context for ``language``.

    NEVER returns a default when ``language`` is auto-detected (``auto``,
    ``""``, ``None``, ``detect``, ``default``). Language-scoped variables and
    ``OVS_ASR_CONTEXT_DIR`` are isolated per language so Chinese and English
    hotword lists never bleed across languages.
    """
    lang_key = normalize_context_language(language)
    if lang_key is None:
        return None

    src = env if env is not None else os.environ
    lang_upper = lang_key.upper()

    # 1. Explicit per-language file
    lang_file = (src.get(f"{ENV_CONTEXT_FILE_PREFIX}{lang_upper}") or "").strip()
    if lang_file:
        cleaned = sanitize_asr_context(_read_context_file(lang_file), env=src)
        return cleaned or None

    # 2. Explicit per-language inline prompt
    lang_prompt = src.get(f"{ENV_CONTEXT_PROMPT_PREFIX}{lang_upper}")
    if lang_prompt is not None and lang_prompt.strip():
        cleaned = sanitize_asr_context(lang_prompt, env=src)
        return cleaned or None

    # 3. Directory of per-language files (<dir>/<lang>.txt)
    ctx_dir = (src.get(ENV_CONTEXT_DIR) or "").strip()
    if ctx_dir and _SAFE_LANG_KEY_RE.match(lang_key):
        candidate = Path(ctx_dir) / f"{lang_key}.txt"
        if candidate.is_file():
            cleaned = sanitize_asr_context(_read_context_file(str(candidate)), env=src)
            return cleaned or None

    # 4. Generic fallback ONLY when no per-language isolation config exists
    #    (and still strictly gated on explicit non-auto language above).
    if _has_any_language_scoped_config(src):
        return None

    generic_file = (src.get(ENV_CONTEXT_FILE) or "").strip()
    if generic_file:
        cleaned = sanitize_asr_context(_read_context_file(generic_file), env=src)
        return cleaned or None

    generic_prompt = src.get(ENV_CONTEXT_PROMPT)
    if generic_prompt is not None and generic_prompt.strip():
        cleaned = sanitize_asr_context(generic_prompt, env=src)
        return cleaned or None

    return None


def resolve_asr_context(
    language: Optional[str],
    explicit_context: Optional[str] = None,
    *,
    strict: bool = False,
    env: Optional[Mapping[str, str]] = None,
) -> Optional[str]:
    """Resolve the effective ASR context for one request or session.

    Precedence:
      1. Caller-supplied ``explicit_context`` (when not ``None``). Passing
         ``""`` explicitly clears any server-configured default for this
         request/session.
      2. Server-configured language-scoped default via
         :func:`resolve_default_asr_context` (always ``None`` when
         ``language="auto"``).
    """
    if explicit_context is not None:
        cleaned = sanitize_asr_context(explicit_context, strict=strict, env=env)
        if not cleaned:
            return None
        if normalize_context_language(language) is None:
            logger.warning(
                "Explicit ASR context supplied with language=%r; monolingual "
                "hotwords under language='auto' may bias language detection",
                language,
            )
        return cleaned
    return resolve_default_asr_context(language, env=env)


def resolve_min_single_segment_s(
    env: Optional[Mapping[str, str]] = None,
) -> Optional[float]:
    """Optional operator override for single-segment short-audio minimum (seconds)."""
    src = env if env is not None else os.environ
    raw = src.get(ENV_MIN_SINGLE_SEGMENT_S)
    if raw is None or not str(raw).strip():
        raw = src.get("EDGE_LLM_ASR_MIN_SINGLE_SEGMENT_SEC")
    if raw is None or not str(raw).strip():
        return None
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError):
        logger.warning("Ignoring invalid %s=%r", ENV_MIN_SINGLE_SEGMENT_S, raw)
        return None
    if value < 0.0:
        logger.warning("Ignoring negative %s=%r", ENV_MIN_SINGLE_SEGMENT_S, raw)
        return None
    return value


def callable_accepts_kwarg(fn: Any, name: str) -> bool:
    """Return True if ``fn`` accepts ``name`` as a keyword argument (or ``**kwargs``)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param_name, param in sig.parameters.items():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param_name == name and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def _warn_unsupported_once(backend: Any, method: str) -> None:
    backend_label = str(getattr(backend, "name", None) or type(backend).__name__)
    key = (backend_label, method)
    with _UNSUPPORTED_WARN_LOCK:
        if key in _UNSUPPORTED_WARNED:
            return
        _UNSUPPORTED_WARNED.add(key)
    logger.warning(
        "ASR backend %r (%s) does not accept context/stream_options in this "
        "voxedge build; ignoring ASR context bias",
        backend_label,
        method,
    )


def transcribe_with_context(
    backend: Any,
    audio_bytes: bytes,
    *,
    language: str = "auto",
    context: Optional[str] = None,
) -> Any:
    """Call ``backend.transcribe`` with ``context`` only when supported."""
    if context and callable_accepts_kwarg(backend.transcribe, "context"):
        return backend.transcribe(audio_bytes, language=language, context=context)
    if context:
        _warn_unsupported_once(backend, "transcribe")
    return backend.transcribe(audio_bytes, language=language)


def create_stream_with_options(
    backend: Any,
    *,
    language: str = "auto",
    stream_options: Optional[Mapping[str, Any]] = None,
) -> Any:
    """Call ``backend.create_stream`` with ``stream_options``/``context`` when supported."""
    opts = {
        k: v
        for k, v in (stream_options or {}).items()
        if v is not None and v != ""
    }
    if opts:
        if callable_accepts_kwarg(backend.create_stream, "stream_options"):
            return backend.create_stream(language=language, stream_options=opts)
        if "context" in opts and callable_accepts_kwarg(backend.create_stream, "context"):
            return backend.create_stream(language=language, context=opts["context"])
        if "context" in opts:
            _warn_unsupported_once(backend, "create_stream")
    return backend.create_stream(language=language)
