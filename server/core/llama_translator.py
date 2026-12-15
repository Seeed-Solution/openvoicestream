"""Local llama-server (Hy-MT1.5-1.8B-1.25bit) translation backend for OVS.

Manages a loopback-only ``llama-server`` subprocess with:
- Fail-closed default (``OVS_TRANSLATOR_BACKEND=none``)
- Lazy startup on first ``/translate`` request (or eager via ``OVS_TRANSLATOR_LAZY=0``)
- Strict single-flight mutual exclusion via ``asyncio.Lock``
- Safe CPU affinity binding (``os.sched_setaffinity`` via ``preexec_fn``) with
  graceful fallback when requested cores exceed host availability
- Read-only GGUF header inspection for legacy ``STQ1_0`` type 42 vs 43 mismatch
- Clean ``SIGTERM -> wait -> SIGKILL`` process teardown
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
import logging
import math
import os
from pathlib import Path
import shutil
import struct
import time
from typing import BinaryIO, Mapping, Optional

import httpx

from server.core.env_helpers import env_float, env_int, truthy

logger = logging.getLogger(__name__)

_GGUF_MAGIC = b"GGUF"
_GGUF_SUPPORTED_VERSIONS = (2, 3)
_GGUF_TYPE_LEGACY_STQ1_0 = 42
_GGUF_TYPE_PR22836_STQ1_0 = 43

# GGUF metadata scalar byte sizes by value_type enum.
_GGUF_SCALAR_SIZES: dict[int, int] = {
    0: 1,   # UINT8
    1: 1,   # INT8
    2: 2,   # UINT16
    3: 2,   # INT16
    4: 4,   # UINT32
    5: 4,   # INT32
    6: 4,   # FLOAT32
    7: 1,   # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}

# Language code normalization table: NLLB codes + ISO-639-1/2 short codes -> English name.
_LANGUAGE_NAMES: dict[str, str] = {
    "zh": "Chinese",
    "zho": "Chinese",
    "zho_hans": "Simplified Chinese",
    "zho_hant": "Traditional Chinese",
    "zh-cn": "Simplified Chinese",
    "zh-hans": "Simplified Chinese",
    "zh-tw": "Traditional Chinese",
    "zh-hant": "Traditional Chinese",
    "en": "English",
    "eng": "English",
    "eng_latn": "English",
    "ja": "Japanese",
    "jpn": "Japanese",
    "jpn_jpan": "Japanese",
    "ko": "Korean",
    "kor": "Korean",
    "kor_hang": "Korean",
    "fr": "French",
    "fra": "French",
    "fra_latn": "French",
    "de": "German",
    "deu": "German",
    "deu_latn": "German",
    "es": "Spanish",
    "spa": "Spanish",
    "spa_latn": "Spanish",
    "it": "Italian",
    "ita": "Italian",
    "ita_latn": "Italian",
    "pt": "Portuguese",
    "por": "Portuguese",
    "por_latn": "Portuguese",
    "ru": "Russian",
    "rus": "Russian",
    "rus_cyrl": "Russian",
    "ar": "Arabic",
    "arb": "Arabic",
    "arb_arab": "Arabic",
    "th": "Thai",
    "tha": "Thai",
    "tha_thai": "Thai",
    "vi": "Vietnamese",
    "vie": "Vietnamese",
    "vie_latn": "Vietnamese",
}


class TranslatorError(RuntimeError):
    """Base error for translator backend failures."""


class TranslatorDisabledError(TranslatorError):
    """Raised when ``OVS_TRANSLATOR_BACKEND`` is disabled (``none``)."""


class TranslatorUnavailableError(TranslatorError):
    """Raised when translator config/binary/model is invalid or process unavailable."""


class TranslatorTimeoutError(TranslatorError):
    """Raised when upstream ``llama-server`` times out."""


class TranslatorUpstreamError(TranslatorError):
    """Raised when upstream ``llama-server`` returns an error or invalid response."""


@dataclass(frozen=True)
class LlamaTranslatorConfig:
    """Resolved configuration for the local ``llama-server`` translator."""

    backend: str = "none"
    lazy: bool = True
    model_path: str = ""
    llama_server_bin: str = "/usr/local/bin/llama-server"
    port: int = 18089
    threads: int = 4
    ctx_size: int = 1024
    max_tokens: int = 160
    timeout_s: float = 10.0
    startup_timeout_s: float = 30.0
    cpu_affinity: str = ""

    @property
    def enabled(self) -> bool:
        return self.backend == "llamacpp"

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def model_name(self) -> str:
        if self.model_path:
            return Path(self.model_path).stem
        return "Hy-MT1.5-1.8B-1.25bit"

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "LlamaTranslatorConfig":
        src = env if env is not None else os.environ
        raw_backend = (src.get("OVS_TRANSLATOR_BACKEND") or "none").strip().lower()
        backend = "none" if raw_backend == "" else raw_backend
        lazy_raw = src.get("OVS_TRANSLATOR_LAZY", "1")
        return cls(
            backend=backend,
            lazy=truthy(lazy_raw),
            model_path=(src.get("OVS_TRANSLATOR_MODEL_PATH") or "").strip(),
            llama_server_bin=(
                src.get("OVS_TRANSLATOR_LLAMA_SERVER_BIN") or "/usr/local/bin/llama-server"
            ).strip(),
            port=env_int("OVS_TRANSLATOR_PORT", 18089, env=src),
            threads=env_int("OVS_TRANSLATOR_THREADS", 4, env=src),
            ctx_size=env_int("OVS_TRANSLATOR_CTX_SIZE", 1024, env=src),
            max_tokens=env_int("OVS_TRANSLATOR_MAX_TOKENS", 160, env=src),
            timeout_s=env_float("OVS_TRANSLATOR_TIMEOUT_S", 10.0, env=src),
            startup_timeout_s=env_float("OVS_TRANSLATOR_STARTUP_TIMEOUT_S", 30.0, env=src),
            cpu_affinity=(src.get("OVS_TRANSLATOR_CPU_AFFINITY") or "").strip(),
        )

    def validate(self) -> None:
        """Validate configuration; raises ``TranslatorDisabledError`` or ``TranslatorUnavailableError``."""
        if self.backend == "none":
            raise TranslatorDisabledError(
                "Translator backend is disabled (set OVS_TRANSLATOR_BACKEND=llamacpp to enable)"
            )
        if self.backend != "llamacpp":
            raise TranslatorUnavailableError(
                f"Unsupported OVS_TRANSLATOR_BACKEND={self.backend!r} (expected 'none' or 'llamacpp')"
            )
        if not (1 <= self.port <= 65535):
            raise TranslatorUnavailableError(f"Invalid OVS_TRANSLATOR_PORT: {self.port}")
        if self.threads < 1:
            raise TranslatorUnavailableError(f"Invalid OVS_TRANSLATOR_THREADS: {self.threads}")
        if self.ctx_size < 1:
            raise TranslatorUnavailableError(f"Invalid OVS_TRANSLATOR_CTX_SIZE: {self.ctx_size}")
        if self.max_tokens < 1:
            raise TranslatorUnavailableError(f"Invalid OVS_TRANSLATOR_MAX_TOKENS: {self.max_tokens}")
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise TranslatorUnavailableError(f"Invalid OVS_TRANSLATOR_TIMEOUT_S: {self.timeout_s}")
        if not math.isfinite(self.startup_timeout_s) or self.startup_timeout_s <= 0:
            raise TranslatorUnavailableError(
                f"Invalid OVS_TRANSLATOR_STARTUP_TIMEOUT_S: {self.startup_timeout_s}"
            )
        if not self.model_path:
            raise TranslatorUnavailableError(
                "OVS_TRANSLATOR_MODEL_PATH is required when OVS_TRANSLATOR_BACKEND=llamacpp"
            )
        model_file = Path(self.model_path)
        if not model_file.is_file():
            raise TranslatorUnavailableError(
                f"Translator model file not found: {self.model_path}"
            )
        bin_resolved = shutil.which(self.llama_server_bin) or (
            self.llama_server_bin if os.path.isfile(self.llama_server_bin) and os.access(self.llama_server_bin, os.X_OK) else None
        )
        if not bin_resolved:
            raise TranslatorUnavailableError(
                f"llama-server binary not found or not executable: {self.llama_server_bin}"
            )


def resolve_language_name(code: str) -> str:
    """Map an NLLB or ISO language code to a human-readable language name."""
    cleaned = (code or "").strip()
    if not cleaned:
        raise ValueError("Language code must not be empty")
    normalized = cleaned.lower().replace("_", "-")
    # Check exact match (both underscore and hyphen forms)
    key_underscore = cleaned.lower()
    if key_underscore in _LANGUAGE_NAMES:
        return _LANGUAGE_NAMES[key_underscore]
    if normalized in _LANGUAGE_NAMES:
        return _LANGUAGE_NAMES[normalized]
    # Try primary subtag (e.g. "en-US" -> "en", "fr_Latn" -> "fr")
    primary = normalized.split("-", 1)[0]
    if primary in _LANGUAGE_NAMES:
        return _LANGUAGE_NAMES[primary]
    return cleaned


def build_translation_messages(text: str, src_lang: str, tgt_lang: str) -> list[dict[str, str]]:
    """Build chat messages for Hy-MT1.5 simultaneous translation."""
    src_name = resolve_language_name(src_lang)
    tgt_name = resolve_language_name(tgt_lang)
    system_prompt = (
        "You are a professional simultaneous interpreter. "
        f"Translate the user's {src_name} text into {tgt_name}. "
        "Output only the translation, with no explanations or extra text."
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": text},
    ]


def parse_cpu_affinity(spec: str) -> set[int]:
    """Parse a CPU list string like ``'4-7'`` or ``'0,2,4-7'`` into CPU indices."""
    cpus: set[int] = set()
    for part in spec.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            bounds = token.split("-")
            if len(bounds) != 2:
                raise ValueError(f"Invalid CPU range token: {token!r}")
            start = int(bounds[0].strip())
            end = int(bounds[1].strip())
            if start < 0 or end < start:
                raise ValueError(f"Invalid CPU range: {token!r}")
            cpus.update(range(start, end + 1))
        else:
            idx = int(token)
            if idx < 0:
                raise ValueError(f"Negative CPU index: {idx}")
            cpus.add(idx)
    if not cpus:
        raise ValueError("Empty CPU affinity specification")
    return cpus


def resolve_cpu_affinity(spec: str) -> Optional[set[int]]:
    """Intersect requested CPU affinity with host allowed CPUs, degrading safely."""
    cleaned = (spec or "").strip()
    if not cleaned:
        return None
    try:
        requested = parse_cpu_affinity(cleaned)
    except ValueError as exc:
        logger.warning("Ignoring invalid OVS_TRANSLATOR_CPU_AFFINITY=%r: %s", spec, exc)
        return None

    if not hasattr(os, "sched_getaffinity"):
        logger.warning("os.sched_getaffinity unavailable on this platform; ignoring CPU affinity")
        return None

    try:
        allowed = os.sched_getaffinity(0)
    except OSError as exc:
        logger.warning("Failed to query os.sched_getaffinity(0): %s", exc)
        return None

    effective = requested & allowed
    missing = requested - allowed
    if missing:
        logger.warning(
            "Requested translator CPUs %s exceed host available CPUs %s",
            sorted(missing),
            sorted(allowed),
        )
    if not effective:
        logger.warning(
            "No requested CPUs %s are available on host %s; running without CPU affinity",
            sorted(requested),
            sorted(allowed),
        )
        return None
    return effective


def _read_exact(f: BinaryIO, n: int) -> bytes:
    data = f.read(n)
    if len(data) != n:
        raise ValueError(f"Unexpected EOF in GGUF header (wanted {n} bytes, got {len(data)})")
    return data


def _read_u32(f: BinaryIO) -> int:
    return struct.unpack("<I", _read_exact(f, 4))[0]


def _read_u64(f: BinaryIO) -> int:
    return struct.unpack("<Q", _read_exact(f, 8))[0]


def _skip_gguf_string(f: BinaryIO) -> None:
    length = _read_u64(f)
    if length > 64 * 1024 * 1024:
        raise ValueError(f"Implausible GGUF string length: {length}")
    _read_exact(f, length)


def _skip_gguf_value(f: BinaryIO, value_type: int) -> None:
    if value_type in _GGUF_SCALAR_SIZES:
        _read_exact(f, _GGUF_SCALAR_SIZES[value_type])
        return
    if value_type == 8:  # STRING
        _skip_gguf_string(f)
        return
    if value_type == 9:  # ARRAY
        elem_type = _read_u32(f)
        count = _read_u64(f)
        if elem_type in _GGUF_SCALAR_SIZES:
            _read_exact(f, count * _GGUF_SCALAR_SIZES[elem_type])
            return
        for _ in range(count):
            _skip_gguf_value(f, elem_type)
        return
    raise ValueError(f"Unsupported GGUF metadata value type: {value_type}")


def inspect_gguf_stq1_header(model_path: str | Path) -> tuple[int, int]:
    """Read-only GGUF header check.

    Returns ``(tensor_count, legacy_type42_count)``. Never modifies the file.
    """
    with open(model_path, "rb") as f:
        magic = _read_exact(f, 4)
        if magic != _GGUF_MAGIC:
            raise ValueError(f"Not a GGUF file (magic={magic!r})")
        version = _read_u32(f)
        if version not in _GGUF_SUPPORTED_VERSIONS:
            raise ValueError(f"Unsupported GGUF version: {version}")
        tensor_count = _read_u64(f)
        kv_count = _read_u64(f)

        for _ in range(kv_count):
            _skip_gguf_string(f)
            val_type = _read_u32(f)
            _skip_gguf_value(f, val_type)

        legacy_42_count = 0
        for _ in range(tensor_count):
            _skip_gguf_string(f)
            n_dims = _read_u32(f)
            _read_exact(f, n_dims * 8)
            ggml_type = _read_u32(f)
            _read_u64(f)  # tensor data offset
            if ggml_type == _GGUF_TYPE_LEGACY_STQ1_0:
                legacy_42_count += 1

    return tensor_count, legacy_42_count


def validate_gguf_model_readonly(model_path: str | Path) -> None:
    """Validate GGUF header without modifying the file; fail-closed on type=42."""
    try:
        _tensor_count, legacy_42_count = inspect_gguf_stq1_header(model_path)
    except (OSError, ValueError) as exc:
        raise TranslatorUnavailableError(
            f"Invalid GGUF model {model_path}: {exc}"
        ) from exc

    if legacy_42_count > 0:
        raise TranslatorUnavailableError(
            f"GGUF model {model_path} has {legacy_42_count} tensors with legacy type={_GGUF_TYPE_LEGACY_STQ1_0} "
            f"(PR #22836 expects GGML_TYPE_STQ1_0={_GGUF_TYPE_PR22836_STQ1_0}). "
            f"Patch a writable copy with: python3 scripts/patch_stq1_gguf.py --in-place {model_path}"
        )


class LlamaTranslatorManager:
    """Manages the loopback ``llama-server`` subprocess and HTTP client."""

    def __init__(self, config: Optional[LlamaTranslatorConfig] = None) -> None:
        self._explicit_config = config
        self._lock: Optional[asyncio.Lock] = None
        self._proc: Optional[asyncio.subprocess.Process] = None
        self._client: Optional[httpx.AsyncClient] = None
        self._stderr_task: Optional[asyncio.Task[None]] = None
        self._stderr_tail: deque[str] = deque(maxlen=50)
        self._active_config: Optional[LlamaTranslatorConfig] = None

    def _get_lock(self) -> asyncio.Lock:
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    def current_config(self) -> LlamaTranslatorConfig:
        if self._explicit_config is not None:
            return self._explicit_config
        return LlamaTranslatorConfig.from_env()

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    async def _drain_stderr(self, stream: Optional[asyncio.StreamReader]) -> None:
        if stream is None:
            return
        try:
            while True:
                line = await stream.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").rstrip()
                if text:
                    self._stderr_tail.append(text)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.debug("llama-server stderr drain stopped", exc_info=True)

    async def _terminate_proc(self) -> None:
        proc = self._proc
        self._proc = None
        if self._stderr_task is not None:
            self._stderr_task.cancel()
            try:
                await self._stderr_task
            except (asyncio.CancelledError, Exception):
                pass
            self._stderr_task = None

        if proc is not None and proc.returncode is None:
            try:
                proc.terminate()
                await asyncio.wait_for(proc.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                logger.warning("llama-server did not exit on SIGTERM; sending SIGKILL")
                try:
                    proc.kill()
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except Exception:
                    logger.debug("llama-server kill wait failed", exc_info=True)
            except ProcessLookupError:
                pass

    async def _close_client(self) -> None:
        if self._client is not None:
            try:
                await self._client.aclose()
            except Exception:
                logger.debug("llama-server httpx client close failed", exc_info=True)
            self._client = None

    async def _wait_until_ready(self, cfg: LlamaTranslatorConfig) -> None:
        assert self._client is not None
        deadline = time.monotonic() + cfg.startup_timeout_s
        last_err: Optional[str] = None
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.returncode is not None:
                tail = "\n".join(self._stderr_tail)
                raise TranslatorUnavailableError(
                    f"llama-server exited prematurely with code {self._proc.returncode}"
                    + (f": {tail}" if tail else "")
                )
            try:
                resp = await self._client.get("/health", timeout=1.0)
                if resp.status_code == 200:
                    return
                last_err = f"HTTP {resp.status_code}"
            except httpx.HTTPError as exc:
                last_err = str(exc)
            await asyncio.sleep(0.1)

        raise TranslatorUnavailableError(
            f"llama-server failed to become ready within {cfg.startup_timeout_s}s ({last_err})"
        )

    async def ensure_started(self) -> LlamaTranslatorConfig:
        """Ensure ``llama-server`` is running and ready, starting it at most once."""
        cfg = self.current_config()
        cfg.validate()

        if self.is_running() and self._client is not None and self._active_config == cfg:
            return cfg

        async with self._get_lock():
            cfg = self.current_config()
            cfg.validate()
            if self.is_running() and self._client is not None and self._active_config == cfg:
                return cfg

            # Clean up any dead process or stale config before (re)starting.
            await self._terminate_proc()
            await self._close_client()
            self._stderr_tail.clear()

            validate_gguf_model_readonly(cfg.model_path)

            effective_cpus = resolve_cpu_affinity(cfg.cpu_affinity)
            preexec = None
            if effective_cpus is not None and hasattr(os, "sched_setaffinity"):
                cpu_set = set(effective_cpus)

                def _apply_affinity() -> None:
                    os.sched_setaffinity(0, cpu_set)

                preexec = _apply_affinity

            cmd = [
                cfg.llama_server_bin,
                "-m", cfg.model_path,
                "--host", "127.0.0.1",
                "--port", str(cfg.port),
                "-t", str(cfg.threads),
                "-c", str(cfg.ctx_size),
                "-n", str(cfg.max_tokens),
                "--temp", "0.0",
                "-ngl", "0",
                "--jinja",
            ]
            logger.info(
                "Starting llama-server on 127.0.0.1:%d (model=%s, threads=%d, ctx=%d, affinity=%s)",
                cfg.port,
                cfg.model_path,
                cfg.threads,
                cfg.ctx_size,
                sorted(effective_cpus) if effective_cpus else "none",
            )
            try:
                self._proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.PIPE,
                    preexec_fn=preexec,
                )
            except OSError as exc:
                self._proc = None
                raise TranslatorUnavailableError(
                    f"Failed to launch llama-server: {exc}"
                ) from exc

            self._stderr_task = asyncio.create_task(self._drain_stderr(self._proc.stderr))
            self._client = httpx.AsyncClient(
                base_url=cfg.base_url,
                timeout=httpx.Timeout(cfg.timeout_s),
            )
            try:
                await self._wait_until_ready(cfg)
            except Exception:
                await self._terminate_proc()
                await self._close_client()
                raise

            self._active_config = cfg
            return cfg

    async def translate(
        self,
        text: str,
        src_lang: str = "zho_Hans",
        tgt_lang: str = "eng_Latn",
    ) -> tuple[str, str]:
        """Translate ``text`` and return ``(translated_text, model_name)``."""
        cfg = await self.ensure_started()
        assert self._client is not None

        payload = {
            "model": cfg.model_name,
            "messages": build_translation_messages(text, src_lang, tgt_lang),
            "temperature": 0.0,
            "max_tokens": cfg.max_tokens,
            "stream": False,
        }
        try:
            resp = await self._client.post(
                "/v1/chat/completions",
                json=payload,
                timeout=httpx.Timeout(cfg.timeout_s),
            )
        except httpx.TimeoutException as exc:
            raise TranslatorTimeoutError(
                f"llama-server translation timed out after {cfg.timeout_s}s"
            ) from exc
        except httpx.HTTPError as exc:
            # If the process died mid-request, clear it so the next request can recover.
            if not self.is_running():
                await self._terminate_proc()
                await self._close_client()
            raise TranslatorUpstreamError(f"llama-server HTTP error: {exc}") from exc

        if resp.status_code != 200:
            raise TranslatorUpstreamError(
                f"llama-server returned HTTP {resp.status_code}: {resp.text[:200]}"
            )

        try:
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise TranslatorUpstreamError(
                f"Invalid llama-server response payload: {exc}"
            ) from exc

        if not isinstance(content, str):
            raise TranslatorUpstreamError("Invalid llama-server response: content is not a string")

        return content.strip(), cfg.model_name

    async def health(self) -> dict[str, object]:
        """Return health status dict; raises ``TranslatorError`` when unhealthy."""
        cfg = self.current_config()
        cfg.validate()
        if not self.is_running():
            if cfg.lazy:
                # Validate GGUF header even before first lazy spawn so bad model fails 503.
                validate_gguf_model_readonly(cfg.model_path)
                return {
                    "status": "ok",
                    "backend": "llamacpp",
                    "mode": "lazy",
                    "running": False,
                    "model": cfg.model_name,
                }
            raise TranslatorUnavailableError("llama-server is not running")

        assert self._client is not None
        try:
            resp = await self._client.get("/health", timeout=2.0)
        except httpx.HTTPError as exc:
            raise TranslatorUpstreamError(f"llama-server health probe failed: {exc}") from exc
        if resp.status_code != 200:
            raise TranslatorUpstreamError(
                f"llama-server health probe returned HTTP {resp.status_code}"
            )
        return {
            "status": "ok",
            "backend": "llamacpp",
            "mode": "lazy" if cfg.lazy else "eager",
            "running": True,
            "model": cfg.model_name,
        }

    async def shutdown(self) -> None:
        """Terminate ``llama-server`` cleanly and release HTTP client resources."""
        async with self._get_lock():
            await self._terminate_proc()
            await self._close_client()
            self._active_config = None


_default_manager: Optional[LlamaTranslatorManager] = None


def get_translator_manager() -> LlamaTranslatorManager:
    """Return the process-wide ``LlamaTranslatorManager`` singleton."""
    global _default_manager
    if _default_manager is None:
        _default_manager = LlamaTranslatorManager()
    return _default_manager
