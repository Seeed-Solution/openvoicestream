"""Local llama-server (Hy-MT1.5-1.8B-1.25bit) translation backend for OVS.

Manages a loopback-only ``llama-server`` subprocess with:
- Fail-closed default (``OVS_TRANSLATOR_BACKEND=none``)
- Lazy import of ``httpx`` after config validation
- Lazy startup on first ``/translate`` request (or eager via ``OVS_TRANSLATOR_LAZY=0``)
- Strict single-flight mutual exclusion via ``asyncio.Lock``
- Port availability pre-check (``socket.bind``) and per-instance ``--api-key`` auth on ``/props``
- Post-spawn ``os.sched_setaffinity(proc.pid, ...)`` with graceful fallback
- Chunked ``stderr`` draining (immune to >64 KiB lines) and cancellation-safe teardown
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import logging
import math
import os
from pathlib import Path
import secrets
import shutil
import socket
import time
from typing import Any, Coroutine, Mapping, Optional

from server.core.env_helpers import env_float, env_int, truthy

logger = logging.getLogger(__name__)

_MAX_CPU_RANGE_SPAN = 4096
_STDERR_TAIL_MAX_BYTES = 8192

# Language code normalization table: NLLB codes + ISO-639-1/2 short codes -> English name.
_LANGUAGE_NAMES: dict[str, str] = {
    "zh": "Chinese", "zho": "Chinese",
    "zho_hans": "Simplified Chinese", "zh-cn": "Simplified Chinese", "zh-hans": "Simplified Chinese",
    "zho_hant": "Traditional Chinese", "zh-tw": "Traditional Chinese", "zh-hant": "Traditional Chinese",
    "en": "English", "eng": "English", "eng_latn": "English",
    "ja": "Japanese", "jpn": "Japanese", "jpn_jpan": "Japanese",
    "ko": "Korean", "kor": "Korean", "kor_hang": "Korean",
    "fr": "French", "fra": "French", "fra_latn": "French",
    "de": "German", "deu": "German", "deu_latn": "German",
    "es": "Spanish", "spa": "Spanish", "spa_latn": "Spanish",
    "it": "Italian", "ita": "Italian", "ita_latn": "Italian",
    "pt": "Portuguese", "por": "Portuguese", "por_latn": "Portuguese",
    "ru": "Russian", "rus": "Russian", "rus_cyrl": "Russian",
    "ar": "Arabic", "arb": "Arabic", "arb_arab": "Arabic",
    "th": "Thai", "tha": "Thai", "tha_thai": "Thai",
    "vi": "Vietnamese", "vie": "Vietnamese", "vie_latn": "Vietnamese",
}


class TranslatorError(RuntimeError):
    """Base error for translator backend failures."""
    code = "translator_error"


class TranslatorDisabledError(TranslatorError):
    """Raised when ``OVS_TRANSLATOR_BACKEND`` is disabled (``none``)."""
    code = "translator_disabled"


class TranslatorUnavailableError(TranslatorError):
    """Raised when translator config/binary/model is invalid or process unavailable."""
    code = "translator_unavailable"


class TranslatorModelIncompatibleError(TranslatorUnavailableError):
    """Raised when GGUF model fails with STQ1_0 42/43 offset mismatch."""
    code = "translator_model_incompatible"


class TranslatorTimeoutError(TranslatorError):
    """Raised when upstream ``llama-server`` times out."""
    code = "translator_timeout"


class TranslatorUpstreamError(TranslatorError):
    """Raised when upstream ``llama-server`` returns an error or invalid response."""
    code = "translator_upstream_error"


def _import_httpx() -> Any:
    """Import ``httpx`` lazily; map missing dependency to 503-eligible error."""
    try:
        import httpx  # type: ignore[import-not-found]
    except ImportError as exc:
        raise TranslatorUnavailableError(
            "httpx package is required when OVS_TRANSLATOR_BACKEND=llamacpp"
        ) from exc
    return httpx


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
        try:
            model_ok = Path(self.model_path).is_file()
        except OSError as exc:
            raise TranslatorUnavailableError(
                f"Translator model path inaccessible ({self.model_path}): {exc}"
            ) from exc
        if not model_ok:
            raise TranslatorUnavailableError(
                f"Translator model file not found: {self.model_path}"
            )

        try:
            bin_resolved = shutil.which(self.llama_server_bin) or (
                self.llama_server_bin
                if os.path.isfile(self.llama_server_bin) and os.access(self.llama_server_bin, os.X_OK)
                else None
            )
        except OSError as exc:
            raise TranslatorUnavailableError(
                f"llama-server binary inaccessible ({self.llama_server_bin}): {exc}"
            ) from exc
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
    key_underscore = cleaned.lower()
    if key_underscore in _LANGUAGE_NAMES:
        return _LANGUAGE_NAMES[key_underscore]
    if normalized in _LANGUAGE_NAMES:
        return _LANGUAGE_NAMES[normalized]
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


def _parse_cpu_intervals(spec: str) -> list[tuple[int, int]]:
    """Parse a CPU list string into bounded ``(start, end)`` intervals without expanding."""
    intervals: list[tuple[int, int]] = []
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
            intervals.append((start, end))
        else:
            idx = int(token)
            if idx < 0:
                raise ValueError(f"Negative CPU index: {idx}")
            intervals.append((idx, idx))
    if not intervals:
        raise ValueError("Empty CPU affinity specification")
    return intervals


def parse_cpu_affinity(spec: str) -> set[int]:
    """Parse a CPU list string like ``'4-7'`` or ``'0,2,4-7'`` into CPU indices."""
    cpus: set[int] = set()
    for start, end in _parse_cpu_intervals(spec):
        span = end - start + 1
        if span > _MAX_CPU_RANGE_SPAN:
            raise ValueError(f"CPU range {start}-{end} exceeds max span {_MAX_CPU_RANGE_SPAN}")
        cpus.update(range(start, end + 1))
    return cpus


def resolve_cpu_affinity(spec: str) -> Optional[set[int]]:
    """Intersect requested CPU intervals with host allowed CPUs without unbounded expansion."""
    cleaned = (spec or "").strip()
    if not cleaned:
        return None
    try:
        intervals = _parse_cpu_intervals(cleaned)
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

    effective = {cpu for cpu in allowed if any(s <= cpu <= e for s, e in intervals)}
    max_allowed = max(allowed) if allowed else -1
    has_out_of_range = any(
        e > max_allowed or any(c not in allowed for c in range(s, min(e, max_allowed) + 1))
        for s, e in intervals
    )
    if has_out_of_range:
        logger.warning(
            "Requested translator CPUs %r exceed host available CPUs %s",
            cleaned,
            sorted(allowed),
        )
    if not effective:
        logger.warning(
            "No requested CPUs %r are available on host %s; running without CPU affinity",
            cleaned,
            sorted(allowed),
        )
        return None
    return effective


def _check_loopback_port_bindable(port: int) -> None:
    """Verify ``127.0.0.1:<port>`` can be bound; fail-closed otherwise."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", port))
    except OSError as exc:
        raise TranslatorUnavailableError(
            f"Translator loopback port 127.0.0.1:{port} is unavailable: {exc}"
        ) from exc


def _build_startup_error(prefix: str, stderr_tail: str) -> TranslatorUnavailableError:
    msg = f"{prefix}: {stderr_tail}" if stderr_tail else prefix
    if "has offset" in stderr_tail and "expected" in stderr_tail:
        return TranslatorModelIncompatibleError(
            f"{msg} (hint: PR #22836 STQ1_0 GGUF type=42 vs type=43 mismatch)"
        )
    return TranslatorUnavailableError(msg)


async def _run_shielded(coro: Coroutine[Any, Any, Any]) -> Any:
    """Run ``coro`` in a shielded task; wait for completion before re-raising outer cancel."""
    task = asyncio.create_task(coro)
    saved_cancel: Optional[asyncio.CancelledError] = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as exc:
            if saved_cancel is None:
                saved_cancel = exc
    result = await task
    if saved_cancel is not None:
        raise saved_cancel
    return result


async def _probe_props_authenticated(
    client: Any,
    auth_headers: Mapping[str, str],
    *,
    timeout: float = 1.0,
) -> tuple[bool, str]:
    """Verify ``/props`` rejects unauthenticated calls (401/403) and accepts ours (200)."""
    unauth = await client.get("/props", timeout=timeout)
    if unauth.status_code == 200:
        raise TranslatorUnavailableError(
            "Unexpected unauthenticated HTTP 200 on /props; port may belong to another service"
        )
    if unauth.status_code not in (401, 403):
        return False, f"unauth HTTP {unauth.status_code}"

    authed = await client.get("/props", headers=auth_headers, timeout=timeout)
    if authed.status_code == 200:
        return True, "ok"
    return False, f"auth HTTP {authed.status_code}"


class LlamaTranslatorManager:
    """Manages the loopback ``llama-server`` subprocess and HTTP client."""

    def __init__(self, config: Optional[LlamaTranslatorConfig] = None) -> None:
        self._explicit_config = config
        self._lock: Optional[asyncio.Lock] = None
        self._proc: Optional[asyncio.subprocess.Process] = None
        self._client: Optional[Any] = None
        self._auth_headers: dict[str, str] = {}
        self._stderr_task: Optional[asyncio.Task[None]] = None
        self._stderr_buf: bytearray = bytearray()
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

    def _append_stderr_chunk(self, chunk: bytes) -> None:
        self._stderr_buf.extend(chunk)
        if len(self._stderr_buf) > _STDERR_TAIL_MAX_BYTES:
            del self._stderr_buf[: len(self._stderr_buf) - _STDERR_TAIL_MAX_BYTES]

    def _stderr_tail_text(self) -> str:
        if not self._stderr_buf:
            return ""
        return bytes(self._stderr_buf).decode("utf-8", errors="replace").strip()

    async def _drain_stderr(self, stream: Optional[asyncio.StreamReader]) -> None:
        if stream is None:
            return
        try:
            while True:
                chunk = await stream.read(4096)
                if not chunk:
                    break
                self._append_stderr_chunk(chunk)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.debug("llama-server stderr drain stopped", exc_info=True)

    async def _terminate_proc(self, proc: asyncio.subprocess.Process) -> None:
        if proc.returncode is not None:
            return
        try:
            proc.terminate()
        except ProcessLookupError:
            return
        try:
            await asyncio.wait_for(proc.wait(), timeout=5.0)
            return
        except asyncio.TimeoutError:
            pass

        logger.warning("llama-server did not exit on SIGTERM; sending SIGKILL")
        try:
            proc.kill()
        except ProcessLookupError:
            return
        try:
            await asyncio.wait_for(proc.wait(), timeout=2.0)
        except asyncio.TimeoutError:
            logger.warning("llama-server wait after SIGKILL timed out; closing transport")

    def _close_proc_transports(self, proc: Optional[asyncio.subprocess.Process]) -> None:
        if proc is None:
            return
        for obj in (proc, getattr(proc, "stderr", None)):
            transport = getattr(obj, "_transport", None)
            if transport is not None:
                try:
                    transport.close()
                except Exception:
                    pass

    async def _cleanup_resources(
        self,
        proc: Optional[asyncio.subprocess.Process],
        client: Optional[Any],
        stderr_task: Optional[asyncio.Task[None]],
    ) -> None:
        """Terminate process, drain/cancel stderr task, close transports, and close client."""
        try:
            if proc is not None:
                await self._terminate_proc(proc)
            if stderr_task is not None:
                try:
                    await asyncio.wait_for(asyncio.shield(stderr_task), timeout=0.5)
                except asyncio.TimeoutError:
                    stderr_task.cancel()
                    self._close_proc_transports(proc)
                await asyncio.gather(stderr_task, return_exceptions=True)
            self._close_proc_transports(proc)
        finally:
            if client is not None:
                try:
                    await client.aclose()
                except Exception:
                    logger.debug("llama-server httpx client close failed", exc_info=True)

    async def _reset_state_locked(self) -> None:
        proc = self._proc
        client = self._client
        stderr_task = self._stderr_task
        self._proc = None
        self._client = None
        self._auth_headers = {}
        self._stderr_task = None
        self._active_config = None
        await self._cleanup_resources(proc, client, stderr_task)

    async def _cleanup_if_dead_instance(self, proc: asyncio.subprocess.Process) -> None:
        async def _inner() -> None:
            async with self._get_lock():
                if self._proc is proc and proc.returncode is not None:
                    await self._reset_state_locked()

        await _run_shielded(_inner())

    async def _wait_until_ready(
        self,
        proc: asyncio.subprocess.Process,
        client: Any,
        auth_headers: Mapping[str, str],
        httpx_mod: Any,
        cfg: LlamaTranslatorConfig,
        deadline: float,
    ) -> str:
        """Poll ``/props`` until ready within ``deadline`` total budget."""
        last_err = "not ready"
        while True:
            if proc.returncode is not None:
                return f"llama-server exited prematurely with code {proc.returncode}"
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                ok, detail = await asyncio.wait_for(
                    _probe_props_authenticated(
                        client, auth_headers, timeout=min(1.0, remaining)
                    ),
                    timeout=remaining,
                )
                if ok and proc.returncode is None and time.monotonic() <= deadline:
                    return ""
                last_err = detail
            except TranslatorUnavailableError as exc:
                return str(exc)
            except (asyncio.TimeoutError, httpx_mod.HTTPError) as exc:
                last_err = str(exc) or "probe timeout"

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            await asyncio.sleep(min(0.1, remaining))

        if proc.returncode is not None:
            return f"llama-server exited prematurely with code {proc.returncode}"
        return f"llama-server failed to become ready within {cfg.startup_timeout_s}s ({last_err})"

    async def ensure_started(
        self,
    ) -> tuple[LlamaTranslatorConfig, asyncio.subprocess.Process, Any, dict[str, str], Any]:
        """Ensure ``llama-server`` is running and ready within ``startup_timeout_s``."""
        cfg = self.current_config()
        deadline = time.monotonic() + cfg.startup_timeout_s
        cfg.validate()
        httpx_mod = _import_httpx()

        if self.is_running() and self._client is not None and self._active_config == cfg:
            assert self._proc is not None
            return cfg, self._proc, self._client, dict(self._auth_headers), httpx_mod

        lock = self._get_lock()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TranslatorUnavailableError(
                f"Translator startup timed out waiting for lock ({cfg.startup_timeout_s}s)"
            )
        try:
            await asyncio.wait_for(lock.acquire(), timeout=remaining)
        except asyncio.TimeoutError as exc:
            raise TranslatorUnavailableError(
                f"Translator startup timed out waiting for lock ({cfg.startup_timeout_s}s)"
            ) from exc

        try:
            cfg = self.current_config()
            cfg.validate()
            httpx_mod = _import_httpx()
            if self.is_running() and self._client is not None and self._active_config == cfg:
                assert self._proc is not None
                return cfg, self._proc, self._client, dict(self._auth_headers), httpx_mod

            await _run_shielded(self._reset_state_locked())
            self._stderr_buf.clear()

            if time.monotonic() >= deadline:
                raise TranslatorUnavailableError(
                    f"Translator startup budget ({cfg.startup_timeout_s}s) exhausted before spawn"
                )
            _check_loopback_port_bindable(cfg.port)

            effective_cpus = resolve_cpu_affinity(cfg.cpu_affinity)
            api_key = f"ovs-{secrets.token_hex(24)}"
            auth_headers = {"Authorization": f"Bearer {api_key}"}
            child_env = {k: v for k, v in os.environ.items() if k != "LLAMA_API_KEY"}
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
                "--api-key", api_key,
            ]
            logger.info(
                "Starting llama-server on 127.0.0.1:%d (model=%s, threads=%d, ctx=%d, affinity=%s)",
                cfg.port, cfg.model_path, cfg.threads, cfg.ctx_size,
                sorted(effective_cpus) if effective_cpus else "none",
            )
            proc: Optional[asyncio.subprocess.Process] = None
            stderr_task: Optional[asyncio.Task[None]] = None
            client: Optional[Any] = None
            try:
                try:
                    proc = await asyncio.create_subprocess_exec(
                        *cmd,
                        env=child_env,
                        stdin=asyncio.subprocess.DEVNULL,
                        stdout=asyncio.subprocess.DEVNULL,
                        stderr=asyncio.subprocess.PIPE,
                    )
                except OSError as exc:
                    raise TranslatorUnavailableError(
                        f"Failed to launch llama-server ({cfg.llama_server_bin}): {exc}"
                    ) from exc

                if effective_cpus is not None and hasattr(os, "sched_setaffinity"):
                    try:
                        os.sched_setaffinity(proc.pid, effective_cpus)
                    except OSError as exc:
                        logger.warning(
                            "Failed to set CPU affinity %s on llama-server pid %d: %s",
                            sorted(effective_cpus), proc.pid, exc,
                        )

                stderr_task = asyncio.create_task(self._drain_stderr(proc.stderr))
                client = httpx_mod.AsyncClient(
                    base_url=cfg.base_url,
                    timeout=httpx_mod.Timeout(cfg.timeout_s),
                    trust_env=False,
                )
                failure_reason = await self._wait_until_ready(
                    proc, client, auth_headers, httpx_mod, cfg, deadline
                )
                if failure_reason:
                    await _run_shielded(self._cleanup_resources(proc, client, stderr_task))
                    proc = client = stderr_task = None
                    raise _build_startup_error(failure_reason, self._stderr_tail_text())
            except BaseException as exc:
                if proc is not None or client is not None or stderr_task is not None:
                    await _run_shielded(self._cleanup_resources(proc, client, stderr_task))
                if isinstance(exc, OSError) and not isinstance(exc, TranslatorError):
                    raise TranslatorUnavailableError(
                        f"Translator OS error during startup: {exc}"
                    ) from exc
                raise

            self._proc = proc
            self._stderr_task = stderr_task
            self._client = client
            self._auth_headers = auth_headers
            self._active_config = cfg
            return cfg, proc, client, dict(auth_headers), httpx_mod
        finally:
            lock.release()

    async def translate(
        self,
        text: str,
        src_lang: str = "zho_Hans",
        tgt_lang: str = "eng_Latn",
    ) -> tuple[str, str]:
        """Translate ``text`` and return ``(translated_text, model_name)``."""
        cfg, proc, client, auth_headers, httpx_mod = await self.ensure_started()

        payload = {
            "model": cfg.model_name,
            "messages": build_translation_messages(text, src_lang, tgt_lang),
            "temperature": 0.0,
            "max_tokens": cfg.max_tokens,
            "stream": False,
        }
        try:
            resp = await client.post(
                "/v1/chat/completions",
                json=payload,
                headers=auth_headers,
                timeout=httpx_mod.Timeout(cfg.timeout_s),
            )
        except httpx_mod.TimeoutException as exc:
            raise TranslatorTimeoutError(
                f"llama-server translation timed out after {cfg.timeout_s}s"
            ) from exc
        except httpx_mod.HTTPError as exc:
            if proc.returncode is not None:
                await self._cleanup_if_dead_instance(proc)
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
        httpx_mod = _import_httpx()

        proc = self._proc
        client = self._client
        auth_headers = dict(self._auth_headers)
        if proc is None or proc.returncode is not None or client is None:
            if proc is not None and proc.returncode is not None:
                await self._cleanup_if_dead_instance(proc)
            if cfg.lazy:
                return {
                    "status": "ok",
                    "backend": "llamacpp",
                    "mode": "lazy",
                    "running": False,
                    "model": cfg.model_name,
                }
            raise TranslatorUnavailableError("llama-server is not running")

        try:
            ok, detail = await _probe_props_authenticated(client, auth_headers, timeout=2.0)
        except TranslatorUnavailableError:
            raise
        except httpx_mod.HTTPError as exc:
            if proc.returncode is not None:
                await self._cleanup_if_dead_instance(proc)
            raise TranslatorUpstreamError(f"llama-server health probe failed: {exc}") from exc
        if not ok:
            raise TranslatorUpstreamError(f"llama-server health probe failed ({detail})")
        return {
            "status": "ok",
            "backend": "llamacpp",
            "mode": "lazy" if cfg.lazy else "eager",
            "running": True,
            "model": cfg.model_name,
        }

    async def shutdown(self) -> None:
        """Terminate ``llama-server`` cleanly and release HTTP client resources."""
        async def _inner() -> None:
            async with self._get_lock():
                await self._reset_state_locked()

        await _run_shielded(_inner())


_default_manager: Optional[LlamaTranslatorManager] = None


def get_translator_manager() -> LlamaTranslatorManager:
    """Return the process-wide ``LlamaTranslatorManager`` singleton."""
    global _default_manager
    if _default_manager is None:
        _default_manager = LlamaTranslatorManager()
    return _default_manager
