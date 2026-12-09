"""Streaming interpretation pipeline and per-WebSocket ``/v1/interpret`` session."""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import websockets
from fastapi import WebSocket, WebSocketDisconnect
from websockets.exceptions import ConnectionClosed

from .committer import SegmentCommitter
from .lang import (
    normalize_asr_language,
    resolve_segment_language,
    resolve_tgt,
    strip_qwen3_prefix,
    to_asr_language,
    to_flores,
)
from .translator import HttpTranslatorClient, TranslatorError

logger = logging.getLogger(__name__)

EventSink = Callable[[dict[str, Any]], Awaitable[None]]

DEFAULT_MAX_COMMIT_QUEUE = 64


@dataclass
class SessionConfig:
    asr_ws_url: str
    src: str
    tgt: str
    translator: HttpTranslatorClient | None
    translator_label: str
    tail_debounce_ms: float = 250.0
    asr_vad_silence_ms: int | None = 900
    asr_connect_timeout_s: float = 5.0
    stop_flush_timeout_s: float = 5.0
    max_commit_queue: int = DEFAULT_MAX_COMMIT_QUEUE


@dataclass
class _CommitJob:
    seg: int
    committed_source: str
    delta: str
    lang: str
    is_final: bool
    submitted_at: float
    passthrough_tail: str = ""


@dataclass
class _TailJob:
    seg: int
    tail_source: str
    lang: str
    submitted_at: float
    ready_at: float


@dataclass
class _SegCaptionState:
    rev: int = 0
    committed_source: str = ""
    committed_caption: str = ""
    finalized: bool = False


def build_asr_ws_url(
    base_url: str,
    src: str,
    vad_silence_ms: int | None = 900,
) -> str:
    """Attach ``language`` (and server-side VAD ``vad_silence_ms``) to ASR WS URL.

    Never sets ``vad=none`` so `/asr/stream` runs server-side VAD auto-finalize
    for per-sentence finals during continuous speech.
    """
    parts = urlsplit(base_url)
    params = dict(parse_qsl(parts.query, keep_blank_values=True))
    params["language"] = to_asr_language(src)
    if vad_silence_ms is not None and "vad_silence_ms" not in params:
        params["vad_silence_ms"] = str(vad_silence_ms)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(params), parts.fragment))


def is_sessions_full_exception(exc: BaseException) -> bool:
    """Return True if ``exc`` represents an ASR ``sessions_full`` rejection (WS 4429 or HTTP 503)."""
    if isinstance(exc, ConnectionClosed):
        return exc.rcvd is not None and exc.rcvd.code == 4429
    resp = getattr(exc, "response", None)
    if resp is not None and getattr(resp, "status_code", None) == 503:
        return True
    return getattr(exc, "status_code", None) == 503


class InterpretPipeline:
    """Transport-agnostic pipeline: ASR WS + SegmentCommitter + translation worker.

    Consumes 16 kHz mono PCM16 frames from an async audio source and emits
    protocol events (``ready``, ``source``, ``caption``, ``error``) to ``sink``.
    Preserves monotonic ``seg`` numbering (via ``initial_seg``) and bounded
    long-running memory.
    """

    def __init__(
        self,
        config: SessionConfig,
        sink: EventSink,
        *,
        emit_ready: bool = True,
        emit_asr_errors: bool = True,
        fail_on_asr_error_msg: bool = False,
        on_asr_failed: Callable[[str], None] | None = None,
        on_asr_ws_closed: Callable[[], None] | None = None,
        initial_seg: int = 0,
        session_id: str | None = None,
    ) -> None:
        self._cfg = config
        self._sink = sink
        self._emit_ready = emit_ready
        self._emit_asr_errors = emit_asr_errors
        self._fail_on_asr_error_msg = fail_on_asr_error_msg
        self._on_asr_failed = on_asr_failed
        self._on_asr_ws_closed = on_asr_ws_closed
        self._session_id = session_id or uuid.uuid4().hex[:12]

        self._committer = SegmentCommitter(strategy="retranslation")
        self._emit_lock = asyncio.Lock()

        # Segment tracking on the ASR ingest side
        self._seg: int = initial_seg
        self._seg_asr_lang: str | None = None
        self._seg_has_emitted_source: bool = False
        self._seg_committed_source: str = ""
        self._seg_last_text: str = ""

        # Translation pipeline state (consumed by single worker; bounded for long sessions)
        self._max_commit_queue = max(1, config.max_commit_queue)
        self._commit_queue: deque[_CommitJob] = deque()
        self._pending_tail: _TailJob | None = None
        self._work_event = asyncio.Event()
        self._stop_worker = False
        self._caption_states: dict[int, _SegCaptionState] = {}
        self._finalized_max_seg: int = initial_seg - 1

        # Lifecycle & ASR connection state
        self._asr_ws: Any = None
        self._asr_connecting: bool = False
        self._eos_deadline: float | None = None

        self._stop_requested = asyncio.Event()
        self._eos_sent = asyncio.Event()
        self._aborted = asyncio.Event()

        self.asr_connected = asyncio.Event()
        self.asr_ws_closed = asyncio.Event()
        self.asr_failed_event = asyncio.Event()
        self.asr_connect_failed: bool = False
        self.asr_failed: bool = False
        self.asr_reject_reason: str | None = None
        self.received_asr_transcript: bool = False
        self.last_error: str | None = None

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def current_seg(self) -> int:
        return self._seg

    @property
    def is_aborted(self) -> bool:
        return self._aborted.is_set()

    @property
    def has_open_asr_ws(self) -> bool:
        return self._asr_ws is not None and not self.asr_failed

    @property
    def has_asr_connection(self) -> bool:
        return self._asr_ws is not None or self._asr_connecting

    def set_emit_asr_errors(self, enabled: bool) -> None:
        self._emit_asr_errors = enabled

    def request_stop(self) -> None:
        self._stop_requested.set()

    def abort(self) -> None:
        self._aborted.set()

    async def _emit(self, payload: dict[str, Any]) -> None:
        if self._aborted.is_set():
            return
        async with self._emit_lock:
            if self._aborted.is_set():
                return
            try:
                await self._sink(payload)
            except Exception:
                self.abort()

    def _notify_asr_failed(self, message: str) -> None:
        self.asr_failed = True
        self.last_error = message
        self.asr_failed_event.set()
        if self._on_asr_failed is not None:
            with contextlib.suppress(Exception):
                self._on_asr_failed(message)

    async def _emit_error(self, code: str, message: str) -> None:
        self.last_error = message
        await self._emit({"type": "error", "code": code, "message": message})

    def _is_passthrough(self, lang: str) -> bool:
        return self._cfg.translator is None or lang == resolve_tgt(self._cfg.tgt, lang)

    def _caption_lang(self, src_lang: str) -> str:
        return src_lang if self._is_passthrough(src_lang) else resolve_tgt(self._cfg.tgt, src_lang)

    def _get_caption_state(self, seg: int) -> _SegCaptionState:
        state = self._caption_states.get(seg)
        if state is None:
            state = _SegCaptionState()
            self._caption_states[seg] = state
        return state

    def _is_seg_finalized(self, seg: int) -> bool:
        if seg <= self._finalized_max_seg:
            return True
        state = self._caption_states.get(seg)
        return state is not None and state.finalized

    def _enqueue_commit(self, job: _CommitJob) -> None:
        """Append a commit job while keeping queue length strictly bounded and ordered.

        Supersedes any queued non-final commit for the same ``seg`` (cumulative
        translation makes earlier prefixes redundant). If still at capacity,
        drops the oldest non-final job first, else the oldest queued job.
        """
        for idx in range(len(self._commit_queue) - 1, -1, -1):
            existing = self._commit_queue[idx]
            if existing.seg == job.seg and not existing.is_final:
                del self._commit_queue[idx]
                break

        while len(self._commit_queue) >= self._max_commit_queue:
            dropped = False
            for idx, existing in enumerate(self._commit_queue):
                if not existing.is_final:
                    del self._commit_queue[idx]
                    dropped = True
                    break
            if not dropped:
                evicted = self._commit_queue.popleft()
                if evicted.is_final:
                    self._finalized_max_seg = max(self._finalized_max_seg, evicted.seg)
                self._caption_states.pop(evicted.seg, None)
                logger.warning(
                    "Translation commit backlog full (%d); dropping oldest queued seg=%d",
                    self._max_commit_queue,
                    evicted.seg,
                )

        self._commit_queue.append(job)
        self._work_event.set()

    async def _connect_asr(self, asr_url: str) -> Any:
        return await asyncio.wait_for(
            websockets.connect(asr_url, max_size=None),
            timeout=self._cfg.asr_connect_timeout_s,
        )

    async def _close_asr_ws(self) -> None:
        ws_to_close = self._asr_ws
        self._asr_ws = None
        closed_live_ws = ws_to_close is not None
        if ws_to_close is not None:
            with contextlib.suppress(asyncio.TimeoutError, Exception):
                await asyncio.wait_for(ws_to_close.close(), timeout=1.0)
        self.asr_ws_closed.set()
        if closed_live_ws and self._on_asr_ws_closed is not None:
            with contextlib.suppress(Exception):
                self._on_asr_ws_closed()

    async def _send_eos_once(self) -> None:
        """Single shutdown path for sender: mark stop, send empty EOS frame if connected."""
        if self._aborted.is_set() or self._eos_sent.is_set():
            return
        self._stop_requested.set()
        self._eos_deadline = time.monotonic() + self._cfg.stop_flush_timeout_s
        ws = self._asr_ws
        if ws is not None:
            with contextlib.suppress(ConnectionClosed, asyncio.TimeoutError, Exception):
                await asyncio.wait_for(
                    ws.send(b""),
                    timeout=min(1.0, max(0.05, self._cfg.stop_flush_timeout_s)),
                )
        self._eos_sent.set()

    async def run(self, audio_source: AsyncIterator[bytes]) -> bool:
        """Run pipeline until audio_source finishes, ASR closes, or aborted.

        Returns True if the initial ASR connection succeeded, False otherwise.
        Exceptions raised by ``audio_source`` are propagated after cleanup.
        """
        if self._stop_requested.is_set() or self._aborted.is_set():
            self.asr_connected.set()
            self.asr_ws_closed.set()
            return False

        asr_url = build_asr_ws_url(
            self._cfg.asr_ws_url,
            self._cfg.src,
            self._cfg.asr_vad_silence_ms,
        )
        self._asr_connecting = True
        try:
            asr_ws = await self._connect_asr(asr_url)
        except Exception as exc:
            self._asr_connecting = False
            if is_sessions_full_exception(exc):
                self.asr_reject_reason = "sessions_full"
                logger.warning("ASR rejected connection: sessions_full (HTTP 503) (%s): %s", asr_url, exc)
                msg = f"ASR rejected connection: sessions_full ({exc})"
            else:
                logger.warning("Failed to connect to ASR (%s): %s", asr_url, exc)
                msg = f"ASR connection failed: {exc}"
            self.asr_connect_failed = True
            self.asr_connected.set()
            self.asr_ws_closed.set()
            if not self._stop_requested.is_set() and not self._aborted.is_set():
                if self._emit_asr_errors:
                    await self._emit_error("asr_unavailable", msg)
                self._notify_asr_failed(msg)
            return False
        finally:
            self._asr_connecting = False

        if self._stop_requested.is_set() or self._aborted.is_set():
            with contextlib.suppress(Exception):
                await asr_ws.close()
            self.asr_connected.set()
            self.asr_ws_closed.set()
            return True

        self._asr_ws = asr_ws
        self.asr_connected.set()

        audio_exc: BaseException | None = None
        try:
            if self._emit_ready:
                await self._emit(
                    {
                        "type": "ready",
                        "session_id": self._session_id,
                        "src": self._cfg.src,
                        "tgt": self._cfg.tgt,
                        "translator": self._cfg.translator_label,
                    }
                )

            worker_task = asyncio.create_task(self._translation_worker())
            audio_task = asyncio.create_task(self._audio_to_asr(audio_source))
            asr_task = asyncio.create_task(self._asr_to_pipeline())

            try:
                done, _ = await asyncio.wait(
                    {audio_task, asr_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )

                if audio_task in done:
                    if not audio_task.cancelled():
                        audio_exc = audio_task.exception()
                    if audio_exc is not None or self._aborted.is_set():
                        asr_task.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await asr_task
                    else:
                        # Graceful stop (or ASR closed during send): wait for ASR task to finish.
                        await asr_task
                elif asr_task in done:
                    audio_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await audio_task
            finally:
                # Always cancel/join audio_task and asr_task, then close the ASR WS immediately
                # BEFORE draining potentially slow translation jobs so the ASR slot is released
                # independently of translation backlog.
                try:
                    for task in (audio_task, asr_task):
                        if not task.done():
                            task.cancel()
                    for task in (audio_task, asr_task):
                        with contextlib.suppress(asyncio.CancelledError, Exception):
                            await task
                finally:
                    try:
                        await self._close_asr_ws()
                    finally:
                        self._stop_worker = True
                        self._pending_tail = None
                        self._work_event.set()
                        if self._aborted.is_set() or audio_exc is not None:
                            worker_task.cancel()
                            with contextlib.suppress(asyncio.CancelledError):
                                await worker_task
                        else:
                            try:
                                await worker_task
                            except asyncio.CancelledError:
                                worker_task.cancel()
                                with contextlib.suppress(asyncio.CancelledError):
                                    await worker_task
                                raise
        finally:
            await self._close_asr_ws()

        if audio_exc is not None:
            raise audio_exc
        return True

    async def _audio_to_asr(self, audio_source: AsyncIterator[bytes]) -> None:
        asr_send_closed = False
        try:
            async for frame in audio_source:
                if self._aborted.is_set() or self._stop_requested.is_set():
                    break
                if not frame:
                    continue
                ws = self._asr_ws
                if ws is None:
                    asr_send_closed = True
                    break
                try:
                    await asyncio.wait_for(
                        ws.send(frame),
                        timeout=max(0.5, self._cfg.stop_flush_timeout_s),
                    )
                except ConnectionClosed as exc:
                    if is_sessions_full_exception(exc):
                        self.asr_reject_reason = "sessions_full"
                    asr_send_closed = True
                    break
                except asyncio.TimeoutError:
                    asr_send_closed = True
                    break
        except asyncio.CancelledError:
            raise
        except Exception:
            self._aborted.set()
            raise
        else:
            if not self._aborted.is_set() and not asr_send_closed:
                await self._send_eos_once()
        finally:
            # Explicitly close async generator sources (e.g. ALSA capture) on early break/return
            # so teardown never waits for garbage collection.
            aclose = getattr(audio_source, "aclose", None)
            if aclose is not None:
                with contextlib.suppress(Exception, asyncio.CancelledError):
                    await asyncio.shield(aclose())

    def _eos_remaining_s(self) -> float:
        if self._eos_deadline is None:
            return self._cfg.stop_flush_timeout_s
        return max(0.0, self._eos_deadline - time.monotonic())

    async def _recv_asr_with_stop_guard(self, asr_ws: Any) -> Any:
        """Receive one ASR message, enforcing a single total deadline after stop/EOS."""
        if self._eos_sent.is_set():
            remaining = self._eos_remaining_s()
            if remaining <= 0.0:
                return None
            recv_task = asyncio.create_task(asr_ws.recv())
            try:
                return await asyncio.wait_for(recv_task, timeout=remaining)
            except asyncio.TimeoutError:
                recv_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await recv_task
                return None

        recv_task = asyncio.create_task(asr_ws.recv())
        eos_task = asyncio.create_task(self._eos_sent.wait())
        try:
            done, _ = await asyncio.wait(
                {recv_task, eos_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if recv_task in done:
                eos_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await eos_task
                return recv_task.result()

            # EOS was just sent while recv_task is pending: enforce remaining EOS deadline.
            remaining = self._eos_remaining_s()
            if remaining <= 0.0:
                recv_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await recv_task
                return None
            try:
                return await asyncio.wait_for(recv_task, timeout=remaining)
            except asyncio.TimeoutError:
                recv_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await recv_task
                return None
        finally:
            if not recv_task.done():
                recv_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await recv_task
            if not eos_task.done():
                eos_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await eos_task

    async def _asr_to_pipeline(self) -> None:
        unexpected_close = False
        unexpected_close_msg: str | None = None
        try:
            while True:
                if self._stop_requested.is_set() and self._asr_ws is None:
                    break
                asr_ws = self._asr_ws
                if asr_ws is None:
                    break
                try:
                    raw = await self._recv_asr_with_stop_guard(asr_ws)
                except ConnectionClosed as exc:
                    if is_sessions_full_exception(exc):
                        self.asr_reject_reason = "sessions_full"
                        reason_suffix = (
                            f" ({exc.rcvd.reason})"
                            if (exc.rcvd is not None and exc.rcvd.reason)
                            else ""
                        )
                        close_msg = f"ASR rejected connection: sessions_full (close 4429{reason_suffix})"
                        logger.warning("%s", close_msg)
                        if not self._stop_requested.is_set() and not self._aborted.is_set():
                            unexpected_close = True
                            unexpected_close_msg = close_msg
                    elif not self._stop_requested.is_set() and not self._aborted.is_set():
                        unexpected_close = True
                    break

                if raw is None:
                    # Stop flush timeout reached without ASR closing.
                    break

                if isinstance(raw, bytes):
                    continue

                try:
                    msg = json.loads(raw)
                except ValueError:
                    continue
                if not isinstance(msg, dict):
                    continue

                msg_type = msg.get("type")
                if msg_type in ("vad_endpoint", "busy", "reset"):
                    continue
                if msg_type == "error" or ("error" in msg and "text" not in msg):
                    err_text = str(msg.get("error") or msg.get("message") or "ASR error")
                    self.last_error = err_text
                    if self._emit_asr_errors:
                        await self._emit_error("asr_unavailable", err_text)
                    if self._fail_on_asr_error_msg:
                        self._notify_asr_failed(err_text)
                        break
                    continue
                if "text" not in msg:
                    continue

                self.received_asr_transcript = True
                raw_text = msg.get("text") or ""
                if not isinstance(raw_text, str):
                    raw_text = str(raw_text)

                clean_text, prefix_lang = strip_qwen3_prefix(raw_text)
                reported_lang = (
                    normalize_asr_language(msg.get("language"))
                    or normalize_asr_language(msg.get("detected_language"))
                    or prefix_lang
                )
                if reported_lang is not None:
                    self._seg_asr_lang = reported_lang

                is_final = bool(msg.get("is_final", False))
                if is_final:
                    await self._handle_asr_final(clean_text)
                    if self._eos_sent.is_set() and msg.get("endpoint") != "vad":
                        break
                else:
                    await self._handle_asr_partial(clean_text)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("ASR reader error: %s", exc)
            if not self._stop_requested.is_set() and not self._aborted.is_set():
                unexpected_close = True

        # Flush any uncommitted partial text if ASR exited cleanly or timed out on stop.
        if self._seg_has_emitted_source and not self._aborted.is_set():
            await self._handle_asr_final(self._seg_last_text)

        if unexpected_close:
            msg = unexpected_close_msg or "ASR connection closed unexpectedly"
            if self._emit_asr_errors:
                await self._emit_error("asr_unavailable", msg)
            self._notify_asr_failed(msg)

    async def _handle_asr_partial(self, text: str) -> None:
        if not text and not self._seg_has_emitted_source:
            return

        events = self._committer.push_partial(text)
        if not events:
            self._seg_last_text = text
            return

        now = time.monotonic()
        lang = resolve_segment_language(self._cfg.src, self._seg_asr_lang, text)
        passthrough = self._is_passthrough(lang)

        for ev in events:
            self._seg_has_emitted_source = True
            self._seg_committed_source = ev.committed_source
            self._seg_last_text = text

            await self._emit(
                {
                    "type": "source",
                    "seg": self._seg,
                    "committed": ev.committed_source,
                    "tail": ev.tail_source,
                    "is_final": False,
                    "lang": lang,
                }
            )

            if ev.kind == "commit":
                if passthrough:
                    self._enqueue_commit(
                        _CommitJob(
                            seg=self._seg,
                            committed_source=ev.committed_source,
                            delta=ev.source_text,
                            lang=lang,
                            is_final=False,
                            submitted_at=now,
                            passthrough_tail=ev.tail_source,
                        )
                    )
                    if self._pending_tail is not None and self._pending_tail.seg == self._seg:
                        self._pending_tail = None
                else:
                    self._enqueue_commit(
                        _CommitJob(
                            seg=self._seg,
                            committed_source=ev.committed_source,
                            delta=ev.source_text,
                            lang=lang,
                            is_final=False,
                            submitted_at=now,
                        )
                    )
                    if ev.tail_source:
                        self._schedule_tail(self._seg, ev.tail_source, lang, now)
                    elif self._pending_tail is not None and self._pending_tail.seg == self._seg:
                        self._pending_tail = None
            elif ev.kind == "tail":
                self._schedule_tail(self._seg, ev.tail_source, lang, now)

            self._work_event.set()

    async def _handle_asr_final(self, text: str) -> None:
        prev_committed = self._seg_committed_source
        events = self._committer.finalize(text)

        if not text and not self._seg_has_emitted_source:
            self._seg_asr_lang = None
            self._seg_committed_source = ""
            self._seg_last_text = ""
            return

        now = time.monotonic()
        if events:
            final_ev = events[-1]
            committed_source = final_ev.committed_source
            delta = final_ev.source_text
        else:
            committed_source = text if text else prev_committed
            delta = (
                committed_source[len(prev_committed) :]
                if committed_source.startswith(prev_committed)
                else ""
            )

        lang = resolve_segment_language(self._cfg.src, self._seg_asr_lang, committed_source)
        seg = self._seg

        await self._emit(
            {
                "type": "source",
                "seg": seg,
                "committed": committed_source,
                "tail": "",
                "is_final": True,
                "lang": lang,
            }
        )

        # Drop any pending tail for this seg before enqueueing the final commit.
        if self._pending_tail is not None and self._pending_tail.seg <= seg:
            self._pending_tail = None

        self._enqueue_commit(
            _CommitJob(
                seg=seg,
                committed_source=committed_source,
                delta=delta,
                lang=lang,
                is_final=True,
                submitted_at=now,
            )
        )

        # Advance to next segment.
        self._seg += 1
        self._seg_asr_lang = None
        self._seg_has_emitted_source = False
        self._seg_committed_source = ""
        self._seg_last_text = ""

    def _schedule_tail(self, seg: int, tail_source: str, lang: str, now: float) -> None:
        debounce_s = 0.0 if self._is_passthrough(lang) else max(0.0, self._cfg.tail_debounce_ms / 1000.0)
        self._pending_tail = _TailJob(
            seg=seg,
            tail_source=tail_source,
            lang=lang,
            submitted_at=now,
            ready_at=now + debounce_s,
        )

    async def _translate_or_fallback(
        self,
        text: str,
        lang: str,
        fallback: str,
    ) -> str:
        if not text:
            return ""
        if self._is_passthrough(lang):
            return text
        assert self._cfg.translator is not None
        try:
            translated = await self._cfg.translator.translate(
                text,
                src_lang=to_flores(lang),
                tgt_lang=to_flores(resolve_tgt(self._cfg.tgt, lang)),
            )
            return translated if translated else fallback
        except TranslatorError as exc:
            await self._emit_error("translator_unavailable", str(exc))
            return fallback

    async def _translation_worker(self) -> None:
        try:
            while True:
                # 1. Always process committed/final jobs in strict FIFO order.
                if self._commit_queue:
                    job = self._commit_queue.popleft()
                    await self._process_commit_job(job)
                    continue

                # 2. Exit once stop is requested and all committed jobs are drained.
                if self._stop_worker:
                    return

                # 3. Handle debounced tail re-translation (latest only).
                tail_job = self._pending_tail
                if tail_job is None:
                    self._work_event.clear()
                    if self._commit_queue or self._pending_tail is not None or self._stop_worker:
                        continue
                    await self._work_event.wait()
                    continue

                if self._is_seg_finalized(tail_job.seg):
                    if self._pending_tail is tail_job:
                        self._pending_tail = None
                    continue

                remaining = tail_job.ready_at - time.monotonic()
                if remaining > 0:
                    self._work_event.clear()
                    if self._commit_queue or self._stop_worker or self._pending_tail is not tail_job:
                        continue
                    try:
                        await asyncio.wait_for(self._work_event.wait(), timeout=remaining)
                    except asyncio.TimeoutError:
                        pass
                    continue

                # Debounce elapsed and commit queue is empty; claim this tail job.
                self._pending_tail = None
                await self._process_tail_job(tail_job)
        except asyncio.CancelledError:
            raise

    async def _process_commit_job(self, job: _CommitJob) -> None:
        state = self._get_caption_state(job.seg)
        needs_translate = bool(job.committed_source) and (
            job.committed_source != state.committed_source or not state.committed_caption
        )

        if needs_translate:
            if state.committed_caption:
                if state.committed_source and job.committed_source.startswith(state.committed_source):
                    untranslated = job.committed_source[len(state.committed_source) :]
                else:
                    untranslated = job.delta
                fallback = (
                    f"{state.committed_caption} {untranslated}".strip()
                    if untranslated
                    else state.committed_caption
                )
            else:
                fallback = job.committed_source
            translated = await self._translate_or_fallback(
                job.committed_source,
                job.lang,
                fallback=fallback,
            )
            state.committed_source = job.committed_source
            state.committed_caption = translated

        if job.is_final:
            state.finalized = True
            self._finalized_max_seg = max(self._finalized_max_seg, job.seg)
            if self._pending_tail is not None and self._pending_tail.seg <= job.seg:
                self._pending_tail = None

        state.rev += 1
        latency_ms = max(0, int(round((time.monotonic() - job.submitted_at) * 1000)))
        tail_out = "" if job.is_final else job.passthrough_tail

        await self._emit(
            {
                "type": "caption",
                "seg": job.seg,
                "rev": state.rev,
                "committed": state.committed_caption,
                "tail": tail_out,
                "is_final": job.is_final,
                "lang": self._caption_lang(job.lang),
                "latency_ms": latency_ms,
            }
        )

        # Retire finalized segment state so long-running sessions stay O(1) in memory.
        if job.is_final:
            self._caption_states.pop(job.seg, None)

    async def _process_tail_job(self, job: _TailJob) -> None:
        if self._is_seg_finalized(job.seg):
            return
        state = self._get_caption_state(job.seg)

        translated_tail = await self._translate_or_fallback(
            job.tail_source,
            job.lang,
            fallback=job.tail_source,
        )

        # Re-check after awaiting translation so we never emit after finalize.
        if self._is_seg_finalized(job.seg) or self._aborted.is_set():
            return

        state.rev += 1
        latency_ms = max(0, int(round((time.monotonic() - job.submitted_at) * 1000)))
        await self._emit(
            {
                "type": "caption",
                "seg": job.seg,
                "rev": state.rev,
                "committed": state.committed_caption,
                "tail": translated_tail,
                "is_final": False,
                "lang": self._caption_lang(job.lang),
                "latency_ms": latency_ms,
            }
        )


class InterpretSession:
    """Runs one ``/v1/interpret`` WebSocket session (client audio source + single-WS sink)."""

    def __init__(self, client_ws: WebSocket, config: SessionConfig) -> None:
        self._ws = client_ws
        self._cfg = config
        self._client_disconnected = asyncio.Event()
        self._send_lock = asyncio.Lock()
        self._pipeline = InterpretPipeline(
            config=config,
            sink=self._send_json,
            emit_ready=True,
        )

    async def _send_json(self, payload: dict[str, Any]) -> None:
        if self._client_disconnected.is_set():
            return
        async with self._send_lock:
            if self._client_disconnected.is_set():
                return
            try:
                await self._ws.send_json(payload)
            except Exception:
                self._client_disconnected.set()
                self._pipeline.abort()

    async def _client_audio_source(self) -> AsyncIterator[bytes]:
        try:
            while True:
                msg = await self._ws.receive()
                msg_type = msg.get("type")
                if msg_type == "websocket.disconnect":
                    self._client_disconnected.set()
                    self._pipeline.abort()
                    return

                data = msg.get("bytes")
                if data is not None:
                    if len(data) == 0:
                        continue
                    yield data
                    continue

                text = msg.get("text")
                if text is not None:
                    try:
                        payload = json.loads(text)
                    except ValueError:
                        await self._send_json(
                            {
                                "type": "error",
                                "code": "bad_request",
                                "message": "Invalid JSON message",
                            }
                        )
                        continue
                    if not isinstance(payload, dict):
                        await self._send_json(
                            {
                                "type": "error",
                                "code": "bad_request",
                                "message": "Expected JSON object",
                            }
                        )
                        continue
                    if payload.get("type") == "stop":
                        return
        except WebSocketDisconnect:
            self._client_disconnected.set()
            self._pipeline.abort()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("Client reader ended with error: %s", exc)
            self._client_disconnected.set()
            self._pipeline.abort()

    async def run(self) -> None:
        try:
            connected = await self._pipeline.run(self._client_audio_source())
        finally:
            if not self._client_disconnected.is_set():
                close_code = 1011 if self._pipeline.asr_connect_failed else 1000
                with contextlib.suppress(Exception):
                    await self._ws.close(code=close_code)
        _ = connected
