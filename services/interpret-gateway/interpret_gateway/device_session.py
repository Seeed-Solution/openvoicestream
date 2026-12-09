"""Singleton device-mic session manager, self-recovery, and ``/v1/captions`` subscriber fan-out."""
from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import math
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect

from .asr_probe import probe_asr_readyz_state
from .audio_capture import (
    AudioConfigError,
    AudioDeviceLost,
    alsa_audio_source,
    compile_device_regex,
    list_audio_devices,
    match_audio_device,
    pcm16_sum_squares,
    rms_dbfs_from_sum_squares,
)
from .lang import VALID_SRC
from .session import InterpretPipeline, SessionConfig
from .translator import HttpTranslatorClient

logger = logging.getLogger(__name__)

MAX_HISTORY_SEGS = 20
DEFAULT_SUBSCRIBER_QUEUE_SIZE = 128
DEFAULT_LEVEL_INTERVAL_S = 0.2
DEFAULT_DEVICE_POLL_INTERVAL_S = 2.0
DEFAULT_ASR_RECONNECT_MIN_S = 1.0
DEFAULT_ASR_RECONNECT_MAX_S = 10.0
DEFAULT_ASR_SLOT_POLL_INTERVAL_S = 0.5
DEFAULT_ASR_SLOT_STUCK_TIMEOUT_S = 10.0
MAX_AUDIO_PIPE_QUEUE = 8

AudioSourceFactory = Callable[..., AsyncIterator[bytes]]
DeviceLister = Callable[[], Awaitable[list[dict[str, Any]]]]
AsrReadyzProber = Callable[[str], Awaitable[str]]


class SessionConflictError(RuntimeError):
    """Raised when a control action is invalid for the current session state."""

    def __init__(self, status: dict[str, Any], message: str = "Invalid session state") -> None:
        super().__init__(message)
        self.status = status


@dataclass
class _SegHistory:
    latest_source: dict[str, Any] | None = None
    latest_caption: dict[str, Any] | None = None


class CaptionSubscriber:
    """Bounded per-subscriber queue that drops oldest ``level`` events before overflowing."""

    def __init__(self, maxsize: int = DEFAULT_SUBSCRIBER_QUEUE_SIZE) -> None:
        self.maxsize = max(1, maxsize)
        self._buf: deque[dict[str, Any]] = deque()
        self._wake = asyncio.Event()
        self.overflow_event = asyncio.Event()
        self.overflowed: bool = False
        self.closed: bool = False

    def _drop_oldest_level(self) -> bool:
        for idx, ev in enumerate(self._buf):
            if ev.get("type") == "level":
                del self._buf[idx]
                return True
        return False

    def enqueue(self, event: dict[str, Any]) -> bool:
        """Synchronously enqueue an event without blocking the broadcaster.

        Returns ``False`` if the subscriber overflowed (or is already closed).
        """
        if self.closed or self.overflowed:
            return False

        if len(self._buf) >= self.maxsize:
            if not self._drop_oldest_level():
                if event.get("type") == "level":
                    # Ephemeral telemetry does not evict captions or kill a subscriber.
                    return True
                self.overflowed = True
                self.overflow_event.set()
                self._wake.set()
                return False

        self._buf.append(event)
        self._wake.set()
        return True

    async def get(self) -> dict[str, Any] | None:
        """Pop the next queued event, or return ``None`` if closed/overflowed."""
        while not self._buf:
            if self.closed or self.overflowed:
                return None
            self._wake.clear()
            if self._buf or self.closed or self.overflowed:
                break
            await self._wake.wait()
        if self.closed or self.overflowed:
            return None
        return self._buf.popleft()

    def close(self) -> None:
        self.closed = True
        self._wake.set()


class _BoundedAudioPipe:
    """Bounded frame handoff from capture loop to one ``InterpretPipeline`` instance.

    Drops oldest audio frames when full so an ASR stall never buffers unboundedly.
    ``close()`` appends a ``None`` sentinel that cleanly ends the pipeline iterator
    (triggering EOS finalization of any interrupted segment).
    """

    def __init__(self, maxsize: int = MAX_AUDIO_PIPE_QUEUE) -> None:
        self._maxsize = max(1, maxsize)
        self._buf: deque[bytes] = deque()
        self._closed = False
        self._wake = asyncio.Event()

    def push(self, frame: bytes) -> None:
        if self._closed:
            return
        while len(self._buf) >= self._maxsize:
            self._buf.popleft()
        self._buf.append(frame)
        self._wake.set()

    def close(self, *, drop_buffered: bool = False) -> None:
        if drop_buffered:
            self._buf.clear()
        self._closed = True
        self._wake.set()

    async def iterate(self) -> AsyncIterator[bytes]:
        while True:
            while self._buf:
                yield self._buf.popleft()
            if self._closed:
                return
            self._wake.clear()
            if self._buf or self._closed:
                continue
            await self._wake.wait()


class _SessionRun:
    """Per-session coordination state shared by capture and pipeline recovery loops."""

    def __init__(self) -> None:
        self.stop_event = asyncio.Event()
        self.mic_ok: bool = True
        self.asr_ok: bool = False
        self.mic_ready = asyncio.Event()
        self.mic_ready.set()
        self.want_asr = asyncio.Event()
        self.want_asr.set()
        self.asr_closed = asyncio.Event()
        self.asr_closed.set()
        self.asr_attempt_done = asyncio.Event()
        self.active_pipe: _BoundedAudioPipe | None = None
        self.fatal_error: str | None = None

    def close_active_pipe(self, *, drop_buffered: bool = False) -> None:
        pipe = self.active_pipe
        self.active_pipe = None
        if pipe is not None:
            pipe.close(drop_buffered=drop_buffered)


async def _sleep_interruptible(seconds: float, stop_event: asyncio.Event) -> bool:
    """Sleep up to ``seconds``, returning ``True`` immediately if ``stop_event`` fires."""
    if stop_event.is_set():
        return True
    try:
        await asyncio.wait_for(stop_event.wait(), timeout=max(0.0, seconds))
        return True
    except asyncio.TimeoutError:
        return stop_event.is_set()


async def _wait_either(ev_a: asyncio.Event, ev_b: asyncio.Event) -> None:
    if ev_a.is_set() or ev_b.is_set():
        return
    ta = asyncio.create_task(ev_a.wait())
    tb = asyncio.create_task(ev_b.wait())
    try:
        await asyncio.wait({ta, tb}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for t in (ta, tb):
            if not t.done():
                t.cancel()
        for t in (ta, tb):
            with contextlib.suppress(asyncio.CancelledError):
                await t


async def _sleep_until_events_or_timeout(
    seconds: float,
    *events: asyncio.Event,
) -> bool:
    """Sleep up to ``seconds``, returning ``True`` early if any event is set."""
    if any(ev.is_set() for ev in events):
        return True
    tasks = [asyncio.create_task(ev.wait()) for ev in events]
    try:
        done, _ = await asyncio.wait(
            tasks,
            timeout=max(0.0, seconds),
            return_when=asyncio.FIRST_COMPLETED,
        )
        return bool(done) or any(ev.is_set() for ev in events)
    finally:
        for t in tasks:
            if not t.done():
                t.cancel()
        for t in tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await t


def _utc_iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class DeviceSessionManager:
    """Singleton manager owning the device-mic pipeline, self-recovery, and ``/v1/captions`` fan-out."""

    def __init__(
        self,
        *,
        asr_ws_url: str,
        translator_getter: Callable[[], HttpTranslatorClient | None],
        translator_label: str = "mt-cpu",
        tail_debounce_ms: float = 250.0,
        asr_vad_silence_ms: int | None = 900,
        asr_connect_timeout_s: float = 5.0,
        stop_flush_timeout_s: float = 5.0,
        subscriber_queue_size: int = DEFAULT_SUBSCRIBER_QUEUE_SIZE,
        level_interval_s: float = DEFAULT_LEVEL_INTERVAL_S,
        device_poll_interval_s: float = DEFAULT_DEVICE_POLL_INTERVAL_S,
        asr_reconnect_min_s: float = DEFAULT_ASR_RECONNECT_MIN_S,
        asr_reconnect_max_s: float = DEFAULT_ASR_RECONNECT_MAX_S,
        asr_slot_poll_interval_s: float = DEFAULT_ASR_SLOT_POLL_INTERVAL_S,
        asr_slot_stuck_timeout_s: float = DEFAULT_ASR_SLOT_STUCK_TIMEOUT_S,
        auto_device_match: str = "4-Mic Array|XVF3800",
        audio_source_factory: AudioSourceFactory | None = None,
        device_lister: DeviceLister | None = None,
        asr_readyz_prober: AsrReadyzProber | None = None,
        external_asr_holder: Callable[[], bool] | None = None,
    ) -> None:
        self._asr_ws_url = asr_ws_url
        self._translator_getter = translator_getter
        self._translator_label = translator_label
        self._tail_debounce_ms = tail_debounce_ms
        self._asr_vad_silence_ms = asr_vad_silence_ms
        self._session_vad_silence_ms: int | None = None
        self._asr_connect_timeout_s = asr_connect_timeout_s
        self._stop_flush_timeout_s = stop_flush_timeout_s
        self._subscriber_queue_size = max(1, subscriber_queue_size)
        self._level_interval_s = max(0.02, level_interval_s)
        self._device_poll_interval_s = max(0.02, device_poll_interval_s)
        self._asr_reconnect_min_s = max(0.02, asr_reconnect_min_s)
        self._asr_reconnect_max_s = max(self._asr_reconnect_min_s, asr_reconnect_max_s)
        self._asr_slot_poll_interval_s = max(0.02, asr_slot_poll_interval_s)
        self._asr_slot_stuck_timeout_s = max(self._asr_slot_poll_interval_s, asr_slot_stuck_timeout_s)
        self._default_device_match = auto_device_match
        self._audio_source_factory: AudioSourceFactory = audio_source_factory or alsa_audio_source
        self._custom_device_lister: DeviceLister | None = device_lister
        self._asr_readyz_prober: AsrReadyzProber = asr_readyz_prober or probe_asr_readyz_state
        self._external_asr_holder = external_asr_holder

        self._lock = asyncio.Lock()
        self._generation: int = 0
        self._closing: bool = False

        self._state: str = "idle"
        self._desired_state: str = "idle"
        self._device: str | None = None
        self._device_name: str | None = None
        self._requested_device: str | None = None
        self._match_regex: str | None = None
        self._src: str = "auto"
        self._started_at: str | None = None
        self._seg: int = 0
        self._recover_attempts: int = 0
        self._error: str | None = None

        self._pipeline: InterpretPipeline | None = None
        self._runner_task: asyncio.Task[None] | None = None
        self._active_run: _SessionRun | None = None
        self._teardown_task: asyncio.Task[None] | None = None
        self._slot_watch_task: asyncio.Task[None] | None = None
        self._slot_watch_deadline: float | None = None
        self._asr_slot_stuck: bool = False

        self._history: dict[int, _SegHistory] = {}
        self._subscribers: set[CaptionSubscriber] = set()
        self._device_channels_cache: dict[tuple[str, str], int] = {}
        self._compiled_match_regex: Any = None

        # Level accumulator (reset on session start/stop)
        self._level_sum_sq: float = 0.0
        self._level_count: int = 0
        self._last_level_at: float = 0.0

    @property
    def state(self) -> str:
        return self._state

    @property
    def asr_slot_stuck(self) -> bool:
        return self._asr_slot_stuck

    @property
    def has_asr_connection(self) -> bool:
        pipeline = self._pipeline
        return pipeline is not None and pipeline.has_open_asr_ws

    @property
    def _holds_confirmed_asr_slot(self) -> bool:
        run = self._active_run
        pipeline = self._pipeline
        if run is not None and run.asr_ok and pipeline is not None and pipeline.has_open_asr_ws:
            return True
        if self._external_asr_holder is not None:
            return bool(self._external_asr_holder())
        return False

    @property
    def gateway_holds_asr_connection(self) -> bool:
        if self.has_asr_connection:
            return True
        if self._external_asr_holder is not None:
            return bool(self._external_asr_holder())
        return False

    def note_asr_readyz_ok(self) -> None:
        """Clear lingering-slot flag when ``/readyz`` reports ready."""
        self._asr_slot_stuck = False
        self._cancel_slot_watch()

    def _cancel_slot_watch(self) -> None:
        task = self._slot_watch_task
        self._slot_watch_task = None
        self._slot_watch_deadline = None
        if task is not None and not task.done():
            task.cancel()

    def _start_slot_release_watch(
        self,
        *,
        keep_if_active: bool = False,
        deadline: float | None = None,
    ) -> None:
        if self._closing:
            return
        if keep_if_active:
            if self._asr_slot_stuck:
                return
            if self._slot_watch_task is not None and not self._slot_watch_task.done():
                return
        self._cancel_slot_watch()
        effective_deadline = (
            deadline if deadline is not None else time.monotonic() + self._asr_slot_stuck_timeout_s
        )
        self._slot_watch_deadline = effective_deadline
        self._slot_watch_task = asyncio.create_task(
            self._watch_asr_slot_release(effective_deadline)
        )

    async def _probe_readyz_bounded(self, timeout_s: float) -> str:
        prober = self._asr_readyz_prober
        if prober is probe_asr_readyz_state:
            return await probe_asr_readyz_state(self._asr_ws_url, timeout_s=timeout_s)
        return await asyncio.wait_for(prober(self._asr_ws_url), timeout=timeout_s)

    async def _watch_asr_slot_release(self, deadline: float) -> None:
        """Poll ASR ``/readyz`` on a fixed monotonic cadence up to ``deadline`` to detect a lingering ``sessions_full`` slot."""
        poll_s = self._asr_slot_poll_interval_s
        next_probe_at = time.monotonic()
        last_state: str | None = None

        try:
            while True:
                if self._closing or self._holds_confirmed_asr_slot:
                    return

                now = time.monotonic()
                remaining = deadline - now
                if remaining <= 0.0:
                    if last_state is None:
                        try:
                            last_state = await asyncio.wait_for(
                                self._probe_readyz_bounded(min(0.5, poll_s)),
                                timeout=min(0.5, poll_s),
                            )
                        except (asyncio.TimeoutError, Exception):
                            last_state = "down"
                    if last_state == "sessions_full" and not self._holds_confirmed_asr_slot:
                        if not self._asr_slot_stuck:
                            self._asr_slot_stuck = True
                            logger.warning("asr slot not released after close")
                    return

                if now < next_probe_at:
                    sleep_s = min(next_probe_at - now, remaining)
                    if sleep_s > 0.0:
                        await asyncio.sleep(sleep_s)
                    continue

                probe_timeout = min(2.0, remaining)
                try:
                    state = await asyncio.wait_for(
                        self._probe_readyz_bounded(probe_timeout),
                        timeout=remaining,
                    )
                except asyncio.TimeoutError:
                    state = "down"

                if self._closing or self._holds_confirmed_asr_slot:
                    return

                last_state = state
                if state == "ok":
                    self._asr_slot_stuck = False
                    return
                if state == "not_supported":
                    return

                after = time.monotonic()
                next_probe_at += poll_s
                if next_probe_at <= after:
                    missed = int((after - next_probe_at) // poll_s) + 1
                    next_probe_at += missed * poll_s
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("ASR slot release watch error: %s", exc)
        finally:
            if self._slot_watch_task is asyncio.current_task():
                self._slot_watch_deadline = None

    def status(self) -> dict[str, Any]:
        return {
            "state": self._state,
            "device": self._device,
            "device_name": self._device_name,
            "src": self._src,
            "started_at": self._started_at,
            "seg": self._seg,
            "recover_attempts": self._recover_attempts,
            "error": self._error,
            "vad_silence_ms": self._effective_vad_silence_ms(),
        }

    def _effective_vad_silence_ms(self) -> int | None:
        if self._session_vad_silence_ms is not None:
            return self._session_vad_silence_ms
        return self._asr_vad_silence_ms

    def _session_event(self) -> dict[str, Any]:
        return {"type": "session", **self.status()}

    def _snapshot_events(self) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = [self._session_event()]
        for seg in sorted(self._history.keys())[-MAX_HISTORY_SEGS:]:
            snap = self._history[seg]
            if snap.latest_source is not None:
                events.append(snap.latest_source)
            if snap.latest_caption is not None:
                events.append(snap.latest_caption)
        return events

    def subscribe(self) -> tuple[CaptionSubscriber, list[dict[str, Any]]]:
        """Atomically capture snapshot + register subscriber (no awaits)."""
        initial = self._snapshot_events()
        sub = CaptionSubscriber(maxsize=self._subscriber_queue_size)
        self._subscribers.add(sub)
        return sub, initial

    def unsubscribe(self, sub: CaptionSubscriber) -> None:
        sub.close()
        self._subscribers.discard(sub)

    def broadcast(self, event: dict[str, Any]) -> None:
        """Non-blocking fan-out to all active caption subscribers."""
        for sub in list(self._subscribers):
            sub.enqueue(event)

    async def _list_devices_fast(self) -> list[dict[str, Any]]:
        """List capture devices without opening ALSA hardware for hw-params probes."""
        if self._custom_device_lister is not None:
            return await self._custom_device_lister()
        return await list_audio_devices(probe_channels=False)

    async def list_devices(self) -> list[dict[str, Any]]:
        if self._custom_device_lister is not None:
            return await self._custom_device_lister()
        # Never open physical hw:* devices for probing while a capture session is active
        # or recovering to avoid EBUSY contention.
        async with self._lock:
            can_probe = self._state not in ("running", "paused", "recovering")
        devices = await list_audio_devices(probe_channels=can_probe)
        for dev in devices:
            dev_id = dev.get("id")
            dev_name = dev.get("name")
            if not isinstance(dev_id, str) or not isinstance(dev_name, str):
                continue
            cache_key = (dev_id, dev_name)
            ch = dev.get("channels")
            if isinstance(ch, int):
                self._device_channels_cache[cache_key] = ch
            elif ch is None and cache_key in self._device_channels_cache:
                dev["channels"] = self._device_channels_cache[cache_key]
        return devices

    def _create_audio_source(
        self,
        device: str | None,
        channel: int | None,
        gain: float | None,
        *,
        expected_name: str | None = None,
        expected_regex: Any = None,
        on_opened: Callable[[str, str], None] | None = None,
    ) -> AsyncIterator[bytes]:
        factory = self._audio_source_factory
        if factory is alsa_audio_source:
            return alsa_audio_source(
                device,
                channel=channel,
                gain=gain,
                expected_name=expected_name,
                expected_regex=expected_regex,
                on_opened=on_opened,
            )
        try:
            sig = inspect.signature(factory)
            params = sig.parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            kwargs: dict[str, Any] = {}
            if has_var_kw or "channel" in params:
                kwargs["channel"] = channel
            if has_var_kw or "gain" in params:
                kwargs["gain"] = gain
            if has_var_kw or "expected_name" in params:
                kwargs["expected_name"] = expected_name
            if has_var_kw or "on_opened" in params:
                kwargs["on_opened"] = on_opened
            return factory(device, **kwargs)
        except (TypeError, ValueError):
            return factory(device)

    def _record_history(self, event: dict[str, Any]) -> None:
        ev_type = event.get("type")
        seg = event.get("seg")
        if ev_type not in ("source", "caption") or not isinstance(seg, int):
            return

        if seg not in self._history:
            if len(self._history) >= MAX_HISTORY_SEGS:
                oldest_seg = min(self._history.keys())
                if seg < oldest_seg:
                    return
                del self._history[oldest_seg]
            self._history[seg] = _SegHistory()

        entry = self._history[seg]
        if ev_type == "source":
            entry.latest_source = event
            if event.get("is_final"):
                self._seg = max(self._seg, seg + 1)
            else:
                self._seg = max(self._seg, seg)
        elif ev_type == "caption":
            entry.latest_caption = event

    def _reset_level(self) -> None:
        self._level_sum_sq = 0.0
        self._level_count = 0
        self._last_level_at = 0.0

    def _update_level(self, frame: bytes) -> None:
        sum_sq, count = pcm16_sum_squares(frame)
        self._level_sum_sq += sum_sq
        self._level_count += count
        now = time.monotonic()
        if self._last_level_at == 0.0 or (now - self._last_level_at) >= self._level_interval_s:
            rms_db = rms_dbfs_from_sum_squares(self._level_sum_sq, self._level_count)
            self._level_sum_sq = 0.0
            self._level_count = 0
            self._last_level_at = now
            self.broadcast({"type": "level", "rms_db": rms_db})

    async def _await_pending_teardown(self) -> None:
        teardown = self._teardown_task
        if teardown is not None and not teardown.done():
            await asyncio.shield(teardown)

    def _reconcile_state(self, run: _SessionRun, gen: int) -> None:
        """Single synchronous state convergence point for recovery/restore/error transitions."""
        if gen != self._generation:
            return
        # Handle fatal non-recoverable errors BEFORE checking stop_event so fatal error
        # teardown always publishes state="error".
        if run.fatal_error is not None:
            if self._state != "error":
                self._state = "error"
                self._error = run.fatal_error
                self.broadcast(self._session_event())
            return
        if run.stop_event.is_set():
            return

        if self._desired_state == "paused":
            if run.mic_ok:
                if self._state != "paused":
                    self._state = "paused"
                    self._error = None
                    self.broadcast(self._session_event())
            else:
                if self._state != "recovering":
                    self._state = "recovering"
                    self.broadcast(self._session_event())
            return

        if self._desired_state == "running":
            if run.mic_ok and run.asr_ok:
                if self._state != "running":
                    self._state = "running"
                    self._error = None
                    self.broadcast(self._session_event())
            else:
                if self._state != "recovering":
                    self._state = "recovering"
                    self.broadcast(self._session_event())

    async def start(
        self,
        *,
        device: str | None = None,
        src: str = "auto",
        channel: int | None = None,
        gain: float | None = None,
        device_name: str | None = None,
        match_regex: str | None = None,
        vad_silence_ms: int | None = None,
    ) -> dict[str, Any]:
        if src not in VALID_SRC:
            raise ValueError(f"Invalid src={src!r}; expected one of {VALID_SRC}")
        if device is not None:
            device = device.strip() or None
        if device is not None and (device.startswith("-") or "\x00" in device):
            raise ValueError(f"Invalid device={device!r}")
        if channel is not None:
            if isinstance(channel, bool) or not isinstance(channel, int) or channel < 0:
                raise ValueError(f"Invalid channel={channel!r}; expected non-negative integer")
        if gain is not None:
            if isinstance(gain, bool) or not isinstance(gain, (int, float)) or not math.isfinite(gain) or gain <= 0:
                raise ValueError(f"Invalid gain={gain!r}; expected finite positive number")
            gain = float(gain)

        # Reject concurrent Start immediately when active, stopping, or fatal cleanup still running.
        async with self._lock:
            if (
                self._state in ("running", "paused", "recovering")
                or (self._teardown_task is not None and not self._teardown_task.done())
                or (self._runner_task is not None and not self._runner_task.done())
            ):
                raise SessionConflictError(self.status(), "Device session is already active")

        # Resolve card name from current device list so USB re-plug can re-match by name
        # even if the card index (hw:N,0) changes later.
        resolved_name = device_name
        resolved_dev = device
        if resolved_name is None and resolved_dev is not None and resolved_dev != "default":
            with contextlib.suppress(Exception):
                listed = await self._list_devices_fast()
                for entry in listed:
                    if entry.get("id") == resolved_dev and isinstance(entry.get("name"), str):
                        resolved_name = entry["name"]
                        break

        async with self._lock:
            if (
                self._state in ("running", "paused", "recovering")
                or (self._teardown_task is not None and not self._teardown_task.done())
                or (self._runner_task is not None and not self._runner_task.done())
            ):
                raise SessionConflictError(self.status(), "Device session is already active")

            self._generation += 1
            gen = self._generation

            self._state = "running"
            self._desired_state = "running"
            self._requested_device = resolved_dev
            self._device = resolved_dev or "default"
            self._device_name = resolved_name
            self._match_regex = match_regex if match_regex is not None else (
                self._default_device_match if resolved_name is not None else None
            )
            self._compiled_match_regex = compile_device_regex(self._match_regex)
            self._src = src
            self._session_vad_silence_ms = vad_silence_ms
            self._started_at = _utc_iso_now()
            self._seg = 0
            self._recover_attempts = 0
            self._error = None
            self._history.clear()
            self._reset_level()

            run = _SessionRun()
            self._active_run = run
            self._pipeline = None

            self.broadcast(self._session_event())
            runner = asyncio.create_task(
                self._run_session(gen, run, resolved_dev, src, channel, gain)
            )
            self._runner_task = runner

        # Wait outside lock until initial ASR handshake finishes (or runner exits early).
        asr_wait = asyncio.create_task(run.asr_attempt_done.wait())
        try:
            await asyncio.wait(
                {asr_wait, runner},
                timeout=self._asr_connect_timeout_s + 1.0,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            if not asr_wait.done():
                asr_wait.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await asr_wait

        return self.status()

    async def pause(self) -> dict[str, Any]:
        run: _SessionRun | None = None
        pipeline_to_close: InterpretPipeline | None = None
        async with self._lock:
            if self._teardown_task is not None and not self._teardown_task.done():
                raise SessionConflictError(self.status(), "Device session is stopping")
            if self._state == "paused" and self._desired_state == "paused":
                run = self._active_run
                pipeline_to_close = self._pipeline
            elif self._state == "running" or (self._state == "paused" and self._desired_state == "running"):
                self._desired_state = "paused"
                run = self._active_run
                pipeline_to_close = self._pipeline
                if run is not None:
                    run.want_asr.clear()
                    run.asr_ok = False
                    run.close_active_pipe(drop_buffered=True)
                    run.asr_attempt_done.set()
                if pipeline_to_close is not None:
                    pipeline_to_close.request_stop()
            else:
                raise SessionConflictError(self.status(), f"Cannot pause from state={self._state!r}")

        if run is not None:
            wait_events: list[asyncio.Event] = [run.asr_closed, run.stop_event]
            if pipeline_to_close is not None:
                wait_events.append(pipeline_to_close.asr_ws_closed)
            wait_budget_s = max(self._stop_flush_timeout_s, self._asr_connect_timeout_s) + 2.0
            await _sleep_until_events_or_timeout(wait_budget_s, *wait_events)
            # If the ASR WS already closed while translation is still draining, wait briefly
            # for final caption/state reconciliation, but never leave the ASR WS open.
            if not run.asr_closed.is_set() and not run.stop_event.is_set():
                await _sleep_until_events_or_timeout(1.0, run.asr_closed, run.stop_event)
            if (
                not run.stop_event.is_set()
                and self._desired_state == "paused"
                and pipeline_to_close is not None
                and pipeline_to_close.has_open_asr_ws
            ):
                await pipeline_to_close._close_asr_ws()
            if self._desired_state == "paused" and not run.stop_event.is_set():
                self._reconcile_state(run, self._generation)
        return self.status()

    async def resume(self) -> dict[str, Any]:
        run: _SessionRun | None = None
        runner: asyncio.Task[None] | None = None
        attempt_ev: asyncio.Event | None = None
        async with self._lock:
            if self._teardown_task is not None and not self._teardown_task.done():
                raise SessionConflictError(self.status(), "Device session is stopping")
            if self._state == "running" and self._desired_state == "running":
                return self.status()
            if self._state != "paused" and self._desired_state != "paused":
                raise SessionConflictError(self.status(), f"Cannot resume from state={self._state!r}")
            run = self._active_run
            runner = self._runner_task
            if self._desired_state != "running":
                self._desired_state = "running"
                if run is not None:
                    attempt_ev = asyncio.Event()
                    run.asr_attempt_done = attempt_ev
                    run.want_asr.set()
            elif run is not None:
                attempt_ev = run.asr_attempt_done

        if run is not None and runner is not None and attempt_ev is not None:
            asr_wait = asyncio.create_task(attempt_ev.wait())
            try:
                await asyncio.wait(
                    {asr_wait, runner},
                    timeout=self._asr_connect_timeout_s + 1.0,
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                if not asr_wait.done():
                    asr_wait.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await asr_wait

        return self.status()

    async def _perform_teardown(
        self,
        runner: asyncio.Task[None] | None,
        run: _SessionRun | None,
        pipeline: InterpretPipeline | None,
    ) -> None:
        """Single teardown owner: finishes cleanup and publishes ``idle`` even if Stop is cancelled."""
        had_session = self._state != "idle" or pipeline is not None or runner is not None
        try:
            if run is not None:
                run.stop_event.set()
                run.mic_ready.set()
                run.want_asr.set()
                run.close_active_pipe()
            if pipeline is not None:
                pipeline.request_stop()

            if runner is not None:
                try:
                    await asyncio.wait_for(runner, timeout=self._stop_flush_timeout_s + 2.0)
                except asyncio.TimeoutError:
                    runner.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await runner
                except (asyncio.CancelledError, Exception):
                    pass
        finally:
            self._generation += 1
            self._state = "idle"
            self._desired_state = "idle"
            self._device = None
            self._device_name = None
            self._requested_device = None
            self._match_regex = None
            self._compiled_match_regex = None
            self._started_at = None
            self._seg = 0
            self._recover_attempts = 0
            self._error = None
            self._pipeline = None
            self._runner_task = None
            self._active_run = None
            self._history.clear()
            self._reset_level()
            self._teardown_task = None
            self.broadcast(self._session_event())
            if had_session and not self._closing:
                self._start_slot_release_watch(keep_if_active=True)

    async def stop(self) -> dict[str, Any]:
        async with self._lock:
            if self._teardown_task is not None and not self._teardown_task.done():
                teardown = self._teardown_task
            elif self._state == "idle":
                return self.status()
            else:
                teardown = asyncio.create_task(
                    self._perform_teardown(
                        self._runner_task,
                        self._active_run,
                        self._pipeline,
                    )
                )
                self._teardown_task = teardown

        # Shield teardown so disconnecting the HTTP Stop client cannot abort cleanup or leave stuck state.
        await asyncio.shield(teardown)
        return self.status()

    async def aclose(self) -> None:
        self._closing = True
        self._cancel_slot_watch()
        await self.stop()
        self._cancel_slot_watch()
        for sub in list(self._subscribers):
            sub.close()
        self._subscribers.clear()

    async def _next_frame_interruptible(
        self,
        raw_source: AsyncIterator[bytes],
        stop_event: asyncio.Event,
    ) -> tuple[bool, bytes]:
        """Read next frame from ``raw_source``, cancelling cleanly if ``stop_event`` fires.

        Returns ``(stopped, frame)``.
        """
        if stop_event.is_set():
            return True, b""
        next_task = asyncio.create_task(raw_source.__anext__())
        stop_wait = asyncio.create_task(stop_event.wait())
        try:
            done, _ = await asyncio.wait(
                {next_task, stop_wait},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if stop_wait in done:
                next_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, StopAsyncIteration, Exception):
                    await next_task
                return True, b""
            try:
                frame = next_task.result()
            except StopAsyncIteration as exc:
                raise AudioDeviceLost("Audio capture source ended unexpectedly") from exc
            return False, frame
        finally:
            if not next_task.done():
                next_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, StopAsyncIteration, Exception):
                    await next_task
            if not stop_wait.done():
                stop_wait.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await stop_wait

    async def _close_raw_source(self, raw_source: AsyncIterator[bytes] | None) -> None:
        if raw_source is None:
            return
        aclose = getattr(raw_source, "aclose", None)
        if aclose is not None:
            with contextlib.suppress(Exception, asyncio.CancelledError):
                await asyncio.shield(aclose())

    def _dispatch_captured_frame(self, run: _SessionRun, frame: bytes) -> None:
        self._update_level(frame)
        # Drop frames while paused, pausing, or recovering (e.g. ASR down) — never buffer unbounded.
        # While running with an active pipeline pipe, enqueue into the bounded 8-frame pipe
        # so startup frames yielded during the initial ASR WS handshake are not lost.
        if self._state == "running" and self._desired_state == "running" and run.active_pipe is not None:
            run.active_pipe.push(frame)

    async def _capture_loop(
        self,
        gen: int,
        run: _SessionRun,
        initial_device: str | None,
        channel: int | None,
        gain: float | None,
    ) -> None:
        """Own the ALSA capture lifecycle: stream frames, detect loss, poll by card name, reopen."""
        current_device = initial_device
        raw_source: AsyncIterator[bytes] | None = None
        first_open = True

        def _record_opened(opened_dev: str, opened_name: str) -> None:
            if gen != self._generation or run.stop_event.is_set():
                return
            if opened_dev:
                self._device = opened_dev
            if opened_name and not self._device_name:
                self._device_name = opened_name

        try:
            while not run.stop_event.is_set() and gen == self._generation:
                # 1. Open capture source (initial or recovered) and read first frame to verify device works.
                if first_open:
                    first_open = False
                    raw_source = self._create_audio_source(
                        current_device,
                        channel,
                        gain,
                        expected_name=self._device_name,
                        expected_regex=self._compiled_match_regex,
                        on_opened=_record_opened,
                    )
                else:
                    # Mic recovery polling loop: poll every device_poll_interval_s until matched card opens.
                    recovered_frame: bytes | None = None
                    while not run.stop_event.is_set() and gen == self._generation:
                        if await _sleep_interruptible(self._device_poll_interval_s, run.stop_event):
                            return
                        if gen != self._generation or run.stop_event.is_set():
                            return

                        self._recover_attempts += 1
                        target_dev: str | None = current_device
                        target_name: str | None = self._device_name

                        if self._device_name or self._compiled_match_regex is not None:
                            try:
                                devices = await self._list_devices_fast()
                            except Exception as exc:
                                logger.debug("Device poll list_devices failed: %s", exc)
                                continue
                            matched = match_audio_device(
                                devices,
                                device_name=self._device_name,
                                name_regex=self._compiled_match_regex,
                            )
                            if matched is None:
                                continue
                            target_dev = str(matched["id"])
                            target_name = str(matched["name"])

                        cand_source: AsyncIterator[bytes] | None = None
                        try:
                            cand_source = self._create_audio_source(
                                target_dev,
                                channel,
                                gain,
                                expected_name=target_name or self._device_name,
                                expected_regex=self._compiled_match_regex,
                                on_opened=_record_opened,
                            )
                            stopped, frame = await self._next_frame_interruptible(
                                cand_source,
                                run.stop_event,
                            )
                            if stopped:
                                await self._close_raw_source(cand_source)
                                return
                        except AudioConfigError as exc:
                            await self._close_raw_source(cand_source)
                            run.fatal_error = str(exc)
                            self.broadcast(
                                {
                                    "type": "error",
                                    "code": "audio_device_lost",
                                    "message": str(exc),
                                }
                            )
                            self._reconcile_state(run, gen)
                            run.stop_event.set()
                            run.close_active_pipe()
                            return
                        except asyncio.CancelledError:
                            await self._close_raw_source(cand_source)
                            raise
                        except Exception as exc:
                            logger.debug(
                                "Mic reopen attempt #%d on %r failed: %s",
                                self._recover_attempts,
                                target_dev,
                                exc,
                            )
                            await self._close_raw_source(cand_source)
                            continue

                        raw_source = cand_source
                        current_device = target_dev
                        self._device = target_dev or "default"
                        if target_name:
                            self._device_name = target_name
                        run.mic_ok = True
                        run.mic_ready.set()
                        recovered_frame = frame
                        logger.info(
                            "Audio device recovered: id=%s name=%r (attempts=%d)",
                            self._device,
                            self._device_name,
                            self._recover_attempts,
                        )
                        self._reconcile_state(run, gen)
                        break

                    if recovered_frame is not None:
                        self._dispatch_captured_frame(run, recovered_frame)

                # 2. Stream frames until stop_event or AudioDeviceLost.
                assert raw_source is not None
                try:
                    while not run.stop_event.is_set() and gen == self._generation:
                        stopped, frame = await self._next_frame_interruptible(
                            raw_source,
                            run.stop_event,
                        )
                        if stopped or gen != self._generation:
                            return
                        self._dispatch_captured_frame(run, frame)
                except AudioConfigError as exc:
                    await self._close_raw_source(raw_source)
                    raw_source = None
                    run.fatal_error = str(exc)
                    self.broadcast(
                        {
                            "type": "error",
                            "code": "audio_device_lost",
                            "message": str(exc),
                        }
                    )
                    self._reconcile_state(run, gen)
                    run.stop_event.set()
                    run.close_active_pipe()
                    return
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    await self._close_raw_source(raw_source)
                    raw_source = None
                    if run.stop_event.is_set() or gen != self._generation:
                        return

                    msg = str(exc) or "Audio device lost"
                    logger.warning("Audio device lost (%s): %s; entering recovering state", self._device, msg)
                    run.mic_ok = False
                    run.asr_ok = False
                    run.mic_ready.clear()
                    # Gracefully end the current pipeline's audio iterator so ASR receives b""
                    # and finalizes the interrupted segment cleanly.
                    run.close_active_pipe()
                    self._error = msg
                    self.broadcast(
                        {
                            "type": "error",
                            "code": "audio_device_lost",
                            "message": msg,
                        }
                    )
                    self._reconcile_state(run, gen)
        finally:
            await self._close_raw_source(raw_source)

    async def _pipeline_loop(
        self,
        gen: int,
        run: _SessionRun,
        src: str,
    ) -> None:
        """Own the ASR + translation pipeline lifecycle across pause/resume, mic recovery, and ASR reconnects."""
        backoff_s = self._asr_reconnect_min_s
        emitted_asr_error = False
        first_connect = True

        while not run.stop_event.is_set() and gen == self._generation:
            if self._desired_state == "paused":
                run.asr_ok = False
                run.asr_closed.set()
                run.asr_attempt_done.set()
                await _wait_either(run.want_asr, run.stop_event)
                if run.stop_event.is_set() or gen != self._generation:
                    break
                if self._desired_state == "paused":
                    continue
                emitted_asr_error = False
                backoff_s = self._asr_reconnect_min_s

            if not run.mic_ok:
                await _wait_either(run.mic_ready, run.stop_event)
                if run.stop_event.is_set() or gen != self._generation:
                    break
                continue

            if self._desired_state == "paused":
                continue

            translator = self._translator_getter()
            translator_label = "none" if translator is None else self._translator_label

            async def _sink(event: dict[str, Any]) -> None:
                if gen != self._generation:
                    return
                self._record_history(event)
                self.broadcast(event)

            def _on_asr_failed(msg: str) -> None:
                if (
                    gen != self._generation
                    or run.stop_event.is_set()
                    or not run.mic_ok
                    or self._desired_state == "paused"
                ):
                    return
                # Transition immediately to recovering before slow translation queue drains.
                run.asr_ok = False
                if run.active_pipe is pipe:
                    run.active_pipe = None
                self._error = msg
                self._reconcile_state(run, gen)

            def _on_asr_ws_closed() -> None:
                if (
                    gen == self._generation
                    and self._desired_state == "paused"
                    and not run.stop_event.is_set()
                ):
                    self._start_slot_release_watch(keep_if_active=True)

            pipeline = InterpretPipeline(
                config=SessionConfig(
                    asr_ws_url=self._asr_ws_url,
                    src=src,
                    tgt="other",
                    translator=translator,
                    translator_label=translator_label,
                    tail_debounce_ms=self._tail_debounce_ms,
                    asr_vad_silence_ms=self._effective_vad_silence_ms(),
                    asr_connect_timeout_s=self._asr_connect_timeout_s,
                    stop_flush_timeout_s=self._stop_flush_timeout_s,
                ),
                sink=_sink,
                emit_ready=False,
                emit_asr_errors=not emitted_asr_error,
                fail_on_asr_error_msg=True,
                on_asr_failed=_on_asr_failed,
                on_asr_ws_closed=_on_asr_ws_closed,
                initial_seg=self._seg,
            )

            pipe = _BoundedAudioPipe()
            run.active_pipe = pipe
            run.asr_closed.clear()
            attempt_ev = run.asr_attempt_done
            self._pipeline = pipeline
            is_resume_or_recovery = (
                (not first_connect)
                or emitted_asr_error
                or (self._slot_watch_task is not None and not self._slot_watch_task.done())
            )
            first_connect = False
            prev_backoff_s = backoff_s
            prev_asr_slot_stuck = self._asr_slot_stuck
            prev_watch_deadline: float | None = None

            async def _watch_connect(p: InterpretPipeline) -> None:
                nonlocal emitted_asr_error, backoff_s, prev_watch_deadline
                await p.asr_connected.wait()
                if (
                    gen != self._generation
                    or run.stop_event.is_set()
                    or self._desired_state == "paused"
                    or run.active_pipe is not pipe
                ):
                    attempt_ev.set()
                    return
                if not p.asr_connect_failed:
                    if is_resume_or_recovery:
                        # Brief stability check before declaring connect/recovery complete & resetting backoff,
                        # so a server that accepts WS and immediately closes with 4429/1013 does not flap
                        # state or spam duplicate asr_unavailable errors.
                        stability_s = min(0.25, max(0.03, self._asr_reconnect_min_s * 0.5))
                        await _sleep_until_events_or_timeout(
                            stability_s,
                            run.stop_event,
                            p.asr_failed_event,
                        )
                        if (
                            p.asr_failed
                            or gen != self._generation
                            or run.stop_event.is_set()
                            or self._desired_state == "paused"
                            or run.active_pipe is not pipe
                        ):
                            attempt_ev.set()
                            return
                        p.set_emit_asr_errors(True)
                        emitted_asr_error = False
                        backoff_s = self._asr_reconnect_min_s
                    if run.active_pipe is not pipe or self._desired_state == "paused":
                        attempt_ev.set()
                        return
                    if self._slot_watch_task is not None and not self._slot_watch_task.done():
                        prev_watch_deadline = self._slot_watch_deadline
                    self._cancel_slot_watch()
                    self._asr_slot_stuck = False
                    run.asr_ok = True
                    self._reconcile_state(run, gen)
                    attempt_ev.set()
                else:
                    run.asr_ok = False
                    if self._desired_state == "running":
                        self._error = p.last_error or "ASR connection failed"
                        self._reconcile_state(run, gen)
                    attempt_ev.set()

            watch_task = asyncio.create_task(_watch_connect(pipeline))
            asr_was_opened = False
            try:
                connected = await pipeline.run(pipe.iterate())
                asr_was_opened = connected
            finally:
                if not watch_task.done():
                    watch_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await watch_task
                pipe.close()
                if run.active_pipe is pipe:
                    run.active_pipe = None
                if gen == self._generation:
                    self._seg = max(self._seg, pipeline.current_seg)
                if self._pipeline is pipeline:
                    self._pipeline = None
                if (
                    asr_was_opened
                    and gen == self._generation
                    and self._desired_state == "paused"
                    and not run.stop_event.is_set()
                ):
                    self._reconcile_state(run, gen)
                    self._start_slot_release_watch(keep_if_active=True)
                elif gen == self._generation and self._desired_state == "paused" and not run.stop_event.is_set():
                    self._reconcile_state(run, gen)
                run.asr_closed.set()
                attempt_ev.set()

            if run.stop_event.is_set() or gen != self._generation:
                break

            if self._desired_state == "paused":
                run.asr_ok = False
                emitted_asr_error = False
                backoff_s = self._asr_reconnect_min_s
                continue

            if not run.mic_ok:
                # Pipeline ended cleanly via mic_lost EOS flush; wait for mic recovery before reconnecting ASR.
                run.asr_ok = False
                emitted_asr_error = False
                backoff_s = self._asr_reconnect_min_s
                continue

            if not connected or pipeline.asr_failed:
                run.asr_ok = False
                emitted_asr_error = True
                if pipeline.asr_reject_reason == "sessions_full" and not pipeline.received_asr_transcript:
                    # Preserve backoff, stuck state, and any interrupted release-watch deadline if a
                    # delayed 4429 arrived after the stability check.
                    backoff_s = max(backoff_s, prev_backoff_s)
                    if prev_asr_slot_stuck:
                        self._asr_slot_stuck = True
                    elif prev_watch_deadline is not None:
                        self._start_slot_release_watch(keep_if_active=True, deadline=prev_watch_deadline)
                self._error = pipeline.last_error or "ASR connection closed unexpectedly"
                if pipeline.asr_reject_reason == "sessions_full":
                    logger.warning(
                        "ASR rejected with sessions_full (%s); entering recovering state (next retry in %.1fs)",
                        self._error,
                        backoff_s,
                    )
                else:
                    logger.warning(
                        "ASR unavailable (%s); entering recovering state (next retry in %.1fs)",
                        self._error,
                        backoff_s,
                    )
                self._reconcile_state(run, gen)
                if await _sleep_interruptible(backoff_s, run.stop_event):
                    break
                if gen != self._generation or run.stop_event.is_set():
                    break
                self._recover_attempts += 1
                backoff_s = min(backoff_s * 2.0, self._asr_reconnect_max_s)
                continue

            # Reset backoff if pipeline ran cleanly before looping.
            emitted_asr_error = False
            backoff_s = self._asr_reconnect_min_s

    async def _run_session(
        self,
        gen: int,
        run: _SessionRun,
        device: str | None,
        src: str,
        channel: int | None,
        gain: float | None,
    ) -> None:
        capture_task = asyncio.create_task(
            self._capture_loop(gen, run, device, channel, gain)
        )
        pipeline_task = asyncio.create_task(self._pipeline_loop(gen, run, src))
        try:
            await asyncio.gather(capture_task, pipeline_task)
        except asyncio.CancelledError:
            for t in (capture_task, pipeline_task):
                if not t.done():
                    t.cancel()
            for t in (capture_task, pipeline_task):
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await t
            raise
        finally:
            run.asr_closed.set()
            run.asr_attempt_done.set()
            for t in (capture_task, pipeline_task):
                if not t.done():
                    t.cancel()
            for t in (capture_task, pipeline_task):
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await t
            if gen == self._generation and run.fatal_error is not None:
                self._pipeline = None
                self._runner_task = None
                self._active_run = None


async def serve_caption_subscriber(
    ws: WebSocket,
    manager: DeviceSessionManager,
) -> None:
    """Serve one ``/v1/captions`` WebSocket subscriber until disconnect or overflow (1013)."""
    sub, initial_events = manager.subscribe()

    async def _sender() -> None:
        for ev in initial_events:
            if sub.overflowed or sub.closed:
                return
            await ws.send_json(ev)
        while True:
            ev = await sub.get()
            if ev is None:
                return
            await ws.send_json(ev)

    async def _reader() -> None:
        try:
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    return
        except WebSocketDisconnect:
            return

    async def _overflow_waiter() -> None:
        await sub.overflow_event.wait()

    sender_task = asyncio.create_task(_sender())
    reader_task = asyncio.create_task(_reader())
    overflow_task = asyncio.create_task(_overflow_waiter())
    tasks = (sender_task, reader_task, overflow_task)

    try:
        done, _ = await asyncio.wait(
            tasks,
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in done:
            if not task.cancelled():
                with contextlib.suppress(Exception):
                    task.result()

        if sub.overflowed:
            for task in tasks:
                if not task.done():
                    task.cancel()
            for task in tasks:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
            with contextlib.suppress(asyncio.TimeoutError, Exception):
                await asyncio.wait_for(
                    ws.close(code=1013, reason="Subscriber queue overflow"),
                    timeout=1.0,
                )
    finally:
        # Ensure all sibling tasks are cancelled and joined even on external handler cancellation.
        for task in tasks:
            if not task.done():
                task.cancel()
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        manager.unsubscribe(sub)
