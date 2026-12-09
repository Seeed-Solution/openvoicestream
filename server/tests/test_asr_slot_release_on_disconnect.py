"""Tests for ASR-SLOT-1 rev5: setup leak fix, sample_rate guard, and stuck visibility.

Covers ``server.main.asr_stream``, ``_asr_stream_backend``, ``_AsrSlotJobs``,
and ``readyz`` using fake WebSocket / backend / stream objects in the style of
``test_asr_sentence_level_locking.py``.
"""
from __future__ import annotations

import asyncio
import functools
import json
import logging
import os
import sys
import threading
import time

import numpy as np
import pytest
from fastapi import WebSocketDisconnect

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import server.main as main_mod  # noqa: E402
from server.core import backend_manager as bm_mod  # noqa: E402
from server.core import coordinator as coord_mod  # noqa: E402
from server.core import gpu_watchdog as gw_mod  # noqa: E402
from server.core import session_limiter as sl_mod  # noqa: E402
from server.core import tts_service as tts_mod  # noqa: E402
from server.core.asr_backend import ASRCapability  # noqa: E402

_SR = 16000
_CHUNK = np.zeros(1600, dtype=np.int16).tobytes()  # 100 ms @ 16 kHz mono


def _asynctest(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(fn(*args, **kwargs))
        finally:
            loop.close()

    return wrapper


def _import_inflight():
    try:
        from server.core import asr_inflight
        return asr_inflight
    except ImportError:
        return None


# ── fakes ──────────────────────────────────────────────────────────────


class FakeStream:
    def __init__(
        self,
        *,
        finalize_entered: threading.Event | None = None,
        finalize_unblock: threading.Event | None = None,
        accept_entered: threading.Event | None = None,
        accept_unblock: threading.Event | None = None,
        on_close=None,
    ) -> None:
        self._finalize_entered = finalize_entered
        self._finalize_unblock = finalize_unblock
        self._accept_entered = accept_entered
        self._accept_unblock = accept_unblock
        self._on_close = on_close
        self.accept_calls = 0
        self.prepare_finalize_calls = 0
        self.finalize_calls = 0
        self.closed = False

    def accept_waveform(self, sr: int, samples) -> None:  # noqa: ANN001
        self.accept_calls += 1
        if self._accept_entered is not None:
            self._accept_entered.set()
        if self._accept_unblock is not None:
            self._accept_unblock.wait(timeout=10.0)

    def get_partial(self):
        return "", False

    def prepare_finalize(self) -> None:
        self.prepare_finalize_calls += 1

    def finalize(self):
        self.finalize_calls += 1
        if self._finalize_entered is not None:
            self._finalize_entered.set()
        if self._finalize_unblock is not None:
            self._finalize_unblock.wait(timeout=10.0)
        return "hello world", "en"

    def close(self) -> None:
        if self._on_close is not None:
            self._on_close()
        self.closed = True


class FakeBackend:
    name = "fake-asr-stream"

    def __init__(self, **stream_kwargs) -> None:
        self._stream_kwargs = stream_kwargs
        self.streams: list[FakeStream] = []

    def is_ready(self) -> bool:
        return True

    def has_capability(self, cap) -> bool:
        return cap == ASRCapability.STREAMING

    def create_stream(self, language: str = "auto") -> FakeStream:
        s = FakeStream(**self._stream_kwargs)
        self.streams.append(s)
        return s


class FakeWS:
    def __init__(self, messages: list[dict] | None = None) -> None:
        self._msgs = list(messages or [])
        self.headers: dict[str, str] = {}
        self.accepted = False
        self.sent: list[dict] = []
        self.closed = False
        self.closed_code: int | None = None
        self.closed_reason: str | None = None

    async def accept(self) -> None:
        self.accepted = True

    async def receive(self) -> dict:
        if self._msgs:
            return self._msgs.pop(0)
        raise WebSocketDisconnect(1000)

    async def send_json(self, payload: dict) -> None:
        self.sent.append(payload)

    async def close(self, code: int = 1000, reason: str | None = None) -> None:
        self.closed = True
        self.closed_code = code
        self.closed_reason = reason


class _ReadyMgr:
    def is_ready(self) -> bool:
        return True

    def register_ws(self, handle) -> None:
        pass

    def unregister_ws(self, handle) -> None:
        pass


@pytest.fixture(autouse=True)
def _isolated_runtime(monkeypatch):
    """Fresh limiter, coordinator, inflight registry, and readyz deps per test."""
    prev_limiter = sl_mod._limiter
    prev_coord = coord_mod._coordinator
    prev_flag = main_mod._asr_sentence_level_locking

    monkeypatch.delenv("OVS_API_KEYS", raising=False)
    monkeypatch.delenv("OVS_ASR_STUCK_TIMEOUT_S", raising=False)
    sl_mod._limiter = sl_mod.SessionLimiter(1)
    coord_mod.init_coordinator({"mode": "serialized"}, profile=None)
    main_mod._asr_sentence_level_locking = False

    inflight = _import_inflight()
    if inflight is not None:
        inflight.reset_for_tests()

    yield

    if inflight is not None:
        inflight.reset_for_tests()
    sl_mod._limiter = prev_limiter
    coord_mod._coordinator = prev_coord
    main_mod._asr_sentence_level_locking = prev_flag


def _patch_readyz_healthy(monkeypatch, backend):
    mgr = _ReadyMgr()
    monkeypatch.setattr(main_mod, "_get_asr_backend", lambda: backend)
    monkeypatch.setattr(main_mod, "_try_asr_manager", lambda: mgr)
    monkeypatch.setattr(bm_mod, "asr_manager", lambda: mgr)
    monkeypatch.setattr(bm_mod, "tts_manager", lambda: mgr)
    monkeypatch.setattr(tts_mod, "is_configured", lambda: False)
    monkeypatch.setattr(gw_mod, "is_ok", lambda: True)
    monkeypatch.setattr(gw_mod, "status", lambda: None)


# ── tests ──────────────────────────────────────────────────────────────


@_asynctest
async def test_bare_disconnect_after_audio_skips_finalize_and_frees_slot(monkeypatch):
    """Bare websocket.disconnect after audio must not finalize and must free slot <= 1s."""
    backend = FakeBackend()
    _patch_readyz_healthy(monkeypatch, backend)
    ws = FakeWS([
        {"type": "websocket.receive", "bytes": _CHUNK},
        {"type": "websocket.receive", "bytes": _CHUNK},
        {"type": "websocket.disconnect", "code": 1006},
    ])

    t0 = time.monotonic()
    await asyncio.wait_for(
        main_mod.asr_stream(ws, language="auto", sample_rate=_SR, vad="none"),
        timeout=1.0,
    )
    elapsed = time.monotonic() - t0

    assert elapsed < 1.0
    assert len(backend.streams) == 1
    stream = backend.streams[0]
    assert stream.accept_calls == 2
    assert stream.prepare_finalize_calls == 0
    assert stream.finalize_calls == 0
    assert stream.closed is True
    assert sl_mod.get_limiter().available == 1


@_asynctest
async def test_setup_exception_releases_session_token(monkeypatch):
    """An exception during setup after token acquire must not leak the session slot."""
    def _boom():
        raise RuntimeError("backend lookup failed")

    monkeypatch.setattr(main_mod, "_get_asr_backend", _boom)
    monkeypatch.setattr(main_mod, "_try_asr_manager", lambda: None)
    ws = FakeWS([])

    with pytest.raises(RuntimeError, match="backend lookup failed"):
        await main_mod.asr_stream(ws, language="auto", sample_rate=_SR, vad="none")

    assert sl_mod.get_limiter().available == 1


@_asynctest
async def test_vad_init_failure_releases_session_token(monkeypatch):
    """VAD init error closes 1011 and releases the session slot via unified finally."""
    from server.core import vad as vad_mod

    backend = FakeBackend()
    _patch_readyz_healthy(monkeypatch, backend)
    monkeypatch.setattr(
        vad_mod,
        "create_vad",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("vad boom")),
    )
    ws = FakeWS([])

    await main_mod.asr_stream(ws, language="auto", sample_rate=_SR, vad="webrtcvad")

    assert sl_mod.get_limiter().available == 1
    assert ws.closed_code == 1011
    assert any(m.get("type") == "error" and "vad boom" in m.get("error", "") for m in ws.sent)


@pytest.mark.parametrize("bad_sr", [0, -16000, 192001, True])
def test_invalid_sample_rate_rejected_without_taking_token(monkeypatch, bad_sr):
    """Invalid sample_rate is rejected before session admission (no token acquired)."""
    backend_called = False

    def _get_be():
        nonlocal backend_called
        backend_called = True
        return FakeBackend()

    monkeypatch.setattr(main_mod, "_get_asr_backend", _get_be)

    async def _run():
        limiter = sl_mod.get_limiter()
        # Case 1: limiter has capacity -> rejected with 1008, slot untouched.
        ws1 = FakeWS([])
        await main_mod.asr_stream(ws1, language="auto", sample_rate=bad_sr, vad="none")
        assert ws1.closed is True
        assert ws1.closed_code == 1008
        assert any(m.get("type") == "error" for m in ws1.sent)
        assert limiter.available == 1
        assert backend_called is False

        # Case 2: limiter is ALREADY full -> still 1008 (not 4429), proving
        # validation runs before try_acquire_ws.
        held = limiter.try_acquire()
        assert held is not None
        try:
            ws2 = FakeWS([])
            await main_mod.asr_stream(ws2, language="auto", sample_rate=bad_sr, vad="none")
            assert ws2.closed is True
            assert ws2.closed_code == 1008
            assert limiter.available == 0
        finally:
            held.release()
        assert limiter.available == 1

    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(_run())
    finally:
        loop.close()


def test_blocked_finalize_marks_readyz_asr_worker_stuck_and_clears(monkeypatch, caplog):
    """Blocked finalize past OVS_ASR_STUCK_TIMEOUT_S sets /readyz asr_worker_stuck,
    logs ERROR once with stack dump, clears on finish, and frees the slot."""
    monkeypatch.setenv("OVS_ASR_STUCK_TIMEOUT_S", "0.3")
    entered = threading.Event()
    unblock = threading.Event()
    backend = FakeBackend(finalize_entered=entered, finalize_unblock=unblock)
    _patch_readyz_healthy(monkeypatch, backend)

    async def _run():
        ws = FakeWS([
            {"type": "websocket.receive", "bytes": _CHUNK},
            {"type": "websocket.receive", "bytes": b""},
        ])
        task = asyncio.create_task(
            main_mod.asr_stream(ws, language="auto", sample_rate=_SR, vad="none")
        )
        try:
            # Wait until finalize is blocked in the executor thread.
            for _ in range(100):
                if entered.is_set():
                    break
                await asyncio.sleep(0.02)
            assert entered.is_set(), "finalize did not start"

            # Before threshold: not stuck yet.
            resp_early = await main_mod.readyz()
            body_early = json.loads(resp_early.body)
            assert "asr_worker_stuck" not in body_early.get("reasons", [])

            # Wait past 0.3 s threshold.
            await asyncio.sleep(0.35)

            with caplog.at_level(logging.ERROR):
                resp1 = await main_mod.readyz()
                body1 = json.loads(resp1.body)
                assert resp1.status_code == 503
                assert "asr_worker_stuck" in body1["reasons"]

                # Dump + log run on a background thread; wait for it.
                for _ in range(100):
                    if any(r.levelno == logging.ERROR and "asr_worker_stuck" in r.message for r in caplog.records):
                        break
                    await asyncio.sleep(0.02)
                stuck_logs = [
                    r for r in caplog.records
                    if r.levelno == logging.ERROR and "asr_worker_stuck" in r.message
                ]
                assert len(stuck_logs) == 1
                msg = stuck_logs[0].message
                assert "finalize" in msg
                assert ("Thread " in msg) or ("Current thread " in msg)

                # Second /readyz while still stuck keeps reason, does NOT double-log.
                resp2 = await main_mod.readyz()
                body2 = json.loads(resp2.body)
                assert resp2.status_code == 503
                assert "asr_worker_stuck" in body2["reasons"]
                stuck_logs_after = [
                    r for r in caplog.records
                    if r.levelno == logging.ERROR and "asr_worker_stuck" in r.message
                ]
                assert len(stuck_logs_after) == 1

            # Unblock finalize and wait for handler exit.
            unblock.set()
            await asyncio.wait_for(task, timeout=2.0)
        finally:
            unblock.set()
            if not task.done():
                task.cancel()
                try:
                    await asyncio.wait_for(task, timeout=2.0)
                except (asyncio.CancelledError, Exception):
                    pass

        # After handler exits: slot released, readyz healthy, registry empty.
        assert sl_mod.get_limiter().available == 1
        assert any(m.get("type") == "final" and m.get("text") == "hello world" for m in ws.sent)
        resp_ok = await main_mod.readyz()
        body_ok = json.loads(resp_ok.body)
        assert resp_ok.status_code == 200
        assert body_ok["status"] == "ready"
        inflight = _import_inflight()
        assert inflight is not None
        assert inflight.snapshot() == {}

    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(_run())
    finally:
        loop.close()


def test_blocked_accept_waveform_marks_readyz_asr_worker_stuck(monkeypatch):
    """Direct accept_waveform executor submission is also tracked for stuck detection."""
    monkeypatch.setenv("OVS_ASR_STUCK_TIMEOUT_S", "0.3")
    entered = threading.Event()
    unblock = threading.Event()
    backend = FakeBackend(accept_entered=entered, accept_unblock=unblock)
    _patch_readyz_healthy(monkeypatch, backend)

    async def _run():
        ws = FakeWS([
            {"type": "websocket.receive", "bytes": _CHUNK},
            {"type": "websocket.disconnect", "code": 1000},
        ])
        task = asyncio.create_task(
            main_mod.asr_stream(ws, language="auto", sample_rate=_SR, vad="none")
        )
        try:
            for _ in range(100):
                if entered.is_set():
                    break
                await asyncio.sleep(0.02)
            assert entered.is_set(), "accept_waveform did not start"

            await asyncio.sleep(0.35)
            resp = await main_mod.readyz()
            body = json.loads(resp.body)
            assert resp.status_code == 503
            assert "asr_worker_stuck" in body["reasons"]

            unblock.set()
            await asyncio.wait_for(task, timeout=2.0)
        finally:
            unblock.set()
            if not task.done():
                task.cancel()
                try:
                    await asyncio.wait_for(task, timeout=2.0)
                except (asyncio.CancelledError, Exception):
                    pass

        assert sl_mod.get_limiter().available == 1
        resp_ok = await main_mod.readyz()
        assert resp_ok.status_code == 200
        inflight = _import_inflight()
        assert inflight is not None
        assert inflight.snapshot() == {}

    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(_run())
    finally:
        loop.close()


@_asynctest
async def test_registry_tracks_inline_close_and_has_no_leftovers_after_eos(monkeypatch):
    """Normal EOS/final/close tracks inline stream.close() and leaves registry empty."""
    inflight = _import_inflight()
    assert inflight is not None, "server.core.asr_inflight module missing"

    close_snapshots: list[dict] = []

    def _on_close():
        close_snapshots.append(inflight.snapshot())

    backend = FakeBackend(on_close=_on_close)
    _patch_readyz_healthy(monkeypatch, backend)
    ws = FakeWS([
        {"type": "websocket.receive", "bytes": _CHUNK},
        {"type": "websocket.receive", "bytes": _CHUNK},
        {"type": "websocket.receive", "bytes": b""},
    ])

    await main_mod.asr_stream(ws, language="auto", sample_rate=_SR, vad="none")

    assert len(backend.streams) == 1
    assert backend.streams[0].closed is True
    assert any(m.get("type") == "final" and m.get("text") == "hello world" for m in ws.sent)
    assert sl_mod.get_limiter().available == 1
    # Inline close() was tracked while running:
    assert len(close_snapshots) == 1
    assert any(op == "close" for op, _ts in close_snapshots[0].values())
    # Registry is completely clean after completion:
    assert inflight.snapshot() == {}
