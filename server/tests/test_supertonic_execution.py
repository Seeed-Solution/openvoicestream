"""Ownership and full-text contracts for the Supertonic service path."""

import asyncio
import threading

import pytest

from server.core.api_execution import _TransportDisconnected, execute_tts


class _Lease:
    def __init__(self, events, value=None):
        self.events, self.value = events, value

    async def __aenter__(self):
        self.events.append("enter")
        return self.value

    async def __aexit__(self, *exc):
        self.events.append("exit")


class _Coordinator:
    def __init__(self, events): self.events = events
    def acquire(self, _slot): return _Lease(self.events)


class _Manager:
    def __init__(self, backend, events):
        self.backend, self.events = backend, events
    def acquire(self): return _Lease(self.events, self.backend)


class _Supertonic:
    name = "rk.supertonic3"
    sample_rate = 44100
    supports_finite_cancellation = True

    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()
        self.thread = None
        self.cancel_event = None

    def synthesize(self, **kwargs):
        self.thread = threading.get_ident()
        self.cancel_event = kwargs.get("cancel_event")
        self.started.set()
        self.release.wait(2)
        return b"wav", {"sample_rate": 44100}


def test_supertonic_synthesis_runs_off_loop_and_keeps_leases_until_done():
    async def run():
        events, backend = [], _Supertonic()
        task = asyncio.create_task(execute_tts(
            text="hello", language="en", voice_kwargs={},
            manager=_Manager(backend, events), legacy_service=None,
            coordinator=_Coordinator(events), cancel_event=threading.Event(),
        ))
        assert await asyncio.to_thread(backend.started.wait, 1)
        assert backend.thread != threading.get_ident()
        assert events == ["enter", "enter"]
        backend.release.set()
        result = await task
        assert result.audio == b"wav"
        assert events == ["enter", "enter", "exit", "exit"]

    asyncio.run(run())


def test_supertonic_disconnect_sets_cancel_and_drains_native_before_release():
    async def run():
        events, backend = [], _Supertonic()
        disconnected = asyncio.Event()

        async def receive_disconnect():
            await disconnected.wait()
            return True

        task = asyncio.create_task(execute_tts(
            text="hello", language="en", voice_kwargs={},
            manager=_Manager(backend, events), legacy_service=None,
            coordinator=_Coordinator(events), disconnect_awaitable=receive_disconnect,
        ))
        assert await asyncio.to_thread(backend.started.wait, 1)
        disconnected.set()
        assert await asyncio.to_thread(backend.cancel_event.wait, 1)
        assert events == ["enter", "enter"]
        backend.release.set()
        with pytest.raises(_TransportDisconnected):
            await task
        assert events == ["enter", "enter", "exit", "exit"]

    asyncio.run(run())


def test_full_text_stream_contract_does_not_pre_split_or_drop_empty(monkeypatch):
    from server.core import tts_service

    class Backend:
        name = "rk.supertonic3"
        supports_full_text_stream = True

    backend = Backend()
    monkeypatch.setattr(tts_service, "get_backend", lambda: backend)
    assert tts_service.stream_sentences("first. second.", "ja") == ["first. second."]
    assert tts_service.stream_sentences("", "ja") == [""]


def test_full_text_stream_contract_rejects_long_or_invalid_tail(monkeypatch):
    from server.core import tts_service
    from server.core.supertonic_tts import SupertonicBackend, _UnicodeText
    from unittest.mock import Mock

    backend = SupertonicBackend()
    backend._runner = Mock()
    backend._unicode = object.__new__(_UnicodeText)
    backend._unicode.index = range(65536)
    monkeypatch.setattr(tts_service, "get_backend", lambda: backend)
    for text in ("ok. <ja>bad</ja>", "word. " * 400, ""):
        jobs = tts_service.stream_sentences(text, "ja")
        with pytest.raises(ValueError):
            next(backend.generate_streaming(jobs[0], language="ja"))
    backend._runner.render.assert_not_called()


def test_worker_cancel_is_not_logged_as_failure(caplog):
    from concurrent.futures import CancelledError
    from server.core.api_execution import _execute_kokoro_call

    cancel = threading.Event()

    def synth():
        assert cancel.wait(2)
        raise CancelledError()

    async def disconnected():
        return True

    with pytest.raises(_TransportDisconnected):
        asyncio.run(_execute_kokoro_call(synth, cancel, disconnected))
    assert "backend failed after client disconnect" not in caplog.text
