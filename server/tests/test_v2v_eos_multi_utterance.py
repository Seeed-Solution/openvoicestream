"""Regression test for the asr_eos + multi_utterance fix (commit bf24284).

Before the fix, a client sending ``{"type":"asr_eos"}`` in a
``multi_utterance`` session would unconditionally close the ASR side of
the session (``asr_session_closed=True``). That made the
``asr_out_task`` emit a final with ``session_complete=True`` and return,
forcing the client to reopen the WebSocket for the next utterance —
defeating the entire purpose of multi_utterance mode.

The fix at ``server/main.py:1069-1072`` mirrors the VAD speech-end behavior
at ``server/main.py:1046-1051``: ``endpoint_pending`` is set unconditionally
(so the current utterance does get finalized) but ``asr_session_closed``
is only flipped on for *single*-utterance sessions.

Scenarios covered:

1. ``multi_utterance=True`` + 3× client ``asr_eos`` → 3 distinct finals,
   all with ``session_complete=False``; WS stays open after #3.
2. ``multi_utterance=False`` + 1× client ``asr_eos`` → 1 final with
   ``session_complete=True`` (or no flag, depending on branch) and the
   server-side ``asr_out_task`` returns.
3. Symmetry: in multi_utterance, ``endpoint_pending="vad"`` and
   ``endpoint_pending="client_eos"`` produce identical session-lifecycle
   outcomes (both keep the loop alive).

Scaffolding note
----------------
The real ``/v2v/stream`` endpoint pulls in the full FastAPI stack +
profile loader + backend factories + VAD. We DO use the real FastAPI
``TestClient`` WebSocket against ``server.main.app`` for scenarios 1 & 2 —
this is the real wire-level integration test the spec asked for. ASR
backend is replaced with a minimal in-process fake via monkeypatching
``server.main._asr_backend`` and ``server.main._get_asr_backend``. VAD is
disabled at the protocol level (``vad: "none"`` in config), so the no-VAD
code path is exercised and audio chunks open an utterance lazily on
first arrival.

For scenario 3 we use a smaller, asyncio-level harness that re-creates
the state-dict contract from ``asr_out_task`` (since injecting a
synthetic VAD speech-end through the real TestClient flow without a
real VAD backend is more invasive than is warranted for this symmetry
check). Both halves of scenario 3 set the same ``endpoint_pending``
values the production code does on those triggers and assert identical
post-finalize state.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from typing import List, Optional, Tuple

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from server.core.asr_backend import ASRBackend, ASRCapability
from server.core import vad as vad_mod


# ──────────────────────────────────────────────────────────────────────
# Test doubles
# ──────────────────────────────────────────────────────────────────────


class _FakeStream:
    """Minimal stream stand-in.

    ``finalize()`` returns the next pre-queued text on the parent backend.
    ``get_partial()`` is a no-op (returns "" so asr_out_task emits
    nothing on the partial branch).
    """

    def __init__(self, backend: "_FakeASRBackend", stream_index: int):
        self._backend = backend
        self._stream_index = stream_index
        self.accepted_chunks: List[int] = []
        self.finalized = False
        self.cancelled = False
        self.prefer_backend_endpoint_vad = backend.prefer_backend_endpoint_vad

    def accept_waveform(self, sr: int, samples) -> None:
        if self._backend.fail_accept_stream_index == self._stream_index:
            raise RuntimeError("injected pending-turn accept failure")
        self.accepted_chunks.append(len(samples))

    def get_partial(self) -> Tuple[str, bool]:
        # Return no partials and never a backend-driven endpoint —
        # the test drives endpoints solely through client asr_eos
        # (and VAD speech-end in the unit-harness half of scenario 3).
        return "", False

    def finalize(self):
        gate = self._backend.finalize_gate
        if self._backend.finalize_started is not None:
            self._backend.finalize_started.set()
        if gate is not None:
            gate.wait(timeout=5.0)
        self.finalized = True
        text = self._backend._next_final_text()
        # ASRStream finalize ABC now returns ``(text, detected_language)``.
        return text, None

    def cancel(self) -> None:
        self.cancelled = True
        if self._backend.finalize_gate is not None:
            self._backend.finalize_gate.set()

    def cancel_and_finalize(self) -> str:
        self.cancelled = True
        return ""


class _FakeASRBackend(ASRBackend):
    """Streaming-capable backend that hands out _FakeStream instances.

    Pre-loaded with a list of final texts; each ``stream.finalize()`` pops
    one. Tracks the number of streams created so tests can assert
    per-utterance lifecycle.
    """

    def __init__(self, finals: List[str]):
        self._finals = list(finals)
        self.streams_created: List[_FakeStream] = []
        self._lock = threading.Lock()
        self._final_idx = 0
        self.prefer_backend_endpoint_vad = False
        self.finalize_gate: Optional[threading.Event] = None
        self.finalize_started: Optional[threading.Event] = None
        self.fail_accept_stream_index: Optional[int] = None

    # ASRBackend abstract surface ──────────────────────────────────────
    @property
    def name(self) -> str:  # type: ignore[override]
        return "fake-eos-test"

    @property
    def capabilities(self):  # type: ignore[override]
        return {ASRCapability.STREAMING}

    @property
    def sample_rate(self) -> int:  # type: ignore[override]
        return 16000

    def is_ready(self) -> bool:  # type: ignore[override]
        return True

    def preload(self) -> None:  # type: ignore[override]
        return None

    def transcribe(self, audio_bytes: bytes, language: str = "auto"):  # type: ignore[override]
        from server.core.asr_backend import TranscriptionResult
        return TranscriptionResult(text="", duration=0.0, inference_time=0.0,
                                   rtf=0.0, n_tokens=0, per_token_ms=0.0,
                                   backend=self.name)

    def transcribe_audio(self, audio, language="auto"):  # type: ignore[override]
        # Not used by the streaming path under test.
        from server.core.asr_backend import TranscriptionResult
        return TranscriptionResult(text="", duration=0.0, inference_time=0.0,
                                   rtf=0.0, n_tokens=0, per_token_ms=0.0,
                                   backend=self.name)

    # Streaming surface called by ASRSessionManager ────────────────────
    def create_stream(self, language: str = "auto"):
        s = _FakeStream(self, len(self.streams_created))
        self.streams_created.append(s)
        return s

    # Internal ─────────────────────────────────────────────────────────
    def _next_final_text(self) -> str:
        with self._lock:
            if self._final_idx < len(self._finals):
                t = self._finals[self._final_idx]
                self._final_idx += 1
                return t
            return ""


# ──────────────────────────────────────────────────────────────────────
# Real WS integration scenarios (1 & 2)
# ──────────────────────────────────────────────────────────────────────


def _silence_pcm16(ms: int = 50, sr: int = 16000) -> bytes:
    n = (sr * ms) // 1000
    return np.zeros(n, dtype=np.int16).tobytes()


def _drain_until_final(ws, timeout_s: float = 5.0):
    """Receive JSON messages from the test WS until an asr_final arrives.

    Returns (final_payload, all_payloads_seen).
    """
    deadline = time.monotonic() + timeout_s
    seen = []
    while time.monotonic() < deadline:
        try:
            payload = ws.receive_json()
        except Exception as e:  # noqa: BLE001
            raise AssertionError(f"WS receive error before asr_final: {e}; seen={seen}")
        seen.append(payload)
        if payload.get("type") == "asr_final":
            return payload, seen
    raise AssertionError(f"timed out waiting for asr_final; seen={seen}")


class _ScriptedVAD:
    def __init__(self, events):
        self._events = iter(events)

    def process(self, _samples):
        return next(self._events, None)


class _ScriptedEventsVAD:
    def __init__(self, events):
        self._events = iter(events)

    def process_events(self, samples):
        event = next(self._events, None)
        return [(event, len(samples))] if event is not None else []


@pytest.fixture
def fake_asr_backend(monkeypatch):
    """Install a fake ASR backend into server.main so /v2v/stream can run.

    Also init the backend coordinator (normally done by the startup
    lifespan event, which we deliberately skip to avoid downloading
    real models on Mac CI). Returns the backend so tests can pre-seed
    finals.
    """
    import server.main as main_mod
    from server.core.coordinator import init_coordinator
    from server.core import session_limiter
    previous_limiter = session_limiter.get_limiter()
    init_coordinator({"mode": "concurrent"})
    session_limiter._reset_for_tests()
    session_limiter.init_limiter({})

    be = _FakeASRBackend(finals=["one", "two", "three", "four"])
    monkeypatch.setattr(main_mod, "_asr_backend", be, raising=False)
    monkeypatch.setattr(main_mod, "_get_asr_backend", lambda: be)
    try:
        yield be
    finally:
        session_limiter._limiter = previous_limiter


def _open_v2v(client, *, multi_utterance: bool, vad: str = "none"):
    """Open /v2v/stream and send the initial config frame.

    ``vad="none"`` disables VAD so audio chunks lazily open an utterance
    and the only endpoint trigger in play is the client asr_eos message.
    No TTS configured → no TTS backend dependency.
    """
    cfg = {
        "type": "config",
        "asr_language": "en",
        "vad": vad,
        "sample_rate": 16000,
        "multi_utterance": multi_utterance,
    }
    ws = client.websocket_connect("/v2v/stream")
    ws.__enter__()
    ws.send_json(cfg)
    return ws


def test_scenario1_multi_utterance_three_eos_three_finals(fake_asr_backend):
    """3× client asr_eos in multi_utterance mode → 3 finals, session stays open."""
    from fastapi.testclient import TestClient
    from server.main import app
    from server.core.asr_session_manager import ASRSessionManager

    fake_asr_backend._finals = ["utterance one", "utterance two", "utterance three"]
    fake_asr_backend._final_idx = 0

    # NOTE: deliberately not using ``with TestClient(app) as client`` —
    # that triggers ``@app.on_event("startup")`` which tries to download
    # real model files into /opt/models. We pre-init only what
    # /v2v/stream actually reaches for (coordinator + fake ASR backend)
    # via the fake_asr_backend fixture.
    client = TestClient(app)
    ws = _open_v2v(client, multi_utterance=True)
    try:
        finals = []
        for _ in range(3):
            ws.send_bytes(_silence_pcm16(50))   # opens utterance lazily
            ws.send_json({"type": "asr_eos"})   # triggers finalize
            payload, _seen = _drain_until_final(ws)
            finals.append(payload)

        assert len(finals) == 3, f"expected 3 finals, got {len(finals)}"
        for i, f in enumerate(finals):
            assert f.get("type") == "asr_final"
            # The load-bearing assertion: multi_utterance + client_eos
            # must NOT close the session.
            assert f.get("session_complete") is False, (
                f"final #{i+1} prematurely closed session: {f}"
            )

        # Texts should track the pre-seeded queue, one per utterance.
        assert [f.get("text") for f in finals] == [
            "utterance one", "utterance two", "utterance three",
        ]

        # Three distinct stream objects must have been created
        # (one per utterance), each with finalize=True.
        assert len(fake_asr_backend.streams_created) == 3, (
            f"expected 3 streams, got {len(fake_asr_backend.streams_created)}"
        )
        assert all(s.finalized for s in fake_asr_backend.streams_created)

        # WS still alive: send one more EOS, expect a 4th final.
        ws.send_bytes(_silence_pcm16(50))
        ws.send_json({"type": "asr_eos"})
        payload, _seen = _drain_until_final(ws)
        assert payload.get("session_complete") is False
    finally:
        ws.__exit__(None, None, None)


def test_vad_end_start_is_queued_while_old_finalize_is_blocked(
    fake_asr_backend, monkeypatch
):
    """A real WS dispatcher keeps both generations while finalize blocks."""
    from fastapi.testclient import TestClient
    import server.main as main_mod
    from server.main import app

    fake_asr_backend._finals = ["first", "second"]
    fake_asr_backend._final_idx = 0
    fake_asr_backend.finalize_gate = threading.Event()
    fake_asr_backend.finalize_started = threading.Event()
    monkeypatch.setattr(
        vad_mod,
        "create_vad",
        lambda *args, **kwargs: _ScriptedEventsVAD([
            vad_mod.VADSession.SPEECH_START,
            vad_mod.VADSession.SPEECH_END,
            vad_mod.VADSession.SPEECH_START,
            vad_mod.VADSession.SPEECH_END,
        ]),
    )
    # Keep the assertion tied to the production fallback-free path.
    assert hasattr(main_mod, "_split_vad_block")
    client = TestClient(app)
    ws = _open_v2v(client, multi_utterance=True, vad="silero")
    try:
        first_a = _silence_pcm16(100)
        first_b = _silence_pcm16(200)
        second_a = _silence_pcm16(300)
        second_b = _silence_pcm16(400)
        ws.send_bytes(first_a)
        ws.send_bytes(first_b)
        # Give asr_out_task time to enter the deliberately blocked finalize.
        time.sleep(0.10)
        ws.send_bytes(second_a)
        ws.send_bytes(second_b)
        # The receive task remains live while generation 1 is finalizing.
        fake_asr_backend.finalize_gate.set()
        first_final, _ = _drain_until_final(ws)
        second_final, _ = _drain_until_final(ws)

        assert [first_final.get("text"), second_final.get("text")] == [
            "first", "second"
        ]
        assert [s.accepted_chunks for s in fake_asr_backend.streams_created] == [
            [1600, 3200], [4800, 6400]
        ]
    finally:
        fake_asr_backend.finalize_gate.set()
        ws.__exit__(None, None, None)
        fake_asr_backend.finalize_gate = None


def test_pending_audio_overflow_is_explicit_error(fake_asr_backend, monkeypatch):
    """A queued turn over the configured bound is rejected, never dropped."""
    from fastapi.testclient import TestClient
    from server.main import app

    monkeypatch.setenv("OVS_V2V_PENDING_AUDIO_S", "1")
    fake_asr_backend.finalize_gate = threading.Event()
    fake_asr_backend.finalize_started = threading.Event()
    monkeypatch.setattr(
        vad_mod,
        "create_vad",
        lambda *args, **kwargs: _ScriptedEventsVAD([
            vad_mod.VADSession.SPEECH_START,
            vad_mod.VADSession.SPEECH_END,
            vad_mod.VADSession.SPEECH_START,
        ]),
    )
    client = TestClient(app)
    ws = _open_v2v(client, multi_utterance=True, vad="silero")
    try:
        ws.send_bytes(_silence_pcm16(100))
        ws.send_bytes(_silence_pcm16(100))
        time.sleep(0.10)
        ws.send_bytes(_silence_pcm16(2000))
        seen = []
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            payload = ws.receive_json()
            seen.append(payload)
            if payload.get("type") == "error":
                break
        assert any(
            "pending audio limit exceeded" in str(item.get("error"))
            for item in seen
        ), seen
    finally:
        fake_asr_backend.finalize_gate.set()
        ws.__exit__(None, None, None)
        fake_asr_backend.finalize_gate = None


def test_pending_turn_activation_failure_cancels_new_stream(
    fake_asr_backend, monkeypatch
):
    """A queued turn feed failure cancels its just-created native stream."""
    from fastapi.testclient import TestClient
    from server.main import app
    from server.core.asr_session_manager import ASRSessionManager

    fake_asr_backend._finals = ["first"]
    fake_asr_backend._final_idx = 0
    fake_asr_backend.finalize_gate = threading.Event()
    fake_asr_backend.finalize_started = threading.Event()
    monkeypatch.setattr(
        vad_mod,
        "create_vad",
        lambda *args, **kwargs: _ScriptedEventsVAD([
            vad_mod.VADSession.SPEECH_START,
            vad_mod.VADSession.SPEECH_END,
            vad_mod.VADSession.SPEECH_START,
            vad_mod.VADSession.SPEECH_END,
        ]),
    )
    _real_accept_audio = ASRSessionManager.accept_audio

    async def _reject_second_generation(self, samples):
        if self.current_generation == 2:
            raise RuntimeError("injected pending-turn activation failure")
        return await _real_accept_audio(self, samples)

    monkeypatch.setattr(ASRSessionManager, "accept_audio", _reject_second_generation)
    client = TestClient(app)
    ws = _open_v2v(client, multi_utterance=True, vad="silero")
    try:
        ws.send_bytes(_silence_pcm16(100))
        ws.send_bytes(_silence_pcm16(100))
        assert fake_asr_backend.finalize_started.wait(timeout=2.0)
        ws.send_bytes(_silence_pcm16(100))
        ws.send_bytes(_silence_pcm16(100))
        fake_asr_backend.finalize_gate.set()
        seen = []
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            payload = ws.receive_json()
            seen.append(payload)
            if payload.get("type") == "error":
                break
        assert any(item.get("type") == "asr_final" for item in seen), seen
        assert any(
            "pending turn activation failed" in str(item.get("error"))
            for item in seen
        ), seen
        assert len(fake_asr_backend.streams_created) == 2
        assert fake_asr_backend.streams_created[1].cancelled is True
    finally:
        fake_asr_backend.finalize_gate.set()
        ws.__exit__(None, None, None)
        fake_asr_backend.finalize_gate = None
        fake_asr_backend.finalize_started = None


def test_finalize_timeout_emits_error_and_clears_pending(fake_asr_backend, monkeypatch):
    """A bounded finalize timeout is visible to the WS client."""
    from fastapi.testclient import TestClient
    from server.main import app

    monkeypatch.setenv("OVS_ASR_TURN_TIMEOUT_S", "0.2")
    fake_asr_backend.finalize_gate = threading.Event()
    monkeypatch.setattr(
        vad_mod,
        "create_vad",
        lambda *args, **kwargs: _ScriptedEventsVAD([
            vad_mod.VADSession.SPEECH_START,
            vad_mod.VADSession.SPEECH_END,
        ]),
    )
    client = TestClient(app)
    ws = _open_v2v(client, multi_utterance=True, vad="silero")
    try:
        ws.send_bytes(_silence_pcm16(100))
        ws.send_bytes(_silence_pcm16(100))
        seen = []
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            payload = ws.receive_json()
            seen.append(payload)
            if payload.get("type") == "error":
                break
        assert any("finalize timeout" in str(item.get("error")) for item in seen), seen
    finally:
        fake_asr_backend.finalize_gate.set()
        ws.__exit__(None, None, None)
        fake_asr_backend.finalize_gate = None


def test_rejected_finalize_emits_error_and_does_not_retry(
    fake_asr_backend, monkeypatch
):
    """A non-abort rejected generation is explicit and terminal for that turn."""
    from fastapi.testclient import TestClient
    from server.main import app
    from server.core.asr_session_manager import ASRSessionManager

    async def reject_finalize(self, reason="vad_end"):
        return self.current_generation, "", False, None

    monkeypatch.setattr(ASRSessionManager, "finalize_with_status", reject_finalize)
    client = TestClient(app)
    ws = _open_v2v(client, multi_utterance=True, vad="none")
    try:
        ws.send_bytes(_silence_pcm16(100))
        ws.send_json({"type": "asr_eos"})
        seen = []
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            payload = ws.receive_json()
            seen.append(payload)
            if payload.get("type") == "error":
                break
        assert any("finalize rejected" in str(item.get("error")) for item in seen), seen
        assert not any(item.get("type") == "asr_final" for item in seen)
    finally:
        ws.__exit__(None, None, None)


def test_abort_clears_queued_generation_while_finalize_is_blocked(
    fake_asr_backend, monkeypatch
):
    """Client abort cancels old finalize and discards queued audio explicitly."""
    from fastapi.testclient import TestClient
    from server.main import app

    fake_asr_backend.finalize_gate = threading.Event()
    fake_asr_backend.finalize_started = threading.Event()
    monkeypatch.setattr(
        vad_mod,
        "create_vad",
        lambda *args, **kwargs: _ScriptedEventsVAD([
            vad_mod.VADSession.SPEECH_START,
            vad_mod.VADSession.SPEECH_END,
            vad_mod.VADSession.SPEECH_START,
        ]),
    )
    client = TestClient(app)
    ws = _open_v2v(client, multi_utterance=True, vad="silero")
    try:
        ws.send_bytes(_silence_pcm16(100))
        ws.send_bytes(_silence_pcm16(100))
        assert fake_asr_backend.finalize_started.wait(timeout=2.0)
        ws.send_bytes(_silence_pcm16(300))
        ws.send_json({"type": "abort"})
        # Give the dispatcher a scheduling turn to cancel the child finalize
        # task, then release the fake worker call.  The assertion below checks
        # that the queued generation was discarded before drain, rather than
        # accepting a second stream after the gate opens.
        time.sleep(0.10)
        fake_asr_backend.finalize_gate.set()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if fake_asr_backend.streams_created[0].cancelled:
                break
            time.sleep(0.01)
        assert fake_asr_backend.streams_created[0].cancelled is True
        time.sleep(0.10)
        assert len(fake_asr_backend.streams_created) == 1, [
            (s.accepted_chunks, s.cancelled, s.finalized)
            for s in fake_asr_backend.streams_created
        ]
        assert fake_asr_backend.streams_created[0].cancelled is True
    finally:
        fake_asr_backend.finalize_gate.set()
        ws.__exit__(None, None, None)
        fake_asr_backend.finalize_gate = None
        fake_asr_backend.finalize_started = None


def test_abort_cleanup_cannot_cancel_following_generation(
    fake_asr_backend, monkeypatch
):
    """Audio after abort waits for old cancel before opening a new stream."""
    from fastapi.testclient import TestClient
    from server.main import app

    fake_asr_backend.finalize_gate = threading.Event()
    fake_asr_backend.finalize_started = threading.Event()
    monkeypatch.setattr(
        vad_mod,
        "create_vad",
        lambda *args, **kwargs: _ScriptedEventsVAD([
            vad_mod.VADSession.SPEECH_START,
            vad_mod.VADSession.SPEECH_END,
            vad_mod.VADSession.SPEECH_START,
        ]),
    )
    client = TestClient(app)
    ws = _open_v2v(client, multi_utterance=True, vad="silero")
    try:
        ws.send_bytes(_silence_pcm16(100))
        ws.send_bytes(_silence_pcm16(100))
        assert fake_asr_backend.finalize_started.wait(timeout=2.0)
        ws.send_json({"type": "abort"})
        time.sleep(0.05)
        # This frame must not open a new stream until old cancel has completed.
        ws.send_bytes(_silence_pcm16(300))
        fake_asr_backend.finalize_gate.set()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and len(fake_asr_backend.streams_created) < 2:
            time.sleep(0.01)
        assert len(fake_asr_backend.streams_created) == 2
        assert fake_asr_backend.streams_created[0].cancelled is True
        assert fake_asr_backend.streams_created[1].cancelled is False
        assert fake_asr_backend.streams_created[1].accepted_chunks == [4800]
    finally:
        fake_asr_backend.finalize_gate.set()
        ws.__exit__(None, None, None)
        fake_asr_backend.finalize_gate = None
        fake_asr_backend.finalize_started = None


def test_scenario2_single_utterance_eos_closes_session(fake_asr_backend):
    """1× client asr_eos in single-utterance mode → final + loop exit."""
    from fastapi.testclient import TestClient
    from server.main import app

    fake_asr_backend._finals = ["only utterance"]
    fake_asr_backend._final_idx = 0

    client = TestClient(app)
    ws = _open_v2v(client, multi_utterance=False)
    try:
        ws.send_bytes(_silence_pcm16(50))
        ws.send_json({"type": "asr_eos"})
        payload, _seen = _drain_until_final(ws)

        assert payload.get("type") == "asr_final"
        assert payload.get("text") == "only utterance"
        # Single-utterance final is the terminating event. Per the
        # production branch at server/main.py:1178-1181 it does NOT
        # carry session_complete; the loop just returns after the
        # send. Either absent OR True is acceptable; "False" would
        # be a regression.
        sc = payload.get("session_complete", None)
        assert sc in (None, True), (
            f"single-utterance final must not advertise session_complete=False: {payload}"
        )

        # After the final the server's asr_out_task returns; client
        # closing its side completes the teardown cleanly.
    finally:
        ws.__exit__(None, None, None)


# ──────────────────────────────────────────────────────────────────────
# Scenario 3 (unit-level): symmetry between VAD endpoint and client_eos
# ──────────────────────────────────────────────────────────────────────
#
# Both ``vad`` SPEECH_END and client ``asr_eos`` must, in multi_utterance
# mode, produce the same observable post-finalize state on the shared
# ``state`` dict:
#   - endpoint_pending consumed (None)
#   - asr_session_closed STILL False  ← the load-bearing invariant
#   - emitted asr_final has session_complete=False
#
# We mirror exactly the two production code paths that set these flags:
#   - VAD branch: server/main.py:1047-1050
#   - asr_eos branch: server/main.py:1069-1072
# and then run a minimal version of asr_out_task's relevant decision
# block. This is the documented fallback the task spec sanctions.


def _apply_vad_speech_end(state: dict, multi_utterance: bool) -> None:
    """Mirror server/main.py:1047-1050 verbatim."""
    state["endpoint_pending"] = "vad"
    if not multi_utterance:
        state["asr_session_closed"] = True


def _apply_client_asr_eos(state: dict, multi_utterance: bool) -> None:
    """Mirror server/main.py:1069-1072 verbatim (the fix under test)."""
    state["endpoint_pending"] = "client_eos"
    if not multi_utterance:
        state["asr_session_closed"] = True


def _emit_final_decision(state: dict, multi_utterance: bool, final_text: str) -> dict:
    """Mirror the multi_utterance branch of asr_out_task (lines 1159-1177).

    Returns the asr_final payload that would be sent.
    """
    # endpoint_pending consumed
    endpoint_reason = state["endpoint_pending"]
    state["endpoint_pending"] = None
    assert endpoint_reason is not None

    if multi_utterance:
        is_closing = state["asr_session_closed"]
        if is_closing:
            return {
                "type": "asr_final",
                "text": final_text or "",
                "session_complete": True,
                "duplicate_of_streamed": False,
            }
        return {
            "type": "asr_final",
            "text": final_text or "",
            "session_complete": False,
        }
    return {"type": "asr_final", "text": final_text or ""}


def test_scenario3_symmetry_vad_vs_client_eos_in_multi_utterance():
    """VAD speech-end and client asr_eos behave identically in multi_utterance."""
    # ── VAD path ──
    state_vad = {"endpoint_pending": None, "asr_session_closed": False}
    _apply_vad_speech_end(state_vad, multi_utterance=True)
    assert state_vad["endpoint_pending"] == "vad"
    assert state_vad["asr_session_closed"] is False, (
        "VAD speech-end in multi_utterance must NOT close the session"
    )
    final_vad = _emit_final_decision(state_vad, multi_utterance=True, final_text="hello")
    assert final_vad["session_complete"] is False
    assert state_vad["asr_session_closed"] is False  # still alive

    # ── client_eos path ──
    state_eos = {"endpoint_pending": None, "asr_session_closed": False}
    _apply_client_asr_eos(state_eos, multi_utterance=True)
    assert state_eos["endpoint_pending"] == "client_eos"
    assert state_eos["asr_session_closed"] is False, (
        "client asr_eos in multi_utterance must NOT close the session "
        "— this is exactly the bug fixed by commit bf24284"
    )
    final_eos = _emit_final_decision(state_eos, multi_utterance=True, final_text="hello")
    assert final_eos["session_complete"] is False
    assert state_eos["asr_session_closed"] is False  # still alive

    # ── symmetry assertions ──
    assert final_vad["session_complete"] == final_eos["session_complete"]
    assert state_vad["asr_session_closed"] == state_eos["asr_session_closed"]


def test_scenario3_single_utterance_both_paths_close():
    """Sanity counter-part: in single-utterance mode, BOTH paths close."""
    for applier in (_apply_vad_speech_end, _apply_client_asr_eos):
        state = {"endpoint_pending": None, "asr_session_closed": False}
        applier(state, multi_utterance=False)
        assert state["asr_session_closed"] is True, (
            f"{applier.__name__} must close session in single-utterance mode"
        )


# ──────────────────────────────────────────────────────────────────────
# Structural pin: guard against silent removal of the load-bearing
# ``if not multi_utterance:`` guard in main.py. If someone deletes the
# guard, this test fails fast even if the integration tests above
# somehow flake out.
# ──────────────────────────────────────────────────────────────────────


def test_asr_eos_branch_has_multi_utterance_guard():
    """Pin the source: asr_eos handler must guard the close on multi_utterance.

    Looks for the pattern
        elif typ == v2v_proto.CLIENT_ASR_EOS:
            state["endpoint_pending"] = "client_eos"
            if not multi_utterance:
                state["asr_session_closed"] = True
    in server/main.py. If the ``if not multi_utterance:`` line gets removed
    in a future refactor, this test will catch it immediately.
    """
    import re

    here = os.path.dirname(__file__)
    main_path = os.path.abspath(os.path.join(here, "..", "main.py"))
    with open(main_path, "r", encoding="utf-8") as f:
        src = f.read()
    # Be lenient on whitespace; strict on structure. The handler's nesting
    # depth (and therefore its leading indentation) has drifted across
    # refactors — what matters is the structural order of the statements, not
    # the exact column. Match with flexible leading whitespace so this stays a
    # behavior pin and not an indentation pin.
    pattern = re.compile(
        r"CLIENT_ASR_EOS:\s*\n"
        r"\s*state\[\"endpoint_pending\"\] = \"client_eos\"\s*\n"
        r"\s*state\[\"endpoint_pending_gen\"\] = state\[\"asr_active_gen\"\]\s*\n"
        r"\s*if not multi_utterance:\s*\n"
        r"\s*state\[\"asr_session_closed\"\] = True"
    )
    assert pattern.search(src), (
        "fix from commit bf24284 appears to have been reverted: "
        "the `if not multi_utterance:` guard around "
        "`state['asr_session_closed'] = True` in the asr_eos handler is missing"
    )


def test_backend_owned_endpoint_vad_speech_start_does_not_preempt_active_stream():
    """Pin the opt-in no-preempt branch for backend-owned endpoint streams.

    Outer VAD SPEECH_START is still a client/TTS barge-in signal, but if the
    active stream explicitly exposes ``prefer_backend_endpoint_vad=True`` the
    handler must not call ``on_speech_start()`` again and discard the rolling
    encoder buffer.
    """
    import re

    here = os.path.dirname(__file__)
    main_path = os.path.abspath(os.path.join(here, "..", "main.py"))
    with open(main_path, "r", encoding="utf-8") as f:
        src = f.read()

    helper = re.compile(
        r"def _asr_stream_prefers_backend_endpoint_vad\(\).*?"
        r"prefer_backend_endpoint_vad",
        re.S,
    )
    branch = re.compile(
        r"state\[\"asr_active\"\]\s*\n"
        r"\s*and _asr_stream_prefers_backend_endpoint_vad\(\).*?"
        r"Backend-owned endpoint streams keep.*?"
        r"else:\s*\n"
        r"\s*try:\s*\n"
        r"\s*async with coord\.acquire\(\"asr\"\):\s*\n"
        r"\s*new_gen = await asr_manager\.on_speech_start\(\)",
        re.S,
    )
    assert helper.search(src), "missing backend-owned endpoint VAD helper"
    assert branch.search(src), (
        "outer VAD speech_start appears to preempt backend-owned endpoint "
        "streams again"
    )


def test_backend_owned_endpoint_vad_gets_audio_from_first_frame_and_hybrid_eou():
    """Pin first-frame feed + opt-in frontend EOU finalize for backend VAD."""
    import re

    here = os.path.dirname(__file__)
    main_path = os.path.abspath(os.path.join(here, "..", "main.py"))
    with open(main_path, "r", encoding="utf-8") as f:
        src = f.read()

    backend_helper = re.compile(
        r"def _asr_backend_prefers_backend_endpoint_vad\(\).*?"
        r"prefer_backend_endpoint_vad",
        re.S,
    )
    frontend_eou_helper = re.compile(
        r"def _asr_stream_allows_frontend_eou_finalize\(\).*?"
        r"allow_frontend_eou_finalize",
        re.S,
    )
    frontend_eou_min_helper = re.compile(
        r"def _asr_stream_frontend_eou_min_audio_s\(\).*?"
        r"frontend_eou_min_audio_s",
        re.S,
    )
    accepted_audio_counter = re.compile(
        r"asr_audio_samples_accepted.*?"
        r"await asr_manager\.accept_audio\(samples\).*?"
        r"asr_audio_samples_accepted.*?len\(samples\)",
        re.S,
    )
    first_frame_open = re.compile(
        r"\(vad is None or _asr_backend_prefers_backend_endpoint_vad\(\)\)"
        r".*?not state\[\"asr_active\"\].*?"
        r"new_gen = await asr_manager\.on_speech_start\(\)",
        re.S,
    )
    speech_end_hybrid = re.compile(
        r"if speech_ended_now:\s*\n"
        r"\s*backend_owns_endpoint = _asr_stream_prefers_backend_endpoint_vad\(\)\s*\n"
        r"\s*accepted_audio_s = \(.*?"
        r"\s*frontend_eou_may_finalize = \(.*?"
        r"not backend_owns_endpoint.*?"
        r"_asr_stream_allows_frontend_eou_finalize\(\).*?"
        r"accepted_audio_s >= _asr_stream_frontend_eou_min_audio_s\(\).*?"
        r"if frontend_eou_may_finalize:\s*\n"
        r"\s*_schedule_asr_prepare\(\"vad_speech_end\"\)\s*\n"
        r"\s*state\[\"endpoint_pending\"\] = \"vad\"",
        re.S,
    )
    backend_owned_fallback = re.compile(
        r"elif not multi_utterance:\s*\n"
        r".*?Keep accepting trailing silence.*?"
        r"active backend-owned stream.*?"
        r"pass",
        re.S,
    )

    assert backend_helper.search(src), "missing backend-level endpoint-VAD helper"
    assert frontend_eou_helper.search(src), "missing frontend-EOU opt-in helper"
    assert frontend_eou_min_helper.search(src), "missing frontend-EOU min-audio helper"
    assert accepted_audio_counter.search(src), (
        "frontend-EOU gate is not based on audio actually accepted by ASR"
    )
    assert first_frame_open.search(src), (
        "backend-owned endpoint VAD no longer opens ASR from the first audio frame"
    )
    assert speech_end_hybrid.search(src), (
        "frontend VAD speech_end no longer supports opt-in hybrid finalize"
    )
    assert backend_owned_fallback.search(src), (
        "frontend VAD speech_end fallback no longer keeps backend-owned "
        "single-utterance streams open for backend endpointing"
    )


def test_backend_endpoint_single_utterance_closes_input_before_finalize():
    """Backend endpoint must prevent trailing silence from reopening ASR."""
    import re

    here = os.path.dirname(__file__)
    main_path = os.path.abspath(os.path.join(here, "..", "main.py"))
    with open(main_path, "r", encoding="utf-8") as f:
        src = f.read()

    backend_endpoint_close = re.compile(
        r"if endpoint_fired:\s*\n"
        r"\s*if not multi_utterance:\s*\n"
        r".*?state\[\"asr_session_closed\"\] = True.*?"
        r"if \(\s*\n"
        r"\s*is_endpoint\s*\n"
        r"\s*and not endpoint_reason\s*\n"
        r"\s*and not multi_utterance\s*\n"
        r"\s*\):\s*\n"
        r".*?queued trailing silence cannot\s*\n"
        r".*?open a second ASR stream.*?\n"
        r"\s*state\[\"asr_session_closed\"\] = True",
        re.S,
    )
    first_frame_guard = re.compile(
        r"\(vad is None or _asr_backend_prefers_backend_endpoint_vad\(\)\)"
        r".*?not state\[\"asr_active\"\]"
        r".*?state\[\"endpoint_pending\"\] is None"
        r".*?new_gen = await asr_manager\.on_speech_start\(\)",
        re.S,
    )

    assert backend_endpoint_close.search(src), (
        "backend endpoint in single-utterance mode no longer closes the input "
        "side before finalize"
    )
    assert first_frame_guard.search(src), (
        "first-frame ASR open can run while another endpoint is already pending"
    )


def test_backend_endpoint_single_utterance_stream_opens_once(
    fake_asr_backend, monkeypatch
):
    """An active backend-owned stream accepts a later VAD start chunk once."""
    from fastapi.testclient import TestClient
    from server.main import app

    fake_asr_backend.prefer_backend_endpoint_vad = True
    monkeypatch.setattr(
        vad_mod, "create_vad",
        lambda *args, **kwargs: _ScriptedVAD([
            None, vad_mod.VADSession.SPEECH_START, vad_mod.VADSession.SPEECH_END
        ]),
    )
    client = TestClient(app)
    ws = _open_v2v(client, multi_utterance=False, vad="silero")
    try:
        ws.send_bytes(_silence_pcm16(50))
        ws.send_bytes(np.full(960, 1000, dtype=np.int16).tobytes())
        ws.send_bytes(np.full(1120, 2000, dtype=np.int16).tobytes())
        ws.send_json({"type": "asr_eos"})
        payload, _seen = _drain_until_final(ws)
        assert payload.get("type") == "asr_final"
    finally:
        ws.__exit__(None, None, None)

    assert len(fake_asr_backend.streams_created) == 1
    assert fake_asr_backend.streams_created[0].accepted_chunks == [800, 960, 1120]

def test_single_utterance_final_stops_dispatcher_and_skips_cleanup_cancel():
    """Normal single-turn final should not leave dispatcher/cancel racing."""
    import re

    here = os.path.dirname(__file__)
    main_path = os.path.abspath(os.path.join(here, "..", "main.py"))
    with open(main_path, "r", encoding="utf-8") as f:
        src = f.read()

    final_closes_client = re.compile(
        r"await send_json\(final_payload\)\s*\n"
        r"\s*state\[\"client_closed\"\] = True\s*\n"
        r"\s*return",
        re.S,
    )
    # The receive is now wrapped in an idle-watchdog wait_for(ws.receive()), but
    # the post-receive "client_closed → break" gate (which stops the dispatcher
    # from processing a frame received after final) is what this pins.
    receive_gate = re.compile(
        r"msg = await asyncio\.wait_for\(\s*\n"
        r"\s*ws\.receive\(\), timeout=_v2v_idle_timeout_s\s*\n"
        r"\s*\).*?"
        r"if state\[\"client_closed\"\]:\s*\n"
        r"\s*break",
        re.S,
    )
    cleanup_cancel_guard = re.compile(
        r"if asr_manager is not None and state\.get\(\"asr_active\"\):\s*\n"
        r"\s*try:\s*\n"
        r"\s*await asyncio\.wait_for\(\s*\n"
        r"\s*asr_manager\.cancel\(\"ws_close\"\),",
        re.S,
    )

    assert final_closes_client.search(src), (
        "single-utterance asr_final no longer stops the dispatcher promptly"
    )
    assert receive_gate.search(src), (
        "dispatcher can process an already-received audio frame after final"
    )
    assert cleanup_cancel_guard.search(src), (
        "cleanup can call asr_manager.cancel('ws_close') after a normal final"
    )


def test_v2v_asr_prepare_control_is_generation_gated():
    """Source pin: dialogue clients can precompute final ASR before EOS."""
    import re

    here = os.path.dirname(__file__)
    main_path = os.path.abspath(os.path.join(here, "..", "main.py"))
    v2v_path = os.path.abspath(os.path.join(here, "..", "core", "v2v.py"))
    with open(main_path, "r", encoding="utf-8") as f:
        src = f.read()
    with open(v2v_path, "r", encoding="utf-8") as f:
        proto_src = f.read()

    assert 'CLIENT_ASR_PREPARE = "asr_prepare"' in proto_src
    assert '"asr_prepare_task": None' in src
    assert '"asr_prepare_gen": None' in src
    assert "def _schedule_asr_prepare(reason: str)" in src
    assert 'getattr(v2v_proto, "CLIENT_ASR_PREPARE", "asr_prepare")' in src
    assert '_schedule_asr_prepare("client_prepare")' in src

    generation_gate = re.compile(
        r"gen = int\(state\.get\(\"asr_active_gen\"\) or 0\).*?"
        r"prepare_finalize_for_generation.*?await fn\(gen\)",
        re.S,
    )
    assert generation_gate.search(src), (
        "ASR prepare is no longer bound to the active generation"
    )


def test_v2v_vad_eou_prepares_before_endpoint_finalize():
    """Source pin: frontend VAD EOU schedules prepare before latching endpoint."""
    import re

    here = os.path.dirname(__file__)
    main_path = os.path.abspath(os.path.join(here, "..", "main.py"))
    with open(main_path, "r", encoding="utf-8") as f:
        src = f.read()

    speech_end_prepare = re.compile(
        r"if frontend_eou_may_finalize:\s*\n"
        r"\s*_schedule_asr_prepare\(\"vad_speech_end\"\)\s*\n"
        r"\s*state\[\"endpoint_pending\"\] = \"vad\"\s*\n"
        r"\s*state\[\"endpoint_pending_gen\"\] = state\[\"asr_active_gen\"\]",
        re.S,
    )
    assert speech_end_prepare.search(src), (
        "VAD speech_end no longer starts prepare before endpoint finalize"
    )


def test_v2v_finalize_waits_for_same_generation_prepare():
    """Source pin: finalize waits for only the matching prepare task."""
    import re

    here = os.path.dirname(__file__)
    main_path = os.path.abspath(os.path.join(here, "..", "main.py"))
    with open(main_path, "r", encoding="utf-8") as f:
        src = f.read()

    assert 'prep_task = state.get("asr_prepare_task")' in src
    assert 'state.get("asr_prepare_gen") == finalize_gen' in src
    # asyncio.wait (not wait_for): an abort-cancelled prepare must not
    # re-raise CancelledError into asr_out_task.
    assert re.search(r"await\s+asyncio\.wait\(\s*\{prep_task\}", src)
    assert "async def _finalize_with_coord" in src


def test_abort_cancelling_blocked_prepare_keeps_session_alive(
    fake_asr_backend, monkeypatch
):
    """Non-kept abort while finalize awaits a blocked prepare.

    Interleaving: asr_out_task is inside a partial poll (holding the manager
    lock) when the client sends asr_prepare + asr_eos, so it leaves the poll,
    sees the endpoint and parks on the same-generation prepare task, which
    then blocks in the worker. The abort cancels that prepare task; the
    finalize path must treat it as a retired generation rather than as its
    own cancellation, so the session stays up and the next utterance works.
    """
    from fastapi.testclient import TestClient
    from server.main import app

    prepare_gate = threading.Event()
    prepare_started = threading.Event()
    partial_gate = threading.Event()
    partial_entered = threading.Event()
    partial_armed = threading.Event()
    orig_create = fake_asr_backend.create_stream

    def _create_stream(language: str = "auto"):
        stream = orig_create(language)
        if stream._stream_index == 0:
            def _get_partial():
                if partial_armed.is_set() and not partial_entered.is_set():
                    partial_entered.set()
                    partial_gate.wait(timeout=5.0)
                return "", False

            def _prepare_finalize():
                prepare_started.set()
                prepare_gate.wait(timeout=5.0)

            stream.get_partial = _get_partial
            stream.prepare_finalize = _prepare_finalize
        return stream

    monkeypatch.setattr(fake_asr_backend, "create_stream", _create_stream)
    fake_asr_backend._finals = ["after-abort"]
    fake_asr_backend._final_idx = 0
    client = TestClient(app)
    ws = _open_v2v(client, multi_utterance=True)
    try:
        ws.send_bytes(_silence_pcm16(100))
        partial_armed.set()
        assert partial_entered.wait(timeout=2.0)
        ws.send_json({"type": "asr_prepare"})
        ws.send_json({"type": "asr_eos"})
        time.sleep(0.10)
        partial_gate.set()
        assert prepare_started.wait(timeout=2.0)
        # asr_out_task is now parked on the blocked prepare for gen 1.
        time.sleep(0.10)
        ws.send_json({"type": "abort"})
        time.sleep(0.10)
        prepare_gate.set()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if fake_asr_backend.streams_created[0].cancelled:
                break
            time.sleep(0.01)
        assert fake_asr_backend.streams_created[0].cancelled is True
        assert fake_asr_backend.streams_created[0].finalized is False
        # Session survived: a new utterance opens a stream and finalizes.
        ws.send_bytes(_silence_pcm16(300))
        ws.send_json({"type": "asr_eos"})
        final, seen = _drain_until_final(ws)
        assert final.get("text") == "after-abort", seen
        assert final.get("session_complete") is not True
        assert len(fake_asr_backend.streams_created) == 2
        assert fake_asr_backend.streams_created[1].accepted_chunks == [4800]
    finally:
        partial_gate.set()
        prepare_gate.set()
        ws.__exit__(None, None, None)


def test_keep_asr_abort_preserves_queued_turn_behind_slow_finalize(
    fake_asr_backend, monkeypatch
):
    """keep_asr abort while finalize is blocked keeps the queued next turn.

    Speech that starts while gen 1 finalizes is queued in pending_turns. A
    keep_asr abort must not erase it or the endpoint/finalizing markers, so
    PCM after the abort keeps routing into that pending turn (not into the
    finalizing stream) and the queued speech is transcribed as gen 2.
    """
    from fastapi.testclient import TestClient
    from server.main import app

    fake_asr_backend._finals = ["first", "second"]
    fake_asr_backend._final_idx = 0
    fake_asr_backend.finalize_gate = threading.Event()
    fake_asr_backend.finalize_started = threading.Event()
    monkeypatch.setattr(
        vad_mod,
        "create_vad",
        lambda *args, **kwargs: _ScriptedEventsVAD([
            vad_mod.VADSession.SPEECH_START,
            vad_mod.VADSession.SPEECH_END,
            vad_mod.VADSession.SPEECH_START,
            None,
            vad_mod.VADSession.SPEECH_END,
        ]),
    )
    client = TestClient(app)
    ws = _open_v2v(client, multi_utterance=True, vad="silero")
    try:
        ws.send_bytes(_silence_pcm16(100))
        ws.send_bytes(_silence_pcm16(200))
        assert fake_asr_backend.finalize_started.wait(timeout=2.0)
        ws.send_bytes(_silence_pcm16(300))   # speech-start, queued
        time.sleep(0.05)
        ws.send_json({"type": "abort", "keep_asr": True})
        time.sleep(0.05)
        ws.send_bytes(_silence_pcm16(400))   # must route to the pending turn
        ws.send_bytes(_silence_pcm16(500))   # speech-end of queued turn
        time.sleep(0.10)
        assert fake_asr_backend.streams_created[0].accepted_chunks == [1600, 3200]
        fake_asr_backend.finalize_gate.set()
        first_final, _ = _drain_until_final(ws)
        second_final, _ = _drain_until_final(ws)
        assert [first_final.get("text"), second_final.get("text")] == [
            "first", "second"
        ]
        assert fake_asr_backend.streams_created[0].cancelled is False
        assert [s.accepted_chunks for s in fake_asr_backend.streams_created] == [
            [1600, 3200], [4800, 6400, 8000]
        ]
    finally:
        fake_asr_backend.finalize_gate.set()
        ws.__exit__(None, None, None)
        fake_asr_backend.finalize_gate = None
        fake_asr_backend.finalize_started = None


def test_asr_stream_manual_eou_rearms_terminal_stream(monkeypatch):
    """M1: /asr/stream manual EOU closes & re-arms terminal-state streams."""
    from fastapi.testclient import TestClient
    import server.main as main_mod
    from server.core.coordinator import init_coordinator
    from server.core import session_limiter

    init_coordinator({"mode": "concurrent"})
    session_limiter._reset_for_tests()
    session_limiter.init_limiter({})
    streams = []

    class _TerminalRKStream:
        def __init__(self, idx: int):
            self.idx, self.terminal, self.accepted, self.closed = idx, False, 0, False
        def accept_waveform(self, sr, samples):
            if not self.terminal: self.accepted += len(samples)
        def get_partial(self): return "", False
        def prepare_finalize(self): pass
        def finalize(self):
            self.terminal = True
            return f"turn-{self.idx + 1}-{self.accepted}", "Chinese"
        def close(self): self.closed = True

    class _Backend:
        name, sample_rate = "fake-rk-asr-stream", 16000
        def is_ready(self): return True
        def has_capability(self, cap): return cap == ASRCapability.STREAMING
        def create_stream(self, language="auto"):
            s = _TerminalRKStream(len(streams)); streams.append(s); return s

    monkeypatch.setattr(main_mod, "_get_asr_backend", lambda: _Backend())
    monkeypatch.setattr(main_mod, "_try_asr_manager", lambda: None)
    monkeypatch.setattr(main_mod, "_asr_sentence_level_locking", False)

    with TestClient(main_mod.app).websocket_connect("/asr/stream?language=zh&vad=none") as ws:
        ws.send_bytes(_silence_pcm16(100)); ws.send_json({"type": "eou"})
        f1 = ws.receive_json()
        assert f1["type"] == "final" and f1["text"] == "turn-1-1600" and streams[0].closed
        ws.send_bytes(_silence_pcm16(150)); ws.send_json({"type": "eou"})
        f2 = ws.receive_json()
        assert f2["type"] == "final" and f2["text"] == "turn-2-2400" and len(streams) >= 3

    # Minor 1: (a) create_stream failure during re-arm must not double-close old stream;
    # (b) force_endpoint branch also resets vad_session.
    close_counts = []
    class _FailRearmBackend(_Backend):
        def create_stream(self, language="auto"):
            if close_counts:
                raise RuntimeError("rearm boom")
            s = _TerminalRKStream(0)
            orig_close = s.close
            def _counted_close():
                close_counts.append(1); orig_close()
            s.close = _counted_close
            return s

    monkeypatch.setattr(main_mod, "_get_asr_backend", lambda: _FailRearmBackend())
    with TestClient(main_mod.app).websocket_connect("/asr/stream?language=zh&vad=none") as ws:
        ws.send_bytes(_silence_pcm16(100)); ws.send_json({"type": "eou"})
        assert ws.receive_json()["type"] == "final"
        try: ws.receive_json()
        except Exception: pass
    assert len(close_counts) == 1

    vad_resets = []
    class _ForceStream:
        def accept_waveform(self, sr, samples): pass
        def get_partial(self): return "", False
        def force_endpoint(self): return "forced"
        def close(self): pass
    class _ForceBackend(_Backend):
        def create_stream(self, language="auto"): return _ForceStream()
    class _FakeVAD:
        def process(self, samples): return None
        def reset(self): vad_resets.append(1)

    monkeypatch.setattr(main_mod, "_get_asr_backend", lambda: _ForceBackend())
    import server.core.vad as vad_mod
    monkeypatch.setattr(vad_mod, "create_vad", lambda *a, **kw: _FakeVAD())
    with TestClient(main_mod.app).websocket_connect("/asr/stream?language=zh&vad=silero") as ws:
        ws.send_bytes(_silence_pcm16(100)); ws.send_json({"type": "eou"})
        assert ws.receive_json()["text"] == "forced"
    assert len(vad_resets) >= 1


def test_v2v_tts_epoch_queued_flush_v2_cancel_and_send_lock_recheck(
    fake_asr_backend, monkeypatch
):
    """Major 1 + Minor 3: (a) queued flush preserves consecutive flushes & invalidates
    stale flush/dequeued item on abort; (b) V2 response.cancel emits response.done(cancelled)
    independently and next turn gets a fresh completed response_id; (c) epoch re-checked
    inside send_lock drops stale frames."""
    import asyncio, json as _json
    from fastapi.testclient import TestClient
    import server.main as main_mod
    from server.core.coordinator import init_coordinator
    from server.core import session_limiter, tts_service
    from server.core.tts_backend import TTSCapability

    init_coordinator({"mode": "concurrent"})
    session_limiter._reset_for_tests()
    session_limiter.init_limiter({})
    spoken, popped_stale, release_stale = [], threading.Event(), threading.Event()
    v2_in_synth, release_v2 = threading.Event(), threading.Event()

    class _FakeTTS:
        model_id, sample_rate = "fake-tts", 16000
        def is_ready(self): return True
        def has_capability(self, cap): return cap == TTSCapability.STREAMING
        def generate_streaming(self, text, **kwargs):
            spoken.append(text)
            if "取消我" in text:
                v2_in_synth.set()
                ev = kwargs.get("cancel_event")
                if ev is not None: ev.wait(timeout=2.0)
                else: release_v2.wait(timeout=2.0)
                return
            yield b"\x01\x00" * 16

    fake_tts = _FakeTTS()
    monkeypatch.setattr(tts_service, "is_ready", lambda: True)
    monkeypatch.setattr(tts_service, "has_capability", lambda c: c == TTSCapability.STREAMING)
    monkeypatch.setattr(tts_service, "get_backend", lambda: fake_tts)
    monkeypatch.setattr(tts_service, "get_sample_rate", lambda: 16000)
    monkeypatch.setattr(main_mod, "_try_tts_manager", lambda: None)

    orig_wait_for = asyncio.wait_for
    async def _pausing_wait_for(aw, timeout):
        res = await orig_wait_for(aw, timeout)
        if isinstance(res, tuple) and len(res) == 2 and res[1] == "旧句竞态。":
            popped_stale.set()
            while not release_stale.is_set():
                await asyncio.sleep(0.005)
        return res
    monkeypatch.setattr(asyncio, "wait_for", _pausing_wait_for)

    try:
        # (a) V1: dequeued stale item + stale flush dropped on abort; consecutive flushes preserved
        with TestClient(main_mod.app).websocket_connect("/v2v/stream") as ws:
            ws.send_json({"type": "config", "asr_language": None, "tts_language": "zh", "vad": "none", "multi_utterance": True})
            ws.send_json({"type": "text", "text": "旧句竞态。"})
            ws.send_json({"type": "tts_flush"})
            assert popped_stale.wait(timeout=2.0)
            ws.send_json({"type": "abort"})
            ws.send_json({"type": "text", "text": "新回合"})
            time.sleep(0.05); release_stale.set(); time.sleep(0.05)
            ws.send_json({"type": "text", "text": "完整回复。"})
            ws.send_json({"type": "tts_flush"})
            ws.send_json({"type": "tts_flush"})  # 2nd consecutive flush must NOT coalesce
            events = []
            while len([e for e in events if e.get("type") == "tts_done"]) < 2:
                msg = ws.receive()
                if msg.get("bytes") is not None: continue
                events.append(_json.loads(msg["text"]))
            assert [e["sentence"] for e in events if e.get("type") == "tts_started"] == ["新回合完整回复。"]
            assert spoken == ["新回合完整回复。"]

        # (b) V2: response.cancel emits response.done(cancelled) and next turn gets new response_id
        with TestClient(main_mod.app).websocket_connect(
            "/v2v/stream", subprotocols=["seeed.realtime.v2"]
        ) as ws:
            assert ws.receive_json()["type"] == "session.created"
            ws.send_json({
                "type": "session.update",
                "session": {
                    "modalities": ["audio", "text"],
                    "audio": {
                        "input": {"turn_detection": {"type": "none", "create_response": False}},
                        "output": {"language": "zh"},
                    },
                },
            })
            assert ws.receive_json()["type"] == "session.updated"
            ws.send_json({"type": "text", "text": "取消我吧。"})
            assert v2_in_synth.wait(timeout=2.0)
            ws.send_json({"type": "response.cancel"})
            v2_ev1 = []
            while True:
                m = ws.receive()
                if m.get("bytes") is not None: continue
                e = _json.loads(m["text"]); v2_ev1.append(e)
                if e.get("type") == "response.done": break
            cancelled_resp = v2_ev1[-1]["response"]
            assert cancelled_resp["status"] == "cancelled"

            ws.send_json({"type": "text", "text": "新回复。"})
            ws.send_json({"type": "tts_flush"})
            v2_ev2 = []
            while True:
                m = ws.receive()
                if m.get("bytes") is not None: continue
                e = _json.loads(m["text"]); v2_ev2.append(e)
                if e.get("type") == "response.done": break
            completed_resp = v2_ev2[-1]["response"]
            assert completed_resp["status"] == "completed"
            assert completed_resp["id"] != cancelled_resp["id"]

        # (c) Live send_lock contention race: abort increments tts_epoch while
        # send_bytes is waiting to enter send_lock -> stale audio frame dropped!
        stale_marker = b"\x7f\x00" * 16
        lock_waiting, release_lock = threading.Event(), threading.Event()
        orig_lock_cls = asyncio.Lock

        class _PausingSendLock(orig_lock_cls):
            def __init__(self):
                super().__init__()
                self._n = 0
            async def acquire(self):
                self._n += 1
                # 1st acquire: sr header, 2nd: tts_started, 3rd: stale_marker send_bytes!
                if self._n == 3:
                    lock_waiting.set()
                    while not release_lock.is_set():
                        await asyncio.sleep(0.005)
                return await super().acquire()

        class _MarkerTTS(_FakeTTS):
            def generate_streaming(self, text, **kwargs):
                yield stale_marker if "锁竞态" in text else b"\x02\x00" * 16

        monkeypatch.setattr(tts_service, "get_backend", lambda: _MarkerTTS())
        monkeypatch.setattr(asyncio, "Lock", _PausingSendLock)
        try:
            with TestClient(main_mod.app).websocket_connect("/v2v/stream") as ws:
                ws.send_json({"type": "config", "asr_language": None, "tts_language": "zh", "vad": "none", "multi_utterance": True})
                ws.send_json({"type": "text", "text": "锁竞态。"})
                assert lock_waiting.wait(timeout=2.0)
                ws.send_json({"type": "abort"})
                time.sleep(0.03)
                release_lock.set()
                ws.send_json({"type": "text", "text": "干净回复。"})
                ws.send_json({"type": "tts_flush"})
                pcm_received = []
                while True:
                    m = ws.receive()
                    if m.get("bytes") is not None:
                        pcm_received.append(m["bytes"])
                        continue
                    if _json.loads(m["text"]).get("type") == "tts_done":
                        break
                assert stale_marker not in pcm_received, "stale audio leaked past send_lock epoch check"
                assert b"\x02\x00" * 16 in pcm_received
        finally:
            release_lock.set()

        # (d) Major 3: terminal single-utterance flush waiting on send_lock while
        # abort increments tts_epoch must NEVER emit stale tts_done!
        # Deterministic events: term_waiting (entered send_lock), abort_processed
        # (CLIENT_ABORT bumped tts_epoch and called tts_buffer.reset), term_acquired.
        term_waiting, term_release, term_acquired, abort_processed = (
            threading.Event(), threading.Event(), threading.Event(), threading.Event(),
        )
        lock_instances = []
        from server.core import v2v as v2v_mod
        orig_reset = v2v_mod.LowLatencyTTSBuffer.reset

        def _spy_reset(self):
            orig_reset(self)
            abort_processed.set()

        class _PausingTerminalLock(orig_lock_cls):
            def __init__(self):
                super().__init__()
                self._n = 0
                lock_instances.append(self)
            async def acquire(self):
                self._n += 1
                if len(lock_instances) == 1 and self._n == 1:
                    term_waiting.set()
                    while not term_release.is_set():
                        await asyncio.sleep(0.005)
                    res = await super().acquire()
                    term_acquired.set()
                    return res
                return await super().acquire()

        monkeypatch.setattr(v2v_mod.LowLatencyTTSBuffer, "reset", _spy_reset)
        monkeypatch.setattr(asyncio, "Lock", _PausingTerminalLock)
        try:
            with TestClient(main_mod.app).websocket_connect("/v2v/stream") as ws:
                ws.send_json({"type": "config", "asr_language": None, "tts_language": "zh", "vad": "none", "multi_utterance": False})
                ws.send_json({"type": "tts_flush"})
                assert term_waiting.wait(timeout=2.0), "terminal tts_done never entered send_lock"
                ws.send_json({"type": "abort"})
                assert abort_processed.wait(timeout=2.0), "CLIENT_ABORT did not bump tts_epoch"
                term_release.set()
                assert term_acquired.wait(timeout=2.0), "terminal tts_done never resumed past send_lock"
                received_after = []
                closed_cleanly = False
                while True:
                    m = ws.receive()
                    if m.get("type") == "websocket.close":
                        closed_cleanly = True
                        break
                    if m.get("text"):
                        received_after.append(_json.loads(m["text"]))
                assert closed_cleanly is True
                assert not any(e.get("type") == "tts_done" for e in received_after), received_after
        finally:
            term_release.set()
    finally:
        release_stale.set(); release_v2.set()


def test_v2v_voxedge_engine_path_unaffected_by_legacy_optimizations(fake_asr_backend, monkeypatch):
    """M3: OVS_V2V_ENGINE=voxedge constructs ConversationEngine cleanly."""
    from fastapi.testclient import TestClient
    import server.main as main_mod
    import voxedge.engine.conversation as vox_conv

    captured: dict = {}
    class _StubEngine:
        def __init__(self, **kwargs): captured["init_kwargs"] = kwargs
        async def run(self, transport): captured["ran"] = True; await transport.close()

    monkeypatch.setenv("OVS_V2V_ENGINE", "voxedge")
    monkeypatch.setenv("OVS_TTS_LOW_LATENCY_CHUNKING", "maybe")
    monkeypatch.setattr(vox_conv, "ConversationEngine", _StubEngine)
    with TestClient(main_mod.app).websocket_connect("/v2v/stream") as ws:
        ws.send_json({"type": "config", "asr_language": "zh", "tts_language": None, "vad": "none", "multi_utterance": True})
        try: ws.receive()
        except Exception: pass
    assert captured.get("ran") is True and captured["init_kwargs"]["low_latency_tts"] is True


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
