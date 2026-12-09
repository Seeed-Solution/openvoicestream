"""In-flight native ASR op registry for stuck-worker visibility (ASR-SLOT-1)."""
from __future__ import annotations

import faulthandler, logging, math, os, tempfile, threading, time
from contextlib import contextmanager
from typing import Iterator

logger = logging.getLogger(__name__)
DEFAULT_STUCK_TIMEOUT_S = 60.0
_lock = threading.Lock()
_seq = 0
_ops: dict[int, list] = {}  # op_id -> [conn_id, op_name, start_monotonic, logged]

def stuck_timeout_s() -> float:
    raw = os.environ.get("OVS_ASR_STUCK_TIMEOUT_S", "").strip()
    try:
        val = float(raw) if raw else DEFAULT_STUCK_TIMEOUT_S
    except ValueError:
        return DEFAULT_STUCK_TIMEOUT_S
    return val if (math.isfinite(val) and val > 0) else DEFAULT_STUCK_TIMEOUT_S

def begin(conn_id: str, op_name: str) -> int:
    global _seq
    with _lock:
        _seq += 1
        _ops[_seq] = [conn_id, op_name, time.monotonic(), False]
        return _seq

def end(op_id: int) -> None:
    with _lock:
        _ops.pop(op_id, None)

@contextmanager
def track(conn_id: str, op_name: str) -> Iterator[int]:
    op_id = begin(conn_id, op_name)
    try:
        yield op_id
    finally:
        end(op_id)

def snapshot() -> dict[str, tuple[str, float]]:
    """Return {conn_id: (op_name, start_monotonic)} (oldest op per conn)."""
    with _lock:
        out: dict[str, tuple[str, float]] = {}
        for cid, op, start, _ in _ops.values():
            if cid not in out or start < out[cid][1]:
                out[cid] = (op, start)
        return out

def _dump_stacks() -> str:
    try:
        with tempfile.TemporaryFile(mode="w+b") as tmp:
            faulthandler.dump_traceback(file=tmp, all_threads=True)
            tmp.seek(0)
            return tmp.read().decode("utf-8", errors="replace")
    except Exception:
        return "<faulthandler dump unavailable>"

def check_stuck(now: float | None = None) -> list[tuple[str, str, float]]:
    """Return stuck ops [(conn_id, op_name, age_s)] and log ERROR once per op."""
    threshold, t = stuck_timeout_s(), (time.monotonic() if now is None else now)
    stuck, newly = [], []
    with _lock:
        for e in _ops.values():
            age = t - e[2]
            if age > threshold:
                item = (e[0], e[1], age)
                stuck.append(item)
                if not e[3]:
                    e[3] = True
                    newly.append(item)
    if newly:
        # Dump + log off the event loop: a slow filesystem or log sink must not
        # delay /readyz or live sessions.
        threading.Thread(target=_log_stuck, args=(newly,), name="asr-stuck-dump", daemon=True).start()
    return stuck


def _log_stuck(newly: list[tuple[str, str, float]]) -> None:
    stacks = _dump_stacks()
    for c, op, age in newly:
        logger.error("asr_worker_stuck: conn=%s op=%s age=%.1fs\n%s", c, op, age, stacks)

def reset_for_tests() -> None:
    with _lock:
        _ops.clear()
