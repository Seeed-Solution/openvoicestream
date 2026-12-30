"""Generic fail-open DOA lock & AGC-cap plugin for XVF3800 / Reachy Mini Audio."""
from __future__ import annotations

import logging, math, threading, time
from collections import deque
from typing import Any, Callable, Sequence

from ..audio.xvf3800 import DoaSample, Xvf3800Client, discover_xvf3800_usb
from ..plugin import Plugin

logger = logging.getLogger(__name__)


def _parse_bool(raw: Any, default: bool) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        s = raw.strip().lower()
        return True if s in ("1", "true", "yes", "on") else False if s in ("0", "false", "no", "off") else default
    return default


def _parse_float(raw: Any, default: float | None) -> float | None:
    if raw is None or isinstance(raw, bool):
        return default
    if isinstance(raw, (int, float)):
        return float(raw) if math.isfinite(float(raw)) else default
    if isinstance(raw, str) and raw.strip() and "${" not in raw:
        try:
            v = float(raw.strip())
            return v if math.isfinite(v) else default
        except ValueError:
            return default
    return default


def angular_distance_deg(a: float, b: float) -> float:
    """Shortest angular distance in degrees [0, 180]."""
    return abs(((float(a) - float(b) + 180.0) % 360.0) - 180.0)


def circular_mean_deg(angles: Sequence[float], weights: Sequence[float] | None = None) -> float:
    """Weighted circular mean angle in degrees [0, 360)."""
    if not angles:
        raise ValueError("angles must be non-empty")
    ws = [1.0] * len(angles) if weights is None else [max(0.0, float(w)) for w in weights]
    if sum(ws) <= 0.0:
        ws = [1.0] * len(angles)
    sx = sum(w * math.cos(math.radians(float(a))) for a, w in zip(angles, ws))
    sy = sum(w * math.sin(math.radians(float(a))) for a, w in zip(angles, ws))
    if sx == 0.0 and sy == 0.0:
        return float(angles[0]) % 360.0
    deg = math.degrees(math.atan2(sy, sx)) % 360.0
    return 0.0 if abs(deg - 360.0) < 1e-9 else deg


class DoaLockPlugin(Plugin):
    """Tracks XVF3800 DOA samples and gates onset to the wake speaker direction."""

    name = "doa_lock"
    is_doa_lock = True

    def __init__(
        self, app=None, *, enabled: bool | str = True, tolerance_deg: float | str = 25.0,  # noqa: ANN001
        strict_until_sleep: bool = False,
        lock_duration_s: float | str | None = None, wake_window_s: float | str = 2.0,
        poll_interval_s: float | str = 0.1, stale_sample_s: float | str = 0.8,
        agc_max_gain: float | str | None = None, client: Xvf3800Client | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(app)
        self.enabled = _parse_bool(enabled, True)
        self.tolerance_deg = float(_parse_float(tolerance_deg, 25.0) or 25.0)
        # Strict expiry only applies after a successful lock. Missing direction
        # or a polling gap permits speech without a directional match or renewal.
        self.strict_until_sleep = strict_until_sleep
        default_duration = 22.0 if strict_until_sleep else 15.0
        self.lock_duration_s = float(_parse_float(lock_duration_s, default_duration) or default_duration)
        self.wake_window_s = float(_parse_float(wake_window_s, 2.0) or 2.0)
        self.poll_interval_s = max(0.02, float(_parse_float(poll_interval_s, 0.1) or 0.1))
        self.stale_sample_s = float(_parse_float(stale_sample_s, 0.8) or 0.8)
        self.agc_max_gain = _parse_float(agc_max_gain, None)
        self._client, self._owns_client, self._clock = client, client is None, clock
        self.available, self._device_label, self._firmware, self._applied_agc_max_gain = False, "", None, None
        self._lock, self._samples = threading.Lock(), deque()
        self._locked_deg: float | None = None
        self._expires_at = 0.0
        self._stop_evt = threading.Event()
        self._poll_thread: threading.Thread | None = None

    def setup(self, app=None) -> bool:  # noqa: ANN001
        if app is not None:
            self.app = app
        if not self.enabled:
            self.available = False
            return True
        if self._client is None:
            info = discover_xvf3800_usb()
            if info is None:
                logger.info("doa_lock: no supported XVF3800 USB device found; disabled (fail-open)")
                self.available = False
                return True
            try:
                self._client = Xvf3800Client(info.dev_path)
                self._device_label = f"{info.label} ({info.vid}:{info.pid})"
            except Exception as exc:
                logger.info("doa_lock: unable to open %s (%s); disabled (fail-open)", info.dev_path, exc)
                self.available = False
                return True
        else:
            self._device_label = getattr(self._client, "dev_path", "") or "injected"
        ver = self._client.read_version()
        self._firmware = ".".join(str(x) for x in ver) if ver is not None else None
        if self.agc_max_gain is not None and self.agc_max_gain > 0.0 and self._client.set_agc_max_gain(self.agc_max_gain):
            readback = self._client.read_agc_max_gain()
            if isinstance(readback, (int, float)) and math.isfinite(readback):
                self._applied_agc_max_gain = readback
            if self._applied_agc_max_gain != max(1.0, min(64.0, self.agc_max_gain)):
                logger.warning("DOA AGC readback requested=%s actual=%s", self.agc_max_gain, self._applied_agc_max_gain)
        self.available = True
        self._stop_evt.clear()
        self._poll_thread = threading.Thread(target=self._poll_loop, name="xvf3800-doa-poll", daemon=True)
        self._poll_thread.start()
        logger.info("doa_lock ready: device=%s fw=%s agc_cap=%s tol=%.1f°", self._device_label, self._firmware or "unknown", self._applied_agc_max_gain, self.tolerance_deg)
        return True

    def _poll_loop(self) -> None:
        while not self._stop_evt.is_set():
            if self._client is not None:
                try:
                    sample = self._client.read_doa(now=self._clock())
                    if sample is not None:
                        self.record_sample(sample)
                except (OSError, ValueError):
                    logger.exception("DOA sample read failed")
            self._stop_evt.wait(self.poll_interval_s)

    def teardown(self, app=None) -> None:  # noqa: ANN001, ARG002
        self._stop_evt.set()
        if self._poll_thread is not None:
            self._poll_thread.join(timeout=1.0)
            self._poll_thread = None
        if self._client is not None:
            try:
                self._client.restore_agc_max_gain()
                self._client.close()
            finally:
                if self._owns_client:
                    self._client = None
        self.available = False
        with self._lock:
            self._samples.clear()
            self._locked_deg = None
            self._expires_at = 0.0
            self._applied_agc_max_gain = None

    async def stop(self) -> None:
        self.teardown()
        await super().stop()

    def record_sample(self, sample: DoaSample) -> None:
        # Keep the original 3 s utterance through a 12 s cold ASR wait.
        cutoff = sample.ts - max(15.0, self.wake_window_s)
        with self._lock:
            self._samples.append(sample)
            while self._samples and self._samples[0].ts < cutoff:
                self._samples.popleft()

    def lock_from_recent(self, now: float | None = None, *, speech_window: tuple[float, float] | None = None) -> float | None:
        ts = self._clock() if now is None else float(now)
        # Timestamp the lock at acceptance, but select samples at speech time.
        start, end = speech_window or (ts - self.wake_window_s, ts)
        start = max(start, end - self.wake_window_s)
        with self._lock:
            # A sample at the left boundary closes the preceding PCM block.
            window = [s for s in self._samples if start + 1e-6 < s.ts <= end]
            if not window:
                self._locked_deg, self._expires_at = None, 0.0
                logger.info("DOA lock skipped: no samples window=%.3f..%.3f", start, end)
                return None
            speech = [s for s in window if s.speech_detected]
            chosen = speech if speech else window
            deg = circular_mean_deg([s.azimuth_deg for s in chosen], [s.energy for s in chosen] if speech else None)
            # Energy telemetry can be zero even during confirmed PCM speech.
            # Opposing clusters have no meaningful mean direction.
            coherence = sum(math.cos(math.radians(s.azimuth_deg - deg)) for s in chosen) / len(chosen)
            if coherence < 0.7:
                self._locked_deg, self._expires_at = None, 0.0
                logger.info("DOA lock skipped: ambiguous samples=%d coherence=%.2f", len(chosen), coherence)
                return None
            self._locked_deg, self._expires_at = deg, ts + self.lock_duration_s
            logger.info("DOA locked deg=%.1f source=%s samples=%d lag_s=%.3f duration_s=%.1f",
                        deg, "energy" if speech else "vad" if speech_window else "recent",
                        len(chosen), ts - end, self.lock_duration_s)
            return deg

    def cover_sleep_timeout(self, seconds: float) -> None:
        """Extend a live deadline by the difference, never revive an expired lock."""
        with self._lock:
            delta = max(0.0, float(seconds) + 2.0 - self.lock_duration_s)
            if self._locked_deg is not None and self._clock() < self._expires_at:
                self._expires_at += delta
            self.lock_duration_s += delta

    def renew_lock(self, now: float | None = None) -> None:
        ts = self._clock() if now is None else float(now)
        with self._lock:
            if self._locked_deg is not None and ts < self._expires_at:
                self._expires_at = ts + self.lock_duration_s

    def unlock(self) -> None:
        with self._lock:
            self._locked_deg, self._expires_at = None, 0.0

    def allows_onset(self, now: float | None = None) -> tuple[bool, dict[str, Any]]:
        ts = self._clock() if now is None else float(now)
        if not self.enabled:
            return (True, {"reason": "disabled"})
        if not self.available:
            return (True, {"reason": "unavailable"})
        with self._lock:
            if self._locked_deg is None:
                return (True, {"reason": "unlocked"})
            if ts >= self._expires_at:
                if self.strict_until_sleep:
                    return (False, {"reason": "expired"})
                self._locked_deg, self._expires_at = None, 0.0
                return (True, {"reason": "expired"})
            latest = self._samples[-1] if self._samples else None
            if latest is None or not 0 <= ts - latest.ts <= self.stale_sample_s:
                return (True, {"reason": "stale"})
            diff = angular_distance_deg(latest.azimuth_deg, self._locked_deg)
            return (diff <= self.tolerance_deg, {"cur_deg": round(latest.azimuth_deg, 1), "locked_deg": round(self._locked_deg, 1), "diff_deg": round(diff, 1), "tolerance_deg": self.tolerance_deg})

    def apply_runtime_settings(
        self,
        *,
        agc_max_gain: float | None = None,
        tolerance_deg: float | None = None,
    ) -> dict[str, Any]:
        """Hot-update tolerance_deg and/or agc_max_gain (fail-open if hardware is absent/errors)."""
        if tolerance_deg is not None:
            tol = _parse_float(tolerance_deg, None)
            if tol is not None and tol > 0.0:
                self.tolerance_deg = tol
        if agc_max_gain is not None:
            gain = _parse_float(agc_max_gain, None)
            if gain is not None and gain > 0.0:
                self.agc_max_gain = gain
                if self._client is not None:
                    try:
                        if self._client.set_agc_max_gain(gain):
                            readback = self._client.read_agc_max_gain()
                            if isinstance(readback, (int, float)) and math.isfinite(readback):
                                self._applied_agc_max_gain = readback
                            else:
                                self._applied_agc_max_gain = max(1.0, min(64.0, gain))
                    except Exception as exc:
                        logger.warning("DOA runtime set_agc_max_gain(%s) failed (degraded): %s", gain, exc)
        return {
            "tolerance_deg": self.tolerance_deg,
            "agc_max_gain": self.agc_max_gain,
            "applied_agc_max_gain": self._applied_agc_max_gain,
        }

    def status(self) -> dict[str, Any]:
        ts = self._clock()
        with self._lock:
            locked = self._locked_deg is not None and ts < self._expires_at
            latest = self._samples[-1] if self._samples else None
            return {
                "enabled": self.enabled, "available": self.available, "device": self._device_label,
                "firmware": self._firmware, "agc_max_gain": self._applied_agc_max_gain,
                "sample_age_s": round(ts - latest.ts, 3) if latest is not None else None,
                "lock_duration_s": self.lock_duration_s,
                "locked": locked, "locked_deg": round(self._locked_deg, 1) if locked and self._locked_deg is not None else None,
                "current_deg": round(latest.azimuth_deg, 1) if latest is not None else None,
                "speech_detected": bool(latest.speech_detected) if latest is not None else False,
                "tolerance_deg": self.tolerance_deg, "remaining_s": round(max(0.0, self._expires_at - ts) if locked else 0.0, 1),
            }


__all__ = ["DoaLockPlugin", "angular_distance_deg", "circular_mean_deg"]
