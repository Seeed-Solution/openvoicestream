"""Optional Reachy Mini companion plugin for showroom_director (contract §8.5).

Daemon HTTP endpoints used:
  - GET  /api/daemon/status
  - GET  /api/state/full
  - GET  /api/state/doa
      Verified in official source: pollen-robotics/reachy_mini@67514b7b
      (src/reachy_mini/daemon/app/routers/state.py:get_doa, mounted under /api
      in src/reachy_mini/daemon/app/main.py; returns DoAInfo={"angle": float,
      "speech_detected": bool} or null, where 0=left, pi/2=front, pi=right).
  - POST /api/media/tracking/enable
  - POST /api/media/tracking/disable
  - GET  /api/media/tracking/face
  - POST /api/move/goto
  - GET  /api/move/running
  - POST /api/move/stop
  - POST /api/move/play/recorded-move-dataset/pollen-robotics/reachy-mini-emotions-library/{move}
  - GET  /api/motors/status
  - POST /api/motors/set_mode/enabled
  - POST /api/daemon/restart (ONLY when transport=="wired" AND allow_daemon_restart==True)

Degradation guarantees:
  - When media/tracking is available, every motion confirms face tracking is
    disabled BEFORE issuing goto/play; when daemon explicitly reports
    `state == "running"` and `no_media is True`, media/tracking calls are skipped.
  - Any Reachy timeout / 5xx / disconnect degrades silently with backoff; NEVER
    blocks or raises into voice or arm pipelines.
  - When transport == "wireless", NEVER restarts daemon even if allow_daemon_restart=True.
"""
from __future__ import annotations

import asyncio
import logging
import math
import time
from typing import Any, Awaitable, Callable

import aiohttp

from ovs_agent.plugin import Plugin

from .config import ReachyConfig

logger = logging.getLogger(__name__)

EMOTIONS_DATASET = "pollen-robotics/reachy-mini-emotions-library"
THINKING_MOVES: tuple[str, ...] = (
    "thoughtful1",
    "thoughtful2",
)
SAFE_MOVE_POOL: tuple[str, ...] = (
    "inquiring2",
    "thoughtful2",
    "laughing2",
    "attentive2",
    "displeased1",
    "thoughtful1",
)
TERMINAL_RUN_STATUSES: frozenset[str] = frozenset({"completed", "stopped", "failed"})
ACTIVE_RUN_PHASES: frozenset[str] = frozenset(
    {"homing_start", "approach", "playing", "homing_end"}
)
_MAX_HEAD_YAW_RAD = 0.8  # ~45.8 deg relative head-to-body cap (inside Reachy 65 deg IK limit)
_MAX_BODY_YAW_RAD = math.radians(160.0)  # Reachy Mini safe body rotation cap
_MAX_TARGET_YAW_RAD = math.pi


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def compute_world_yaw_target(azimuth_deg: float) -> tuple[float, float]:
    """Compute world-frame (head_yaw, body_yaw) in radians for Reachy Mini goto.

    Reachy Mini's `/api/move/goto` takes `head_pose.yaw` in the WORLD frame
    (positive left / counter-clockwise, negative right / clockwise), and its
    analytical IK constrains `|head_pose.yaw - body_yaw| <= 65 deg` (~1.13 rad).
    Keeping relative offset within +/-0.8 rad (~45.8 deg) and body_yaw within
    +/-160 deg ensures accurate world-frame orientation up to +/-180 deg without
    head-body twisting or IK errors.
    """
    target = _clamp(math.radians(float(azimuth_deg)), -_MAX_TARGET_YAW_RAD, _MAX_TARGET_YAW_RAD)
    body_yaw = _clamp(
        target - _clamp(target, -_MAX_HEAD_YAW_RAD, _MAX_HEAD_YAW_RAD),
        -_MAX_BODY_YAW_RAD,
        _MAX_BODY_YAW_RAD,
    )
    head_yaw = _clamp(target, body_yaw - _MAX_HEAD_YAW_RAD, body_yaw + _MAX_HEAD_YAW_RAD)
    return head_yaw, body_yaw


class ReachyHTTPError(RuntimeError):
    """HTTP 4xx/5xx error returned by reachy-mini-daemon preserving status code."""

    def __init__(self, op: str, status: int, detail: Any = None) -> None:
        self.op = op
        self.status = int(status)
        self.detail = detail
        super().__init__(f"reachy {op} HTTP {status}")


class ReachyClient:
    """Async aiohttp client for reachy-mini-daemon."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout_s: float = 2.0,
        session: aiohttp.ClientSession | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self._external_session = session is not None
        self._session: aiohttp.ClientSession | None = session

    def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
            self._external_session = False
        return self._session

    async def close(self) -> None:
        if self._session is not None and not self._external_session and not self._session.closed:
            await self._session.close()
        self._session = None

    async def request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
    ) -> tuple[int, Any]:
        """Issue an HTTP request and return (status, parsed_json_or_None).

        Raises aiohttp.ClientError / asyncio.TimeoutError / RuntimeError(5xx/4xx)
        on failure so the plugin can track failures and apply backoff.
        """
        eff = float(timeout_s if timeout_s is not None else self.timeout_s)
        timeout = aiohttp.ClientTimeout(total=eff, sock_connect=min(1.0, eff))
        url = f"{self.base_url}{path}"
        session = self._ensure_session()
        async with session.request(method, url, json=body, timeout=timeout) as resp:
            status = resp.status
            raw = await resp.text()
            parsed: Any = None
            if raw.strip():
                try:
                    import json

                    parsed = json.loads(raw)
                except Exception:
                    parsed = None
            return status, parsed

    async def daemon_status(self, *, timeout_s: float = 1.0) -> dict[str, Any] | None:
        """GET /api/daemon/status -> parsed status dict or None on 404/non-dict."""
        status, parsed = await self.request("GET", "/api/daemon/status", timeout_s=timeout_s)
        if status == 404:
            return None
        if status >= 400:
            raise ReachyHTTPError("GET /api/daemon/status", status, parsed)
        if not isinstance(parsed, dict):
            return None
        return parsed

    async def get_doa(self, *, timeout_s: float = 1.0) -> dict[str, Any] | None:
        """GET /api/state/doa -> {'angle': float, 'speech_detected': bool} or None."""
        status, parsed = await self.request("GET", "/api/state/doa", timeout_s=timeout_s)
        if status == 404:
            return None
        if status >= 400:
            raise ReachyHTTPError("GET /api/state/doa", status, parsed)
        if not isinstance(parsed, dict):
            return None
        return parsed

    async def tracking_enable(self, weight: float = 1.0) -> bool:
        status, parsed = await self.request(
            "POST", "/api/media/tracking/enable", {"weight": weight}
        )
        if status >= 400:
            raise ReachyHTTPError("tracking enable", status, parsed)
        return bool(isinstance(parsed, dict) and parsed.get("enabled", True))

    async def tracking_disable(self) -> bool:
        status, parsed = await self.request("POST", "/api/media/tracking/disable")
        if status >= 400:
            raise ReachyHTTPError("tracking disable", status, parsed)
        return True

    async def face_detected(self) -> bool:
        status, parsed = await self.request("GET", "/api/media/tracking/face")
        if status >= 400:
            raise ReachyHTTPError("tracking face", status, parsed)
        if not isinstance(parsed, dict):
            return False
        return bool((parsed.get("face_target") or {}).get("detected"))

    async def goto(
        self,
        *,
        yaw: float = 0.0,
        pitch: float = 0.0,
        roll: float = 0.0,
        antennas: tuple[float, float] | None = None,
        body_yaw: float | None = None,
        duration: float = 0.8,
    ) -> None:
        body: dict[str, Any] = {
            "head_pose": {
                "x": 0.0,
                "y": 0.0,
                "z": 0.0,
                "roll": roll,
                "pitch": pitch,
                "yaw": yaw,
            },
            "duration": duration,
            "interpolation": "minjerk",
        }
        if antennas is not None:
            body["antennas"] = [antennas[0], antennas[1]]
        if body_yaw is not None:
            body["body_yaw"] = body_yaw
        status, parsed = await self.request("POST", "/api/move/goto", body)
        if status >= 400:
            raise ReachyHTTPError("goto", status, parsed)

    async def play_move(self, move: str) -> None:
        path = f"/api/move/play/recorded-move-dataset/{EMOTIONS_DATASET}/{move}"
        status, parsed = await self.request("POST", path)
        if status >= 400:
            raise ReachyHTTPError(f"play_move({move})", status, parsed)

    async def running_moves(self) -> list[Any]:
        status, parsed = await self.request("GET", "/api/move/running")
        if status >= 400:
            raise ReachyHTTPError("running_moves", status, parsed)
        return parsed if isinstance(parsed, list) else []

    async def stop_move(self, move_uuid: str) -> None:
        status, parsed = await self.request("POST", "/api/move/stop", {"uuid": move_uuid})
        if status >= 400:
            raise ReachyHTTPError("stop_move", status, parsed)

    async def ensure_motors_enabled(self) -> None:
        status, parsed = await self.request("GET", "/api/motors/status")
        if status >= 400:
            raise ReachyHTTPError("motors status", status, parsed)
        mode = parsed.get("mode") if isinstance(parsed, dict) else None
        if mode in ("enabled", "MotorControlMode.Enabled"):
            return
        st2, parsed2 = await self.request("POST", "/api/motors/set_mode/enabled")
        if st2 >= 400:
            raise ReachyHTTPError("motors enable", st2, parsed2)

    async def restart_daemon(self) -> None:
        status, parsed = await self.request("POST", "/api/daemon/restart")
        if status >= 400:
            raise ReachyHTTPError("daemon restart", status, parsed)


class ReachyPlugin(Plugin):
    """Maps OVS dialogue phases and arm events to Reachy Mini motions."""

    name = "showroom_reachy"

    def __init__(
        self,
        app: Any,
        config: ReachyConfig,
        *,
        arm_azimuth_deg: float = 0.0,
        client: ReachyClient | None = None,
        speaking_interval_s: float = 10.0,
        idle_face_lost_s: float = 10.0,
        idle_scan_interval_s: float = 15.0,
        loop_tick_s: float = 1.0,
        failure_limit: int = 3,
        base_backoff_s: float = 1.0,
        max_backoff_s: float = 30.0,
        restart_cooldown_s: float = 60.0,
        run_poll_interval_s: float = 0.5,
        run_poll_failure_limit: int = 3,
        run_poll_hard_max_s: float = 180.0,
    ) -> None:
        super().__init__(app)
        self.config = config
        self.arm_azimuth_deg = float(arm_azimuth_deg)
        self.client = client or ReachyClient(config.base_url)
        self._speaking_interval_s = speaking_interval_s
        self._idle_face_lost_s = idle_face_lost_s
        self._idle_scan_interval_s = idle_scan_interval_s
        self._loop_tick_s = loop_tick_s
        self._failure_limit = max(1, int(failure_limit))
        self._base_backoff_s = base_backoff_s
        self._max_backoff_s = max_backoff_s
        self._restart_cooldown_s = restart_cooldown_s
        self._run_poll_interval_s = max(0.01, float(run_poll_interval_s))
        self._run_poll_failure_limit = max(1, int(run_poll_failure_limit))
        self._run_poll_hard_max_s = max(0.05, float(run_poll_hard_max_s))

        self._phase: str = "idle"
        self._media_available: bool = True
        self._tracking_on: bool = False
        self._arm_watching: bool = False
        self._arm_watch_gen: int = 0
        self._last_arm_run_phase: str | None = None
        self._pending_neutral_recovery: bool = False
        self._face_lost_at: float | None = None
        self._last_scan_at: float = 0.0
        self._last_speaking_move_at: float = 0.0
        self._thinking_move_index: int = 0
        self._move_deck: list[str] = list(SAFE_MOVE_POOL)
        self._move_index: int = 0

        self._consecutive_failures: int = 0
        self._backoff_until: float = 0.0
        self._last_daemon_restart_at: float = 0.0
        self.daemon_restart_count: int = 0

        self._lock = asyncio.Lock()
        self._loop_task: asyncio.Task[Any] | None = None
        self._arm_timer_task: asyncio.Task[Any] | None = None
        self._pending_tasks: set[asyncio.Task[Any]] = set()

    def setup(self) -> bool:
        return bool(self.config.enabled)

    async def start(self) -> None:
        if not self.config.enabled:
            return
        await super().start()
        try:
            await self.client.ensure_motors_enabled()
        except Exception as exc:
            await self._record_failure("ensure_motors_enabled", exc)
        else:
            await self._probe_no_media()
        self._loop_task = asyncio.create_task(self._background_loop(), name="showroom-reachy-loop")

    async def stop(self) -> None:
        self._running = False
        if self._arm_timer_task is not None and not self._arm_timer_task.done():
            self._arm_timer_task.cancel()
        if self._loop_task is not None and not self._loop_task.done():
            self._loop_task.cancel()
        pending = list(self._pending_tasks)
        for task in pending:
            if not task.done():
                task.cancel()
        tasks_to_gather = [
            t for t in [self._arm_timer_task, self._loop_task, *pending] if t is not None
        ]
        if tasks_to_gather:
            await asyncio.gather(*tasks_to_gather, return_exceptions=True)
        self._arm_timer_task = None
        self._loop_task = None
        self._pending_tasks.clear()
        await self.client.close()
        await super().stop()

    def _spawn(self, coro: Any, name: str) -> asyncio.Task[Any]:
        task = asyncio.create_task(coro, name=name)
        self._pending_tasks.add(task)
        task.add_done_callback(self._pending_tasks.discard)
        return task

    async def wait_pending(self) -> None:
        """Test helper: wait for queued non-loop tasks to finish."""
        pending = list(self._pending_tasks)
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    def _in_backoff(self, now: float | None = None) -> bool:
        t = time.monotonic() if now is None else now
        return t < self._backoff_until

    def _record_success(self) -> None:
        self._consecutive_failures = 0
        self._backoff_until = 0.0

    async def _record_failure(
        self,
        op: str,
        exc: Exception,
        *,
        allow_restart: bool = True,
    ) -> None:
        self._consecutive_failures += 1
        delay = min(
            self._max_backoff_s,
            self._base_backoff_s * (2 ** min(self._consecutive_failures - 1, 6)),
        )
        now = time.monotonic()
        self._backoff_until = now + delay
        logger.warning(
            "reachy %s failed (transport=%s failures=%d backoff=%.1fs): %s",
            op,
            self.config.transport,
            self._consecutive_failures,
            delay,
            exc,
        )

        # Contract §8.5 & B34:
        # Wireless NEVER restarts daemon even if allow_daemon_restart is True!
        # Also stop-motion neutral recovery must NEVER trigger a daemon restart.
        if not allow_restart or self.config.transport == "wireless":
            return

        if (
            self.config.allow_daemon_restart
            and self._consecutive_failures >= self._failure_limit
            and (now - self._last_daemon_restart_at) >= self._restart_cooldown_s
        ):
            self._last_daemon_restart_at = now
            self._consecutive_failures = 0
            try:
                await self.client.restart_daemon()
                self.daemon_restart_count += 1
                logger.warning("reachy daemon restart requested (wired transport)")
            except Exception as restart_exc:
                logger.warning("reachy daemon restart failed: %s", restart_exc)

    @staticmethod
    def _is_http_503(exc: Exception) -> bool:
        return getattr(exc, "status", None) == 503

    async def _probe_no_media(self) -> bool:
        """Check GET /api/daemon/status and disable media calls ONLY when daemon
        explicitly reports state == 'running' and no_media is True.

        Never raises and never modifies failure/backoff state on probe errors so
        un-stubbed test servers or real daemon faults keep standard failure handling.
        """
        try:
            info = await self.client.daemon_status()
        except Exception:
            return False
        if isinstance(info, dict) and info.get("state") == "running" and info.get("no_media") is True:
            if self._media_available:
                logger.info(
                    "reachy daemon running with --no-media; disabling media/face-tracking calls"
                )
            self._media_available = False
            self._tracking_on = False
            self._face_lost_at = None
            return True
        return False

    async def _confirm_tracking_disabled(self, *, allow_restart: bool = True) -> bool:
        """Disable tracking and confirm daemon accepted it before any motion.

        When the daemon is confirmed running in `--no-media` mode, media/tracking
        endpoints are unavailable by design so no tracking/disable call is needed.
        """
        if not self._media_available:
            self._tracking_on = False
            return True
        try:
            ok = await self.client.tracking_disable()
            if ok:
                self._tracking_on = False
                self._record_success()
                return True
            return False
        except Exception as exc:
            if self._is_http_503(exc) and await self._probe_no_media():
                self._record_success()
                return True
            await self._record_failure("tracking_disable", exc, allow_restart=allow_restart)
            return False

    async def _stop_running_moves_best_effort(self, *, allow_restart: bool = True) -> None:
        try:
            running = await self.client.running_moves()
        except Exception as exc:
            await self._record_failure("running_moves", exc, allow_restart=allow_restart)
            return
        for item in running:
            move_uuid = item.get("uuid") if isinstance(item, dict) else str(item)
            if not move_uuid:
                continue
            try:
                await self.client.stop_move(move_uuid)
            except Exception as exc:
                await self._record_failure("stop_move", exc, allow_restart=allow_restart)

    async def _attempt_neutral_recovery_locked(self, *, op: str, allow_restart: bool = False) -> bool:
        """Attempt tracking_disable + neutral goto while holding self._lock."""
        if not await self._confirm_tracking_disabled(allow_restart=allow_restart):
            self._pending_neutral_recovery = True
            return False
        try:
            await self.client.goto(
                yaw=0.0,
                pitch=0.0,
                roll=0.0,
                antennas=(0.0, 0.0),
                body_yaw=0.0,
                duration=0.8,
            )
            self._pending_neutral_recovery = False
            self._record_success()
            return True
        except Exception as exc:
            self._pending_neutral_recovery = True
            await self._record_failure(op, exc, allow_restart=allow_restart)
            return False

    def _next_safe_move(self) -> str:
        move = self._move_deck[self._move_index % len(self._move_deck)]
        self._move_index += 1
        return move

    def _peek_thinking_move(self) -> str:
        return THINKING_MOVES[self._thinking_move_index % len(THINKING_MOVES)]

    # ── Plugin observer hooks (never raise, never block voice/arm) ──

    async def on_wake(self, data: dict) -> None:
        if not self.config.enabled:
            return
        self._spawn(self.handle_wake(), name="showroom-reachy-wake")

    async def on_state_change(self, data: dict) -> None:
        if not self.config.enabled:
            return
        raw_state = str((data or {}).get("state", "idle")).lower()
        phase_map = {
            "listening": "listening",
            "thinking": "thinking",
            "speaking": "speaking",
            "idle": "idle",
            "sleeping": "idle",
            "barged_in": "listening",
        }
        phase = phase_map.get(raw_state, "idle")
        self._spawn(self.handle_phase(phase), name=f"showroom-reachy-phase-{phase}")

    # ── Core behaviors (directly testable without sleeps) ──

    async def handle_wake(self) -> bool:
        """On wake: query DoA if enabled and media available; turn toward speaker if valid, else silently skip."""
        if not self.config.enabled or not self.config.doa_enabled or not self._media_available:
            return False
        if self._in_backoff() or self._arm_watching:
            return False
        async with self._lock:
            if not self._media_available or self._in_backoff() or self._arm_watching:
                return False
            try:
                doa = await self.client.get_doa()
            except Exception as exc:
                if self._is_http_503(exc) and await self._probe_no_media():
                    self._record_success()
                    return False
                # Degrade silently on DoA errors (B31/B33)
                await self._record_failure("get_doa", exc)
                return False
            if not isinstance(doa, dict):
                return False
            if not doa.get("speech_detected"):
                return False
            raw_angle = doa.get("angle")
            if isinstance(raw_angle, bool):
                return False
            try:
                angle = float(raw_angle)
            except (TypeError, ValueError):
                return False
            if not math.isfinite(angle):
                return False

            # Official DoA convention (pollen-robotics/reachy_mini):
            # 0 = left, pi/2 = front, pi = right -> head yaw = pi/2 - angle.
            yaw = _clamp((math.pi / 2.0) - angle, -_MAX_HEAD_YAW_RAD, _MAX_HEAD_YAW_RAD)
            if not await self._confirm_tracking_disabled():
                return False
            try:
                await self.client.goto(yaw=yaw, pitch=0.0, roll=0.0, duration=0.6)
                self._record_success()
                return True
            except Exception as exc:
                await self._record_failure("wake_goto_doa", exc)
                return False

    async def handle_phase(self, phase: str) -> None:
        """Apply contract §8.5 phase transition."""
        if not self.config.enabled:
            return
        self._phase = phase
        if self._arm_watching or self._in_backoff():
            return

        async with self._lock:
            if self._arm_watching or self._in_backoff():
                return
            if self._pending_neutral_recovery:
                if not await self._attempt_neutral_recovery_locked(op="pending_neutral_recovery"):
                    return
            if phase == "listening":
                enabled = False
                if self._media_available:
                    try:
                        enabled = await self.client.tracking_enable(weight=1.0)
                        self._record_success()
                    except Exception as exc:
                        if self._is_http_503(exc) and await self._probe_no_media():
                            self._record_success()
                            enabled = False
                        else:
                            await self._record_failure("listening_tracking_enable", exc)
                            return

                face_ok = False
                if enabled and self._media_available:
                    self._tracking_on = True
                    try:
                        face_ok = await self.client.face_detected()
                        self._record_success()
                    except Exception as exc:
                        if self._is_http_503(exc) and await self._probe_no_media():
                            self._record_success()
                            enabled = False
                            face_ok = False
                        else:
                            await self._record_failure("listening_face_check", exc)
                            face_ok = False
                if not enabled or not face_ok:
                    # No face detected (or tracking/media unavailable) -> confirm tracking off, play attentive2.
                    if await self._confirm_tracking_disabled():
                        try:
                            await self.client.play_move("attentive2")
                            self._record_success()
                        except Exception as exc:
                            await self._record_failure("listening_attentive2", exc)
                self._face_lost_at = None

            elif phase == "thinking":
                if not await self._confirm_tracking_disabled():
                    return
                try:
                    running = await self.client.running_moves()
                    if running:
                        self._record_success()
                        return
                    move = self._peek_thinking_move()
                    await self.client.play_move(move)
                    self._thinking_move_index += 1
                    self._record_success()
                except Exception as exc:
                    await self._record_failure("thinking_play_move", exc)

            elif phase == "speaking":
                if not await self._confirm_tracking_disabled():
                    return
                try:
                    await self.client.goto(
                        yaw=0.0,
                        pitch=0.0,
                        roll=0.0,
                        antennas=(0.0, 0.0),
                        body_yaw=0.0,
                        duration=0.8,
                    )
                    self._last_speaking_move_at = time.monotonic()
                    self._record_success()
                except Exception as exc:
                    await self._record_failure("speaking_neutral", exc)

            elif phase == "idle":
                self._face_lost_at = None

    async def speaking_tick(self, *, now: float | None = None) -> bool:
        """Periodic speaking accent move (every 10s from SAFE_MOVE_POOL)."""
        if not self.config.enabled or self._phase != "speaking" or self._arm_watching:
            return False
        t = time.monotonic() if now is None else now
        if self._in_backoff(t):
            return False
        if (t - self._last_speaking_move_at) < self._speaking_interval_s:
            return False
        async with self._lock:
            if self._phase != "speaking" or self._arm_watching or self._in_backoff(t):
                return False
            if not await self._confirm_tracking_disabled():
                return False
            try:
                running = await self.client.running_moves()
                if running:
                    return False
                move = self._next_safe_move()
                await self.client.play_move(move)
                self._last_speaking_move_at = t
                self._record_success()
                return True
            except Exception as exc:
                await self._record_failure("speaking_tick", exc)
                return False

    async def idle_tick(self, *, now: float | None = None) -> str:
        """Periodic idle behavior:
        - If a previous stop_motion neutralization failed, retry it first upon recovery.
        - When media/tracking is available:
          - Tracking on & face lost >= 10s -> disable tracking
          - Tracking off & >= 15s since last scan -> re-enable tracking (scan)
        """
        if not self.config.enabled or self._arm_watching:
            return "skip"
        if not self._pending_neutral_recovery and self._phase != "idle":
            return "skip"
        t = time.monotonic() if now is None else now
        if self._in_backoff(t):
            return "backoff"
        async with self._lock:
            if self._arm_watching or self._in_backoff(t):
                return "skip"
            if self._pending_neutral_recovery:
                ok = await self._attempt_neutral_recovery_locked(op="pending_neutral_recovery")
                return "neutral_recovered" if ok else "error"
            if self._phase != "idle":
                return "skip"
            if not self._media_available:
                return "noop"
            if self._tracking_on:
                try:
                    detected = await self.client.face_detected()
                    self._record_success()
                except Exception as exc:
                    if self._is_http_503(exc) and await self._probe_no_media():
                        self._record_success()
                        return "noop"
                    await self._record_failure("idle_face_detected", exc)
                    return "error"
                if detected:
                    self._face_lost_at = None
                    return "face_kept"
                if self._face_lost_at is None:
                    self._face_lost_at = t
                    return "face_lost_wait"
                if (t - self._face_lost_at) >= self._idle_face_lost_s:
                    if await self._confirm_tracking_disabled():
                        self._face_lost_at = None
                        self._last_scan_at = t
                        return "tracking_disabled"
                    return "error"
                return "face_lost_wait"
            else:
                if (t - self._last_scan_at) >= self._idle_scan_interval_s:
                    self._last_scan_at = t
                    try:
                        enabled = await self.client.tracking_enable(weight=1.0)
                        self._record_success()
                        if enabled:
                            self._tracking_on = True
                            self._face_lost_at = t
                            return "scan_enabled"
                        return "scan_unavailable"
                    except Exception as exc:
                        if self._is_http_503(exc) and await self._probe_no_media():
                            self._record_success()
                            return "noop"
                        await self._record_failure("idle_scan_enable", exc)
                        return "error"
                return "noop"

    async def _watch_arm_run(
        self,
        watch_gen: int,
        *,
        run_id: str | None,
        expected_duration_s: float | None,
        get_run: Callable[[str], Awaitable[dict[str, Any] | None]] | None,
    ) -> None:
        """Keep Reachy looking at the arm until GET /api/runs/{id} hits terminal state.

        Contract v1.1 §4.1 & §5:
        - Triggered playback includes homing_start -> approach -> playing -> homing_end.
        - Poll GET /api/runs/{run_id} at bounded interval with hard duration cap.
        - If run queries fail repeatedly (or get_run/run_id is unavailable), fall back
          to expected_duration_s so Reachy still recovers reliably.
        """
        started_mono = time.monotonic()
        has_valid_expected = (
            expected_duration_s is not None
            and math.isfinite(expected_duration_s)
            and expected_duration_s > 0
        )
        fallback_deadline: float | None = (
            started_mono + float(expected_duration_s) if has_valid_expected else None
        )
        if has_valid_expected:
            # Allow headroom beyond expected_duration_s for real homing/transition variance,
            # while enforcing a strict upper bound so a stuck run never polls forever.
            budget = max(float(expected_duration_s) * 3.0 + 15.0, float(expected_duration_s) + 30.0)
            max_poll_deadline = started_mono + min(self._run_poll_hard_max_s, budget)
        else:
            max_poll_deadline = started_mono + self._run_poll_hard_max_s

        fell_back_on_error = False
        try:
            if run_id and callable(get_run):
                consecutive_failures = 0
                while self._arm_watching and self._arm_watch_gen == watch_gen:
                    now = time.monotonic()
                    if now >= max_poll_deadline:
                        logger.warning(
                            "arm run poll hit hard cap (run_id=%s); recovering Reachy",
                            run_id,
                        )
                        break

                    sleep_s = min(self._run_poll_interval_s, max(0.0, max_poll_deadline - now))
                    if sleep_s > 0:
                        await asyncio.sleep(sleep_s)

                    if not self._arm_watching or self._arm_watch_gen != watch_gen:
                        return

                    try:
                        info = await get_run(run_id)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        logger.warning("arm get_run(%s) raised: %s", run_id, exc)
                        info = None

                    status = info.get("status") if isinstance(info, dict) else None
                    if status in TERMINAL_RUN_STATUSES:
                        self._last_arm_run_phase = info.get("phase") if isinstance(info, dict) else None
                        logger.info(
                            "arm run %s reached terminal status=%s reason=%r; recovering Reachy",
                            run_id,
                            status,
                            info.get("reason") if isinstance(info, dict) else None,
                        )
                        break

                    if status == "running":
                        consecutive_failures = 0
                        phase = info.get("phase") if isinstance(info, dict) else None
                        if phase != self._last_arm_run_phase:
                            logger.debug("arm run %s phase -> %r", run_id, phase)
                            self._last_arm_run_phase = str(phase) if isinstance(phase, str) else None
                        continue

                    # Query failed (None / non-200 / malformed status)
                    consecutive_failures += 1
                    logger.warning(
                        "arm run poll failed (%d/%d) for run_id=%s",
                        consecutive_failures,
                        self._run_poll_failure_limit,
                        run_id,
                    )
                    if consecutive_failures >= self._run_poll_failure_limit:
                        fell_back_on_error = True
                        logger.warning(
                            "arm run poll exhausted failures for run_id=%s; falling back to expected_duration_s=%r",
                            run_id,
                            expected_duration_s,
                        )
                        break
            else:
                fell_back_on_error = True

            if fell_back_on_error and self._arm_watching and self._arm_watch_gen == watch_gen:
                if fallback_deadline is not None:
                    remaining = fallback_deadline - time.monotonic()
                    if remaining > 0:
                        await asyncio.sleep(remaining)
                elif not (run_id and callable(get_run)):
                    # Neither polling nor expected_duration_s provided: stay until explicit stop_motion().
                    return

            if self._arm_watching and self._arm_watch_gen == watch_gen:
                await self.on_arm_ended(watch_gen=watch_gen)
        except asyncio.CancelledError:
            pass
        finally:
            if self._arm_timer_task is asyncio.current_task():
                self._arm_timer_task = None

    def _is_watch_active(self, watch_gen: int) -> bool:
        return self._arm_watching and self._arm_watch_gen == watch_gen

    async def on_arm_started(
        self,
        expected_duration_s: float | None = None,
        *,
        run_id: str | None = None,
        get_run: Callable[[str], Awaitable[dict[str, Any] | None]] | None = None,
    ) -> bool:
        """Look toward arm azimuth when arm motion starts (202 + running).

        Stays oriented toward the arm until `GET /api/runs/{run_id}` reaches a
        terminal status (`completed`/`stopped`/`failed`), `stop_motion()` is
        called, or polling fails and falls back to `expected_duration_s`.

        Re-checks stop/generation state after acquiring the lock, after every
        HTTP call, and right before creating the watch timer so a concurrent
        `stop_motion()` can never be overridden by a late head turn or timer.
        """
        if not self.config.enabled:
            return False
        if self._arm_timer_task is not None and not self._arm_timer_task.done():
            self._arm_timer_task.cancel()
            self._arm_timer_task = None

        self._arm_watch_gen += 1
        watch_gen = self._arm_watch_gen
        self._arm_watching = True
        self._last_arm_run_phase = None
        turned = False

        async with self._lock:
            # 1) Re-check immediately after acquiring lock (stop may have arrived while waiting).
            if not self._is_watch_active(watch_gen):
                return False

            await self._stop_running_moves_best_effort()
            # 2) Re-check after stopping running moves HTTP call(s).
            if not self._is_watch_active(watch_gen):
                return False

            tracking_disabled = await self._confirm_tracking_disabled()
            # 3) Re-check after tracking/disable HTTP call.
            if not self._is_watch_active(watch_gen):
                return False

            if tracking_disabled:
                head_yaw, body_yaw = compute_world_yaw_target(self.arm_azimuth_deg)
                try:
                    await self.client.goto(
                        yaw=head_yaw,
                        pitch=0.0,
                        roll=0.0,
                        body_yaw=body_yaw,
                        duration=0.8,
                    )
                    self._pending_neutral_recovery = False
                    self._record_success()
                    turned = True
                except Exception as exc:
                    await self._record_failure("arm_started_goto", exc)

            # 4) Re-check after goto(azimuth) and BEFORE creating the watch timer.
            if not self._is_watch_active(watch_gen):
                if turned:
                    # Stop arrived while goto(azimuth) was in flight (and stop_motion
                    # may have timed out waiting on _lock). Reuse neutral recovery so
                    # any transient error sets _pending_neutral_recovery without restarting.
                    await self._attempt_neutral_recovery_locked(
                        op="arm_started_stop_recover",
                        allow_restart=False,
                    )
                return False

            has_valid_expected = (
                expected_duration_s is not None
                and math.isfinite(expected_duration_s)
                and expected_duration_s > 0
            )
            if (run_id and callable(get_run)) or has_valid_expected:
                self._arm_timer_task = asyncio.create_task(
                    self._watch_arm_run(
                        watch_gen,
                        run_id=run_id,
                        expected_duration_s=expected_duration_s,
                        get_run=get_run,
                    ),
                    name="showroom-reachy-arm-watch",
                )
        return turned

    async def on_arm_ended(self, *, watch_gen: int | None = None) -> None:
        """Return from arm-watching azimuth back to neutral / current phase."""
        if not self.config.enabled:
            return
        if watch_gen is not None and watch_gen != self._arm_watch_gen:
            return
        if self._arm_timer_task is not None and not self._arm_timer_task.done():
            current = asyncio.current_task()
            if self._arm_timer_task is not current:
                self._arm_timer_task.cancel()
                self._arm_timer_task = None

        self._arm_watching = False
        self._last_arm_run_phase = None
        async with self._lock:
            if watch_gen is not None and watch_gen != self._arm_watch_gen:
                return
            await self._attempt_neutral_recovery_locked(
                op="arm_ended_neutral",
                allow_restart=False,
            )

    async def stop_motion(self) -> bool:
        """Stop all running Reachy moves, disable tracking, and return to neutral.

        Always disables tracking and neutralizes head/body regardless of whether
        Reachy was in arm-watching mode. If neutralization fails (e.g. daemon
        temporarily unreachable), marks `_pending_neutral_recovery = True` so
        subsequent ticks retry neutralization upon reconnection without ever
        triggering a daemon restart.

        Returns True iff neutral recovery succeeded (or plugin disabled).
        """
        if not self.config.enabled:
            return True
        self._arm_watch_gen += 1
        if self._arm_timer_task is not None and not self._arm_timer_task.done():
            self._arm_timer_task.cancel()
            self._arm_timer_task = None
        self._arm_watching = False
        self._last_arm_run_phase = None

        async with self._lock:
            await self._stop_running_moves_best_effort(allow_restart=False)
            return await self._attempt_neutral_recovery_locked(
                op="stop_motion_neutral",
                allow_restart=False,
            )

    async def _background_loop(self) -> None:
        while self._running:
            try:
                if self._pending_neutral_recovery and not self._arm_watching and not self._in_backoff():
                    async with self._lock:
                        if self._pending_neutral_recovery and not self._arm_watching and not self._in_backoff():
                            await self._attempt_neutral_recovery_locked(op="pending_neutral_recovery")
                if self._phase == "speaking":
                    await self.speaking_tick()
                elif self._phase == "idle":
                    await self.idle_tick()
            except asyncio.CancelledError:
                break
            except Exception:
                logger.debug("reachy background loop error", exc_info=True)
            await asyncio.sleep(self._loop_tick_s)


__all__ = [
    "ACTIVE_RUN_PHASES",
    "EMOTIONS_DATASET",
    "ReachyClient",
    "ReachyHTTPError",
    "ReachyPlugin",
    "SAFE_MOVE_POOL",
    "TERMINAL_RUN_STATUSES",
    "THINKING_MOVES",
    "compute_world_yaw_target",
]
