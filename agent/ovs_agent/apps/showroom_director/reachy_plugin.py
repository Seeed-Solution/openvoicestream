"""Optional Reachy Mini companion plugin for showroom_director (contract §8.5).

Daemon HTTP endpoints used:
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
  - Every motion confirms face tracking is disabled BEFORE issuing goto/play.
  - Any Reachy timeout / 5xx / disconnect degrades silently with backoff; NEVER
    blocks or raises into voice or arm pipelines.
  - When transport == "wireless", NEVER restarts daemon even if allow_daemon_restart=True.
"""
from __future__ import annotations

import asyncio
import logging
import math
import random
import time
from typing import Any

import aiohttp

from ovs_agent.plugin import Plugin

from .config import ReachyConfig

logger = logging.getLogger(__name__)

EMOTIONS_DATASET = "pollen-robotics/reachy-mini-emotions-library"
SAFE_MOVE_POOL: tuple[str, ...] = (
    "inquiring2",
    "thoughtful2",
    "laughing2",
    "attentive2",
    "displeased1",
    "thoughtful1",
)
_MAX_HEAD_YAW_RAD = 0.8


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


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

    async def get_doa(self, *, timeout_s: float = 1.0) -> dict[str, Any] | None:
        """GET /api/state/doa -> {'angle': float, 'speech_detected': bool} or None."""
        status, parsed = await self.request("GET", "/api/state/doa", timeout_s=timeout_s)
        if status == 404:
            return None
        if status >= 400:
            raise RuntimeError(f"reachy GET /api/state/doa HTTP {status}")
        if not isinstance(parsed, dict):
            return None
        return parsed

    async def tracking_enable(self, weight: float = 1.0) -> bool:
        status, parsed = await self.request(
            "POST", "/api/media/tracking/enable", {"weight": weight}
        )
        if status >= 400:
            raise RuntimeError(f"reachy tracking enable HTTP {status}")
        return bool(isinstance(parsed, dict) and parsed.get("enabled", True))

    async def tracking_disable(self) -> bool:
        status, _ = await self.request("POST", "/api/media/tracking/disable")
        if status >= 400:
            raise RuntimeError(f"reachy tracking disable HTTP {status}")
        return True

    async def face_detected(self) -> bool:
        status, parsed = await self.request("GET", "/api/media/tracking/face")
        if status >= 400:
            raise RuntimeError(f"reachy tracking face HTTP {status}")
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
        status, _ = await self.request("POST", "/api/move/goto", body)
        if status >= 400:
            raise RuntimeError(f"reachy goto HTTP {status}")

    async def play_move(self, move: str) -> None:
        path = f"/api/move/play/recorded-move-dataset/{EMOTIONS_DATASET}/{move}"
        status, _ = await self.request("POST", path)
        if status >= 400:
            raise RuntimeError(f"reachy play_move({move}) HTTP {status}")

    async def running_moves(self) -> list[Any]:
        status, parsed = await self.request("GET", "/api/move/running")
        if status >= 400:
            raise RuntimeError(f"reachy running_moves HTTP {status}")
        return parsed if isinstance(parsed, list) else []

    async def stop_move(self, move_uuid: str) -> None:
        status, _ = await self.request("POST", "/api/move/stop", {"uuid": move_uuid})
        if status >= 400:
            raise RuntimeError(f"reachy stop_move HTTP {status}")

    async def ensure_motors_enabled(self) -> None:
        status, parsed = await self.request("GET", "/api/motors/status")
        if status >= 400:
            raise RuntimeError(f"reachy motors status HTTP {status}")
        mode = parsed.get("mode") if isinstance(parsed, dict) else None
        if mode in ("enabled", "MotorControlMode.Enabled"):
            return
        st2, _ = await self.request("POST", "/api/motors/set_mode/enabled")
        if st2 >= 400:
            raise RuntimeError(f"reachy motors enable HTTP {st2}")

    async def restart_daemon(self) -> None:
        status, _ = await self.request("POST", "/api/daemon/restart")
        if status >= 400:
            raise RuntimeError(f"reachy daemon restart HTTP {status}")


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
        idle_gaze_interval_s: float = 8.0,
        loop_tick_s: float = 1.0,
        failure_limit: int = 3,
        base_backoff_s: float = 1.0,
        max_backoff_s: float = 30.0,
        restart_cooldown_s: float = 60.0,
        rng: random.Random | None = None,
    ) -> None:
        super().__init__(app)
        self.config = config
        self.arm_azimuth_deg = float(arm_azimuth_deg)
        self.client = client or ReachyClient(config.base_url)
        self._speaking_interval_s = speaking_interval_s
        self._idle_face_lost_s = idle_face_lost_s
        self._idle_scan_interval_s = idle_scan_interval_s
        self._idle_gaze_interval_s = idle_gaze_interval_s
        self._loop_tick_s = loop_tick_s
        self._failure_limit = max(1, int(failure_limit))
        self._base_backoff_s = base_backoff_s
        self._max_backoff_s = max_backoff_s
        self._restart_cooldown_s = restart_cooldown_s
        self._rng = rng or random.Random()

        self._phase: str = "idle"
        self._tracking_on: bool = False
        self._arm_watching: bool = False
        self._face_lost_at: float | None = None
        self._last_scan_at: float = 0.0
        self._last_gaze_at: float = 0.0
        self._last_speaking_move_at: float = 0.0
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

    async def _record_failure(self, op: str, exc: Exception) -> None:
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
        if self.config.transport == "wireless":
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

    async def _confirm_tracking_disabled(self) -> bool:
        """Disable tracking and confirm daemon accepted it before any motion."""
        try:
            ok = await self.client.tracking_disable()
            if ok:
                self._tracking_on = False
                self._record_success()
                return True
            return False
        except Exception as exc:
            await self._record_failure("tracking_disable", exc)
            return False

    async def _stop_running_moves_best_effort(self) -> None:
        try:
            running = await self.client.running_moves()
        except Exception as exc:
            await self._record_failure("running_moves", exc)
            return
        for item in running:
            move_uuid = item.get("uuid") if isinstance(item, dict) else str(item)
            if not move_uuid:
                continue
            try:
                await self.client.stop_move(move_uuid)
            except Exception as exc:
                await self._record_failure("stop_move", exc)

    def _next_safe_move(self) -> str:
        move = self._move_deck[self._move_index % len(self._move_deck)]
        self._move_index += 1
        return move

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
        """On wake: query DoA if enabled; turn toward speaker if valid, else silently skip."""
        if not self.config.enabled or not self.config.doa_enabled:
            return False
        if self._in_backoff() or self._arm_watching:
            return False
        async with self._lock:
            try:
                doa = await self.client.get_doa()
            except Exception as exc:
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
            if phase == "listening":
                try:
                    enabled = await self.client.tracking_enable(weight=1.0)
                    self._record_success()
                except Exception as exc:
                    await self._record_failure("listening_tracking_enable", exc)
                    return

                face_ok = False
                if enabled:
                    self._tracking_on = True
                    try:
                        face_ok = await self.client.face_detected()
                        self._record_success()
                    except Exception as exc:
                        await self._record_failure("listening_face_check", exc)
                        face_ok = False
                if not enabled or not face_ok:
                    # No face detected (or tracking unavailable) -> confirm tracking off, play attentive2.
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
                    await self.client.goto(yaw=0.06, pitch=0.02, roll=0.0, duration=0.8)
                    self._record_success()
                except Exception as exc:
                    await self._record_failure("thinking_goto", exc)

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
        - Tracking on & face lost >= 10s -> disable tracking
        - Tracking off & >= 15s since last scan -> re-enable tracking (scan)
        - Tracking off & >= 8s since last gaze -> confirm tracking off & micro-gaze
        """
        if not self.config.enabled or self._phase != "idle" or self._arm_watching:
            return "skip"
        t = time.monotonic() if now is None else now
        if self._in_backoff(t):
            return "backoff"
        async with self._lock:
            if self._phase != "idle" or self._arm_watching or self._in_backoff(t):
                return "skip"
            if self._tracking_on:
                try:
                    detected = await self.client.face_detected()
                    self._record_success()
                except Exception as exc:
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
                        await self._record_failure("idle_scan_enable", exc)
                        return "error"
                if (t - self._last_gaze_at) >= self._idle_gaze_interval_s:
                    if not await self._confirm_tracking_disabled():
                        return "error"
                    try:
                        await self.client.goto(
                            yaw=self._rng.uniform(-0.05, 0.05),
                            pitch=self._rng.uniform(-0.02, 0.03),
                            roll=self._rng.uniform(-0.03, 0.03),
                            antennas=(
                                self._rng.uniform(-0.06, 0.06),
                                self._rng.uniform(-0.06, 0.06),
                            ),
                            duration=1.4,
                        )
                        self._last_gaze_at = t
                        self._record_success()
                        return "gaze_wander"
                    except Exception as exc:
                        await self._record_failure("idle_gaze_wander", exc)
                        return "error"
                return "noop"

    async def on_arm_started(self, expected_duration_s: float | None = None) -> bool:
        """Look toward arm azimuth when arm motion starts (202 + running)."""
        if not self.config.enabled:
            return False
        if self._arm_timer_task is not None and not self._arm_timer_task.done():
            self._arm_timer_task.cancel()
            self._arm_timer_task = None

        self._arm_watching = True
        turned = False
        async with self._lock:
            await self._stop_running_moves_best_effort()
            if await self._confirm_tracking_disabled():
                rad = math.radians(self.arm_azimuth_deg)
                head_yaw = _clamp(rad, -_MAX_HEAD_YAW_RAD, _MAX_HEAD_YAW_RAD)
                body_yaw = rad - head_yaw
                try:
                    await self.client.goto(
                        yaw=head_yaw,
                        pitch=0.0,
                        roll=0.0,
                        body_yaw=body_yaw,
                        duration=0.8,
                    )
                    self._record_success()
                    turned = True
                except Exception as exc:
                    await self._record_failure("arm_started_goto", exc)

        if (
            expected_duration_s is not None
            and math.isfinite(expected_duration_s)
            and expected_duration_s > 0
        ):
            async def _recover_after(delay: float) -> None:
                try:
                    await asyncio.sleep(delay)
                    await self.on_arm_ended()
                except asyncio.CancelledError:
                    pass

            self._arm_timer_task = asyncio.create_task(
                _recover_after(float(expected_duration_s)),
                name="showroom-reachy-arm-recover",
            )
        return turned

    async def on_arm_ended(self) -> None:
        """Return from arm-watching azimuth back to neutral / current phase."""
        if not self.config.enabled:
            return
        if self._arm_timer_task is not None and not self._arm_timer_task.done():
            current = asyncio.current_task()
            if self._arm_timer_task is not current:
                self._arm_timer_task.cancel()
            self._arm_timer_task = None

        self._arm_watching = False
        async with self._lock:
            if await self._confirm_tracking_disabled():
                try:
                    await self.client.goto(
                        yaw=0.0,
                        pitch=0.0,
                        roll=0.0,
                        antennas=(0.0, 0.0),
                        body_yaw=0.0,
                        duration=0.8,
                    )
                    self._record_success()
                except Exception as exc:
                    await self._record_failure("arm_ended_neutral", exc)

    async def stop_motion(self) -> None:
        """Stop all running Reachy moves and recover from arm-watching mode."""
        if not self.config.enabled:
            return
        if self._arm_timer_task is not None and not self._arm_timer_task.done():
            self._arm_timer_task.cancel()
            self._arm_timer_task = None
        was_arm_watching = self._arm_watching
        self._arm_watching = False

        async with self._lock:
            await self._stop_running_moves_best_effort()
            if was_arm_watching:
                if await self._confirm_tracking_disabled():
                    try:
                        await self.client.goto(
                            yaw=0.0,
                            pitch=0.0,
                            roll=0.0,
                            antennas=(0.0, 0.0),
                            body_yaw=0.0,
                            duration=0.8,
                        )
                        self._record_success()
                    except Exception as exc:
                        await self._record_failure("stop_motion_neutral", exc)

    async def _background_loop(self) -> None:
        while self._running:
            try:
                if self._phase == "speaking":
                    await self.speaking_tick()
                elif self._phase == "idle":
                    await self.idle_tick()
            except asyncio.CancelledError:
                break
            except Exception:
                logger.debug("reachy background loop error", exc_info=True)
            await asyncio.sleep(self._loop_tick_s)


__all__ = ["EMOTIONS_DATASET", "ReachyClient", "ReachyPlugin", "SAFE_MOVE_POOL"]
