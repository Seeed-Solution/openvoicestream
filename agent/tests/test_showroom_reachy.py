"""Reachy Mini companion plugin tests (B30–B34).

All tests use loopback fake HTTP servers only; no real robot or LAN hosts.
"""
from __future__ import annotations

import asyncio
import math
from typing import Any

from aiohttp import web
import pytest

from ovs_agent.apps.showroom_director.arm_client import ArmClient
from ovs_agent.apps.showroom_director.config import (
    ActionConfig,
    ArmConfig,
    ReachyConfig,
    RepliesConfig,
    ShowroomConfig,
)
from ovs_agent.apps.showroom_director.reachy_plugin import (
    EMOTIONS_DATASET,
    SAFE_MOVE_POOL,
    THINKING_MOVES,
    ReachyClient,
    ReachyPlugin,
)
from ovs_agent.apps.showroom_director.service import ShowroomService


class FakeReachyServer:
    """Loopback fake reachy-mini-daemon recording ordered API calls."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, Any]] = []
        self.tracking_enabled: bool = False
        self.tracking_disable_fails: bool = False
        self.tracking_status_override: int | None = None
        self.no_media_mode: bool = False
        self.daemon_status_response: Any = None
        self.daemon_status_code: int | None = None
        self.face_detected: bool = True
        self.doa_response: Any = None
        self.doa_status: int = 200
        self.running_moves: list[dict[str, str]] = []
        self.fail_all_status: int | None = None
        self.hang_event: asyncio.Event | None = None
        self.interceptor: Any = None
        self.daemon_restarts: int = 0
        self._runner: web.AppRunner | None = None
        self.port: int = 0

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    async def __aenter__(self) -> "FakeReachyServer":
        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", self._handle)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        self.port = site._server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None

    async def _handle(self, request: web.Request) -> web.Response:
        body: Any = None
        if request.can_read_body:
            raw = await request.text()
            if raw.strip():
                try:
                    import json

                    body = json.loads(raw)
                except Exception:
                    body = raw
        path = request.path
        self.calls.append((request.method, path, body))

        if self.interceptor is not None:
            await self.interceptor(request, body)

        if path == "/api/daemon/restart":
            self.daemon_restarts += 1
            return web.json_response({"ok": True})

        if self.hang_event is not None:
            await self.hang_event.wait()

        if self.fail_all_status is not None:
            return web.json_response({"error": "injected"}, status=self.fail_all_status)

        if path == "/api/daemon/status":
            if self.daemon_status_code is not None:
                return web.Response(status=self.daemon_status_code)
            if self.daemon_status_response is not None:
                return web.json_response(self.daemon_status_response)
            if self.no_media_mode:
                return web.json_response({"state": "running", "no_media": True})
            return web.json_response({"ok": True})

        if path == "/api/state/doa":
            if self.no_media_mode and self.doa_status == 200 and self.doa_response is None:
                return web.json_response({"detail": "media disabled"}, status=503)
            if self.doa_status != 200:
                return web.Response(status=self.doa_status)
            return web.json_response(self.doa_response)

        if path.startswith("/api/media/tracking/"):
            if self.tracking_status_override is not None:
                return web.json_response({"detail": "tracking error"}, status=self.tracking_status_override)
            if self.no_media_mode:
                return web.json_response({"detail": "media disabled"}, status=503)

        if path == "/api/media/tracking/enable":
            self.tracking_enabled = True
            return web.json_response({"enabled": True})

        if path == "/api/media/tracking/disable":
            if self.tracking_disable_fails:
                return web.json_response({"error": "cannot disable"}, status=500)
            self.tracking_enabled = False
            return web.json_response({"enabled": False})

        if path == "/api/media/tracking/face":
            return web.json_response({"face_target": {"detected": self.face_detected}})

        if path == "/api/move/goto":
            return web.json_response({"uuid": "goto-1"})

        if path.startswith("/api/move/play/recorded-move-dataset/"):
            return web.json_response({"uuid": "move-1"})

        if path == "/api/move/running":
            return web.json_response(list(self.running_moves))

        if path == "/api/move/stop":
            stopped_id = (body or {}).get("uuid") if isinstance(body, dict) else None
            self.running_moves = [m for m in self.running_moves if m.get("uuid") != stopped_id]
            return web.json_response({"ok": True})

        if path == "/api/motors/status":
            return web.json_response({"mode": "enabled"})

        if path == "/api/motors/set_mode/enabled":
            return web.json_response({"ok": True})

        return web.json_response({"ok": True})


def _assert_every_motion_preceded_by_confirmed_tracking_disable(
    calls: list[tuple[str, str, Any]],
) -> None:
    """Invariant check for B30: every goto / play_move MUST follow a tracking/disable."""
    for idx, (method, path, _body) in enumerate(calls):
        if path == "/api/move/goto" or path.startswith("/api/move/play/"):
            # Walk backwards to find the most recent tracking enable/disable call.
            prev_tracking = [
                p
                for _, p, _ in calls[:idx]
                if p in ("/api/media/tracking/disable", "/api/media/tracking/enable")
            ]
            assert prev_tracking and prev_tracking[-1] == "/api/media/tracking/disable", (
                f"Motion {method} {path} at index {idx} was NOT preceded by tracking/disable! "
                f"history={[c[1] for c in calls[:idx + 1]]}"
            )


# ── B30: 四阶段映射；每次动作前追踪已确认关闭 ─────────────────────────────

@pytest.mark.asyncio
async def test_B30_four_phases_and_tracking_disabled_before_every_motion() -> None:
    """B30: listening/thinking/speaking/idle 四阶段映射，且每次动作前已确认关闭追踪。"""
    async with FakeReachyServer() as reachy_srv:
        cfg = ReachyConfig(enabled=True, base_url=reachy_srv.base_url, transport="wired")
        plugin = ReachyPlugin(
            app=None,
            config=cfg,
            speaking_interval_s=10.0,
            idle_face_lost_s=10.0,
            idle_scan_interval_s=15.0,
        )
        try:
            # 1) listening WITH face -> tracking enabled, no attentive2 needed.
            reachy_srv.face_detected = True
            await plugin.handle_phase("listening")
            assert reachy_srv.tracking_enabled is True
            assert not any("attentive2" in p for _, p, _ in reachy_srv.calls)

            # 2) listening WITHOUT face -> disables tracking & plays attentive2.
            reachy_srv.face_detected = False
            await plugin.handle_phase("listening")
            assert reachy_srv.tracking_enabled is False
            assert any(p.endswith("/attentive2") for _, p, _ in reachy_srv.calls)

            # 3) thinking -> disables tracking & plays official thoughtful1 (no handwritten goto).
            gotos_before_thinking = sum(1 for _, p, _ in reachy_srv.calls if p == "/api/move/goto")
            await plugin.handle_phase("thinking")
            gotos_after_thinking = sum(1 for _, p, _ in reachy_srv.calls if p == "/api/move/goto")
            assert gotos_after_thinking == gotos_before_thinking
            play_paths = [p for _, p, _ in reachy_srv.calls if p.startswith("/api/move/play/")]
            assert play_paths[-1] == f"/api/move/play/recorded-move-dataset/{EMOTIONS_DATASET}/thoughtful1"

            # 4) speaking -> disables tracking, neutral pose, then safe pool move at +10s.
            await plugin.handle_phase("speaking")
            goto_bodies = [b for _, p, b in reachy_srv.calls if p == "/api/move/goto"]
            assert goto_bodies[-1]["head_pose"]["yaw"] == pytest.approx(0.0)
            assert goto_bodies[-1]["head_pose"]["pitch"] == pytest.approx(0.0)

            played = await plugin.speaking_tick(now=plugin._last_speaking_move_at + 10.5)
            assert played is True
            play_paths = [p for _, p, _ in reachy_srv.calls if p.startswith("/api/move/play/")]
            assert any(p.rsplit("/", 1)[-1] in SAFE_MOVE_POOL for p in play_paths)

            # 5) idle -> tracking on & face lost >= 10s disables tracking; no handwritten goto; +15s rescan.
            await plugin.handle_phase("idle")
            plugin._tracking_on = True
            reachy_srv.tracking_enabled = True
            reachy_srv.face_detected = False
            assert await plugin.idle_tick(now=100.0) == "face_lost_wait"
            assert await plugin.idle_tick(now=110.5) == "tracking_disabled"
            assert reachy_srv.tracking_enabled is False

            # Before scan interval elapses -> noop, zero handwritten goto calls!
            plugin._last_scan_at = 110.5
            gotos_before_idle = sum(1 for _, p, _ in reachy_srv.calls if p == "/api/move/goto")
            assert await plugin.idle_tick(now=119.0) == "noop"
            assert sum(1 for _, p, _ in reachy_srv.calls if p == "/api/move/goto") == gotos_before_idle

            # After 15s since last scan -> re-enables tracking to scan.
            assert await plugin.idle_tick(now=126.0) == "scan_enabled"
            assert reachy_srv.tracking_enabled is True

            # Verify invariant across ALL recorded motions!
            _assert_every_motion_preceded_by_confirmed_tracking_disable(reachy_srv.calls)

            # 6) If tracking/disable FAILS -> motion MUST be skipped!
            calls_before = len(reachy_srv.calls)
            reachy_srv.tracking_disable_fails = True
            await plugin.handle_phase("thinking")
            new_paths = [p for _, p, _ in reachy_srv.calls[calls_before:]]
            assert "/api/media/tracking/disable" in new_paths
            assert "/api/move/goto" not in new_paths
            assert not any(p.startswith("/api/move/play/") for p in new_paths)
        finally:
            await plugin.client.close()


# ── B31: 无 DoA 时静默跳过 ────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_B31_doa_absent_silently_skipped_and_valid_doa_turns() -> None:
    """B31: DoA 不可用/404/null/无语音时静默跳过；有效 DoA 时先关追踪再转向声源。"""
    async with FakeReachyServer() as reachy_srv:
        cfg = ReachyConfig(enabled=True, base_url=reachy_srv.base_url, transport="wired")
        plugin = ReachyPlugin(app=None, config=cfg)
        try:
            # 1) null payload -> skip silently
            reachy_srv.doa_status = 200
            reachy_srv.doa_response = None
            assert await plugin.handle_wake() is False

            # 2) speech_detected=False -> skip silently
            reachy_srv.doa_response = {"angle": 1.0, "speech_detected": False}
            assert await plugin.handle_wake() is False

            # 3) HTTP 404 (daemon without DoA endpoint) -> skip silently
            reachy_srv.doa_status = 404
            assert await plugin.handle_wake() is False

            # Zero goto calls so far!
            assert not any(p == "/api/move/goto" for _, p, _ in reachy_srv.calls)

            # 4) Valid DoA (angle=1.0 rad -> yaw = pi/2 - 1.0 ≈ 0.5708 rad)
            reachy_srv.doa_status = 200
            reachy_srv.doa_response = {"angle": 1.0, "speech_detected": True}
            assert await plugin.handle_wake() is True
            gotos = [b for _, p, b in reachy_srv.calls if p == "/api/move/goto"]
            assert len(gotos) == 1
            assert gotos[0]["head_pose"]["yaw"] == pytest.approx((math.pi / 2.0) - 1.0, abs=1e-3)
            _assert_every_motion_preceded_by_confirmed_tracking_disable(reachy_srv.calls)
        finally:
            await plugin.client.close()


# ── B32: 机械臂开始时看向方位角，停止后恢复 ───────────────────────────────

@pytest.mark.asyncio
async def test_B32_arm_started_looks_at_azimuth_and_recovers_on_stop_or_timeout() -> None:
    """B32: 机械臂已开始时头转向 azimuth_deg，停止或到时后恢复回中。"""
    async with FakeReachyServer() as reachy_srv:
        cfg = ReachyConfig(enabled=True, base_url=reachy_srv.base_url, transport="wired")
        plugin = ReachyPlugin(app=None, config=cfg, arm_azimuth_deg=30.0)
        try:
            reachy_srv.running_moves = [{"uuid": "active-emo-1"}]
            turned = await plugin.on_arm_started(expected_duration_s=60.0)
            assert turned is True
            # Existing recorded move was stopped, tracking disabled, head turned to 30 deg.
            assert any(p == "/api/move/stop" for _, p, _ in reachy_srv.calls)
            gotos = [b for _, p, b in reachy_srv.calls if p == "/api/move/goto"]
            assert gotos[-1]["head_pose"]["yaw"] == pytest.approx(math.radians(30.0), abs=1e-3)

            # Stop recovers head to neutral!
            await plugin.stop_motion()
            gotos = [b for _, p, b in reachy_srv.calls if p == "/api/move/goto"]
            assert gotos[-1]["head_pose"]["yaw"] == pytest.approx(0.0)
            assert gotos[-1]["body_yaw"] == pytest.approx(0.0)

            # Also verify auto-recovery timer when expected_duration_s expires (no get_run).
            await plugin.on_arm_started(expected_duration_s=0.05)
            assert plugin._arm_timer_task is not None
            await plugin._arm_timer_task
            gotos = [b for _, p, b in reachy_srv.calls if p == "/api/move/goto"]
            assert gotos[-1]["head_pose"]["yaw"] == pytest.approx(0.0)
            _assert_every_motion_preceded_by_confirmed_tracking_disable(reachy_srv.calls)
        finally:
            await plugin.stop()


@pytest.mark.asyncio
async def test_B32_v11_run_polling_holds_through_all_four_phases_until_terminal() -> None:
    """B32 (v1.1): Reachy 持续看向机械臂直到 GET /api/runs/{id} 走完四阶段并进入终态，即使超过 expected_duration_s。"""
    async with FakeReachyServer() as reachy_srv:
        cfg = ReachyConfig(enabled=True, base_url=reachy_srv.base_url, transport="wired")
        plugin = ReachyPlugin(
            app=None,
            config=cfg,
            arm_azimuth_deg=35.0,
            run_poll_interval_s=0.01,
            run_poll_failure_limit=3,
            run_poll_hard_max_s=10.0,
        )

        # Deterministic step-by-step run phase sequence controlled by events (no sleep luck).
        phases = [
            {"run_id": "run-v11", "status": "running", "phase": "homing_start"},
            {"run_id": "run-v11", "status": "running", "phase": "approach"},
            {"run_id": "run-v11", "status": "running", "phase": "playing"},
            {"run_id": "run-v11", "status": "running", "phase": "homing_end"},
            {"run_id": "run-v11", "status": "completed", "phase": None, "reason": None},
        ]
        poll_idx = 0
        homing_end_seen = asyncio.Event()
        allow_complete = asyncio.Event()

        async def _fake_get_run(run_id: str) -> dict[str, Any] | None:
            nonlocal poll_idx
            assert run_id == "run-v11"
            idx = min(poll_idx, len(phases) - 1)
            poll_idx += 1
            item = phases[idx]
            if item["phase"] == "homing_end":
                homing_end_seen.set()
            if item["status"] == "completed":
                await allow_complete.wait()
            return item

        try:
            # Deliberately tiny expected_duration_s (0.02s) to prove polling does NOT
            # prematurely return to neutral while run is still running in homing_end!
            await plugin.on_arm_started(
                expected_duration_s=0.02,
                run_id="run-v11",
                get_run=_fake_get_run,
            )
            await asyncio.wait_for(homing_end_seen.wait(), timeout=2.0)

            # Still watching during homing_end; head is STILL at azimuth 35 deg (NOT neutral)!
            assert plugin._arm_watching is True
            assert plugin._last_arm_run_phase == "homing_end"
            gotos = [b for _, p, b in reachy_srv.calls if p == "/api/move/goto"]
            assert len(gotos) == 1
            assert gotos[-1]["head_pose"]["yaw"] == pytest.approx(math.radians(35.0), abs=1e-3)

            # Release terminal 'completed' -> watcher finishes and returns head to neutral.
            allow_complete.set()
            assert plugin._arm_timer_task is not None
            await asyncio.wait_for(plugin._arm_timer_task, timeout=2.0)

            assert plugin._arm_watching is False
            gotos = [b for _, p, b in reachy_srv.calls if p == "/api/move/goto"]
            assert len(gotos) == 2
            assert gotos[-1]["head_pose"]["yaw"] == pytest.approx(0.0)
            _assert_every_motion_preceded_by_confirmed_tracking_disable(reachy_srv.calls)

            # Also verify 'failed' terminal status triggers immediate recovery.
            async def _failed_run(run_id: str) -> dict[str, Any]:
                return {"run_id": run_id, "status": "failed", "phase": None, "reason": "safety_gate"}

            await plugin.on_arm_started(expected_duration_s=30.0, run_id="run-fail", get_run=_failed_run)
            assert plugin._arm_timer_task is not None
            await asyncio.wait_for(plugin._arm_timer_task, timeout=2.0)
            assert plugin._arm_watching is False
            gotos = [b for _, p, b in reachy_srv.calls if p == "/api/move/goto"]
            assert gotos[-1]["head_pose"]["yaw"] == pytest.approx(0.0)
        finally:
            allow_complete.set()
            await plugin.stop()


@pytest.mark.asyncio
async def test_B32_v11_run_polling_fallback_on_error_and_hard_cap_and_service_wiring() -> None:
    """B32 (v1.1): 轮询连续失败按 expected_duration_s 兜底恢复；永不终态受上限约束；Service 端到端走 /api/runs/{id}。"""
    async with FakeReachyServer() as reachy_srv:
        cfg = ReachyConfig(enabled=True, base_url=reachy_srv.base_url, transport="wired")
        plugin = ReachyPlugin(
            app=None,
            config=cfg,
            arm_azimuth_deg=25.0,
            run_poll_interval_s=0.01,
            run_poll_failure_limit=2,
            run_poll_hard_max_s=0.12,
        )

        # Case 1: get_run fails repeatedly -> stops polling after failure_limit & recovers via expected_duration_s.
        fail_calls = 0

        async def _always_none(run_id: str) -> dict[str, Any] | None:
            nonlocal fail_calls
            fail_calls += 1
            return None

        try:
            await plugin.on_arm_started(
                expected_duration_s=0.04,
                run_id="run-err",
                get_run=_always_none,
            )
            assert plugin._arm_timer_task is not None
            await asyncio.wait_for(plugin._arm_timer_task, timeout=2.0)
            assert fail_calls == 2  # Stopped polling at failure_limit
            assert plugin._arm_watching is False
            gotos = [b for _, p, b in reachy_srv.calls if p == "/api/move/goto"]
            assert gotos[-1]["head_pose"]["yaw"] == pytest.approx(0.0)

            # Case 2: run stays 'running' forever -> bounded by run_poll_hard_max_s!
            stuck_calls = 0

            async def _always_running(run_id: str) -> dict[str, Any]:
                nonlocal stuck_calls
                stuck_calls += 1
                return {"run_id": run_id, "status": "running", "phase": "playing"}

            await plugin.on_arm_started(
                expected_duration_s=60.0,
                run_id="run-stuck",
                get_run=_always_running,
            )
            assert plugin._arm_timer_task is not None
            await asyncio.wait_for(plugin._arm_timer_task, timeout=2.0)
            assert stuck_calls >= 1
            assert plugin._arm_watching is False
            gotos = [b for _, p, b in reachy_srv.calls if p == "/api/move/goto"]
            assert gotos[-1]["head_pose"]["yaw"] == pytest.approx(0.0)
        finally:
            await plugin.stop()

    # Case 3: End-to-end ShowroomService -> FakeArmServer (/api/trigger + /api/runs/{id}) -> ReachyPlugin.
    run_queries: list[tuple[str, str | None]] = []
    run_done = asyncio.Event()

    async def _arm_trigger(req: web.Request) -> web.Response:
        return web.json_response(
            {
                "run_id": "run-e2e-v11",
                "status": "running",
                "expected_duration_s": 30.0,
                "deduplicated": False,
            },
            status=202,
        )

    async def _arm_get_run(req: web.Request) -> web.Response:
        rid = req.match_info["run_id"]
        run_queries.append((rid, req.headers.get("Authorization")))
        if len(run_queries) == 1:
            return web.json_response({"run_id": rid, "status": "running", "phase": "homing_end"})
        run_done.set()
        return web.json_response({"run_id": rid, "status": "completed", "phase": None})

    arm_app = web.Application()
    arm_app.router.add_post("/api/trigger", _arm_trigger)
    arm_app.router.add_get("/api/runs/{run_id}", _arm_get_run)
    arm_runner = web.AppRunner(arm_app)
    await arm_runner.setup()
    arm_site = web.TCPSite(arm_runner, "127.0.0.1", 0)
    await arm_site.start()
    arm_port = arm_site._server.sockets[0].getsockname()[1]

    try:
        async with FakeReachyServer() as reachy_srv:
            r_cfg = ReachyConfig(enabled=True, base_url=reachy_srv.base_url, transport="wired")
            reachy_plugin = ReachyPlugin(
                app=None,
                config=r_cfg,
                arm_azimuth_deg=40.0,
                run_poll_interval_s=0.01,
                run_poll_hard_max_s=5.0,
            )
            s_cfg = ShowroomConfig(
                arm=ArmConfig(
                    base_url=f"http://127.0.0.1:{arm_port}",
                    token_env="REBOT_TRIGGER_TOKEN",
                    token="tok-v11-poll",
                    azimuth_deg=40.0,
                ),
                actions={"dance": ActionConfig(key="dance", phrases=("跳舞",), start="好，看我跳。")},
                stop_phrases=("别跳了",),
                replies=RepliesConfig(
                    ARM_BUSY="忙", ARM_IN_TELEOP="遥操", ARM_OFFLINE="离线", ARM_ESTOP="已锁定", unknown="未知"
                ),
                reachy=r_cfg,
            )
            service = ShowroomService(s_cfg, ArmClient(s_cfg.arm), reachy=reachy_plugin)
            try:
                res = await service.trigger("dance", speak=False)
                assert res.started is True
                await asyncio.wait_for(run_done.wait(), timeout=2.0)
                if reachy_plugin._arm_timer_task is not None:
                    await asyncio.wait_for(reachy_plugin._arm_timer_task, timeout=2.0)

                assert len(run_queries) >= 2
                assert all(rid == "run-e2e-v11" for rid, _ in run_queries)
                assert all(auth == "Bearer tok-v11-poll" for _, auth in run_queries)
                gotos = [b for _, p, b in reachy_srv.calls if p == "/api/move/goto"]
                assert gotos[0]["head_pose"]["yaw"] == pytest.approx(math.radians(40.0), abs=1e-3)
                assert gotos[-1]["head_pose"]["yaw"] == pytest.approx(0.0)
            finally:
                await service.close()
                await reachy_plugin.stop()
    finally:
        await arm_runner.cleanup()


# ── B33: Reachy 超时/5xx/断连不影响语音与机械臂 ───────────────────────────

@pytest.mark.asyncio
async def test_B33_reachy_failures_never_block_voice_or_arm() -> None:
    """B33: Reachy 超时、5xx 或断连只降级，绝不阻塞或抛错影响语音与机械臂。"""
    arm_hits: list[str] = []

    async def _arm_trigger(req: web.Request) -> web.Response:
        arm_hits.append("trigger")
        return web.json_response(
            {"run_id": "r-b33", "status": "running", "expected_duration_s": 5.0, "deduplicated": False},
            status=202,
        )

    async def _arm_stop(req: web.Request) -> web.Response:
        arm_hits.append("stop")
        return web.json_response({"ok": True})

    arm_app = web.Application()
    arm_app.router.add_post("/api/trigger", _arm_trigger)
    arm_app.router.add_post("/api/actions/stop", _arm_stop)
    arm_runner = web.AppRunner(arm_app)
    await arm_runner.setup()
    arm_site = web.TCPSite(arm_runner, "127.0.0.1", 0)
    await arm_site.start()
    arm_port = arm_site._server.sockets[0].getsockname()[1]

    try:
        async with FakeReachyServer() as reachy_srv:
            # 1) Reachy returns 500 on everything
            reachy_srv.fail_all_status = 500
            r_cfg = ReachyConfig(enabled=True, base_url=reachy_srv.base_url, transport="wired")
            r_client = ReachyClient(reachy_srv.base_url, timeout_s=0.15)
            reachy_plugin = ReachyPlugin(app=None, config=r_cfg, client=r_client, arm_azimuth_deg=20.0)

            s_cfg = ShowroomConfig(
                arm=ArmConfig(
                    base_url=f"http://127.0.0.1:{arm_port}",
                    token_env="REBOT_TRIGGER_TOKEN",
                    token="tok-b33",
                ),
                actions={"dance": ActionConfig(key="dance", phrases=("跳舞",), start="好，看我跳。")},
                stop_phrases=("别跳了",),
                replies=RepliesConfig(
                    ARM_BUSY="忙", ARM_IN_TELEOP="遥操", ARM_OFFLINE="离线", ARM_ESTOP="已锁定", unknown="未知"
                ),
                reachy=r_cfg,
            )
            arm_client = ArmClient(s_cfg.arm)
            service = ShowroomService(s_cfg, arm_client, reachy=reachy_plugin, cleanup_timeout_s=0.15)

            # Trigger succeeds fast AND speaks promptly despite Reachy hanging (C.2)!
            reachy_srv.fail_all_status = None
            reachy_srv.hang_event = asyncio.Event()
            order: list[str] = []
            orig_notify = service._notify_reachy_arm_started

            def _spy_notify(expected_duration_s: float | None, *, run_id: str | None = None) -> None:
                order.append("notify_reachy")
                orig_notify(expected_duration_s, run_id=run_id)

            service._notify_reachy_arm_started = _spy_notify

            class _SpyCtx:
                async def speak(self, text: str) -> None:
                    order.append(f"speak:{text}")

            res = await asyncio.wait_for(
                service.trigger("dance", ctx=_SpyCtx(), speak=True),
                timeout=0.5,
            )
            assert res.started is True
            assert order == ["notify_reachy", "speak:好，看我跳。"]

            # 2) Reachy still hangs completely -> stop still completes promptly!
            stop_res = await asyncio.wait_for(service.stop(cancel_dialogue=False), timeout=0.5)
            assert stop_res.ok is True
            reachy_srv.hang_event.set()

            # 3) Phase hooks do not raise on 500 either.
            reachy_srv.hang_event = None
            reachy_srv.fail_all_status = 502
            await reachy_plugin.handle_phase("thinking")
            await reachy_plugin.handle_wake()

            assert arm_hits == ["trigger", "stop"]
            await service.close()
            await reachy_plugin.stop()
    finally:
        await arm_runner.cleanup()


# ── B34: wireless 连续丢包 0 次 daemon restart ────────────────────────────

@pytest.mark.asyncio
async def test_B34_wireless_never_restarts_daemon_even_if_allowed() -> None:
    """B34: transport=wireless 时即使 allow_daemon_restart=True，连续失败也 0 次重启 daemon，只退避。"""
    async with FakeReachyServer() as reachy_srv:
        reachy_srv.fail_all_status = 503

        # Wireless with allow_daemon_restart=True -> MUST NEVER restart daemon!
        w_cfg = ReachyConfig(
            enabled=True,
            base_url=reachy_srv.base_url,
            transport="wireless",
            allow_daemon_restart=True,
        )
        wireless_plugin = ReachyPlugin(
            app=None,
            config=w_cfg,
            failure_limit=2,
            base_backoff_s=0.05,
            max_backoff_s=1.0,
            restart_cooldown_s=0.0,
        )
        try:
            for _ in range(6):
                # Force past backoff window to simulate repeated failures over time.
                wireless_plugin._backoff_until = 0.0
                await wireless_plugin.handle_phase("thinking")
                assert wireless_plugin._backoff_until > 0.0

            assert reachy_srv.daemon_restarts == 0
            assert wireless_plugin.daemon_restart_count == 0
            assert wireless_plugin._consecutive_failures >= 6
        finally:
            await wireless_plugin.stop()

        # Contrast: wired with allow_daemon_restart=True MAY restart after failure_limit.
        wired_cfg = ReachyConfig(
            enabled=True,
            base_url=reachy_srv.base_url,
            transport="wired",
            allow_daemon_restart=True,
        )
        wired_plugin = ReachyPlugin(
            app=None,
            config=wired_cfg,
            failure_limit=2,
            base_backoff_s=0.01,
            restart_cooldown_s=0.0,
        )
        try:
            for _ in range(2):
                wired_plugin._backoff_until = 0.0
                await wired_plugin.handle_phase("thinking")
            assert reachy_srv.daemon_restarts == 1
            assert wired_plugin.daemon_restart_count == 1
        finally:
            await wired_plugin.stop()


# ── Review C.1: stop_motion 与 on_arm_started 竞争（锁等待 / HTTP 途中） ────

@pytest.mark.asyncio
async def test_B32_C1_stop_racing_on_arm_started_never_turns_or_creates_timer() -> None:
    """B32/C1: 停止在 on_arm_started 等锁、关追踪 HTTP、转头 HTTP 途中到来时，绝不继续转头或建定时器。"""
    # Subcase 1: stop_motion() arrives while on_arm_started() is waiting to acquire self._lock.
    async with FakeReachyServer() as reachy_srv:
        cfg = ReachyConfig(enabled=True, base_url=reachy_srv.base_url, transport="wired")
        plugin = ReachyPlugin(app=None, config=cfg, arm_azimuth_deg=35.0)
        try:
            lock_acquired = asyncio.Event()
            release_lock = asyncio.Event()

            async def _hold_lock() -> None:
                async with plugin._lock:
                    lock_acquired.set()
                    await release_lock.wait()

            holder = asyncio.create_task(_hold_lock())
            await lock_acquired.wait()

            start_task = asyncio.create_task(plugin.on_arm_started(expected_duration_s=30.0))
            await asyncio.sleep(0)  # Let start_task bump watch_gen and block on self._lock.
            assert plugin._arm_watching is True

            stop_task = asyncio.create_task(plugin.stop_motion())
            await asyncio.sleep(0)  # stop_motion bumps watch_gen & clears _arm_watching before _lock.
            assert plugin._arm_watching is False

            release_lock.set()
            await holder
            turned = await start_task
            await stop_task

            assert turned is False
            assert plugin._arm_watching is False
            assert plugin._arm_timer_task is None
            # No goto toward azimuth 35 deg was ever issued!
            gotos = [b for _, p, b in reachy_srv.calls if p == "/api/move/goto"]
            assert all(abs(b["head_pose"]["yaw"]) < 1e-6 for b in gotos)
        finally:
            await plugin.stop()

    # Subcase 2: stop_motion() arrives while on_arm_started() is awaiting tracking/disable HTTP.
    async with FakeReachyServer() as reachy_srv:
        disable_entered = asyncio.Event()
        allow_disable_finish = asyncio.Event()

        async def _intercept_disable(request: web.Request, _body: Any) -> None:
            if request.path == "/api/media/tracking/disable":
                disable_entered.set()
                await allow_disable_finish.wait()

        reachy_srv.interceptor = _intercept_disable
        cfg = ReachyConfig(enabled=True, base_url=reachy_srv.base_url, transport="wired")
        plugin = ReachyPlugin(app=None, config=cfg, arm_azimuth_deg=40.0)
        try:
            start_task = asyncio.create_task(plugin.on_arm_started(expected_duration_s=30.0))
            await asyncio.wait_for(disable_entered.wait(), timeout=2.0)

            stop_task = asyncio.create_task(plugin.stop_motion())
            await asyncio.sleep(0)
            allow_disable_finish.set()

            turned = await asyncio.wait_for(start_task, timeout=2.0)
            await asyncio.wait_for(stop_task, timeout=2.0)

            assert turned is False
            assert plugin._arm_watching is False
            assert plugin._arm_timer_task is None
            gotos = [b for _, p, b in reachy_srv.calls if p == "/api/move/goto"]
            # Must NEVER have sent an azimuth goto!
            assert all(abs(b["head_pose"]["yaw"]) < 1e-6 for b in gotos)
        finally:
            allow_disable_finish.set()
            await plugin.stop()

    # Subcase 3: stop_motion() arrives while on_arm_started() is awaiting goto(azimuth) HTTP,
    # AND stop_motion() is cancelled by a short timeout (as in ShowroomService.stop)!
    # on_arm_started must NOT create a timer AND must recover head back to neutral.
    async with FakeReachyServer() as reachy_srv:
        goto_entered = asyncio.Event()
        allow_goto_finish = asyncio.Event()
        first_goto = True

        async def _intercept_goto(request: web.Request, _body: Any) -> None:
            nonlocal first_goto
            if request.path == "/api/move/goto" and first_goto:
                first_goto = False
                goto_entered.set()
                await allow_goto_finish.wait()

        reachy_srv.interceptor = _intercept_goto
        cfg = ReachyConfig(enabled=True, base_url=reachy_srv.base_url, transport="wired")
        plugin = ReachyPlugin(app=None, config=cfg, arm_azimuth_deg=45.0)
        try:
            start_task = asyncio.create_task(plugin.on_arm_started(expected_duration_s=30.0))
            await asyncio.wait_for(goto_entered.wait(), timeout=2.0)

            # Simulate stop_motion arriving and timing out while waiting for _lock.
            stop_task = asyncio.create_task(plugin.stop_motion())
            await asyncio.sleep(0)
            stop_task.cancel()
            try:
                await stop_task
            except asyncio.CancelledError:
                pass

            allow_goto_finish.set()
            turned = await asyncio.wait_for(start_task, timeout=2.0)

            assert turned is False
            assert plugin._arm_watching is False
            assert plugin._arm_timer_task is None
            gotos = [b for _, p, b in reachy_srv.calls if p == "/api/move/goto"]
            assert len(gotos) >= 2
            assert gotos[-1]["head_pose"]["yaw"] == pytest.approx(0.0)
            assert gotos[-1]["body_yaw"] == pytest.approx(0.0)
        finally:
            allow_goto_finish.set()
            await plugin.stop()


# ── Official emotion moves (no handwritten pose motions) & --no-media mode ───


@pytest.mark.asyncio
async def test_thinking_plays_official_thoughtful_moves_and_skips_when_running() -> None:
    """thinking 阶段仅调用官方 emotions library (thoughtful1/thoughtful2)，无手写 goto，有运行中动作时不叠加。"""
    async with FakeReachyServer() as reachy_srv:
        cfg = ReachyConfig(enabled=True, base_url=reachy_srv.base_url, transport="wired")
        plugin = ReachyPlugin(app=None, config=cfg)
        try:
            # 1) First thinking call plays thoughtful1, zero goto.
            await plugin.handle_phase("thinking")
            # 2) Second thinking call rotates to thoughtful2, zero goto.
            await plugin.handle_phase("thinking")
            # 3) When a move is already running, thinking does not play another move.
            reachy_srv.running_moves = [{"uuid": "busy-move-1"}]
            await plugin.handle_phase("thinking")

            assert not any(p == "/api/move/goto" for _, p, _ in reachy_srv.calls)
            play_paths = [p for _, p, _ in reachy_srv.calls if p.startswith("/api/move/play/")]
            assert play_paths == [
                f"/api/move/play/recorded-move-dataset/{EMOTIONS_DATASET}/{m}"
                for m in THINKING_MOVES
            ]
            _assert_every_motion_preceded_by_confirmed_tracking_disable(reachy_srv.calls)
        finally:
            await plugin.stop()


@pytest.mark.asyncio
async def test_idle_tick_never_emits_handwritten_goto() -> None:
    """idle_tick 不编造随机头部/天线 goto，仅负责追踪超时关闭与定时扫描（及待补回中）。"""
    async with FakeReachyServer() as reachy_srv:
        cfg = ReachyConfig(enabled=True, base_url=reachy_srv.base_url, transport="wired")
        plugin = ReachyPlugin(
            app=None,
            config=cfg,
            idle_face_lost_s=10.0,
            idle_scan_interval_s=15.0,
        )
        try:
            await plugin.handle_phase("idle")
            plugin._last_scan_at = 100.0
            for t in (101.0, 105.0, 108.5, 112.0, 114.9):
                assert await plugin.idle_tick(now=t) == "noop"

            # Scan triggers at +15s without any goto.
            assert await plugin.idle_tick(now=115.5) == "scan_enabled"
            reachy_srv.face_detected = False
            assert await plugin.idle_tick(now=120.0) == "face_lost_wait"
            assert await plugin.idle_tick(now=126.0) == "tracking_disabled"
            assert await plugin.idle_tick(now=135.0) == "noop"

            assert not any(p == "/api/move/goto" for _, p, _ in reachy_srv.calls)
        finally:
            await plugin.stop()


@pytest.mark.asyncio
async def test_no_media_mode_skips_tracking_without_blocking_or_backoff() -> None:
    """--no-media (state=running, no_media=True): 503 不阻塞转头/回正/listening/thinking，不触发退避或误报故障。"""
    # Subcase 1: Discovered lazily on first tracking 503 (without calling start()).
    async with FakeReachyServer() as reachy_srv:
        reachy_srv.no_media_mode = True
        cfg = ReachyConfig(enabled=True, base_url=reachy_srv.base_url, transport="wired")
        plugin = ReachyPlugin(app=None, config=cfg, arm_azimuth_deg=30.0)
        try:
            turned = await plugin.on_arm_started(expected_duration_s=30.0)
            assert turned is True
            assert plugin._media_available is False
            assert plugin._consecutive_failures == 0
            assert plugin._backoff_until == 0.0
            gotos = [b for _, p, b in reachy_srv.calls if p == "/api/move/goto"]
            assert len(gotos) == 1
            assert gotos[0]["head_pose"]["yaw"] == pytest.approx(math.radians(30.0), abs=1e-3)

            # Subsequent calls must skip /api/media/tracking/* completely.
            calls_after_detect = len(reachy_srv.calls)
            await plugin.on_arm_ended()
            await plugin.handle_phase("listening")
            await plugin.handle_phase("thinking")
            await plugin.handle_phase("idle")
            assert await plugin.idle_tick(now=1000.0) == "noop"
            assert await plugin.handle_wake() is False

            later_paths = [p for _, p, _ in reachy_srv.calls[calls_after_detect:]]
            assert not any(p.startswith("/api/media/tracking/") for p in later_paths)
            assert "/api/state/doa" not in later_paths
            assert f"/api/move/play/recorded-move-dataset/{EMOTIONS_DATASET}/attentive2" in later_paths
            assert f"/api/move/play/recorded-move-dataset/{EMOTIONS_DATASET}/thoughtful1" in later_paths
            assert plugin._consecutive_failures == 0
            assert plugin._backoff_until == 0.0
            gotos = [b for _, p, b in reachy_srv.calls if p == "/api/move/goto"]
            assert gotos[-1]["head_pose"]["yaw"] == pytest.approx(0.0)
            assert gotos[-1]["body_yaw"] == pytest.approx(0.0)
        finally:
            await plugin.stop()

    # Subcase 1b: Discovered lazily on listening tracking_enable 503 -> directly plays attentive2 with zero backoff.
    async with FakeReachyServer() as reachy_srv:
        reachy_srv.no_media_mode = True
        cfg = ReachyConfig(enabled=True, base_url=reachy_srv.base_url, transport="wired")
        plugin = ReachyPlugin(app=None, config=cfg)
        try:
            await plugin.handle_phase("listening")
            assert plugin._media_available is False
            assert plugin._consecutive_failures == 0
            assert plugin._backoff_until == 0.0
            paths = [p for _, p, _ in reachy_srv.calls]
            assert "/api/media/tracking/enable" in paths
            assert "/api/daemon/status" in paths
            assert "/api/media/tracking/disable" not in paths
            assert f"/api/move/play/recorded-move-dataset/{EMOTIONS_DATASET}/attentive2" in paths
        finally:
            await plugin.stop()

    # Subcase 2: Discovered upfront during start() -> zero /api/media/tracking/* calls ever.
    async with FakeReachyServer() as reachy_srv:
        reachy_srv.no_media_mode = True
        cfg = ReachyConfig(enabled=True, base_url=reachy_srv.base_url, transport="wired")
        plugin = ReachyPlugin(app=None, config=cfg, arm_azimuth_deg=25.0, loop_tick_s=60.0)
        try:
            await plugin.start()
            assert plugin._media_available is False
            await plugin.handle_phase("listening")
            assert await plugin.on_arm_started(expected_duration_s=30.0) is True
            await plugin.on_arm_ended()
            await plugin.handle_phase("idle")
            assert await plugin.idle_tick(now=1000.0) == "noop"

            all_paths = [p for _, p, _ in reachy_srv.calls]
            assert "/api/daemon/status" in all_paths
            assert not any(p.startswith("/api/media/tracking/") for p in all_paths)
            assert f"/api/move/play/recorded-move-dataset/{EMOTIONS_DATASET}/attentive2" in all_paths
            assert plugin._consecutive_failures == 0
            assert plugin._backoff_until == 0.0
        finally:
            await plugin.stop()

    # Subcase 3: Un-stubbed /api/daemon/status (404) must NOT assume --no-media.
    async with FakeReachyServer() as reachy_srv:
        reachy_srv.tracking_status_override = 503
        reachy_srv.daemon_status_code = 404
        cfg = ReachyConfig(enabled=True, base_url=reachy_srv.base_url, transport="wired")
        plugin = ReachyPlugin(app=None, config=cfg, arm_azimuth_deg=25.0)
        try:
            turned = await plugin.on_arm_started(expected_duration_s=30.0)
            assert turned is False
            assert plugin._media_available is True
            assert plugin._consecutive_failures == 1
            assert plugin._backoff_until > 0.0
            assert not any(p == "/api/move/goto" for _, p, _ in reachy_srv.calls)
        finally:
            await plugin.stop()


@pytest.mark.asyncio
async def test_daemon_error_or_disconnect_still_backs_off_and_wireless_never_restarts() -> None:
    """daemon state=error 或真实断连仍正常计失败并指数退避，且 wireless 绝不重启 daemon。"""
    # Subcase 1: daemon reports state="error" (e.g. USB disconnected) even with no_media=True.
    async with FakeReachyServer() as reachy_srv:
        reachy_srv.tracking_status_override = 503
        reachy_srv.daemon_status_response = {"state": "error", "no_media": True}
        cfg = ReachyConfig(
            enabled=True,
            base_url=reachy_srv.base_url,
            transport="wireless",
            allow_daemon_restart=True,
        )
        plugin = ReachyPlugin(
            app=None,
            config=cfg,
            failure_limit=2,
            base_backoff_s=0.05,
            max_backoff_s=1.0,
            restart_cooldown_s=0.0,
        )
        try:
            for _ in range(4):
                plugin._backoff_until = 0.0
                await plugin.handle_phase("listening")
                assert plugin._backoff_until > 0.0
            assert plugin._media_available is True
            assert plugin._consecutive_failures == 4
            assert reachy_srv.daemon_restarts == 0
            assert plugin.daemon_restart_count == 0
            assert not any(p.startswith("/api/move/play/") for _, p, _ in reachy_srv.calls)
        finally:
            await plugin.stop()

    # Subcase 2: Real disconnect (closed loopback port) still records failures, backs off, and never restarts wireless.
    async with FakeReachyServer() as tmp_srv:
        dead_url = tmp_srv.base_url
    cfg = ReachyConfig(
        enabled=True,
        base_url=dead_url,
        transport="wireless",
        allow_daemon_restart=True,
    )
    plugin = ReachyPlugin(
        app=None,
        config=cfg,
        client=ReachyClient(dead_url, timeout_s=0.2),
        failure_limit=2,
        base_backoff_s=0.05,
        max_backoff_s=1.0,
        restart_cooldown_s=0.0,
    )
    try:
        for _ in range(3):
            plugin._backoff_until = 0.0
            await plugin.handle_phase("thinking")
            assert plugin._backoff_until > 0.0
        assert plugin._media_available is True
        assert plugin._consecutive_failures == 3
        assert plugin.daemon_restart_count == 0
    finally:
        await plugin.stop()
