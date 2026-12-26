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
    SAFE_MOVE_POOL,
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
        self.face_detected: bool = True
        self.doa_response: Any = None
        self.doa_status: int = 200
        self.running_moves: list[dict[str, str]] = []
        self.fail_all_status: int | None = None
        self.hang_event: asyncio.Event | None = None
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

        if path == "/api/daemon/restart":
            self.daemon_restarts += 1
            return web.json_response({"ok": True})

        if self.hang_event is not None:
            await self.hang_event.wait()

        if self.fail_all_status is not None:
            return web.json_response({"error": "injected"}, status=self.fail_all_status)

        if path == "/api/state/doa":
            if self.doa_status != 200:
                return web.Response(status=self.doa_status)
            return web.json_response(self.doa_response)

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
            idle_gaze_interval_s=8.0,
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

            # 3) thinking -> disables tracking & goto yaw=0.06, pitch=0.02.
            await plugin.handle_phase("thinking")
            goto_bodies = [b for _, p, b in reachy_srv.calls if p == "/api/move/goto"]
            assert goto_bodies[-1]["head_pose"]["yaw"] == pytest.approx(0.06)
            assert goto_bodies[-1]["head_pose"]["pitch"] == pytest.approx(0.02)

            # 4) speaking -> disables tracking, neutral pose, then safe pool move at +10s.
            await plugin.handle_phase("speaking")
            goto_bodies = [b for _, p, b in reachy_srv.calls if p == "/api/move/goto"]
            assert goto_bodies[-1]["head_pose"]["yaw"] == pytest.approx(0.0)
            assert goto_bodies[-1]["head_pose"]["pitch"] == pytest.approx(0.0)

            played = await plugin.speaking_tick(now=plugin._last_speaking_move_at + 10.5)
            assert played is True
            play_paths = [p for _, p, _ in reachy_srv.calls if p.startswith("/api/move/play/")]
            assert any(p.rsplit("/", 1)[-1] in SAFE_MOVE_POOL for p in play_paths)

            # 5) idle -> tracking on & face lost >= 10s disables tracking; +8s micro-gaze; +15s rescan.
            await plugin.handle_phase("idle")
            plugin._tracking_on = True
            reachy_srv.tracking_enabled = True
            reachy_srv.face_detected = False
            assert await plugin.idle_tick(now=100.0) == "face_lost_wait"
            assert await plugin.idle_tick(now=110.5) == "tracking_disabled"
            assert reachy_srv.tracking_enabled is False

            # After 8s with tracking off -> micro-gaze wander.
            plugin._last_gaze_at = 110.5
            plugin._last_scan_at = 110.5
            assert await plugin.idle_tick(now=119.0) == "gaze_wander"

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

            # Also verify auto-recovery timer when expected_duration_s expires.
            await plugin.on_arm_started(expected_duration_s=0.05)
            assert plugin._arm_timer_task is not None
            await plugin._arm_timer_task
            gotos = [b for _, p, b in reachy_srv.calls if p == "/api/move/goto"]
            assert gotos[-1]["head_pose"]["yaw"] == pytest.approx(0.0)
            _assert_every_motion_preceded_by_confirmed_tracking_disable(reachy_srv.calls)
        finally:
            await plugin.stop()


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
                    ARM_BUSY="忙", ARM_IN_TELEOP="遥操", ARM_OFFLINE="离线", ARM_ESTOP="急停", unknown="未知"
                ),
                reachy=r_cfg,
            )
            arm_client = ArmClient(s_cfg.arm)
            service = ShowroomService(s_cfg, arm_client, reachy=reachy_plugin, cleanup_timeout_s=0.15)

            # Trigger succeeds fast despite Reachy 500!
            res = await asyncio.wait_for(service.trigger("dance", speak=False), timeout=1.0)
            assert res.started is True

            # 2) Reachy hangs completely -> stop still completes promptly!
            reachy_srv.fail_all_status = None
            reachy_srv.hang_event = asyncio.Event()
            stop_res = await asyncio.wait_for(service.stop(cancel_dialogue=False), timeout=1.0)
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
