"""Exercise controller stops and preflight with simulated time and no hardware."""

from __future__ import annotations

import numpy as np
import pytest

from device import live_tracker as lt
from device import sun_safety as ss
from device import velocity_controller as vc
from device.motor_reply import motion_reply_ok
from device.reference_provider import JsonlECEFProvider, ReferenceSample
from device.target_frame import MountFrame
from scripts.trajectory.observer import build_site, lla_to_ecef
from tests.fakes.fake_mount import (
    ClockEvent,
    FakeClock,
    FakeMountClient,
    RecordingMount,
)


@pytest.mark.parametrize(
    "response",
    [
        None,
        {},
        "timeout",
        {"result": "Error: Exceeded allotted wait time for result"},
        {"result": False},
        {"result": -1},
        {"error": {"code": 109}, "result": None},
        {"code": 107, "result": 0},
        {"result": {"code": 107}},
    ],
)
def test_bad_motor_reply_stops_without_reissuing_move(monkeypatch, response):
    monkeypatch.setattr(ss, "sun_safety_is_locked_out", lambda tid: False)
    calls = []

    class Mount:
        def method_sync(self, method, params):
            calls.append(params["speed"])
            return response if params["speed"] else {"result": None}

    mount = Mount()
    with pytest.raises(vc.MotionCommandError, match="not acknowledged"):
        with vc._motor_stop_on_exit(mount):
            vc.speed_move(mount, 400, 90, 5)
    assert calls == [400, 0]


@pytest.mark.parametrize(
    "reply",
    [{"result": None}, {"result": 0}, {"code": 0}, {"result": "ok"}, {"result": True}],
)
def test_motor_reply_acknowledgements(reply):
    assert motion_reply_ok(reply)


class _Reference:
    def __init__(self, clock):
        self.end = clock.time() + 90.0

    def sample(self, t):
        return ReferenceSample(t, 80.0, 40.0, 0.0, 0.0, 0.0, 0.0)

    def valid_range(self):
        return self.end - 100.0, self.end


@pytest.fixture
def preslew(monkeypatch, tmp_path):
    clock = FakeClock()
    mount = RecordingMount(
        FakeMountClient(
            time_fn=clock.time, az_limits_deg=(-450, 450), el_limits_deg=(-90, 85)
        )
    )
    mount.device = 9
    session = lt.LiveTrackSession(
        9,
        "file",
        "sample",
        "Sample",
        _Reference(clock),
        lt.AtomicOffsets(),
        log_dir=tmp_path,
    )
    session._stop_evt = ClockEvent(clock)
    monkeypatch.setattr(lt, "time", clock)
    monkeypatch.setattr(vc, "time", clock)
    monkeypatch.setattr(ss, "is_sun_safe", lambda *a, **kw: (True, ""))
    monkeypatch.setattr(ss, "sun_safety_is_locked_out", lambda tid: tid != 9)
    monkeypatch.setattr(ss, "sun_safety_jog_in_progress", lambda tid: False)
    return clock, mount, session


@pytest.mark.parametrize("start_el", [-90.0, 0.0], ids=["unstow", "slew"])
@pytest.mark.parametrize("during_read", [False, True], ids=["tick_wait", "encoder_rpc"])
def test_cancel_long_move_no_more_nonzero_commands(
    preslew, monkeypatch, start_el, during_read
):
    clock, mount, session = preslew
    mount.set_position(el_deg=start_el)
    wait = session._stop_evt.wait
    rpc = mount.method_sync
    cancelled_at = []

    def cancel():
        cancelled_at.append((clock.time(), len(mount.commands)))
        session.stop()

    def interrupted_wait(timeout=None):
        if not during_read and len(mount.commands) == 8:
            cancel()
        return wait(timeout)

    def interrupted_read(method, params=None):
        reply = rpc(method, params)
        if (
            during_read
            and method == "scope_get_horiz_coord"
            and len(mount.commands) == 8
        ):
            cancel()
        return reply

    monkeypatch.setattr(session._stop_evt, "wait", interrupted_wait)
    monkeypatch.setattr(mount, "method_sync", interrupted_read)
    session._auto_slew(mount, None)
    assert session.status().exit_reason == "stop_signal"
    assert session.status().phase == "stopped"
    assert any(speed > 0 for speed, _, _ in mount.commands[:8])
    assert cancelled_at == [(clock.time(), 8)]
    assert mount.commands[8:] == [(0, 0, 1)]
    assert mount.state.cmd_v_az_degs == mount.state.cmd_v_el_degs == 0.0


def test_cancel_with_unacknowledged_motor_stop_reports_error(preslew, monkeypatch):
    _, mount, session = preslew
    rpc = mount.method_sync

    def stop_after_move(method, params=None):
        reply = rpc(method, params)
        if method == "scope_speed_move":
            if params["speed"]:
                session.stop()
            elif session._stop_evt.is_set():
                return None
        return reply

    monkeypatch.setattr(mount, "method_sync", stop_after_move)
    session._auto_slew(mount, None)
    status = session.status()
    assert status.exit_reason == "pre_slew_failed"
    assert any("motor-stop not acknowledged" in error for error in status.errors)
    assert mount.commands[-1] == (0, 0, 1)


def test_target_expires_during_unstow(preslew):
    clock, mount, session = preslew
    mount.set_position(el_deg=-90.0)
    session._provider.end = clock.time() + 10
    session._auto_slew(mount, None)
    assert session.status().exit_reason == "pre_slew_failed"
    assert "stale" in session.status().errors[-1]
    assert mount.state.el_deg == pytest.approx(-30, abs=1)
    assert mount.state.az_wrapped_deg == pytest.approx(0)


@pytest.mark.parametrize("start_el", [-90.0, 0.0], ids=["unstow", "slew"])
@pytest.mark.parametrize("kind", ["expired_file", "stalled_live", "expired_intercept"])
def test_expired_references_never_reach_motor(preslew, start_el, kind):
    clock, mount, session = preslew
    mount.set_position(el_deg=start_el)
    site = build_site()
    frame = MountFrame.from_identity_enu(site)
    point = lla_to_ecef(site.lat_deg + 0.1, site.lon_deg, site.alt_m + 3000)
    age = 26 if kind == "expired_intercept" else 40
    times = np.arange(clock.time() - age - 3, clock.time() - age + 1)
    if kind == "expired_file":
        session._provider = JsonlECEFProvider.from_samples(
            {}, times, np.tile(point, (4, 1)), frame
        )
    else:
        buf = lt._LiveBuffer(icao24="abcdef", callsign="test")
        for t in times:
            buf.append(t, point)
        session._provider = lt.LiveADSBProvider(buf, frame, extrapolation_s=30.0)

    session._auto_slew(mount, None)
    assert session.status().exit_reason == "pre_slew_failed"
    assert "stale" in session.status().errors[-1]
    assert mount.commands == []


def test_fake_mount_obeys_expiry_and_axis_stops(preslew):
    clock, mount, _ = preslew
    mount.set_position(449, 84)
    vc.speed_move(mount, 1440, 45, 2)
    clock.sleep(3)
    mount.method_sync("scope_get_horiz_coord")
    assert mount.state.el_deg == 85
    assert mount.state.cum_az_deg == 450
    assert mount.state.cmd_v_az_degs == mount.state.cmd_v_el_degs == 0


def test_unstow_checks_rotated_sky_path_before_moving(preslew, monkeypatch):
    _, mount, session = preslew
    mount.set_position(el_deg=-90.0)
    # At encoder elevation -60 the optical axis crosses sky elevation +30.
    session._provider.mount_frame = MountFrame.from_euler_deg(0, -90, 0)

    def check(az, el, **options):
        return ss.angular_separation(az, el, 0, 30) > options[
            "min_separation_deg"
        ], "inside solar cone"

    seen = []

    def options(telescope_id):
        seen.append(telescope_id)
        return {"min_separation_deg": 10}

    monkeypatch.setattr(ss, "monitor_options", options)
    monkeypatch.setattr(ss, "is_sun_safe", check)
    session._auto_slew(mount, None)
    assert session.status().exit_reason == "sun_avoidance"
    assert "inside solar cone" in session.status().errors[-1]
    assert seen == [session.telescope_id]
    assert mount.commands == []


@pytest.mark.parametrize("start_el", [-90.0, 0.0])
def test_missing_site_refuses_preslew_without_motor(preslew, monkeypatch, start_el):
    _, mount, session = preslew
    mount.set_position(el_deg=start_el)

    def unavailable(_telescope_id):
        raise ValueError("unknown site")

    monkeypatch.setattr(ss, "monitor_options", unavailable)
    session._auto_slew(mount, None)
    assert session.status().exit_reason == "sun_avoidance"
    assert "unknown site" in session.status().errors[-1]
    assert mount.commands == []
