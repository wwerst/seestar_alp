"""Regressions for motion through the writer, the watchdog and scope state."""

import json
import logging
import math
from types import SimpleNamespace

import numpy as np
import pytest

from device import live_tracker, live_tracker_service, sun_safety as ss
from device.config import Config
from device.plant_limits import CumulativeAzTracker
from device.scope_state import scope_path
from device.seestar_device import Seestar
from device.target_frame import MountFrame


@pytest.fixture
def scopes(monkeypatch):
    devices = [
        dict(device_num=1, use_shared_limits=True, ip_address="alpha.local"),
        dict(device_num=2, use_shared_limits=True, ip_address="beta.local"),
    ]
    monkeypatch.setattr(Config, "seestars", devices)
    monkeypatch.setattr(Config, "sun_avoidance_enabled", True)
    monkeypatch.setattr(Config, "init_lat", 33)
    monkeypatch.setattr(Config, "init_long", -118)
    monkeypatch.setattr(ss, "compute_sun_altaz", lambda **kw: (0.0, 30.0))
    monkeypatch.setattr(ss, "_MONITORS", {})
    return devices


def _device(tid=1):
    return Seestar(logging.getLogger("test"), "127.0.0.1", 4700, "test", tid, True)


def test_swept_escape_at_upper_limit_and_wrap():
    for az in (0.0, 359.9, 180.0):
        angle = ss.compute_jog_angle(az, 85, az, 70)
        assert angle in (0, 180)
        pts = ss.jog_path_points(az, 85, angle, 1440, 6, step_deg=0.05)
        sep = [ss.angular_separation(*pt, az, 70) for pt in pts]
        assert all(b >= a - 1e-9 for a, b in zip(sep, sep[1:]))
        assert sep[-1] > sep[0]
    assert ss.compute_jog_angle(0, 85, 0, 70, cumulative_az_deg=434.9) == 180
    assert ss.compute_jog_angle(0, 85, 0, 70, cumulative_az_deg=-434.9) == 0
    assert ss.compute_jog_angle(0, 85, 0, 70, cumulative_az_deg=None) is None


def test_unverified_escape_stops_and_stays_locked(scopes, monkeypatch):
    monkeypatch.setattr(ss, "compute_sun_altaz", lambda **kw: (0.0, 70.0))
    sent = []
    aborted = []
    point = (0, 85)
    m = ss.SunSafetyMonitor(
        altaz_reader=lambda: point,
        jog_command=lambda *cmd: sent.append(cmd),
        abort_active=lambda: aborted.append(True),
        travel_reader=lambda az: dict(cumulative_az_deg=None),
    )
    m._tick()
    m._tick()
    assert sent == [(0, 0, 1)]
    assert aborted == [True]
    assert m.is_locked_out() and not m.is_jog_in_progress()
    assert "no verified escape" in m.last_trip().message
    point = (180, 0)
    m._tick()
    assert not m.is_locked_out()


def test_replan_after_partial_escape_and_fail_closed_on_lost_read(scopes):
    readings = iter([(0, 35), (0, 25), None])
    sent = []
    m = ss.SunSafetyMonitor(
        altaz_reader=lambda: next(readings), jog_command=lambda *cmd: sent.append(cmd)
    )
    m._stop_evt.wait = lambda timeout: False
    m._tick()
    assert sent == [(1440, 90, 6), (1440, 270, 6), (0, 0, 1)]
    assert m.is_locked_out()
    assert "unverified" in m.last_trip().message


def test_rotated_mount_and_independent_watchdogs(scopes, monkeypatch):
    monkeypatch.setattr(Config, "load_toml", lambda: None)
    monkeypatch.setattr(ss.SunSafetyMonitor, "start", lambda self: None)
    frame = MountFrame.from_euler_deg(-90, 0, 0)
    assert ss.rotate_pointing(frame, 0, 30, to_mount=True) == pytest.approx((90, 30))
    monkeypatch.setattr(
        live_tracker, "load_session_mount_frame", lambda *args, **kw: frame
    )
    calls = []
    points = {1: (270, 30), 2: (90, 30)}
    monkeypatch.setattr(
        live_tracker_service, "_make_altaz_reader", lambda tid: lambda: points[tid]
    )
    monkeypatch.setattr(
        live_tracker_service,
        "_make_jog_command",
        lambda tid: lambda *args: calls.append((tid, args)),
    )
    monkeypatch.setattr(
        live_tracker_service,
        "_abort_active_sessions",
        lambda tid: calls.append(("abort", tid)),
    )
    monkeypatch.setattr(
        live_tracker_service, "_preempt", lambda tid: calls.append(("preempt", tid))
    )
    main = live_tracker_service.LiveTrackerMain()
    main.start()
    try:
        m1, m2 = ss.get_sun_monitor(1), ss.get_sun_monitor(2)
        assert m1 is not m2 and m1.is_locked_out()
        m1._tick()
        m2._stop_evt.wait = lambda timeout: False
        m2._tick()
        assert calls[:3] == [("preempt", 2), (2, (1440, 90, 6)), ("abort", 2)]
        assert ss.sun_safety_is_locked_out(2) and not ss.sun_safety_is_locked_out(1)
        assert ss.get_sun_monitor().telescope_id == 2
        assert m2.last_trip().separation_deg == pytest.approx(0, abs=1e-5)
        assert not m1.last_trip()
        points[2] = (270, 30)
        m2._tick()
        assert not ss.sun_safety_is_locked_out()
    finally:
        main.stop()


def test_manual_jog_rotated_or_invalid_frame_never_hits_motor(scopes, monkeypatch):
    dev = _device()
    sent = []

    def send(payload):
        sent.append(payload["method"])
        return {"result": [30.0, 90.0]}

    dev.send_message_param_sync = send
    for frame in (
        MountFrame.from_euler_deg(-90, 0, 0),
        SimpleNamespace(topo_to_mount=np.zeros((3, 3))),
        None,
    ):
        monkeypatch.setattr(
            live_tracker, "load_session_mount_frame", lambda *a, **kw: frame
        )
        assert dev.move_scope(0, 100) is False
    assert sent == ["scope_get_horiz_coord"] * 3


def test_stale_and_bad_pointing(scopes, monkeypatch):
    for result in ("23", [91, 0], [math.nan, 0], [0, math.inf], None):
        assert ss.make_scope_altaz_reader(lambda method: {"result": result})() is None
    clock = iter([0, 2.1])
    monkeypatch.setattr(ss, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    assert ss.make_scope_altaz_reader(lambda method: {"result": [30, 180]})() is None


def test_preemption_invalidates_bound_children_and_reconnect(scopes):
    dev = _device()
    writes = []
    dev.s = SimpleNamespace(sendall=writes.append)
    dev._wait_for_reconnect = lambda: True
    jog = json.dumps({"method": "scope_speed_move", "params": {"speed": 100}})
    old = dev._motion.bind(lambda: dev._motion.bind(lambda: dev.send_message(jog))())
    dev._motion.preempt()
    assert not old()
    dev._wait_for_reconnect = lambda: dev._motion.preempt() or True
    assert not dev.send_message(jog)
    assert not writes
    assert dev.send_message(
        json.dumps({"method": "scope_speed_move", "params": {"speed": 0}})
    )
    assert len(writes) == 1


def test_legacy_state_cannot_move_to_another_host(scopes, tmp_path):
    path = tmp_path / "cal.json"
    path.write_text("{}")
    assert scope_path(path, 1) != path
    scopes.pop()
    assert scope_path(path, 1) == path
    scopes[0]["ip_address"] = "replacement.local"
    assert scope_path(path, 1) != path


def test_swapped_scope_state_and_recreated_imagers(scopes, tmp_path, monkeypatch):
    import tomlkit
    from device.seestar_imaging import SeestarImaging, SeestarImagerProtocol
    from front import app

    monkeypatch.setattr(
        Config, "_dict", tomlkit.parse("[stream_quality]\njpeg_quality=91\n")
    )
    monkeypatch.setattr(Config, "save_toml", lambda: None)
    monkeypatch.setattr(SeestarImagerProtocol, "start", lambda self: None)
    cal = tmp_path / "mount_calibration.json"
    monkeypatch.setattr(live_tracker, "_CAL_PATH", cal)
    monkeypatch.setattr(app, "_CALIBRATION_JSON_PATH", cal)
    for tid, angle in ((1, 10), (2, 50)):
        tracker = CumulativeAzTracker.for_telescope(tid, 0)
        tracker.reset(angle, 0)
        tracker.save()
        app._calibration_path(tid).write_text(json.dumps(dict(yaw_offset_deg=angle)))
        app._persist_stream_quality(dict(max_stream_fps=tid, jpeg_quality=angle), tid)
    assert Config.get_toml("stream_quality", "jpeg_quality", 0) == 91
    scopes[0]["device_num"], scopes[1]["device_num"] = 2, 1
    for tid, angle in ((1, 50), (2, 10)):
        assert CumulativeAzTracker.for_telescope(tid, 0).cum_az_deg == angle
        frame = live_tracker.load_session_mount_frame(tid, required=True)
        assert np.allclose(
            frame.topo_to_mount, MountFrame.from_euler_deg(angle, 0, 0).topo_to_mount
        )
        imager = SeestarImaging(
            logging.getLogger("test"), "localhost", 4800, "test", tid
        )
        assert imager.stream_quality() == dict(
            max_stream_fps=3 - tid, jpeg_quality=angle
        )


def test_service_writer_requires_fresh_verified_scope_and_preserves_stop(
    scopes, monkeypatch
):
    dev = _device()
    dev._motion.require_monitor = True
    writes = []
    dev.s = SimpleNamespace(sendall=writes.append)
    dev._wait_for_reconnect = lambda: True
    jog = json.dumps({"method": "scope_speed_move", "params": {"speed": 100}})
    stop = json.dumps({"method": "scope_speed_move", "params": {"speed": 0}})
    assert not dev.send_message(jog)
    readings = iter([(180, 30), None])
    monitor = ss.SunSafetyMonitor(
        altaz_reader=lambda: next(readings),
        frame_reader=MountFrame.from_identity_enu,
        jog_command=lambda *args: None,
        jog_telescope_id=1,
    )
    ss.set_sun_monitor(monitor, 1)
    assert not dev.send_message(jog)
    monitor._tick()
    assert dev.send_message(jog)
    monitor._tick()
    assert not dev.send_message(jog)
    assert dev.send_message(stop)
    assert len(writes) == 2


def test_rejected_emergency_command_is_not_replayed(scopes):
    calls = []

    def jog(speed, angle, duration):
        calls.append(speed)
        raise RuntimeError("no response")

    monitor = ss.SunSafetyMonitor(altaz_reader=lambda: (0, 30), jog_command=jog)
    monitor._tick()
    monitor._tick()
    assert calls == [1440, 0]
    assert monitor.is_locked_out()
    assert "stop unconfirmed" in monitor.last_trip().message


def test_local_watchdog_privilege_expires_before_delayed_write(scopes, monkeypatch):
    from device import motion_authority

    dev = _device()
    now = [0]
    monkeypatch.setattr(
        motion_authority, "time", SimpleNamespace(monotonic=lambda: now[0])
    )
    writes = []
    dev.s = SimpleNamespace(sendall=writes.append)

    def reconnect():
        now[0] += 3
        return True

    dev._wait_for_reconnect = reconnect
    with dev._motion.emergency():
        assert not dev.send_message(
            json.dumps({"method": "scope_speed_move", "params": {"speed": 1440}})
        )
        assert dev.send_message(
            json.dumps({"method": "scope_speed_move", "params": {"speed": 0}})
        )
    assert len(writes) == 1


def test_startup_site_remains_specific_to_scope(scopes):
    from astropy.coordinates import EarthLocation
    from astropy import units as u

    frame = EarthLocation(lat=35 * u.deg, lon=105 * u.deg)
    site = ss.scope_site(1, frame)
    assert (site.lat_deg, site.lon_deg) == pytest.approx((35, 105))
    assert ss.scope_site(2).lon_deg == -118


def test_unsaved_tracker_does_not_grant_azimuth_authority(scopes):
    tracker = CumulativeAzTracker.for_telescope(1)
    tracker.save()
    assert live_tracker_service._travel(1, 0)["cumulative_az_deg"] is None


def test_scoped_limits_require_explicit_owner(scopes, tmp_path):
    from device.scope_state import limits_path, scope_key

    for scope in scopes:
        scope.pop("use_shared_limits")
    shared = tmp_path / "plant_limits.json"
    shared.write_text("{}")
    with pytest.raises(ValueError, match="Missing travel limits"):
        limits_path(shared, 1)
    scopes[0]["use_shared_limits"] = True
    assert limits_path(shared, 1) == shared
    own = shared.with_stem(f"plant_limits.{scope_key(1)}")
    own.write_text("{}")
    assert limits_path(shared, 1) == own
    with pytest.raises(ValueError, match="Missing travel limits"):
        limits_path(shared, 2)


def test_observer_uses_runtime_site_without_cross_mount_leak(scopes, monkeypatch):
    from device.scope_state import observer_site
    from device import telescope
    from astropy.coordinates import EarthLocation

    frame = EarthLocation.from_geodetic(-117, 47, 234)
    monkeypatch.setattr(
        telescope, "seestar_dev", {1: SimpleNamespace(site_altaz_frame=frame)}
    )
    scopes[1].update(init_lat=46, init_long=-116, init_alt=456)
    assert observer_site(1).alt_m == pytest.approx(234)
    assert observer_site(2).lat_deg == 46
    assert observer_site(2).alt_m == 456


def test_managed_manual_jog_checks_travel_at_night(scopes, monkeypatch):
    dev = _device()
    dev._motion.require_monitor = True
    monkeypatch.setattr(ss, "compute_sun_altaz", lambda **kw: (100, -20))
    sent = []

    def send(payload):
        if payload["method"] == "scope_get_horiz_coord":
            return {"result": [84, 0]}
        sent.append(payload)
        return {"result": 0}

    dev.send_message_param_sync = send
    assert not dev.move_scope(90, 600, 3)
    assert not sent
    assert dev.move_scope(270, 600, 3)


def test_manual_jog_checks_actual_encoder_azimuth_after_homing(scopes, monkeypatch):
    dev = _device()
    dev._motion.require_monitor = True
    monkeypatch.setattr(
        live_tracker,
        "load_session_mount_frame",
        lambda *args, **kwargs: MountFrame.from_identity_enu(),
    )
    tracker = CumulativeAzTracker()
    tracker.reset(cum_az_deg=80, wrapped_az_deg=0)
    monkeypatch.setattr(CumulativeAzTracker, "for_telescope", lambda *a, **k: tracker)
    dev.send_message_param_sync = (
        lambda msg: {"result": [30, 0]}
        if msg["method"] == "scope_get_horiz_coord"
        else {"result": 0}
    )
    assert not dev.move_scope(0, 100, 1)
