"""Exercise controller failure paths using synthetic observations only."""

import math

import pytest

from device import velocity_controller as vc
from tests.fakes.fake_mount import FakeClock, FakeMountClient, RecordingMount


@pytest.fixture
def safe_sun(monkeypatch):
    monkeypatch.setattr("device.sun_safety.is_sun_safe", lambda *a, **kw: (True, ""))


def _move(axis, mount):
    if axis == "az":
        return vc.move_azimuth_to_ff(mount, 10, 0, None, 0)
    if axis == "el":
        return vc.move_elevation_to_ff(mount, 10, 0, None)
    return vc.move_to_ff(mount, 10, 10, 0, 0, None)


@pytest.mark.parametrize("axis", ["az", "el", "both"])
@pytest.mark.parametrize("bad", [43, 41, math.nan, math.inf, 4000, None])
def test_bad_firmware_clock_stops_every_mover(monkeypatch, safe_sun, axis, bad):
    clock = FakeClock()
    monkeypatch.setattr(vc, "time", clock)
    mount = RecordingMount(FakeMountClient(time_fn=clock.time))
    orig = mount.method_sync
    timestamps = iter([42, 43])

    def rpc(method, params=None):
        reply = orig(method, params)
        if method == "scope_get_horiz_coord":
            reply["Timestamp"] = next(timestamps, bad)
        return reply

    monkeypatch.setattr(mount, "method_sync", rpc)
    with pytest.raises(vc.MotionCommandError, match="firmware timestamp"):
        _move(axis, mount)
    assert mount.commands[0][0] > 0
    assert mount.commands[-1] == (0, 0, 1)
    assert clock.now < 1_000_004


@pytest.mark.parametrize("axis", ["az", "el", "both"])
def test_stalled_read_cannot_refresh_after_deadline(monkeypatch, safe_sun, axis):
    clock = FakeClock()
    monkeypatch.setattr(vc, "time", clock)
    mount = RecordingMount(FakeMountClient(time_fn=clock.time))
    orig = mount.method_sync

    def rpc(method, params=None):
        reply = orig(method, params)
        if method == "scope_get_horiz_coord":
            reply.pop("Timestamp")
            if len(mount.commands) == 2:
                clock.sleep(20)
        return reply

    monkeypatch.setattr(mount, "method_sync", rpc)
    with pytest.raises(vc.MotionCommandError, match="monotonic deadline"):
        _move(axis, mount)
    assert len(mount.commands) == 3
    assert mount.commands[-1] == (0, 0, 1)


@pytest.mark.parametrize("axis", ["az", "el", "both"])
def test_finite_command_checks_interior_of_sweep(monkeypatch, axis):
    from device import sun_safety as ss

    clock = FakeClock()
    monkeypatch.setattr(vc, "time", clock)
    mount = RecordingMount(FakeMountClient(time_fn=clock.time))
    checked = []

    def narrow_cone(az, el, **options):
        checked.append((az, el))
        return not 6 < max(az, el) < 7, "synthetic exclusion"

    monkeypatch.setattr(ss, "is_sun_safe", narrow_cone)
    with pytest.raises(vc.MotionCommandError, match="synthetic exclusion"):
        _move(axis, mount)
    assert len(checked) > 2
    assert not any(speed for speed, _, _ in mount.commands)
    assert mount.commands[-1] == (0, 0, 1)


def test_expiry_guard_covers_grazing_between_samples(monkeypatch):
    from device import sun_safety as ss

    # A 0.02° cone centred between two samples on a pure azimuth move.
    monkeypatch.setattr(ss, "compute_sun_altaz", lambda **kw: (0.22, 0))
    reason, _ = ss.check_command_path(
        0,
        0,
        0,
        237,
        1,
        options=dict(lat_deg=35, lon_deg=-118, min_separation_deg=0.02),
    )
    assert reason == "sun_avoidance"


def test_measurement_age_and_braking_count_toward_cable_limit():
    from device import sun_safety as ss
    from device.plant_limits import AzimuthLimits

    limits = AzimuthLimits(-450, 450)
    assert ss.check_command_path(433, 20, 0, 237, 1, limits=limits)[0] is None
    reason, _ = ss.check_command_path(
        433, 20, 0, 237, 1, limits=limits, previous_rate=1, age_s=0.5
    )
    assert reason == "cable_wrap"
