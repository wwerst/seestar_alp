"""Exercise controller failure paths using synthetic observations only."""

import math

import pytest

from device import velocity_controller as vc
from tests.fakes.fake_mount import FakeClock, FakeMountClient, RecordingMount


def _move(axis, mount):
    if axis == "az":
        return vc.move_azimuth_to_ff(mount, 10, 0, None, 0)
    if axis == "el":
        return vc.move_elevation_to_ff(mount, 10, 0, None)
    return vc.move_to_ff(mount, 10, 10, 0, 0, None)


@pytest.mark.parametrize("axis", ["az", "el", "both"])
@pytest.mark.parametrize("bad", [43, 41, math.nan, math.inf, 4000, None])
def test_bad_firmware_clock_stops_every_mover(monkeypatch, axis, bad):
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
def test_stalled_read_cannot_refresh_after_deadline(monkeypatch, axis):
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
