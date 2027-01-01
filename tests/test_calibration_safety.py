"""Deterministic calibration safety regressions at the streaming boundary."""

import pytest

from device import calibrate_motion as cm
from device import streaming_controller as sc
from tests.fakes.fake_mount import (
    ClockEvent,
    FakeClock,
    FakeMountClient,
    RecordingMount,
)


@pytest.fixture
def streaming(monkeypatch, tmp_path):
    clock = FakeClock()
    mount = RecordingMount(FakeMountClient(time_fn=clock.time))
    mount.set_position(10.0, 20.0)
    monkeypatch.setattr(cm, "time", clock)
    monkeypatch.setattr(sc, "time", clock)
    monkeypatch.setattr(sc, "_is_sun_safe", lambda *_args, **_kw: (True, ""))
    monkeypatch.setattr("device.plant_limits._STATE_JSON", tmp_path / "state.json")
    return clock, mount


def test_dropped_keyup_expires_and_discards_even_renewed_jog(streaming):
    clock, mount = streaming
    provider = cm.StaticReferenceProvider(3.0, 4.0)
    key, _ = provider.jog_cursor()
    assert provider.set_jog(4, 0, cursor=(key, 1))
    clock.sleep(0.5)
    assert provider.set_jog(4, 0, cursor=(key, 2))
    assert provider.get_target() == (5.0, 4.0)
    result = sc.track(
        mount,
        provider,
        lease_expired=provider.lease_expired,
        stop_signal=ClockEvent(clock),
        max_duration_s=60,
    )
    assert result.exit_reason == "jog_expired"
    assert result.elapsed_s == cm.JOG_LEASE_S
    assert mount.commands[0][0] > 0
    assert mount.commands[-1] == (0, 0, 1)
    clock.sleep(60)
    assert provider.get_jog() == (0, 0)
    assert provider.get_target() == (3, 4)
    assert not provider.set_jog(4, 0, cursor=(key, 3))


def test_lease_checked_after_slow_safety_check(streaming, monkeypatch):
    clock, mount = streaming
    provider = cm.StaticReferenceProvider()
    provider.set_jog(4, 0)

    def pause(*_args, **_kwargs):
        clock.sleep(2.0)
        return True, ""

    monkeypatch.setattr(sc, "_is_sun_safe", pause)
    result = sc.track(
        mount,
        provider,
        lease_expired=provider.lease_expired,
        stop_signal=ClockEvent(clock),
        max_duration_s=60,
    )
    assert result.exit_reason == "jog_expired"
    assert mount.commands == [(0, 0, 1)]


def test_lease_ignores_wall_clock_changes(streaming, monkeypatch):
    clock, _ = streaming
    provider = cm.StaticReferenceProvider()
    provider.set_jog(4, 0)
    clock.sleep(0.25)
    monkeypatch.setattr(clock, "time", lambda: clock.monotonic() + 3600)
    assert provider.get_target() == (1.0, 0.0)
    assert provider.sample(clock.time() + 60).az_cum_deg <= 4.0
    monkeypatch.setattr(clock, "time", lambda: clock.monotonic() - 3600)
    clock.sleep(cm.JOG_LEASE_S)
    assert provider.sample(clock.time()).v_az_degs == 0
    assert provider.get_target() == (0, 0)


def test_streaming_stop_rejection_is_an_error(streaming, monkeypatch):
    clock, mount = streaming
    original = mount.method_sync

    def reject_stop(method, params=None):
        if method == "scope_speed_move" and params["speed"] == 0:
            return {"error": {"code": 203}}
        return original(method, params)

    monkeypatch.setattr(mount, "method_sync", reject_stop)
    event = ClockEvent(clock)
    result = sc.track(
        mount,
        cm.StaticReferenceProvider(),
        stop_signal=event,
        tick_callback=lambda _tick: event.set(),
    )
    assert not result.ok
    assert result.exit_reason == "mount_error"
    assert any("stop" in err and "203" in err for err in result.errors)


@pytest.mark.parametrize("cum", [10, 369.42])
def test_nudge_between_tick_and_delegation_preserves_anchor(streaming, tmp_path, cum):
    from device.plant_limits import CumulativeAzTracker
    from device.rotation_calibration import CalibrationSession
    from scripts.trajectory.faa_dof import HYPERION_06_000301
    from scripts.trajectory.observer import build_site

    clock, mount = streaming
    event = ClockEvent(clock)
    motion = cm.CalibrateMotionSession(99, log_dir=tmp_path)

    def on_tick(tick):
        motion._on_tick(tick)
        event.set()

    tracker = CumulativeAzTracker()
    tracker.reset(cum_az_deg=cum, wrapped_az_deg=10)
    result = sc.track(
        mount,
        motion.provider,
        stop_signal=event,
        tick_callback=on_tick,
        dry_run=True,
        az_tracker=tracker,
    )
    assert result.ok
    motion.nudge_target(2.0, -1.0)
    assert motion.get_target() == (2.0, -1.0)
    session = CalibrationSession(
        99,
        site=build_site(lat_deg=33.96, lon_deg=-118.45, alt_m=2),
        targets=[(HYPERION_06_000301, 30, 40, 1000)],
        out_path=tmp_path / "calibration.json",
    )
    # The encoder is at (10, 20) regardless of cable datum and nudges.
    assert session._delegate_provider_target(motion, 30, 40) == pytest.approx(
        (20, 20, cum + 20)
    )


def test_writer_rechecks_sample_without_manager_or_provider_lock(
    streaming, monkeypatch, tmp_path
):
    clock, _ = streaming
    session = cm.CalibrateMotionSession(99, log_dir=tmp_path)
    monkeypatch.setattr(cm, "_MANAGER", None)
    monkeypatch.setitem(cm._ACTIVE_MOTION, 99, session)
    assert cm.calibration_jog_permitted(98)
    session.set_jog(4, 0)
    session.provider.sample(clock.time())
    with session._lock, session.provider._lock:
        assert cm.calibration_jog_permitted(99)
    assert cm._MANAGER is None
    session.freeze_jog()
    assert not cm.calibration_jog_permitted(99)
    session.set_jog(4, 0)
    session.provider.sample(clock.time())
    clock.sleep(cm.JOG_LEASE_S)
    # No other provider reads or tick callbacks since the simulated stall.
    assert not cm.calibration_jog_permitted(99)
    assert cm.calibration_jog_permitted(98)


def test_writer_rejects_cancelled_session_while_tick_is_blocked(
    streaming, monkeypatch, tmp_path
):
    clock, _ = streaming
    session = cm.CalibrateMotionSession(99, log_dir=tmp_path)
    monkeypatch.setitem(cm._ACTIVE_MOTION, 99, session)
    session.set_jog(4, 0)
    session.provider.sample(clock.time())
    assert cm.calibration_jog_permitted(99)
    session.stop()
    assert not cm.calibration_jog_permitted(99)


def test_freeze_during_preflight_discards_inflight_jog(streaming, monkeypatch):
    clock, mount = streaming
    provider = cm.StaticReferenceProvider()
    provider.set_jog(4, 0)
    event = ClockEvent(clock)
    frozen = False

    def release_key(*_args, **_kwargs):
        nonlocal frozen
        if not frozen:
            provider.freeze_jog()
            frozen = True
        return True, ""

    monkeypatch.setattr(sc, "_is_sun_safe", release_key)
    result = sc.track(
        mount,
        provider,
        lease_expired=provider.lease_expired,
        sample_current=provider.sample_current,
        stop_signal=event,
        tick_callback=lambda tick: event.set(),
        latency_s=0.0,
        max_duration_s=5,
    )
    assert result.ok
    assert mount.commands == [(0, 0, 1)]


@pytest.mark.parametrize(
    "rates, reason", [((4, 0), "cable_wrap"), ((0, 4), "elevation_limit")]
)
def test_reject_command_that_could_reach_limit_before_expiry(streaming, rates, reason):
    from device.plant_limits import AzimuthLimits

    clock, mount = streaming
    provider = cm.StaticReferenceProvider()
    provider.set_jog(*rates)
    limits = AzimuthLimits(-450, 26, el_usable_up_deg=21)
    result = sc.track(
        mount,
        provider,
        az_limits=limits,
        stop_signal=ClockEvent(clock),
        lease_expired=provider.lease_expired,
        max_duration_s=5,
    )
    assert result.exit_reason == reason
    assert mount.commands == [(0, 0, 1)]
