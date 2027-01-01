"""Streaming motion guard and tracking metric checks with no hardware."""

from dataclasses import replace

import pytest

from device import streaming_controller as sc
from device import sun_safety as ss
from device.plant_limits import CumulativeAzTracker
from device.reference_provider import ReferenceSample
from device.target_frame import MountFrame
from tests.fakes.fake_mount import (
    ClockEvent,
    FakeClock,
    FakeMountClient,
    RecordingMount,
)


class _Provider:
    is_live = True
    extrapolation_s = 30.0

    def __init__(self, clock):
        self.start = clock.time()
        self.end = self.start + 10
        self.mount_frame = MountFrame.from_identity_enu()
        self.ref = ReferenceSample(0, 0, 46, 0, -4, 0, 0)

    def valid_range(self):
        return self.start - 10, self.end

    def sample(self, t):
        return replace(self.ref, t_unix=t)


@pytest.fixture
def run(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(sc, "time", clock)
    monkeypatch.setattr(ss, "compute_sun_altaz", lambda **kw: (0, -60))
    mount = RecordingMount(FakeMountClient(time_fn=clock.time))
    mount.set_position(0, 46)
    provider = _Provider(clock)
    stop = ClockEvent(clock)

    def run_track(**kw):
        return sc.track(mount, provider, stop_signal=stop, max_duration_s=2, **kw)

    return mount, provider, stop, run_track


def test_track_aborts_projected_solar_crossing_in_rotated_frame(run, monkeypatch):
    mount, provider, _, track = run
    # Both measured and target positions are 31° from the synthetic Sun.
    # The unmodified (948, 270, 1) command would reach 27° separation.
    provider.mount_frame = MountFrame.from_euler_deg(25, 0, 0)
    monkeypatch.setattr(ss, "compute_sun_altaz", lambda **kw: (25, 15))
    result = track()
    assert result.exit_reason == "sun_avoidance"
    assert "command path" in result.errors[0]
    assert mount.commands == [(0, 0, 1)]


def test_track_checks_standalone_elevation_bounds(run):
    mount, _, _, track = run
    result = track(el_min_deg=43)
    assert result.exit_reason == "elevation_limit"
    assert mount.commands == [(0, 0, 1)]


def test_frame_revision_change_aborts_before_motion(run):
    mount, provider, _, track = run

    def moved():
        raise ValueError("observer changed")

    provider.mount_frame = replace(provider.mount_frame, verify_session=moved)
    result = track()
    assert result.exit_reason == "sun_avoidance"
    assert "observer changed" in result.errors[0]
    assert mount.commands == [(0, 0, 1)]


def test_zero_transition_stops_immediately_without_idle_refresh(run):
    mount, provider, stop, track = run

    def on_tick(tick):
        if tick.tick == 0:
            provider.ref = replace(provider.ref, v_el_degs=0)
        else:
            assert mount.commands == [(948, 270, 1), (0, 0, 1)]
            if tick.tick == 2:
                stop.set()

    result = track(tick_callback=on_tick, kp_pos=0)
    assert result.ok
    assert mount.commands == [(948, 270, 1), (0, 0, 1), (0, 0, 1)]


def test_streaming_persistence_failure_reported(run, monkeypatch):
    mount, _, stop, track = run
    tracker = CumulativeAzTracker()

    def no_space():
        raise OSError("disk full")

    monkeypatch.setattr(tracker, "save", no_space)
    result = track(az_tracker=tracker, tick_callback=lambda _: stop.set())
    assert not result.ok
    assert mount.commands[-1] == (0, 0, 1)
    assert "disk full" in result.errors[-1]


@pytest.mark.parametrize("absolute", [False, True])
def test_only_absolute_mode_corrects_acquisition_miss(run, absolute):
    mount, provider, stop, track = run
    mount.set_position(15, 0)
    ticks = []

    def sample(t):
        # A target that has moved on 5° while the pre-slew was running.
        return ReferenceSample(t, 380 + (t - provider.start), 0, 1, 0, 0, 0)

    provider.sample = sample

    def capture(tick):
        ticks.append(tick)
        stop.set()

    result = track(absolute_mode=absolute, tick_callback=capture)
    assert result.ok
    assert ticks[0].anchor_az_deg == pytest.approx(-360 if absolute else -365.4)
    assert ticks[0].err_az_deg == pytest.approx(5.4 if absolute else 0)
    # Error is against the present target, before lead and anchoring.
    assert result.acquisition_error_deg == pytest.approx(5)
    assert result.sky_err_rms == pytest.approx(5)
    assert result.sky_err_peak == pytest.approx(5)


@pytest.mark.parametrize(
    "age,offset,reason",
    [(31, -10, "stall"), (0, 30, "time_offset"), (0, -30, "time_offset")],
)
def test_trim_errors_distinct_from_stale_source(run, age, offset, reason):
    mount, provider, _, track = run
    provider.end = provider.start - age
    result = track(offset_provider=lambda: sc.OffsetSnapshot(time_offset_s=offset))
    assert result.exit_reason == reason
    assert mount.commands == [(0, 0, 1)]


def test_absolute_track_respects_homed_encoder_datum(run, monkeypatch):
    from device.reference_provider import starting_cumulative_azimuth

    mount, provider, stop, track = run
    mount.set_position(0.58, 46)
    provider.ref = replace(provider.ref, az_cum_deg=0.58, v_el_degs=0)
    tracker = CumulativeAzTracker()
    tracker.reset(cum_az_deg=0, wrapped_az_deg=0.58)
    monkeypatch.setattr(tracker, "save", lambda: None)
    assert starting_cumulative_azimuth(
        provider, 0, provider.start, absolute_mode=True, encoder_az=0.58
    ) == pytest.approx(0)
    rays = []

    def observe(az, el, **kw):
        rays.append(az)
        return True, ""

    monkeypatch.setattr(sc, "_is_sun_safe", observe)
    result = track(
        absolute_mode=True, az_tracker=tracker, tick_callback=lambda _: stop.set()
    )
    assert result.ok
    assert result.az_err_rms == pytest.approx(0)
    assert mount.commands == [(0, 0, 1)]
    assert rays[:2] == pytest.approx([0.58, 0.58])


def test_streaming_stops_on_frozen_encoder_timestamp(run, monkeypatch):
    mount, _, _, track = run
    monkeypatch.setattr(sc, "measure_altaz_timed", lambda *args: (46, 0, 32))
    result = track()
    assert result.exit_reason == "mount_error"
    assert "timestamp" in result.errors[-1].lower()
    assert mount.commands[0][0] > 0
    assert mount.commands[-1] == (0, 0, 1)
