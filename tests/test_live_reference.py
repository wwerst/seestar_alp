"""Offline motion/frame regressions using exact synthetic directions."""

import numpy as np
import pytest

from device.live_tracker import LiveADSBProvider, _LiveBuffer
from device.target_frame import MountFrame
from scripts.trajectory.observer import build_site


def _push(buffer, frame, t, az):
    a = np.radians(az)
    enu = np.array([10000 * np.sin(a), 10000 * np.cos(a), 5000])
    buffer.append(t, frame.site.ecef_xyz + frame.site.enu_rotation.T @ enu)


@pytest.fixture
def frame():
    return MountFrame.from_identity_enu(build_site(lat_deg=35, lon_deg=-118, alt_m=10))


@pytest.mark.parametrize("times", [[0, 5, 10, 15, 20, 25], [0, 1, 4, 14, 22, 25]])
def test_live_constant_rate_at_tail(frame, times):
    buf = _LiveBuffer("abcd11", "TEST")
    for t in times:
        _push(buf, frame, t, 10 + t)
    provider = LiveADSBProvider(buf, frame, extrapolation_s=30)
    for t in [-5, *times, 30]:
        sample = provider.sample(t)
        assert not sample.stale
        assert sample.az_cum_deg == pytest.approx(10 + t)
        assert sample.v_az_degs == pytest.approx(1)
        assert sample.a_az_degs2 == pytest.approx(0, abs=1e-9)


def test_live_constant_velocity_extrapolation_has_no_acceleration(frame):
    buf = _LiveBuffer("abcd11", "TEST")
    for t in range(6):
        _push(buf, frame, t, 10 + 6 * t - t**2 / 2)
    provider = LiveADSBProvider(buf, frame)
    last = provider.sample(5)
    assert last.a_az_degs2 < 0
    next_point = provider.sample(6)
    assert next_point.az_cum_deg == pytest.approx(last.az_cum_deg + last.v_az_degs)
    assert next_point.a_az_degs2 == next_point.a_el_degs2 == 0.0


@pytest.mark.parametrize("start, step", [(358.5, 1), (1.5, -1)])
def test_live_north_crossing_survives_window_eviction(frame, start, step):
    buf = _LiveBuffer("abcd11", "TEST", maxlen=4)
    for t in range(4):
        _push(buf, frame, t, start + step * t)
    provider = LiveADSBProvider(buf, frame, rebuild_s=0)
    for t in range(4, 10):
        _push(buf, frame, t, start + step * t)
        assert provider.sample(t).az_cum_deg == pytest.approx(start + step * t)
        assert provider.sample(t + 1).v_az_degs == pytest.approx(step)
    for t in range(10, 14):
        _push(buf, frame, t, start + step * t)
    with pytest.raises(ValueError, match="azimuth"):
        provider.sample(13)


def test_rotation_matrix_matches_all_axes_and_inverse():
    from device.target_frame import mount_rotation

    a, h = np.radians([40, 17])
    ray = [np.sin(a) * np.cos(h), np.cos(a) * np.cos(h), np.sin(h)]
    rotation = mount_rotation(25, -8, 14)
    east, north, up = rotation @ ray
    assert np.degrees(np.arctan2(east, north)) == pytest.approx(16.284277, abs=1e-6)
    assert np.degrees(np.arcsin(up)) == pytest.approx(5.526719, abs=1e-6)
    np.testing.assert_allclose(rotation.T @ rotation @ ray, ray)


@pytest.fixture
def scoped_sites(tmp_path, monkeypatch):
    import device.live_tracker as lt
    from device.config import Config
    from device.scope_state import scope_path

    devices = [
        dict(device_num=41, ip_address="a", init_lat=35, init_long=-118),
        dict(device_num=42, ip_address="b", init_lat=42, init_long=-110),
    ]
    monkeypatch.setattr(Config, "seestars", devices)
    monkeypatch.setattr(lt, "_CATALOGS", {})
    monkeypatch.setattr(lt, "_CAL_PATH", tmp_path / "calibration.json")
    return devices, scope_path(lt._CAL_PATH, 41)


def test_calibration_reload_or_site_change_invalidates_live_frame(scoped_sites):
    import json
    from device.live_tracker import load_session_mount_frame

    devices, path = scoped_sites
    initial = load_session_mount_frame(41)
    assert not initial.calibrated
    assert initial.site.lat_deg == 35
    initial.check_current()
    path.write_text(
        json.dumps(
            dict(
                yaw_offset_deg=0,
                observer=dict(lat_deg=35, lon_deg=-118, alt_m=147),
            )
        )
    )
    with pytest.raises(ValueError, match="changed"):
        initial.check_current()
    calibrated = load_session_mount_frame(41)
    assert calibrated.calibrated
    assert calibrated.site.alt_m == 147
    calibrated.check_current()
    devices[0]["init_alt"] = 20
    with pytest.raises(ValueError, match="recalibrate"):
        load_session_mount_frame(41)
    devices[0].pop("init_alt")
    devices[0]["init_lat"] = 36
    with pytest.raises(ValueError, match="changed"):
        calibrated.check_current()
    with pytest.raises(ValueError, match="recalibrate"):
        load_session_mount_frame(41)


def test_catalog_polls_scoped_site_and_restarts_after_relocation(
    scoped_sites, monkeypatch
):
    import device.live_tracker as lt

    devices, _ = scoped_sites
    polls = []
    monkeypatch.setattr(
        lt,
        "poll_once_adsbfi",
        lambda session, lat, lon, **kw: polls.append((lat, lon)) or [],
    )
    first = lt.get_catalog(41)
    assert first is lt.get_catalog("41")
    first._poll_once()
    lt.get_catalog(42)._poll_once()
    devices[0]["init_lat"] = 36
    lt.get_catalog(41)._poll_once()
    assert first._live_stop.is_set()
    assert polls == [(35, -118), (42, -110), (36, -118)]


@pytest.mark.parametrize(
    "data",
    [
        dict(yaw_offset_deg=float("nan")),
        dict(yaw_offset_deg=0, pitch_offset_deg=float("inf")),
        dict(yaw_offset_deg=0, origin_offset_ecef_m=[0, 1]),
        dict(yaw_offset_deg=0, origin_offset_ecef_m=[0, 1, float("nan")]),
    ],
)
def test_invalid_rotation_file_is_rejected(data):
    with pytest.raises(ValueError):
        MountFrame.from_calibration_data(data)


class _Aircraft:
    is_live = True
    extrapolation_s = 30.0

    def __init__(self, frame, az=30, rate=1, end=100):
        self.mount_frame = frame
        self.az = az
        self.rate = rate
        self.end = end

    def valid_range(self):
        return min(90.0, self.end - 10), self.end

    def sample(self, t):
        from device.reference_provider import ReferenceSample

        return ReferenceSample(
            t, self.az + self.rate * (t - 100), 40, self.rate, 0, 0, 0
        )


def _session(monkeypatch, tmp_path, provider, auto_slew=True):
    from types import SimpleNamespace
    import device.live_tracker as lt

    monkeypatch.setattr(lt, "time", SimpleNamespace(time=lambda: 100.0))
    return lt.LiveTrackSession(
        41,
        "live",
        "test",
        "test",
        provider,
        lt.AtomicOffsets(),
        log_dir=tmp_path,
        auto_slew=auto_slew,
    )


def test_intercept_solves_lead_with_motion_and_handoff(monkeypatch, tmp_path, frame):
    from device.trajectory import scurve_profile_2d

    session = _session(monkeypatch, tmp_path, _Aircraft(frame))
    intercept = session._preslew_reference(0, 40)
    assert intercept is not None
    assert intercept.az_cum_deg > 40  # a five-second intercept would be only 35°
    plan, _ = scurve_profile_2d(0, 40, intercept.az_cum_deg, 40, 5, 4, 12)
    assert intercept.t_unix == pytest.approx(100 + plan.total_duration + 2.4, abs=0.05)


def test_early_intercept_ok_but_arrival_is_stale(monkeypatch, tmp_path, frame):
    session = _session(monkeypatch, tmp_path, _Aircraft(frame, end=76))
    assert session._preslew_reference() is not None
    assert session._preslew_reference(0, 40) is None
    assert session.status().exit_reason == "pre_slew_failed"


def test_offset_rejects_past_and_future_trim_atomically(monkeypatch, tmp_path, frame):
    session = _session(monkeypatch, tmp_path, _Aircraft(frame))
    previous = session.set_offsets(time_offset_s=2.0)
    for trim in (30, -15):
        with pytest.raises(ValueError, match="available reference"):
            session.set_offsets(time_offset_s=trim, az_bias_deg=1.0)
        assert session.offsets.get() == previous


@pytest.mark.parametrize(
    "calibrated, auto_slew", [(True, True), (False, True), (True, False)]
)
def test_auto_engagement_only_uses_absolute_mode_with_calibration(
    monkeypatch, tmp_path, frame, calibrated, auto_slew
):
    from dataclasses import replace
    from types import SimpleNamespace
    import device.live_tracker as lt
    from tests.fakes.fake_mount import FakeMountClient

    provider = _Aircraft(replace(frame, calibrated=calibrated))
    session = lt.LiveTrackSession(
        141,
        "live",
        "test",
        "test",
        provider,
        lt.AtomicOffsets(),
        log_dir=tmp_path,
        auto_slew=auto_slew,
        dry_run=True,
    )
    calls = []
    monkeypatch.setattr(lt, "get_mount_client", lambda *a, **kw: FakeMountClient())

    def track(*args, **kw):
        calls.append(kw["absolute_mode"])
        return SimpleNamespace(
            exit_reason="end_of_track", errors=[], acquisition_error_deg=2.1
        )

    monkeypatch.setattr(lt, "track", track)
    session._run()
    assert calls == [calibrated and auto_slew]
    assert session.status().acquisition_error_deg == 2.1


def test_missing_startup_encoder_cannot_replace_turn(monkeypatch, tmp_path, frame):
    import device.live_tracker as lt
    from tests.fakes.fake_mount import FakeMountClient

    session = lt.LiveTrackSession(
        140,
        "live",
        "test",
        "test",
        _Aircraft(frame),
        lt.AtomicOffsets(),
        log_dir=tmp_path,
    )
    monkeypatch.setattr(lt, "get_mount_client", lambda *a, **kw: FakeMountClient())

    def fail(*args, **kw):
        raise ValueError("invalid reading")

    monkeypatch.setattr(lt, "measure_altaz_timed", fail)
    monkeypatch.setattr(
        lt.CumulativeAzTracker,
        "for_telescope",
        lambda *args, **kwargs: pytest.fail("cable state accessed"),
    )
    session._run()
    assert session.status().exit_reason == "cable_wrap_unverified"
    assert "invalid reading" in session.status().errors[-1]


def test_starting_turn_differs_between_absolute_and_relative(frame):
    from device.reference_provider import starting_cumulative_azimuth

    provider = _Aircraft(frame)
    # Head az 20, query az 30, encoder 385. A 5° acquisition miss should
    # survive only in the calibrated preflight, on the correct turn.
    assert starting_cumulative_azimuth(provider, 385, 100, absolute_mode=True) == 380
    assert starting_cumulative_azimuth(provider, 385, 100, absolute_mode=False) == 375


def test_cli_uses_device_site_limits_and_motion_session(
    scoped_sites, monkeypatch, tmp_path
):
    import json
    from contextlib import contextmanager
    from types import SimpleNamespace

    from device import plant_limits
    from device.scope_state import scope_path
    from scripts.trajectory import track as cli

    _, path = scoped_sites
    path.write_text(json.dumps(dict(yaw_offset_deg=0)))
    monkeypatch.setattr(plant_limits, "_LIMITS_JSON", str(tmp_path / "limits.json"))
    monkeypatch.setattr(plant_limits, "_STATE_JSON", str(tmp_path / "state.json"))
    limits_path = scope_path(plant_limits._LIMITS_JSON, 41)
    limits_path.write_text(
        json.dumps(dict(ccw_hard_stop_cum_deg=-130, cw_hard_stop_cum_deg=130))
    )
    expected_state = scope_path(plant_limits._STATE_JSON, 41)

    @contextmanager
    def motion_session(client, enabled):
        assert enabled and client.device == 41
        actions.append("begin")
        try:
            yield
        finally:
            actions.append("end")

    def provider(path, frame):
        p = _Aircraft(frame)
        p.header = {}
        return p

    def track(client, p, **options):
        assert p.mount_frame.site.lat_deg == 35
        assert options["absolute_mode"]
        assert options["az_limits"].cw_hard_stop_cum_deg == 130
        assert options["az_tracker"]._path == str(expected_state)
        actions.append("track")
        return SimpleNamespace(
            ok=True,
            ticks=1,
            elapsed_s=0.5,
            exit_reason="end_of_track",
            errors=[],
            az_err_rms=0,
            az_err_peak=0,
            el_err_rms=0,
            el_err_peak=0,
            sat_az_ticks=0,
            sat_el_ticks=0,
            acquisition_error_deg=None,
        )

    actions = []
    monkeypatch.setattr(
        cli,
        "time",
        SimpleNamespace(
            time=lambda: 100.0, strftime=lambda *a: "", localtime=lambda *a: 0
        ),
    )
    monkeypatch.setattr(cli, "motion_session", motion_session)
    monkeypatch.setattr(cli, "JsonlECEFProvider", provider)
    monkeypatch.setattr(cli, "measure_altaz_timed", lambda cli, loc: (40, 30, 100))
    monkeypatch.setattr(cli, "track", track)
    # The fake provider uses an existing path, never accesses the network.
    assert (
        cli.main([str(path), "--device", "41", "--absolute", "--no-position-log"]) == 0
    )
    assert actions == ["begin", "track", "end"]
