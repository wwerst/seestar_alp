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
