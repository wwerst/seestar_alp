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
