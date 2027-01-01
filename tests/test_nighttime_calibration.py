"""Tests for nighttime calibration (plate-solve workflow).

The session uses a background thread for the solver call. To keep tests
deterministic without timing dependencies, the FakePlateSolver returns
canned ``SolveResult`` values keyed by image path; the session's solve
worker is a daemon thread, so we wait briefly with a short polling loop
before asserting on status.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from device.nighttime_calibration import (
    MIN_SIGHTINGS_FOR_APPLY,
    NighttimeCalibrationManager,
    NighttimeCalibrationSession,
    radec_to_topocentric_azel,
)
from device.plate_solver import (
    FakePlateSolver,
    PlateSolverFailed,
    PlateSolverNotAvailable,
    SeestarPlateSolver,
    SolveResult,
    UnavailablePlateSolver,
    _parse_solve_field_stdout,
    get_default_plate_solver,
)
from device.rotation_calibration import solve_rotation_from_pairs
from scripts.trajectory.observer import build_site


DOCKWEILER = dict(lat_deg=33.9615051, lon_deg=-118.4581361, alt_m=2.0)


def _site():
    return build_site(**DOCKWEILER)


# ---------- PlateSolver layer ---------------------------------------


def test_unavailable_plate_solver_raises():
    s = UnavailablePlateSolver()
    assert not s.is_available()
    with pytest.raises(PlateSolverNotAvailable):
        s.solve(Path("/tmp/whatever"))


def test_fake_plate_solver_canned_results(tmp_path):
    canned = SolveResult(
        ra_deg=80.0,
        dec_deg=-10.0,
        fov_x_deg=1.27,
        fov_y_deg=0.71,
        position_angle_deg=12.0,
        stars_used=42,
    )
    img = tmp_path / "frame.jpg"
    img.write_text("dummy")
    fake = FakePlateSolver({str(img): canned})
    result = fake.solve(img)
    assert result == canned
    assert fake.calls == [img]


def test_fake_plate_solver_failure_raises(tmp_path):
    img = tmp_path / "frame.jpg"
    img.write_text("dummy")
    fake = FakePlateSolver({str(img): None})
    with pytest.raises(PlateSolverFailed):
        fake.solve(img)


def test_solve_field_stdout_parse_valid_centre_and_size():
    """Smoke-test the regex against a representative astrometry.net
    stdout fragment so a future solver-version bump shows up here
    instead of as a silent garbage solve."""
    sample = """
Reading input file 1 of 1: "frame.jpg"...
Field 1: solved with index index-4205-09.fits.
Field 1 solved: matched (10 match(es)) of 50 stars
Field 1: solved with index index-4205-09.fits.
Field center: (RA,Dec) = (80.123, -10.456) deg.
Field size: 1.27 x 0.71 degrees
Field rotation angle: up is 12.5 degrees E of N
"""
    parsed = _parse_solve_field_stdout(sample)
    assert parsed.ra_deg == pytest.approx(80.123)
    assert parsed.dec_deg == pytest.approx(-10.456)
    assert parsed.fov_x_deg == pytest.approx(1.27)
    assert parsed.fov_y_deg == pytest.approx(0.71)
    assert parsed.position_angle_deg == pytest.approx(12.5)
    assert parsed.stars_used == 10


def test_solve_field_stdout_parse_arcminute_units():
    """Solver may emit field size in arcminutes for narrow FOV; parser
    must convert."""
    sample = """
Field center: (RA,Dec) = (10.0, 20.0) deg.
Field size: 76.2 x 42.6 arcminutes
"""
    parsed = _parse_solve_field_stdout(sample)
    # 76.2 arcmin / 60 = 1.27°
    assert parsed.fov_x_deg == pytest.approx(1.27, abs=1e-3)
    assert parsed.fov_y_deg == pytest.approx(0.71, abs=1e-3)


def test_solve_field_stdout_parse_missing_centre_raises():
    with pytest.raises(PlateSolverFailed):
        _parse_solve_field_stdout("Field 1 unsolved.")


def test_get_default_plate_solver_returns_unavailable_without_solve_field(monkeypatch):
    import device.plate_solver as ps

    monkeypatch.setattr(ps.shutil, "which", lambda *a, **kw: None)
    s = ps.get_default_plate_solver()
    assert isinstance(s, UnavailablePlateSolver)


def test_get_default_plate_solver_prefers_seestar_when_runner_provided(monkeypatch):
    """Even when ``solve-field`` is on PATH, if the caller passes a
    telescope id and an action runner the factory returns the
    firmware-onboard backend so calibration sessions don't need
    astrometry.net installed."""
    import device.plate_solver as ps

    monkeypatch.setattr(ps.shutil, "which", lambda *a, **kw: "/fake/solve-field")
    s = ps.get_default_plate_solver(telescope_id=1, action_runner=lambda *a, **kw: None)
    assert isinstance(s, SeestarPlateSolver)
    assert s.kind == "seestar"


# ---------- SeestarPlateSolver ----------------------------------------


def test_seestar_plate_solver_parses_firmware_response():
    """Firmware reports RA in **hours** and Dec in **degrees**; the
    solver wraps everything in an Alpaca ``Value`` envelope. We must
    convert RA to degrees so the rotation solver downstream gets
    consistent units with the ``solve-field`` backend."""
    captured = {}

    def fake_runner(action, dev_num, params):
        captured["action"] = action
        captured["dev_num"] = dev_num
        captured["params"] = params
        return {
            "Value": {
                "ra_dec": [12.0, 30.0],  # 12h = 180°, 30°
                "fov": [1.27, 0.71],
                "angle": -177.79,
                "star_number": 1267,
                "duration_ms": 13223,
            },
            "ErrorNumber": 0,
            "ErrorMessage": "",
        }

    solver = SeestarPlateSolver(fake_runner, telescope_id=7, timeout_s=10.0)
    assert solver.is_available()
    result = solver.solve()  # no image_path
    assert captured == {
        "action": "start_solve_sync",
        "dev_num": 7,
        "params": {"timeout_s": 10.0},
    }
    assert result.ra_deg == pytest.approx(180.0)  # 12h × 15
    assert result.dec_deg == pytest.approx(30.0)
    assert result.fov_x_deg == pytest.approx(1.27)
    assert result.fov_y_deg == pytest.approx(0.71)
    assert result.position_angle_deg == pytest.approx(-177.79)
    assert result.stars_used == 1267


def test_seestar_plate_solver_handles_alpaca_error_envelope():
    """Non-zero ``ErrorNumber`` (e.g. firmware ``fail`` event or
    ``request_plate_solve_sync`` timeout surfaced via
    DevDriverException) should raise ``PlateSolverFailed`` with the
    error text propagated."""

    def fake_runner(action, dev_num, params):
        return {
            "ErrorNumber": 0x500,
            "ErrorMessage": "plate solve failed: code 251",
        }

    solver = SeestarPlateSolver(fake_runner, telescope_id=1)
    with pytest.raises(PlateSolverFailed, match="device error"):
        solver.solve()


def test_seestar_plate_solver_handles_unreachable_device():
    """``do_action_device`` returns ``None`` when the Alpaca driver
    refuses the request (e.g. scope offline). The solver must surface
    that as a clear failure rather than crashing on attribute access."""

    def fake_runner(action, dev_num, params):
        return None

    solver = SeestarPlateSolver(fake_runner, telescope_id=1)
    with pytest.raises(PlateSolverFailed, match="no response"):
        solver.solve()


def test_seestar_plate_solver_rejects_malformed_payload():
    def fake_runner(action, dev_num, params):
        return {"Value": {"unrelated": True}}

    solver = SeestarPlateSolver(fake_runner, telescope_id=1)
    with pytest.raises(PlateSolverFailed, match="missing ra_dec"):
        solver.solve()


def test_seestar_plate_solver_propagates_runner_exception():
    """If the action runner itself raises (network blip, JSON parse
    error), the solver should wrap it as ``PlateSolverFailed`` so the
    nighttime session records a failure for that sighting rather than
    aborting the whole run."""

    def fake_runner(action, dev_num, params):
        raise ConnectionError("boom")

    solver = SeestarPlateSolver(fake_runner, telescope_id=1)
    with pytest.raises(PlateSolverFailed, match="boom"):
        solver.solve()


def test_session_capture_sighting_works_without_image_path(tmp_path):
    """The Seestar onboard solver doesn't take an image path. The
    session must accept an omitted ``image_path`` and still record
    the sighting using whatever the solver returns."""
    import device.nighttime_calibration as nc

    # Skip astropy by short-circuiting the topocentric conversion.
    nc_radec = nc.radec_to_topocentric_azel
    try:
        nc.radec_to_topocentric_azel = lambda ra, dec, t, site: (ra, dec)
        canned = SolveResult(
            ra_deg=180.0,
            dec_deg=30.0,
            fov_x_deg=1.27,
            fov_y_deg=0.71,
            position_angle_deg=0.0,
        )
        # ``""`` is the FakePlateSolver sentinel for no image path.
        fake = FakePlateSolver({"": canned})
        session = _make_session(tmp_path, fake)
        session.capture_sighting(
            encoder_az_deg=180.0, encoder_el_deg=40.0
        )  # no image_path
        assert _wait_for(lambda: session.status().pending is None, timeout_s=5.0)
        st = session.status()
        assert st.n_accepted == 1
        assert st.sightings[0]["image_path"] == ""
    finally:
        nc.radec_to_topocentric_azel = nc_radec


def test_session_capture_requires_encoder_position(tmp_path):
    """Forgetting to pass ``encoder_az_deg`` / ``encoder_el_deg`` must
    raise a clear ValueError, not yield a confusing altitude-floor
    error from a silent ``0.0`` default."""
    session = _make_session(tmp_path, FakePlateSolver())
    with pytest.raises(ValueError, match="required"):
        session.capture_sighting(image_path=tmp_path / "img.jpg")
    with pytest.raises(ValueError, match="required"):
        session.capture_sighting(image_path=tmp_path / "img.jpg", encoder_az_deg=180.0)
    with pytest.raises(ValueError, match="required"):
        session.capture_sighting(image_path=tmp_path / "img.jpg", encoder_el_deg=40.0)


def test_solve_field_solver_requires_image_path():
    """``solve-field`` backend must reject a missing path with a clear
    error rather than running the binary on an empty argument."""
    from device.plate_solver import SolveFieldPlateSolver

    sf = SolveFieldPlateSolver(binary_path="/usr/bin/solve-field")
    with pytest.raises(PlateSolverFailed, match="requires an on-disk image"):
        sf.solve(None)


def test_get_default_plate_solver_no_args_keeps_legacy_behaviour(monkeypatch):
    """Calling ``get_default_plate_solver()`` with no args (the
    legacy unified-calibration call site) should still fall back to
    ``solve-field`` when present, preserving compatibility."""
    import device.plate_solver as ps

    monkeypatch.setattr(ps.shutil, "which", lambda *a, **kw: "/fake/solve-field")
    s = get_default_plate_solver()
    assert s.kind == "solve-field"


# ---------- solve_rotation_from_pairs ---------------------------------


def test_solve_rotation_from_pairs_recovers_known_rotation():
    """Generate synthetic sightings under a known rotation and verify
    the solver recovers the same yaw/pitch/roll."""
    # Truth rotation; sightings are synthesised by applying it to
    # randomly-distributed sky positions, then the solver should
    # invert it.
    from device.rotation_calibration import _predict_mount_azel_from_topo

    truth_yaw, truth_pitch, truth_roll = 12.5, -1.2, 0.7
    true_pairs = []
    test_directions = [
        (45.0, 30.0),
        (135.0, 50.0),
        (225.0, 60.0),
        (315.0, 25.0),
    ]
    for true_az, true_el in test_directions:
        enc_az, enc_el = _predict_mount_azel_from_topo(
            truth_yaw, truth_pitch, truth_roll, true_az, true_el
        )
        true_pairs.append((enc_az, enc_el, true_az, true_el))
    sol = solve_rotation_from_pairs(true_pairs)
    assert sol.yaw_deg == pytest.approx(truth_yaw, abs=0.001)
    assert sol.pitch_deg == pytest.approx(truth_pitch, abs=0.001)
    assert sol.roll_deg == pytest.approx(truth_roll, abs=0.001)
    assert sol.residual_rms_deg < 1e-3
    assert len(sol.per_landmark) == 4
    # Per-record dicts use the platesolve schema.
    assert sol.per_landmark[0]["kind"] == "platesolve"


def test_solve_rotation_from_pairs_yaw_only_one_sighting():
    """With one sighting the solver should fit yaw only (auto mode)."""
    from device.rotation_calibration import _predict_mount_azel_from_topo

    enc_az, enc_el = _predict_mount_azel_from_topo(8.0, 0.0, 0.0, 100.0, 30.0)
    sol = solve_rotation_from_pairs([(enc_az, enc_el, 100.0, 30.0)])
    assert sol.yaw_deg == pytest.approx(8.0, abs=0.001)
    assert sol.pitch_deg == 0.0
    assert sol.roll_deg == 0.0


def test_solve_rotation_from_pairs_yaw_only_two_sightings():
    """Regression for the spurious-3-DOF preview bug: with only two
    sightings ``dof='auto'`` must fit yaw only (roll about the line of
    sight is unobservable from two directions), matching
    ``solve_rotation``'s ``MIN_SIGHTINGS_FOR_3DOF`` gate. Fitting full
    3-DOF here reported a spuriously-excellent preview fit at 2 sightings."""
    from device.rotation_calibration import (
        MIN_SIGHTINGS_FOR_3DOF,
        _predict_mount_azel_from_topo,
    )

    assert MIN_SIGHTINGS_FOR_3DOF == 3
    # Synthesize two sightings under a rotation that has real pitch/roll;
    # auto mode must NOT recover them (yaw-only), so they stay at 0.
    truth_yaw, truth_pitch, truth_roll = 9.0, 1.5, -0.8
    pairs = []
    for true_az, true_el in [(80.0, 30.0), (260.0, 40.0)]:
        enc_az, enc_el = _predict_mount_azel_from_topo(
            truth_yaw, truth_pitch, truth_roll, true_az, true_el
        )
        pairs.append((enc_az, enc_el, true_az, true_el))
    sol = solve_rotation_from_pairs(pairs)  # dof='auto'
    assert sol.pitch_deg == 0.0
    assert sol.roll_deg == 0.0
    # The explicit dof='full' override still fits 3-DOF from two sightings.
    sol_full = solve_rotation_from_pairs(pairs, dof="full")
    assert not (sol_full.pitch_deg == 0.0 and sol_full.roll_deg == 0.0)


# ---------- NighttimeCalibrationSession --------------------------------


def _wait_for(predicate, timeout_s: float = 5.0, poll_s: float = 0.05):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(poll_s)
    return False


def _make_session(tmp_path, plate_solver):
    return NighttimeCalibrationSession(
        telescope_id=99,
        site=_site(),
        out_path=tmp_path / "mount_calibration.json",
        plate_solver=plate_solver,
    )


def test_session_capture_below_floor_refuses(tmp_path):
    session = _make_session(tmp_path, FakePlateSolver())
    with pytest.raises(ValueError, match="below.*altitude"):
        session.capture_sighting(
            image_path=tmp_path / "img.jpg",
            encoder_az_deg=180.0,
            encoder_el_deg=5.0,
        )


def test_session_capture_above_ceiling_refuses(tmp_path):
    session = _make_session(tmp_path, FakePlateSolver())
    with pytest.raises(ValueError, match="above"):
        session.capture_sighting(
            image_path=tmp_path / "img.jpg",
            encoder_az_deg=180.0,
            encoder_el_deg=85.0,
        )


def test_session_solver_failure_records_in_status(tmp_path, monkeypatch):
    img = tmp_path / "img.jpg"
    img.write_text("dummy")
    fake = FakePlateSolver({str(img): None})  # None → PlateSolverFailed
    session = _make_session(tmp_path, fake)
    session.capture_sighting(img, encoder_az_deg=180.0, encoder_el_deg=40.0)
    assert _wait_for(lambda: session.status().last_failed is not None)
    st = session.status()
    assert st.last_failed["status"] == "fail"
    assert "fake failure" in (st.last_failed["error"] or "")
    assert st.n_accepted == 0


def test_session_solver_returns_bad_fov_records_failure(tmp_path):
    img = tmp_path / "img.jpg"
    img.write_text("dummy")
    bad = SolveResult(
        ra_deg=90.0,
        dec_deg=20.0,
        fov_x_deg=10.0,  # outside [0.5, 3.0]
        fov_y_deg=10.0,
        position_angle_deg=0.0,
    )
    fake = FakePlateSolver({str(img): bad})
    session = _make_session(tmp_path, fake)
    session.capture_sighting(img, encoder_az_deg=180.0, encoder_el_deg=40.0)
    assert _wait_for(lambda: session.status().last_failed is not None)
    st = session.status()
    assert "FOV" in (st.last_failed["error"] or "")
    assert st.n_accepted == 0


def test_session_three_sightings_fit_succeeds(tmp_path, monkeypatch):
    """Build 3 captures with canned plate solves whose true az/el are
    known to invert under a chosen rotation. The session should accept
    all three and produce a fit. We monkey-patch radec_to_topocentric_azel
    so we don't depend on astropy + the real wall clock."""
    import device.nighttime_calibration as nc
    from device.rotation_calibration import _predict_mount_azel_from_topo

    truth_yaw, truth_pitch, truth_roll = 5.0, 1.0, -0.5
    test_dirs = [(60.0, 30.0), (180.0, 45.0), (300.0, 35.0)]

    # Map (ra, dec) → fake sky direction. Use ra/dec as direct (true_az, true_el)
    # for simplicity — we don't care that they're not realistic celestial
    # coordinates for the purposes of the rotation solver.
    def fake_radec_to_topo(ra, dec, t_unix, site):
        return ra, dec

    monkeypatch.setattr(nc, "radec_to_topocentric_azel", fake_radec_to_topo)

    canned = {}
    captures = []
    for i, (true_az, true_el) in enumerate(test_dirs):
        enc_az, enc_el = _predict_mount_azel_from_topo(
            truth_yaw, truth_pitch, truth_roll, true_az, true_el
        )
        img = tmp_path / f"img{i}.jpg"
        img.write_text("dummy")
        canned[str(img)] = SolveResult(
            ra_deg=true_az,
            dec_deg=true_el,
            fov_x_deg=1.27,
            fov_y_deg=0.71,
            position_angle_deg=0.0,
        )
        captures.append((img, enc_az, enc_el))

    fake = FakePlateSolver(canned)
    session = _make_session(tmp_path, fake)

    for img, enc_az, enc_el in captures:
        session.capture_sighting(img, enc_az, enc_el)
        assert _wait_for(lambda: session.status().pending is None, timeout_s=5.0)
    st = session.status()
    assert st.n_accepted == 3
    assert st.fit is not None
    assert st.fit["yaw_deg"] == pytest.approx(truth_yaw, abs=0.05)
    assert st.fit["pitch_deg"] == pytest.approx(truth_pitch, abs=0.05)
    assert st.fit["roll_deg"] == pytest.approx(truth_roll, abs=0.05)
    assert st.fit["residual_rms_deg"] < 0.1


def test_session_apply_writes_atomic_json(tmp_path, monkeypatch):
    import device.nighttime_calibration as nc

    monkeypatch.setattr(
        nc, "radec_to_topocentric_azel", lambda ra, dec, t, site: (ra, dec)
    )
    # Three minimal sightings with deterministic results.
    canned = {}
    captures = []
    for i, (az, el) in enumerate([(80.0, 35.0), (160.0, 40.0), (250.0, 55.0)]):
        img = tmp_path / f"img{i}.jpg"
        img.write_text("dummy")
        canned[str(img)] = SolveResult(
            ra_deg=az,
            dec_deg=el,
            fov_x_deg=1.27,
            fov_y_deg=0.71,
            position_angle_deg=0.0,
        )
        captures.append((img, az, el))

    fake = FakePlateSolver(canned)
    session = _make_session(tmp_path, fake)
    out = tmp_path / "mount_calibration.json"
    session.out_path = out

    for img, az, el in captures:
        session.capture_sighting(img, az, el)
        assert _wait_for(lambda: session.status().pending is None, timeout_s=5.0)

    session.apply()
    assert out.exists()
    payload = json.loads(out.read_text())
    assert payload["calibration_method"] == "rotation_platesolve"
    assert payload["n_sightings"] == 3
    assert "yaw_offset_deg" in payload
    assert "observer" in payload
    assert payload["observer"]["lat_deg"] == pytest.approx(DOCKWEILER["lat_deg"])
    assert len(payload["sightings"]) == 3
    # Records carry kind=platesolve in the fit per-record list.
    assert payload["fit_per_record"][0]["kind"] == "platesolve"


def test_session_apply_refuses_below_minimum(tmp_path, monkeypatch):
    import device.nighttime_calibration as nc

    monkeypatch.setattr(
        nc, "radec_to_topocentric_azel", lambda ra, dec, t, site: (ra, dec)
    )
    img = tmp_path / "img.jpg"
    img.write_text("dummy")
    fake = FakePlateSolver(
        {
            str(img): SolveResult(
                ra_deg=100.0,
                dec_deg=30.0,
                fov_x_deg=1.27,
                fov_y_deg=0.71,
                position_angle_deg=0.0,
            )
        }
    )
    session = _make_session(tmp_path, fake)
    session.capture_sighting(img, encoder_az_deg=100.0, encoder_el_deg=30.0)
    assert _wait_for(lambda: session.status().pending is None, timeout_s=5.0)
    # Only 1 sighting; apply should refuse.
    with pytest.raises(ValueError, match=f"need .{MIN_SIGHTINGS_FOR_APPLY}"):
        session.apply()


def test_session_skip_pending_clears_failure(tmp_path):
    img = tmp_path / "img.jpg"
    img.write_text("dummy")
    fake = FakePlateSolver({str(img): None})
    session = _make_session(tmp_path, fake)
    session.capture_sighting(img, encoder_az_deg=180.0, encoder_el_deg=40.0)
    assert _wait_for(lambda: session.status().last_failed is not None)
    session.skip_pending()
    st = session.status()
    assert st.pending is None


def test_session_remove_sighting_refits(tmp_path, monkeypatch):
    import device.nighttime_calibration as nc

    monkeypatch.setattr(
        nc, "radec_to_topocentric_azel", lambda ra, dec, t, site: (ra, dec)
    )
    canned = {}
    captures = []
    for i, (az, el) in enumerate([(60.0, 35.0), (180.0, 45.0), (300.0, 35.0)]):
        img = tmp_path / f"img{i}.jpg"
        img.write_text("dummy")
        canned[str(img)] = SolveResult(
            ra_deg=az,
            dec_deg=el,
            fov_x_deg=1.27,
            fov_y_deg=0.71,
            position_angle_deg=0.0,
        )
        captures.append((img, az, el))
    fake = FakePlateSolver(canned)
    session = _make_session(tmp_path, fake)
    for img, az, el in captures:
        session.capture_sighting(img, az, el)
        assert _wait_for(lambda: session.status().pending is None, timeout_s=5.0)
    assert session.status().n_accepted == 3
    session.remove_sighting(1)
    st = session.status()
    assert st.n_accepted == 2


# ---------- NighttimeCalibrationManager ------------------------------


def test_manager_singleton():
    from device.nighttime_calibration import get_nighttime_manager

    a = get_nighttime_manager()
    b = get_nighttime_manager()
    assert a is b


def test_manager_refuses_when_live_tracker_running(tmp_path, monkeypatch):
    import device.live_tracker as lt

    class _FakeAlive:
        def is_alive(self):
            return True

    class _FakeMgr:
        def get(self, tid):
            return _FakeAlive()

    monkeypatch.setattr(lt, "get_manager", lambda: _FakeMgr())
    mgr = NighttimeCalibrationManager()
    session = NighttimeCalibrationSession(
        telescope_id=66,
        site=_site(),
        out_path=tmp_path / "out.json",
        plate_solver=FakePlateSolver(),
    )
    with pytest.raises(RuntimeError, match="live-tracking"):
        mgr.start(session)


def test_radec_to_topocentric_azel_roundtrip():
    """Sanity test the astropy-backed conversion against a known
    target. We pick a star at zenith from the equator at the right
    sidereal time so we can compute the expected AltAz analytically.

    The exact value depends on astropy's IERS table; we just check the
    function returns a finite (az, el) tuple in the expected ranges.
    """
    site = _site()
    # Use current time; we just need finite output, not an exact match.
    az, el = radec_to_topocentric_azel(0.0, 0.0, time.time(), site)
    assert -360.0 <= az <= 720.0
    assert -90.0 <= el <= 90.0


def test_radec_to_topocentric_applies_refraction():
    """The transform must return the *apparent* elevation (refraction
    applied), not the airless geometric one — otherwise the rotation fit
    is biased against the mount, which points at the apparent position.

    Refraction lifts apparent elevation above the airless value; at
    ~55–70° the lift is sub-arcminute-to-~arcminute. We locate a target
    that is high right now (by scanning RA at a dec that transits ~70°
    above the site) and compare the module's output against a pressure=0
    (airless) AltAz.
    """
    from astropy import units as u
    from astropy.coordinates import AltAz, EarthLocation, SkyCoord
    from astropy.time import Time

    site = _site()
    t = time.time()
    loc = EarthLocation.from_geodetic(
        lon=site.lon_deg * u.deg,
        lat=site.lat_deg * u.deg,
        height=site.alt_m * u.m,
    )
    aa_airless = AltAz(obstime=Time(t, format="unix"), location=loc)  # pressure=0
    dec = site.lat_deg - 20.0  # transits ~70° above the horizon
    # Find the RA that is highest right now (nearest the meridian).
    best_ra, best_el = None, -90.0
    for ra in range(0, 360, 5):
        sky = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")
        el = float(sky.transform_to(aa_airless).alt.deg)
        if el > best_el:
            best_el, best_ra = el, ra
    assert best_el > 50.0, "expected a high target now for a meaningful test"

    _, el_apparent = radec_to_topocentric_azel(float(best_ra), dec, t, site)
    # Apparent (refracted) elevation must sit above the airless one, by a
    # small but non-zero, physically-bounded amount.
    assert el_apparent > best_el
    lift_arcmin = (el_apparent - best_el) * 60.0
    assert 0.0 < lift_arcmin < 2.0, f"refraction lift {lift_arcmin:.3f}' out of range"


def test_refit_failure_clears_stale_solution(tmp_path, monkeypatch):
    """If a refit raises, the previous solution must be dropped so a
    later apply() can't persist a stale rotation stamped with the (now
    larger) n_sightings. apply() then refuses with 'no solution'."""
    import device.nighttime_calibration as nc

    monkeypatch.setattr(
        nc, "radec_to_topocentric_azel", lambda ra, dec, t, s: (ra, dec)
    )
    canned = {}
    captures = []
    for i, (az, el) in enumerate([(60.0, 35.0), (180.0, 45.0), (300.0, 35.0)]):
        img = tmp_path / f"img{i}.jpg"
        img.write_text("dummy")
        canned[str(img)] = SolveResult(
            ra_deg=az,
            dec_deg=el,
            fov_x_deg=1.27,
            fov_y_deg=0.71,
            position_angle_deg=0.0,
        )
        captures.append((img, az, el))
    session = _make_session(tmp_path, FakePlateSolver(canned))
    for img, az, el in captures:
        session.capture_sighting(img, az, el)
        assert _wait_for(lambda: session.status().pending is None, timeout_s=5.0)
    # Good fit is present.
    assert session.status().fit is not None
    assert session.status().n_accepted == 3

    # Now make the next refit blow up and drive a refit.
    def _boom(*_a, **_kw):
        raise RuntimeError("synthetic solver failure")

    monkeypatch.setattr(nc, "solve_rotation_from_pairs", _boom)
    session._refit_locked()

    st = session.status()
    assert st.fit is None, "stale solution must be cleared on refit failure"
    assert st.n_accepted == 3  # sightings themselves are untouched
    # apply() must refuse rather than persist a stale rotation.
    with pytest.raises(ValueError, match="no solution"):
        session.apply()


class _GatedPlateSolver:
    """Plate solver whose N-th ``solve`` call blocks until ``gates[N]`` is
    set. ``started[N]`` is set when call N begins, so a test can line up
    a skip / stop / second capture while call N is still in flight."""

    def __init__(self, result: SolveResult, n_calls: int = 2):
        self.result = result
        self.gates = [threading.Event() for _ in range(n_calls)]
        self.started = [threading.Event() for _ in range(n_calls)]
        self._calls = 0
        self._lock = threading.Lock()

    def solve(self, image_path):
        with self._lock:
            idx = self._calls
            self._calls += 1
        self.started[idx].set()
        assert self.gates[idx].wait(5.0), f"gate {idx} never released"
        return self.result


def _gated_solve_result() -> SolveResult:
    return SolveResult(
        ra_deg=100.0,
        dec_deg=30.0,
        fov_x_deg=1.27,
        fov_y_deg=0.71,
        position_angle_deg=0.0,
    )


def test_late_solve_after_skip_is_dropped_and_keeps_next_pending(tmp_path, monkeypatch):
    """A solve that finishes after the operator skipped it must not be
    appended, and must not clear the pending slot of the capture that was
    queued after the skip."""
    import device.nighttime_calibration as nc

    monkeypatch.setattr(
        nc, "radec_to_topocentric_azel", lambda ra, dec, t, s: (ra, dec)
    )
    solver = _GatedPlateSolver(_gated_solve_result())
    session = _make_session(tmp_path, solver)

    session.capture_sighting(encoder_az_deg=100.0, encoder_el_deg=30.0)
    first_thread = session._solve_thread
    assert solver.started[0].wait(5.0)
    session.skip_pending()
    assert session.status().pending is None

    session.capture_sighting(encoder_az_deg=120.0, encoder_el_deg=35.0)
    assert solver.started[1].wait(5.0)

    # Let the skipped solve finish late.
    solver.gates[0].set()
    first_thread.join(5.0)
    assert not first_thread.is_alive()

    st = session.status()
    assert st.n_accepted == 0, "skipped solve must not be accepted"
    assert st.pending is not None, "second capture's pending slot was wiped"
    assert st.pending["status"] == "solving"
    assert st.pending["encoder_az_deg"] == pytest.approx(120.0)

    # The second capture still completes normally.
    solver.gates[1].set()
    assert _wait_for(lambda: session.status().pending is None, timeout_s=5.0)
    st = session.status()
    assert st.n_accepted == 1
    assert st.sightings[0]["encoder_az_deg"] == pytest.approx(120.0)


def test_late_solve_after_stop_is_dropped_and_phase_stays_stopped(
    tmp_path, monkeypatch
):
    import device.nighttime_calibration as nc

    monkeypatch.setattr(
        nc, "radec_to_topocentric_azel", lambda ra, dec, t, s: (ra, dec)
    )
    solver = _GatedPlateSolver(_gated_solve_result(), n_calls=1)
    session = _make_session(tmp_path, solver)

    session.capture_sighting(encoder_az_deg=100.0, encoder_el_deg=30.0)
    worker = session._solve_thread
    assert solver.started[0].wait(5.0)
    session.stop()

    solver.gates[0].set()
    worker.join(5.0)
    assert not worker.is_alive()

    st = session.status()
    assert st.phase == "stopped"
    assert st.n_accepted == 0
    assert st.fit is None


def test_concurrent_refit_does_not_store_stale_solution(tmp_path, monkeypatch):
    """A refit of an older sightings list that finishes after a newer
    refit must not overwrite the newer solution."""
    import device.nighttime_calibration as nc
    from device.nighttime_calibration import NighttimeSighting

    session = _make_session(tmp_path, FakePlateSolver())
    with session._lock:
        for az, el in [(60.0, 35.0), (180.0, 45.0), (300.0, 35.0)]:
            session._sightings.append(
                NighttimeSighting(
                    encoder_az_deg=az,
                    encoder_el_deg=el,
                    true_ra_deg=0.0,
                    true_dec_deg=0.0,
                    true_az_deg=az,
                    true_el_deg=el,
                    fov_x_deg=1.27,
                    fov_y_deg=0.71,
                    position_angle_deg=0.0,
                    image_path="",
                    t_unix=0.0,
                )
            )
        session._sightings_gen += 1

    real_solve = solve_rotation_from_pairs
    first_started = threading.Event()
    release_first = threading.Event()
    calls = []

    def _gated_solve(pairs, **kw):
        calls.append(len(pairs))
        if len(calls) == 1:
            first_started.set()
            assert release_first.wait(5.0)
        return real_solve(pairs, **kw)

    monkeypatch.setattr(nc, "solve_rotation_from_pairs", _gated_solve)

    stale = threading.Thread(target=session._refit_locked, daemon=True)
    stale.start()
    assert first_started.wait(5.0)

    # Newer refit (2 sightings) runs to completion while the first is held.
    session.remove_sighting(0)
    assert len(session.status().fit["per_record"]) == 2

    release_first.set()
    stale.join(5.0)
    assert not stale.is_alive()

    assert calls == [3, 2]
    st = session.status()
    assert st.n_accepted == 2
    assert len(st.fit["per_record"]) == 2, "stale 3-sighting fit overwrote newer"


def _session_with_sightings(tmp_path, monkeypatch, dirs):
    """Session whose captures of ``dirs`` (az, el) have all been accepted
    and refitted. ``radec_to_topocentric_azel`` is identity-patched."""
    import device.nighttime_calibration as nc

    monkeypatch.setattr(
        nc, "radec_to_topocentric_azel", lambda ra, dec, t, s: (ra, dec)
    )
    canned = {}
    captures = []
    for i, (az, el) in enumerate(dirs):
        img = tmp_path / f"img{i}.jpg"
        img.write_text("dummy")
        canned[str(img)] = SolveResult(
            ra_deg=az,
            dec_deg=el,
            fov_x_deg=1.27,
            fov_y_deg=0.71,
            position_angle_deg=0.0,
        )
        captures.append((img, az, el))
    session = _make_session(tmp_path, FakePlateSolver(canned))
    for img, az, el in captures:
        session.capture_sighting(img, az, el)
        assert _wait_for(lambda: session.status().pending is None, timeout_s=5.0)
    return session


_FOUR_DIRS = [(60.0, 35.0), (150.0, 45.0), (240.0, 40.0), (320.0, 50.0)]


def test_apply_refused_while_refit_lags_new_sighting(tmp_path, monkeypatch):
    """Between the worker appending a sighting and its refit storing the
    new solution, apply() must refuse (not persist the previous fit stamped
    with the larger n_sightings). Once the refit lands, apply() succeeds."""
    import device.nighttime_calibration as nc

    session = _session_with_sightings(tmp_path, monkeypatch, _FOUR_DIRS[:3])
    assert session.status().fit is not None
    assert len(session.status().fit["per_record"]) == 3

    real_solve = solve_rotation_from_pairs
    refit_started = threading.Event()
    release_refit = threading.Event()

    def _gated_solve(pairs, **kw):
        refit_started.set()
        assert release_refit.wait(5.0), "refit gate never released"
        return real_solve(pairs, **kw)

    monkeypatch.setattr(nc, "solve_rotation_from_pairs", _gated_solve)

    img = tmp_path / "img3.jpg"  # the helper canned only the first 3
    img.write_text("dummy")
    session.plate_solver.add(
        img,
        SolveResult(
            ra_deg=_FOUR_DIRS[3][0],
            dec_deg=_FOUR_DIRS[3][1],
            fov_x_deg=1.27,
            fov_y_deg=0.71,
            position_angle_deg=0.0,
        ),
    )
    session.capture_sighting(img, *_FOUR_DIRS[3])
    worker = session._solve_thread
    assert refit_started.wait(5.0)

    # Window: 4th sighting appended, refit still running, old 3-fit stored.
    st = session.status()
    assert st.n_accepted == 4
    assert len(st.fit["per_record"]) == 3
    out = session.out_path
    with pytest.raises(ValueError, match="still updating.*retry"):
        session.apply()
    assert not out.exists(), "lagging fit must not be persisted"

    release_refit.set()
    worker.join(5.0)
    assert not worker.is_alive()
    assert session.status().pending is None

    session.apply()
    payload = json.loads(out.read_text())
    assert payload["n_sightings"] == 4
    assert len(payload["sightings"]) == 4
    assert len(payload["fit_per_record"]) == 4


def test_apply_allowed_after_remove_sighting(tmp_path, monkeypatch):
    session = _session_with_sightings(tmp_path, monkeypatch, _FOUR_DIRS)
    session.apply()
    session.remove_sighting(0)
    session.apply()
    payload = json.loads(session.out_path.read_text())
    assert payload["n_sightings"] == 3
    assert len(payload["fit_per_record"]) == 3


def test_apply_allowed_after_refit_failure_then_recovery(tmp_path, monkeypatch):
    """A refit failure clears the solution (apply refuses with 'no
    solution'); the next successful refit must re-enable apply rather than
    leave the generation counters out of step."""
    import device.nighttime_calibration as nc

    session = _session_with_sightings(tmp_path, monkeypatch, _FOUR_DIRS)
    real_solve = solve_rotation_from_pairs

    def _boom(*_a, **_kw):
        raise RuntimeError("synthetic solver failure")

    monkeypatch.setattr(nc, "solve_rotation_from_pairs", _boom)
    session.remove_sighting(3)  # gen bump + failing refit
    with pytest.raises(ValueError, match="no solution"):
        session.apply()

    monkeypatch.setattr(nc, "solve_rotation_from_pairs", real_solve)
    session._refit_locked()
    session.apply()
    payload = json.loads(session.out_path.read_text())
    assert payload["n_sightings"] == 3


def test_apply_allowed_after_list_emptied_and_rebuilt(tmp_path, monkeypatch):
    """Removing every sighting (the empty-list refit path) and then
    capturing again must still allow a later apply."""
    session = _session_with_sightings(tmp_path, monkeypatch, _FOUR_DIRS[:3])
    for _ in range(3):
        session.remove_sighting(0)
    st = session.status()
    assert st.n_accepted == 0
    assert st.fit is None

    for i, (az, el) in enumerate(_FOUR_DIRS[:3]):
        session.capture_sighting(tmp_path / f"img{i}.jpg", az, el)
        assert _wait_for(lambda: session.status().pending is None, timeout_s=5.0)
    session.apply()
    payload = json.loads(session.out_path.read_text())
    assert payload["n_sightings"] == 3


# ---------- auto-calibration ----------------------------------------


def test_pick_auto_calibration_targets_filters_altitude_band(monkeypatch):
    """Synthesise a catalog of stars at known (az, el) and verify the
    picker keeps only the 60–80° band and orders them by greedy
    farthest-point sampling."""
    from datetime import datetime, timezone

    import device.nighttime_calibration as nc
    from scripts.trajectory.celestial_targets import CelestialTarget

    fake_targets = [
        CelestialTarget(name="LowStar", kind="star", ra_hours=0, dec_deg=0, vmag=2.0),
        CelestialTarget(name="HighStar", kind="star", ra_hours=0, dec_deg=0, vmag=2.0),
        CelestialTarget(
            name="ZenithStar", kind="star", ra_hours=0, dec_deg=0, vmag=2.0
        ),
        CelestialTarget(name="EastStar", kind="star", ra_hours=0, dec_deg=0, vmag=2.0),
        CelestialTarget(name="WestStar", kind="star", ra_hours=0, dec_deg=0, vmag=2.0),
    ]
    az_el_by_name = {
        "LowStar": (90.0, 30.0),  # below 60°, dropped
        "HighStar": (10.0, 70.0),  # in band, highest el
        "ZenithStar": (45.0, 85.0),  # above 80°, dropped
        "EastStar": (90.0, 65.0),  # in band
        "WestStar": (270.0, 65.0),  # in band, far from HighStar/EastStar
    }

    def fake_filter(targets, site, when_utc, **kwargs):
        out = []
        for t in targets:
            az, el = az_el_by_name[t.name]
            min_el = kwargs.get("min_el_deg", 20.0)
            if el >= min_el:
                out.append((t, az, el))
        return out

    monkeypatch.setattr(nc, "datetime", datetime)  # ensure import path stable
    import scripts.trajectory.celestial_targets as ct

    monkeypatch.setattr(ct, "filter_visible", fake_filter)
    monkeypatch.setattr(ct, "all_targets", lambda when, site: list(fake_targets))

    candidates = nc.pick_auto_calibration_targets(
        _site(),
        when_utc=datetime(2026, 4, 29, 6, 0, tzinfo=timezone.utc),
        pool_size=5,
    )
    names = [c.label for c in candidates]
    # Above-80° and below-60° entries dropped.
    assert "ZenithStar" not in names
    assert "LowStar" not in names
    # First entry is the highest-elevation in-band candidate.
    assert candidates[0].label == "HighStar"
    # Greedy sampling spreads across azimuth — second pick is the
    # farthest from the first (HighStar at az=10°), which is WestStar.
    assert candidates[1].label == "WestStar"
    # All survivors are in the 60–80° band.
    for c in candidates:
        assert 60.0 <= c.el_deg <= 80.0


def test_pick_auto_calibration_targets_falls_back_to_synthetic(monkeypatch):
    """Empty catalog → synthetic sky waypoints inside the altitude
    window, not an empty list. The onboard plate-solver doesn't need a
    named target, so a hands-free run proceeds even when the curated
    catalog has nothing in the operator's visible-sky cone."""
    import device.nighttime_calibration as nc
    import scripts.trajectory.celestial_targets as ct

    monkeypatch.setattr(ct, "filter_visible", lambda *a, **k: [])
    monkeypatch.setattr(ct, "all_targets", lambda when, site: [])
    candidates = nc.pick_auto_calibration_targets(_site())
    assert candidates
    assert all(c.kind == "sky" for c in candidates)
    assert all(
        nc.AUTO_MIN_ALT_DEG <= c.el_deg <= nc.AUTO_MAX_ALT_DEG for c in candidates
    )


def test_auto_runner_drives_session_to_three_successes(tmp_path, monkeypatch):
    """End-to-end auto loop: 3 candidates, fake plate-solver returns
    canned results, fake slew/encoder always succeed. Runner should
    finish in ``done`` phase with all three sightings accepted."""
    import device.nighttime_calibration as nc
    from device.nighttime_calibration import (
        AutoCandidate,
        NighttimeAutoRunner,
    )

    monkeypatch.setattr(
        nc, "radec_to_topocentric_azel", lambda ra, dec, t, s: (ra, dec)
    )
    candidates = [
        AutoCandidate(label="A", az_deg=10.0, el_deg=70.0),
        AutoCandidate(label="B", az_deg=180.0, el_deg=72.0),
        AutoCandidate(label="C", az_deg=300.0, el_deg=68.0),
    ]
    canned = {
        "": SolveResult(
            ra_deg=10.0,
            dec_deg=70.0,
            fov_x_deg=1.27,
            fov_y_deg=0.71,
            position_angle_deg=0.0,
        )
    }
    fake_solver = FakePlateSolver(canned)
    session = _make_session(tmp_path, fake_solver)
    encoder_pairs = iter([(10.0, 70.0), (180.0, 72.0), (300.0, 68.0)])
    runner = NighttimeAutoRunner(
        session=session,
        candidates=candidates,
        slew_func=lambda az, el: True,
        encoder_func=lambda: next(encoder_pairs),
        n_success_target=3,
        settle_after_slew_s=0.0,
        poll_interval_s=0.01,
    )
    runner.start()
    assert _wait_for(lambda: runner.status().phase == "done", timeout_s=5.0)
    st = runner.status()
    assert st.n_success == 3
    assert st.n_fail == 0
    assert all(c["status"] == "ok" for c in st.candidates)
    assert session.status().n_accepted == 3


def test_auto_runner_records_slew_refusal(tmp_path):
    """Sun-safety / horizon refusals (slew_func returns False) should
    be recorded as ``skipped``, not crash the loop, and the runner
    should continue to the next candidate."""
    from device.nighttime_calibration import AutoCandidate, NighttimeAutoRunner

    candidates = [
        AutoCandidate(label="Refused", az_deg=10.0, el_deg=70.0),
        AutoCandidate(label="Good", az_deg=180.0, el_deg=72.0),
    ]
    canned = {
        "": SolveResult(
            ra_deg=180.0,
            dec_deg=72.0,
            fov_x_deg=1.27,
            fov_y_deg=0.71,
            position_angle_deg=0.0,
        )
    }
    session = _make_session(tmp_path, FakePlateSolver(canned))

    slew_calls = []

    def slew(az, el):
        slew_calls.append((az, el))
        return az < 100.0  # first refused, second OK
        # NOTE: the first candidate's slew returns False → skipped

    # Override radec→azel for the second candidate's solve.
    import device.nighttime_calibration as nc

    nc.radec_to_topocentric_azel = lambda ra, dec, t, s: (ra, dec)
    runner = NighttimeAutoRunner(
        session=session,
        candidates=candidates,
        slew_func=lambda az, el: az > 100.0,
        encoder_func=lambda: (180.0, 72.0),
        n_success_target=1,
        settle_after_slew_s=0.0,
        poll_interval_s=0.01,
    )
    runner.start()
    assert _wait_for(lambda: runner.status().phase == "done", timeout_s=5.0)
    st = runner.status()
    assert st.candidates[0]["status"] == "skipped"
    assert st.candidates[1]["status"] == "ok"
    assert st.n_success == 1


def test_auto_runner_stops_on_cancel(tmp_path, monkeypatch):
    """``stop()`` should make the loop bail without poisoning the
    session — already-accepted sightings remain, no new ones are
    added once the stop event fires."""
    import threading

    import device.nighttime_calibration as nc
    from device.nighttime_calibration import AutoCandidate, NighttimeAutoRunner

    monkeypatch.setattr(
        nc, "radec_to_topocentric_azel", lambda ra, dec, t, s: (ra, dec)
    )
    candidates = [
        AutoCandidate(label=f"T{i}", az_deg=i * 60.0, el_deg=70.0) for i in range(5)
    ]
    canned = {
        "": SolveResult(
            ra_deg=10.0,
            dec_deg=70.0,
            fov_x_deg=1.27,
            fov_y_deg=0.71,
            position_angle_deg=0.0,
        )
    }
    session = _make_session(tmp_path, FakePlateSolver(canned))
    cancel_evt = threading.Event()

    def slow_slew(az, el):
        # First slew completes immediately; subsequent ones block until
        # the test signals cancel via stop().
        if az > 0.0 and not cancel_evt.is_set():
            cancel_evt.wait(timeout=2.0)
        return True

    runner = NighttimeAutoRunner(
        session=session,
        candidates=candidates,
        slew_func=slow_slew,
        encoder_func=lambda: (10.0, 70.0),
        n_success_target=99,
        settle_after_slew_s=0.0,
        poll_interval_s=0.01,
    )
    runner.start()
    # Wait for at least one success, then cancel.
    assert _wait_for(lambda: runner.status().n_success >= 1, timeout_s=5.0)
    runner.stop()
    cancel_evt.set()
    assert _wait_for(lambda: runner.status().phase == "cancelled", timeout_s=5.0)
    # Cancelled run preserved at least the first success.
    assert runner.status().n_success >= 1


def test_auto_manager_refuses_concurrent_runs(tmp_path, monkeypatch):
    """The process-singleton manager rejects a second start while one
    runner is alive on the same telescope — same mutex policy as the
    nighttime session manager."""
    import device.nighttime_calibration as nc
    from device.nighttime_calibration import (
        AutoCandidate,
        NighttimeAutoManager,
        NighttimeAutoRunner,
    )

    monkeypatch.setattr(
        nc, "radec_to_topocentric_azel", lambda ra, dec, t, s: (ra, dec)
    )
    session = _make_session(tmp_path, FakePlateSolver())
    block = threading.Event()

    def hold_slew(az, el):
        block.wait(timeout=2.0)
        return True

    runner = NighttimeAutoRunner(
        session=session,
        candidates=[AutoCandidate(label="X", az_deg=0.0, el_deg=70.0)],
        slew_func=hold_slew,
        encoder_func=lambda: (0.0, 70.0),
        n_success_target=1,
        settle_after_slew_s=0.0,
        poll_interval_s=0.01,
    )
    mgr = NighttimeAutoManager()
    monkeypatch.setattr(nc, "_MANAGER", nc.NighttimeCalibrationManager())
    nc.get_nighttime_manager().start(session)
    mgr.start(99, runner)
    try:
        with pytest.raises(RuntimeError, match="already"):
            mgr.start(99, runner)
    finally:
        block.set()
        runner.stop()


def test_auto_handoff_requires_same_active_session_and_clean_manual_stop(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from device import calibrate_motion as cm
    from device import nighttime_calibration as nc

    manual = cm.CalibrateMotionManager()
    night = nc.NighttimeCalibrationManager()
    auto = nc.NighttimeAutoManager()
    monkeypatch.setattr(cm, "_MANAGER", manual)
    monkeypatch.setattr(nc, "_MANAGER", night)
    monkeypatch.setattr(nc, "_AUTO_MANAGER", auto)
    parent = night.start(_make_session(tmp_path, FakePlateSolver()))
    runner = nc.NighttimeAutoRunner(parent, [], lambda *_: False, lambda: (0, 0))
    started = threading.Event()
    monkeypatch.setattr(runner, "start", started.set)
    night.stop(99)
    with pytest.raises(RuntimeError, match="matching active"):
        auto.start(99, runner)
    replacement = night.start(_make_session(tmp_path, FakePlateSolver()))
    with pytest.raises(RuntimeError, match="matching active"):
        auto.start(99, runner)
    runner.session = replacement

    manual_stop = threading.Event()
    status = SimpleNamespace(jog_id="current", phase="track")
    motion = SimpleNamespace(
        is_alive=lambda: not manual_stop.is_set(),
        stop=lambda timeout: manual_stop.set(),
        status=lambda: status,
    )
    monkeypatch.setattr(manual, "get", lambda _: motion)
    with pytest.raises(RuntimeError, match="session changed"):
        auto.start(99, runner, motion_id="stale")
    assert not manual_stop.is_set()
    status.phase = "error"
    with pytest.raises(RuntimeError, match="did not stop cleanly"):
        auto.start(99, runner, motion_id="current")
    assert manual_stop.is_set()
    assert not started.is_set()
    manual_stop.clear()
    status.phase = "done"
    auto.start(99, runner, motion_id="current")
    assert manual_stop.is_set()
    assert started.is_set()


@pytest.mark.parametrize(
    "dirs",
    [
        [(0, 30)] * 3,
        [(0, 30), (359.95, 30), (0.05, 30)],
        [(0, 30), (90, 30), (90, 30)],
        [(0, 30), (180, -30), (180, -30)],
    ],
)
def test_full_fit_requires_independent_rays_in_each_fold(dirs):
    # Including the audit case that previously produced zero-RMS fits
    # disagreeing by 47.5 degrees when given different initial rolls.
    for roll in (0, 40):
        with pytest.raises(ValueError, match="independent sky"):
            solve_rotation_from_pairs([(*d, *d) for d in dirs], roll_seed_deg=roll)


def test_outlier_cannot_replace_good_night_calibration(tmp_path, monkeypatch):
    session = _session_with_sightings(tmp_path, monkeypatch, _FOUR_DIRS[:3])
    session.apply()
    original = session.out_path.read_bytes()
    assert all(
        row["held_out_error_deg"] < 1e-6 for row in session.status().fit["per_record"]
    )

    bad = tmp_path / "bad.jpg"
    bad.touch()
    session.plate_solver.add(
        bad,
        SolveResult(
            ra_deg=320, dec_deg=50, fov_x_deg=1.27, fov_y_deg=0.71, position_angle_deg=0
        ),
    )
    session.capture_sighting(bad, 320, 52)
    assert _wait_for(lambda: session.status().pending is None)
    assert "held-out sky error" in session.status().errors[-1]
    with pytest.raises(ValueError, match="no solution"):
        session.apply()
    assert session.out_path.read_bytes() == original
    session.remove_sighting(3)
    session.apply()


def test_capture_rejects_invalid_encoder_and_inactive_session(tmp_path):
    session = _make_session(tmp_path, FakePlateSolver({}))
    with pytest.raises(ValueError, match="finite"):
        session.capture_sighting(None, float("nan"), 40)
    session.stop()
    with pytest.raises(RuntimeError, match="stopped"):
        session.capture_sighting(None, 20, 40)


def test_distant_seed_and_high_elevation_use_spherical_fit():
    from device.rotation_calibration import _predict_mount_azel_from_topo

    truth = (179.9, 3.2, -7.4)
    dirs = [(359.95, 20), (90, 89.99), (160, 50), (250, 15)]
    sol = solve_rotation_from_pairs(
        [(*_predict_mount_azel_from_topo(*truth, *d), *d) for d in dirs]
    )
    assert (sol.yaw_deg, sol.pitch_deg, sol.roll_deg) == pytest.approx(truth)
    assert max(row["sky_error_deg"] for row in sol.per_landmark) < 1e-8
    sol.validate_for_commit()
