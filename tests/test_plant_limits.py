"""Unit tests for device.plant_limits — cable-wrap limits + cum-az tracker
persistence."""

import json
import math

import pytest

from device.plant_limits import AzimuthLimits, CumulativeAzTracker


def test_tracker_update_integrates_deltas():
    t = CumulativeAzTracker()
    assert t.update(10.0) == 10.0  # first update anchors
    assert t.update(15.0) == 15.0
    # Wrap through +180° → -175° is a +5° delta, not -355°.
    assert t.update(179.0) == pytest.approx(179.0)
    cum = t.update(-179.0)
    assert cum == pytest.approx(181.0)


def test_tracker_update_rejects_non_finite_first_reading():
    # A NaN as the very first (anchoring) reading must raise, leaving the
    # tracker uninitialized rather than anchored to NaN.
    t = CumulativeAzTracker()
    with pytest.raises(ValueError, match="non-finite"):
        t.update(float("nan"))
    assert t._initialized is False
    assert t.cum_az_deg == 0.0


def test_tracker_update_rejects_non_finite_does_not_poison():
    # One bad encoder reading must NOT poison cum_az permanently.
    t = CumulativeAzTracker()
    t.update(10.0)  # anchor
    assert t.cum_az_deg == 10.0
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="non-finite"):
            t.update(bad)
        assert math.isfinite(t.cum_az_deg)
        assert t.cum_az_deg == 10.0
    # Good readings still integrate afterward.
    assert t.update(12.0) == pytest.approx(12.0)


def test_load_or_fresh_rejects_non_finite_saved_state(tmp_path, capsys):
    # A persisted NaN cum_az (Python's json emits/accepts NaN by default)
    # must fall back to a fresh tracker, not reload the poison.
    path = str(tmp_path / "state.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            {"cum_az_deg": float("nan"), "wrapped_az_deg": 0.0, "initialized": True},
            f,
        )
    t = CumulativeAzTracker.load_or_fresh(current_wrapped_az_deg=0.0, path=path)
    assert t._initialized is False
    assert t.cum_az_deg == 0.0
    assert "failed to load" in capsys.readouterr().err


def test_tracker_reset():
    t = CumulativeAzTracker()
    t.update(10.0)
    t.reset(cum_az_deg=200.0, wrapped_az_deg=-160.0)
    assert t.cum_az_deg == 200.0
    # Next update from wrapped=-159 gives +1° delta → 201.
    assert t.update(-159.0) == pytest.approx(201.0)


def test_save_load_roundtrip(tmp_path):
    path = str(tmp_path / "state.json")
    t = CumulativeAzTracker()
    t.reset(cum_az_deg=250.5, wrapped_az_deg=-109.5)
    t.save(path)

    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    assert payload["cum_az_deg"] == pytest.approx(250.5)
    assert payload["wrapped_az_deg"] == pytest.approx(-109.5)
    assert payload["initialized"] is True
    assert "saved_at_iso" in payload

    # Load with current matching saved → cum preserved (within drift).
    loaded = CumulativeAzTracker.load_or_fresh(
        current_wrapped_az_deg=-109.5,
        path=path,
    )
    assert loaded._initialized is True
    assert loaded.cum_az_deg == pytest.approx(250.5)


def test_load_or_fresh_missing_file(tmp_path):
    path = str(tmp_path / "does_not_exist.json")
    t = CumulativeAzTracker.load_or_fresh(
        current_wrapped_az_deg=42.0,
        path=path,
    )
    assert t._initialized is False
    assert t.cum_az_deg == 0.0
    # First update after a fresh load should anchor to the passed-in reading.
    assert t.update(42.0) == 42.0


def test_load_or_fresh_mismatch_resets(tmp_path, capsys):
    # Simulate a power-cycle: saved at wrapped=-109, current is +5 (home reset).
    path = str(tmp_path / "state.json")
    saved = CumulativeAzTracker()
    saved.reset(cum_az_deg=250.0, wrapped_az_deg=-109.0)
    saved.save(path)

    loaded = CumulativeAzTracker.load_or_fresh(
        current_wrapped_az_deg=5.0,
        path=path,
        tol_deg=2.0,
    )
    # Drift is 114°, far beyond 2° tolerance → fresh tracker.
    assert loaded._initialized is False
    assert loaded.cum_az_deg == 0.0
    err = capsys.readouterr().err
    assert "power-cycle" in err or "reset" in err


def test_load_or_fresh_absorbs_small_drift(tmp_path):
    path = str(tmp_path / "state.json")
    saved = CumulativeAzTracker()
    saved.reset(cum_az_deg=250.0, wrapped_az_deg=-110.0)
    saved.save(path)

    # Current is 0.5° away from saved — within 2° tolerance, so state loads
    # and the drift is absorbed into cum_az.
    loaded = CumulativeAzTracker.load_or_fresh(
        current_wrapped_az_deg=-109.5,
        path=path,
        tol_deg=2.0,
    )
    assert loaded._initialized is True
    assert loaded.cum_az_deg == pytest.approx(250.5)
    # Subsequent update from the same wrapped position produces no motion.
    assert loaded.update(-109.5) == pytest.approx(250.5)


def test_load_or_fresh_corrupt_json(tmp_path, capsys):
    path = str(tmp_path / "state.json")
    with open(path, "w", encoding="utf-8") as f:
        f.write("not-json }{{{")
    t = CumulativeAzTracker.load_or_fresh(
        current_wrapped_az_deg=10.0,
        path=path,
    )
    assert t._initialized is False
    err = capsys.readouterr().err
    assert "failed to load" in err


def test_azimuth_limits_contains_cum():
    lim = AzimuthLimits(
        ccw_hard_stop_cum_deg=-450.0,
        cw_hard_stop_cum_deg=450.0,
        padding_deg=15.0,
    )
    assert lim.usable_ccw_cum_deg == -435.0
    assert lim.usable_cw_cum_deg == 435.0
    assert lim.contains_cum(0.0)
    assert lim.contains_cum(-435.0)
    assert lim.contains_cum(435.0)
    assert not lim.contains_cum(-440.0)
    assert not lim.contains_cum(500.0)


def test_tracker_save_is_atomic_under_simulated_crash(tmp_path, monkeypatch):
    """P1-3 audit: CumulativeAzTracker.save must NOT corrupt the
    destination on SIGKILL/power-loss mid-write. Pre-existing valid
    contents must survive an interrupted overwrite — otherwise the
    next session loses cumulative-az and mis-reports cable-wrap state.
    """
    path = str(tmp_path / "state.json")
    # Baseline write.
    t = CumulativeAzTracker()
    t.reset(cum_az_deg=125.0, wrapped_az_deg=-235.0)
    t.save(path)
    baseline = json.loads(open(path, "r", encoding="utf-8").read())
    assert baseline["cum_az_deg"] == pytest.approx(125.0)

    # Simulate crash mid-json.dump on a subsequent save.
    import device._atomic_json as aj

    def boom(*args, **kwargs):
        f = args[1] if len(args) >= 2 else kwargs.get("fp")
        if f is not None:
            f.write('{"cum_az_deg": 999.0,\n')
            f.flush()
        raise RuntimeError("simulated crash")

    monkeypatch.setattr(aj.json, "dump", boom)
    t2 = CumulativeAzTracker()
    t2.reset(cum_az_deg=999.0, wrapped_az_deg=0.0)
    with pytest.raises(RuntimeError, match="simulated crash"):
        t2.save(path)

    # Restore + verify contents intact.
    monkeypatch.undo()
    survived = json.loads(open(path, "r", encoding="utf-8").read())
    assert survived == baseline


def test_azimuth_limits_save_is_atomic_under_simulated_crash(tmp_path, monkeypatch):
    """P1-3 audit: AzimuthLimits.save must atomically replace the
    destination so an interrupted write cannot drop hard-stop bounds
    that gate motion safety.
    """
    path = str(tmp_path / "limits.json")
    lim = AzimuthLimits(
        ccw_hard_stop_cum_deg=-450.0,
        cw_hard_stop_cum_deg=450.0,
        padding_deg=15.0,
    )
    lim.save(path)
    baseline = json.loads(open(path, "r", encoding="utf-8").read())
    assert baseline["ccw_hard_stop_cum_deg"] == pytest.approx(-450.0)

    import device._atomic_json as aj

    def boom(*args, **kwargs):
        f = args[1] if len(args) >= 2 else kwargs.get("fp")
        if f is not None:
            f.write('{"ccw_hard_stop_cum_deg": 0.0,\n')
            f.flush()
        raise RuntimeError("crash")

    monkeypatch.setattr(aj.json, "dump", boom)
    lim_bad = AzimuthLimits(
        ccw_hard_stop_cum_deg=-1.0,
        cw_hard_stop_cum_deg=1.0,
        padding_deg=0.0,
    )
    with pytest.raises(RuntimeError, match="crash"):
        lim_bad.save(path)

    monkeypatch.undo()
    survived = json.loads(open(path, "r", encoding="utf-8").read())
    assert survived == baseline


@pytest.mark.parametrize("saved", [None, (200, -160), (203, -157)])
def test_managed_restore_preserves_all_possible_turns(saved, tmp_path, monkeypatch):
    state = tmp_path / "scope.json"
    monkeypatch.setattr("device.scope_state.scope_path", lambda *_: state)
    if saved:
        previous = CumulativeAzTracker()
        previous.reset(*saved)
        previous.save(state)
    limits = AzimuthLimits(-450, 450)
    tracker = CumulativeAzTracker.for_telescope(1, -157, limits=limits)
    usable = tracker.effective_limits(limits)
    # Either -157 or +203 is physically plausible. A +250 move is unsafe
    # from +203 even if the tracker anchored to -157. A -300 move would
    # cross the other limit if actually at -157. A small move is fine.
    pos = tracker.cum_az_deg
    assert not usable.contains_cum(pos + 250)
    assert not usable.contains_cum(pos - 300)
    assert usable.contains_cum(pos + 20)
    tracker.update(-137)
    assert tracker.effective_limits(limits) == usable
    tracker.save()
    restored = CumulativeAzTracker.for_telescope(1, -137, limits=limits)
    assert not restored.effective_limits(limits).contains_cum(pos + 250)
    tracker.reset()
    assert tracker.effective_limits(limits) is limits


def test_unknown_turn_at_padding_needs_rehome(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "device.scope_state.scope_path", lambda *_: tmp_path / "missing"
    )
    limits = AzimuthLimits(-450, 450)
    tracker = CumulativeAzTracker.for_telescope(1, 80, limits=limits)
    with pytest.raises(ValueError, match="Re-home"):
        tracker.effective_limits(limits)
    with pytest.raises(ValueError, match="encoder"):
        CumulativeAzTracker.for_telescope(1, limits=limits)
    with pytest.raises(ValueError, match="encoder"):
        CumulativeAzTracker.for_telescope(1, float("nan"), limits=limits)
