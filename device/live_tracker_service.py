"""Run an independent calibrated solar watchdog for each configured telescope."""

from __future__ import annotations

import logging
from functools import partial
from typing import Optional

from device import live_tracker as _lt
from device import sun_safety as _ss
from device.config import Config, ConfigError


logger = logging.getLogger(__name__)


class LiveTrackerMain:
    """AppRunner-compatible wrapper for the live-tracker service."""

    def __init__(self) -> None:
        self._monitors: dict[int, _ss.SunSafetyMonitor] = {}

    # ---------- lifecycle ----------

    def start(self) -> None:
        try:
            Config.load_toml()
        except ConfigError as e:
            # config.toml is unparseable. Keep the last-good (or import-time)
            # config and still start: the sun-safety monitor must not be
            # skipped because of a config typo.
            logger.error("Using last-good config; config.toml is invalid.\n%s", e)

        # Touch the lazy singletons so their state is ready when the
        # Front hits them. Neither call starts a thread.
        _lt.get_manager()
        _lt.get_catalog()

        self._configure()

    def reload(self):
        try:
            Config.load_toml()
        except ConfigError as e:
            logger.error("Ignoring invalid config: %s", e)
            return
        self._configure()

    def _configure(self):
        options = dict(
            min_separation_deg=Config.sun_avoidance_min_sep_deg,
            alt_threshold_deg=Config.sun_avoidance_alt_threshold_deg,
            jog_speed=Config.sun_avoidance_jog_speed,
            jog_duration_s=Config.sun_avoidance_jog_duration_s,
            enabled=Config.sun_avoidance_enabled,
        )
        ids = (
            {int(dev["device_num"]) for dev in Config.seestars}
            if options["enabled"]
            else set()
        )
        for tid in self._monitors.keys() - ids:
            self._monitors.pop(tid).stop()
            _ss.set_sun_monitor(None, tid)
        for tid in sorted(ids):
            if tid in self._monitors:
                self._monitors[tid].reload(**options)
                continue
            monitor = _ss.SunSafetyMonitor(
                altaz_reader=_make_altaz_reader(tid),
                jog_command=_make_jog_command(tid),
                abort_active=partial(_abort_active_sessions, tid),
                preempt=partial(_preempt, tid),
                jog_telescope_id=tid,
                frame_reader=partial(_lt.load_session_mount_frame, tid, required=True),
                site_reader=partial(_site, tid),
                travel_reader=partial(_travel, tid),
                **options,
            )
            self._monitors[tid] = monitor
            _ss.set_sun_monitor(monitor, tid)
            monitor.start()

    def stop(self):
        for tid, monitor in self._monitors.items():
            monitor.stop()
            _ss.set_sun_monitor(None, tid)
        self._monitors.clear()


def _device(tid):
    from device.telescope import get_seestar_device

    return get_seestar_device(tid)


def _site(tid):
    try:
        frame = _device(tid).site_altaz_frame
    except (KeyError, AttributeError):
        frame = None
    return _ss.scope_site(tid, frame)


def _travel(tid, wrapped):
    from device.plant_limits import AzimuthLimits, CumulativeAzTracker

    limits = AzimuthLimits.for_telescope(tid)
    if limits is None:
        raise ValueError("mount limits unavailable")
    tracker = CumulativeAzTracker.for_telescope(tid, wrapped)
    limits = tracker.effective_limits(limits)
    return dict(
        cumulative_az_deg=tracker.cum_az_deg if tracker.initialized else None,
        az_bounds=(limits.usable_ccw_cum_deg, limits.usable_cw_cum_deg),
        el_bounds=(limits.el_usable_down_deg, limits.el_usable_up_deg),
    )


def _make_altaz_reader(tid):
    def _method_sync(method):
        dev = _device(tid)
        if not dev.is_connected:
            return None
        return dev.send_message_param_sync({"method": method})

    return _ss.make_scope_altaz_reader(_method_sync)


def _preempt(tid):
    dev = _device(tid)
    dev._motion.preempt()
    goto = dev.is_goto()
    dev.cancel_scheduler()
    if goto:
        # Stop the firmware operation before the escape. Do not wait for
        # its terminal event or let a stale reply restart the scheduler.
        dev.send_message_param(
            {"method": "iscope_stop_view", "params": {"stage": "AutoGoto"}}
        )


def _make_jog_command(tid):
    """Privilege is scoped to the local watchdog call on the target device."""
    from device.motor_reply import motion_reply_ok

    def _jog(speed, angle, dur_sec):
        dev = _device(tid)
        with dev._motion.emergency():
            reply = dev.send_message_param_sync(
                {
                    "method": "scope_speed_move",
                    "params": {
                        "speed": int(speed),
                        "angle": int(angle),
                        "dur_sec": int(dur_sec),
                    },
                }
            )
        if not motion_reply_ok(reply):
            raise RuntimeError("emergency motor command unconfirmed")

    return _jog


def _abort_active_sessions(telescope_id: Optional[int] = None) -> None:
    """Stop every mount-driving session on the affected scope: live
    tracker, rotation calibration, calibrate-motion, nighttime calibration
    (session + hands-free auto-runner), and the sky-visibility mapper.
    Covering all of them matters — any survivor re-slews right after the
    monitor's jog and re-trips it in a loop. Runs inside the monitor's
    trigger sequence; exceptions are caught per-manager so one failing
    teardown can't shield the rest."""
    import device.calibrate_motion as _cm
    import device.nighttime_calibration as _nc
    import device.rotation_calibration as _rc
    import device.visibility_mapper as _vm

    mgr = _lt.get_manager()
    stops = (
        ("live_tracker", lambda tid: mgr.stop(tid)),
        ("rotation_calibration", lambda tid: _rc.get_calibration_manager().stop(tid)),
        ("calibrate_motion", lambda tid: _cm.get_calibrate_motion_manager().stop(tid)),
        ("nighttime_calibration", lambda tid: _nc.get_nighttime_manager().stop(tid)),
        ("nighttime_auto", lambda tid: _nc.get_nighttime_auto_manager().stop(tid)),
        # force=True: the mapper's 5-minute minimum-runtime gate must not
        # delay an emergency abort.
        (
            "visibility_mapper",
            lambda tid: _vm.get_visibility_manager().stop(tid, force=True),
        ),
    )
    for dev in getattr(Config, "seestars", []) or []:
        tid = int(dev["device_num"])
        if telescope_id is not None and telescope_id != tid:
            continue
        for name, stop in stops:
            try:
                stop(tid)
            except Exception:
                logger.debug("%s stop raised for %s", name, dev, exc_info=True)


__all__ = ["LiveTrackerMain"]
