"""Closed-loop velocity control for Seestar azimuth and elevation.

The finite movers sample a coordinated trajectory and issue five-second
velocity commands using acceleration feed-forward and proportional position
feedback. The host independently bounds execution time and requests a
checked stop on exit. Do not enable sidereal tracking during a sweep.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Protocol, runtime_checkable

from astropy import units as u
from astropy.coordinates import AltAz, EarthLocation, SkyCoord
from astropy.time import Time

# Canonical angle helpers live in device.geometry (geometry.py was copied
# out of this module). Re-exported here so the many callers that still do
# `from device.velocity_controller import wrap_pm180, unwrap_az_series`
# keep working.
from device.geometry import (
    angular_separation_deg,
    unwrap_az_series,  # noqa: F401 — re-exported for external importers
    wrap_pm180,
)
from device.motor_reply import motion_reply_ok
from device.servo_core import AngleConv, AxisMode, MagFn, servo_tick


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Firmware / calibration constants (empirically measured on a Seestar S50)
# ---------------------------------------------------------------------------

SPEED_PER_DEG_PER_SEC = 237  # rate °/s ≈ speed / 237 (verified ±1% speed 80..1440)
MIN_DUR_S = 5  # firmware floor; dur_sec < 5 not used by convention
DUR_SEC_CAP = 10  # firmware ignores dur_sec > 10
MAIN_SPEED = 1440  # firmware-clamped max speed
MAIN_RATE_DEGS = 6.0  # ~6.09 °/s at speed=1440 (10 s burst avg)
PLAN_MAX_RATE_DEGS = 5.0  # Per-axis planner cap (°/s). 1°/s below the firmware
# clamp (~6°/s at speed=1440) so the feedback loop has
# headroom to add correction velocity without saturating.


# ---------------------------------------------------------------------------
# Velocity-controller tuning constants
# ---------------------------------------------------------------------------

VC_LOOP_DT_S = 0.5  # target control-loop period; real dt is HTTP-bound
VC_CMD_DUR_S = 5  # dur_sec TTL on every scope_speed_move.
# Sized from observed update-to-update p99
# (~2.0s across step_response, controller,
# chirp data) with ~2.5x headroom. Shorter
# than the 10s firmware cap so a controller
# crash commits to at most v_max*5 = 30° of
# uncommanded motion instead of 60°. Still
# above the 5s MIN_DUR_S floor.
VC_KP = 0.3  # proportional gain (°/s of rate per ° of error)
VC_KD = 0.4  # derivative gain (°/s per (°/s measured rate))
VC_MAX_RATE_DEGS = 6.0
VC_MIN_SPEED = 40  # approach floor. Phase 1 deadband probe shows
# motion at 100% of linear model (speed/237)
# for every tested speed 20..200; the true
# stiction floor is below 20. 40 keeps a safety
# margin without being excessively conservative.
VC_FINE_MIN_SPEED = 20  # fine-finish floor. Phase 1: speed=20 produces
# +0.085 °/s (matches expected +0.084 within 1%).
VC_FINE_THRESHOLD_FACTOR = 4.0  # use fine floor when |error| <= this × tol
VC_MAIN_CLOSE_ENOUGH_DEG = 2.0
VC_STUCK_MIN_S = 2.0
VC_STUCK_MOVE_FRAC = 0.2
VC_MAX_HALVINGS = 4
VC_DEFAULT_TIMEOUT_S = 120
VC_TAU_S = 0.348  # first-order τ for the plant model. Used by
# move_azimuth_to_ff / move_elevation_to_ff / move_to_ff
# for velocity feedforward v_cmd = v_ref + τ·a_ref + FB.
# Phase 1 fit (fw-timestamped step_response data,
# 20 bursts, trimmed to motor_active window):
# tau=0.348s, k_dc=0.996, train pos-RMSE 0.70°.
# Previous default was 0.8s; the high-τ value
# came from un-trimmed per-burst fits.
VC_USE_PREDICTOR = True


@runtime_checkable
class MountClient(Protocol):
    """Any object exposing the Alpaca-style method_sync RPC."""

    def method_sync(self, method: str, params: Any = None) -> Any: ...


FallbackGotoFn = Callable[[MountClient, float, float, EarthLocation], bool]
"""Signature: (cli, target_az_deg, target_alt_deg, loc) -> True on arrival."""


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def _rate_to_speed(rate_degs: float) -> int:
    """Convert a desired signed rate °/s to an unsigned firmware speed unit."""
    return int(round(abs(rate_degs) * SPEED_PER_DEG_PER_SEC))


class MotionCommandError(RuntimeError):
    """The mount did not acknowledge a speed command. Its state is uncertain."""


class _MoveClock:
    """Align references to the encoder clock, bound every move on the host.

    Some mounts omit Timestamp, or only resolve whole seconds. Use host
    elapsed time when absent and tolerate a short duplicate interval. A
    stall, reset or jump must never extend the command stream indefinitely.
    """

    _SLACK_S = 2.0  # observed p99 command interval

    def __init__(self, start, fw_start, duration, settle_s):
        self.start = self.last_progress = start
        self.fw_start = self.last_fw = fw_start
        self.deadline = start + duration + settle_s + self._SLACK_S
        if not math.isfinite(self.deadline):
            raise ValueError("invalid finite-move deadline")

    def check_deadline(self):
        if time.monotonic() >= self.deadline:
            raise MotionCommandError("finite move exceeded monotonic deadline")

    def sample(self, fw_now, host_elapsed):
        self.check_deadline()
        if self.fw_start is None:
            return host_elapsed
        now = time.monotonic()
        if fw_now is None:
            raise MotionCommandError("firmware timestamp disappeared")
        if fw_now < self.last_fw:
            raise MotionCommandError("firmware timestamp went backwards")
        if fw_now > self.last_fw:
            self.last_progress, self.last_fw = now, fw_now
        elif now - self.last_progress >= self._SLACK_S:
            raise MotionCommandError("firmware timestamp stalled")
        elapsed = fw_now - self.fw_start
        if abs(elapsed - (now - self.start)) > self._SLACK_S:
            raise MotionCommandError("firmware timestamp out of sync with host")
        return elapsed


def _check_tick_path(
    cli,
    cmd,
    clock,
    read_start,
    az,
    el,
    previous_rate,
    loc,
    frame,
    *,
    limits=None,
    tracker=None,
    el_min_deg=None,
    el_max_deg=None,
    unstowing=False,
    homing=False,
):
    """Only authorize a refresh while the measured command path is valid."""
    from device.sun_safety import check_command_path, command_sun_options

    if cmd.speed:
        options = command_sun_options(getattr(cli, "device", None), frame, loc)
        reason, message = check_command_path(
            tracker.cum_az_deg if tracker is not None else az,
            el,
            cmd.angle,
            cmd.speed,
            cmd.dur_sec,
            frame=frame,
            encoder_az=az,
            options=options,
            limits=limits,
            el_min_deg=el_min_deg,
            el_max_deg=el_max_deg,
            age_s=time.monotonic() - read_start,
            previous_rate=previous_rate,
            unstowing=unstowing,
            homing=homing,
        )
        if reason:
            raise MotionCommandError(f"{reason}: {message}")
        if time.monotonic() - read_start > 2:
            raise MotionCommandError("encoder reading expired during path check")
    clock.check_deadline()
    return cmd.speed / SPEED_PER_DEG_PER_SEC


class MotionCancelled(Exception):
    """A caller requested cancellation of an in-progress move."""


def _check_cancelled(stop_signal: threading.Event | None) -> None:
    if stop_signal is not None and stop_signal.is_set():
        raise MotionCancelled("move cancelled")


def _wait_motion(delay: float, stop_signal: threading.Event | None) -> None:
    if stop_signal is None:
        time.sleep(delay)
    elif stop_signal.wait(timeout=delay):
        raise MotionCancelled("move cancelled")


def _send_speed_move(cli: MountClient, speed: int, angle: int, dur_sec: int) -> None:
    # A lost reply can mean the command is already active. Never retry it.
    operation = "scope_speed_move" if speed else "motor-stop"
    try:
        reply = cli.method_sync(
            "scope_speed_move",
            {"speed": int(speed), "angle": int(angle), "dur_sec": int(dur_sec)},
        )
    except Exception as exc:
        raise MotionCommandError(f"{operation} failed: {exc}") from exc
    if not motion_reply_ok(reply):
        raise MotionCommandError(f"{operation} not acknowledged: {reply!r}")


def speed_move(cli: MountClient, speed: int, angle: int, dur_sec: int) -> None:
    """Issue a single scope_speed_move. Caller owns sequencing / timing.

    Refuses while `SunSafetyMonitor` holds the emergency lockout — see
    `device.sun_safety`. The monitor's own jog bypasses this wrapper by
    calling `cli.method_sync("scope_speed_move", ...)` directly, so it
    stays the single privileged motion source during the lockout window.
    """
    # Lazy import so this module stays importable without the sun_safety
    # module in minimal environments (scripts, unit tests of other parts).
    from device.sun_safety import SunSafetyLocked, sun_safety_is_locked_out

    if sun_safety_is_locked_out(getattr(cli, "device", None)):
        raise SunSafetyLocked(
            "sun-safety emergency lockout active — speed_move refused"
        )
    _send_speed_move(cli, speed, angle, dur_sec)


def stop_motion(
    cli: MountClient, *, telescope_id: int | None = None, dur_sec: int = 1
) -> None:
    """Stop even during lockout, except while the monitor owns a bounded jog."""
    from device.sun_safety import sun_safety_jog_in_progress

    if telescope_id is None:
        telescope_id = getattr(cli, "device", None)
    if sun_safety_jog_in_progress(telescope_id):
        logger.warning("motor-stop skipped: sun-safety jog in progress")
        return
    _send_speed_move(cli, 0, 0, dur_sec)


@contextmanager
def _motor_stop_on_exit(cli: MountClient) -> Iterator[None]:
    """End every FF loop with a checked stop, including after cancellation."""
    try:
        yield
    except BaseException as primary:
        try:
            stop_motion(cli)
        except MotionCommandError as cleanup:
            logger.warning("motor-stop on FF tick-loop exit failed", exc_info=True)
            # A failed stop must not look like a successful cancellation.
            raise MotionCommandError(f"{primary}; {cleanup}") from primary
        raise
    else:
        stop_motion(cli)


def wait_for_mount_idle(
    cli: MountClient,
    timeout_s: float,
    poll_s: float = 0.3,
    *,
    stop_signal: threading.Event | None = None,
) -> tuple[bool, float]:
    """Poll mount state until move_type == "none" or timeout.

    Returns (idle, elapsed_s). Polling via get_device_state does NOT cancel
    an active scope_speed_move (probed at 0.3 s cadence).
    """
    t0 = time.monotonic()
    deadline = t0 + timeout_s
    while time.monotonic() < deadline:
        _check_cancelled(stop_signal)
        try:
            resp = cli.method_sync("get_device_state", {"keys": ["mount"]})
            mt = resp["result"]["mount"].get("move_type", "none")
            if mt == "none":
                return True, time.monotonic() - t0
        except Exception:
            pass
        _wait_motion(poll_s, stop_signal)
    return False, time.monotonic() - t0


def measure_altaz(cli: MountClient, loc: EarthLocation) -> tuple[float, float]:
    """Read raw encoder (alt°, az°) with az wrapped to [-180, +180)."""
    alt, az, _ = measure_altaz_timed(cli, loc)
    return alt, az


def measure_altaz_timed(
    cli: MountClient,
    loc: EarthLocation,
    *,
    stop_signal: threading.Event | None = None,
) -> tuple[float, float, Optional[float]]:
    """Read raw motor-encoder alt/az + firmware timestamp.

    Source: `scope_get_horiz_coord` → `[alt_encoder, az_encoder]`. Both
    values are in the mount's internal encoder frame — NOT sky alt/az.
    They're invariant to tripod rotation, independent of compass, and
    update live whenever the respective motor moves.

    Previously this used `scope_get_equ_coord` + astropy conversion,
    which only tracks live when the scope has been plate-solve-aligned
    in the current power session — without alignment, ra/dec is stale.
    The raw encoder path is always correct, so we use it unconditionally.

    `loc` is kept in the signature for backward compat but unused.

    Returns `(alt, az, firmware_t)`. `az` is wrapped to `[-180, +180)`.
    On a malformed OR non-finite response, retry once before raising —
    single-sample glitches shouldn't tear down a multi-second trajectory,
    but a NaN/Inf encoder reading must never propagate into the control law
    or the cumulative-az tracker (where it would poison state permanently).
    """
    del loc  # intentionally unused; raw encoder values are location-agnostic

    def _call_once():
        _check_cancelled(stop_signal)
        resp = cli.method_sync("scope_get_horiz_coord")
        if not isinstance(resp, dict) or "result" not in resp:
            return None, resp
        try:
            alt = float(resp["result"][0])
            az = float(resp["result"][1])
        except (TypeError, ValueError, IndexError, KeyError):
            return None, resp
        if not (math.isfinite(alt) and math.isfinite(az)):
            return None, resp
        return resp, resp

    resp, raw = _call_once()
    if resp is None:
        _wait_motion(0.1, stop_signal)
        resp, raw = _call_once()
    if resp is None:
        raise RuntimeError(
            f"scope_get_horiz_coord returned unexpected payload: {raw!r}"
        )
    result = resp["result"]
    # Firmware returns [alt, az] as a 2-element list.
    alt_deg = float(result[0])
    az_deg = float(result[1])
    ts_raw = resp.get("Timestamp")
    fw_t: Optional[float] = None
    if ts_raw is not None:
        try:
            fw_t = float(ts_raw)
        except (TypeError, ValueError):
            fw_t = None
        if fw_t is not None and not math.isfinite(fw_t):
            raise MotionCommandError("non-finite firmware timestamp")
    return alt_deg, wrap_pm180(az_deg), fw_t


def set_tracking(cli: MountClient, enabled: bool) -> None:
    """Enable/disable firmware sidereal tracking.

    Disable for auto-level sweeps: on stop the firmware otherwise drives
    the mount at up to max slew speed toward stale targets. Observed
    ~5 °/s backward drift between sweep steps until this was disabled.

    Failures are logged at WARNING and swallowed — the call is advisory
    (no caller has a recovery path) but operators need visibility when
    it silently fails (e.g. ``goto_origin`` then proceeds straight into
    cable-hard-stop strikes).
    """
    try:
        cli.method_sync("scope_set_track_state", enabled)
    except Exception as exc:
        logger.warning("set_tracking(%s) failed: %s", enabled, exc)


# ---------------------------------------------------------------------------
# Pure feedforward controller (Phase 2.1)
# ---------------------------------------------------------------------------


def move_azimuth_to_ff(
    cli: MountClient,
    target_az_deg: float,
    cur_az_deg: float,
    loc: EarthLocation,
    target_alt_deg: float,
    tag: str = "",
    position_logger: Any = None,
    v_max: float = PLAN_MAX_RATE_DEGS,
    a_max: float = 4.0,
    j_max: float = 12.0,
    tick_dt: float = 0.5,
    settle_s: float = 1.5,
    cold_start_lag_s: float = 0.0,
    profile: str = "scurve",
    az_forbidden_deg: Optional[float] = None,
    az_limits: Optional[Any] = None,  # plant_limits.AzimuthLimits
    az_tracker: Optional[Any] = None,  # plant_limits.CumulativeAzTracker
    kp_pos: float = 0.5,
    v_corr_max: float = 2.0,
    arrive_tolerance_deg: float = 0.3,
    settle_max_s: float = 5.0,
    converged_ticks_required: int = 2,
    fallback_residual_deg: float = 2.0,
    fallback_goto_fn: Optional[FallbackGotoFn] = None,
    mount_frame: Any = None,
) -> tuple[float, float, dict]:
    """Closed-loop FF+FB azimuth mover.

    At every tick: `v_cmd = v_ff(t) + kp_pos * position_error`, clamped
    to ±v_corr_max for the correction term and ±v_max for the total.

    The plant's trajectory-time is derived from the firmware `Timestamp`
    (not host monotonic) so the error is compared against the correct
    reference despite RPC latency jitter. After the trajectory ends the
    loop keeps running at ref_vel=0 + correction until |error| is within
    `arrive_tolerance_deg` for `converged_ticks_required` consecutive
    ticks or `settle_max_s` elapses.

    Plant model: first-order lag with tau = VC_TAU_S (~0.348 s), k_dc ≈ 1.
    Phase 1 showed warm dead time ≈ 0 s; cold-start is ~0.5 s. The
    closed-loop P feedback absorbs cold-start lag automatically
    (position error accumulates during dead time → v_corr saturates to
    v_corr_max → plant catches up once warm). `cold_start_lag_s` > 0
    adds a pre-trajectory hold, only useful when running pure-FF
    (kp_pos=0) for research.

    Args:
        v_max, a_max, j_max: trajectory planner limits.
        profile: "scurve" (default, smoother first-tick cmd) or "trapezoid".
        tick_dt: command-issue interval (s). ~0.5 s given RPC round-trip.
        settle_s: delay after the final `speed=0` stop before reading
            final position. Covers plant first-order decay + poll wiggle.
        kp_pos: position-error gain (1/s). v_corr = kp_pos · pos_err.
            Set 0 to disable feedback (legacy pure-FF).
        v_corr_max: max |v_corr| in deg/s. Keeps v_corr bounded during
            cold-start windup.
        arrive_tolerance_deg: post-trajectory convergence threshold.
        settle_max_s: max time after trajectory end to wait for convergence.
        converged_ticks_required: # consecutive ticks below tolerance
            required to exit early.
        fallback_residual_deg: if final |residual| exceeds this and
            fallback_goto_fn is provided, invoke iscope fallback.

    Returns (measured_alt, measured_az, stats).
    """
    # Import here to avoid circular imports (trajectory depends on vc).
    from device.trajectory import scurve_profile, trapezoidal_profile

    if profile not in ("trapezoid", "scurve"):
        raise ValueError(f"unknown profile {profile!r}; expected trapezoid or scurve")

    stats = {
        "controller": "ff_fb" if kp_pos > 0 else "ff",
        "profile": profile,
        "kp_pos": kp_pos,
        "v_corr_max": v_corr_max,
        "trajectory_duration_s": 0.0,
        "commands_issued": 0,
        "ticks": 0,
        "tick_dt_mean_s": 0.0,
        "tick_dt_max_s": 0.0,
        "final_residual_deg": None,
        "max_tracking_err_deg": 0.0,
        "mean_tracking_err_deg": 0.0,
        "max_position_error_deg": 0.0,
        "max_v_corr_degs": 0.0,
        "settle_time_s": 0.0,
        "converged": False,
        "fallback_goto_used": False,
        "wall_time_s": 0.0,
        "cold_start_lag_s": cold_start_lag_s,
        # Compat keys for StepResult harness (shared with PD/velocity mode)
        "iterations": 0,
        "sign_flips": 0,
        "rate_ceiling_halvings": 0,
        "loop_dt_mean_s": 0.0,
        "loop_dt_max_s": 0.0,
        "stuck_bail": False,
    }

    # Cable-wrap-aware planning: when `az_limits` + `az_tracker` are
    # given, pick a cumulative target that stays within the mount's
    # usable cable range, and plan in cumulative (unwrapped) space via
    # `wrap_target=False`. Otherwise fall back to the legacy wrapped
    # planner with `az_forbidden_deg`.
    if az_limits is not None and az_tracker is None:
        raise ValueError("cable limits require an azimuth tracker")
    use_cumulative = az_limits is not None
    if use_cumulative:
        from device.plant_limits import pick_cum_target

        p0_plan = az_tracker.update(cur_az_deg)
        p_target_plan = pick_cum_target(
            cum_cur_deg=p0_plan,
            wrapped_cur_deg=cur_az_deg,
            wrapped_target_deg=target_az_deg,
            limits=az_limits,
        )
    else:
        p0_plan = cur_az_deg
        p_target_plan = target_az_deg

    if profile == "scurve":
        traj = scurve_profile(
            p0=p0_plan,
            v0=0.0,
            p_target=p_target_plan,
            v_max=v_max,
            a_max=a_max,
            j_max=j_max,
            tick_dt=tick_dt,
            t_offset=cold_start_lag_s,
            az_forbidden_deg=az_forbidden_deg,
            wrap_target=not use_cumulative,
        )
    else:
        traj = trapezoidal_profile(
            p0=p0_plan,
            v0=0.0,
            p_target=p_target_plan,
            v_max=v_max,
            a_max=a_max,
            tick_dt=tick_dt,
            t_offset=cold_start_lag_s,
            az_forbidden_deg=az_forbidden_deg,
            wrap_target=not use_cumulative,
        )
    stats["trajectory_duration_s"] = traj.total_duration

    if traj.total_duration == 0.0:
        # Already at target; just measure and return.
        measured_alt, measured_az = measure_altaz(cli, loc)
        stats["final_residual_deg"] = wrap_pm180(target_az_deg - measured_az)
        return measured_alt, measured_az, stats

    if position_logger is not None:
        position_logger.set_phase("ff_move")
        position_logger.mark_event(
            "ff_start",
            target_az=target_az_deg,
            cur_az=cur_az_deg,
            traj_duration_s=traj.total_duration,
            v_max=v_max,
            a_max=a_max,
            j_max=j_max,
            tick_dt=tick_dt,
            cold_start_lag_s=cold_start_lag_s,
            profile=profile,
            kp_pos=kp_pos,
            v_corr_max=v_corr_max,
            az_forbidden_deg=az_forbidden_deg,
        )

    # Prime: baseline fw_t so `t_plant = fw_t - fw_t_start` maps firmware
    # clock into trajectory time. The first sample is taken here, and the
    # trajectory-time clock begins from this fw_t.
    _, _, fw_t_start = measure_altaz_timed(cli, loc)
    t_wall_start = time.monotonic()
    clock = _MoveClock(t_wall_start, fw_t_start, traj.total_duration, settle_max_s)

    tick_dts: list[float] = []
    tracking_errs: list[float] = []
    position_errs_abs: list[float] = []
    prev_tick_t = t_wall_start
    tick_idx = 0
    converged_count = 0
    t_settle_enter = None  # wall time when loop entered post-trajectory phase

    # Wrap the FF tick-loop in _motor_stop_on_exit so a SunSafetyLocked
    # (or any other exception) raised mid-loop still issues the firmware
    # motor-stop. Without this guard, the post-loop speed_move(cli, 0, 0, 1)
    # is bypassed and the motor free-runs until the VC_CMD_DUR_S TTL
    # expires — bounded uncommanded motion of up to v_max × 5 s ≈ 30°.
    previous_rate = 0.0
    with _motor_stop_on_exit(cli):
        while True:
            now = time.monotonic()
            t_rel = now - t_wall_start

            # Measure plant first so the correction uses fresh data.
            measured_alt, measured_az, fw_t_now = measure_altaz_timed(cli, loc)

            # Advance cumulative tracker (if any) with the fresh wrapped reading.
            if az_tracker is not None:
                az_tracker.update(measured_az)

            # Plant's trajectory-time (fw-clock based for RPC-jitter immunity).
            t_plant = clock.sample(fw_t_now, t_rel)
            t_plant_clamped = max(0.0, min(t_plant, traj.total_duration))

            # Single reference: use t_plant so ref.pos is compared against the
            # plant state at the same timestamp (error signal) AND ref.vel
            # is the trajectory rate at "now" as the plant sees it. Splitting
            # into two refs (one at t_rel for cmd, one at t_plant for error)
            # introduces a phase offset equal to RPC latency.
            # When planning in cumulative coords, ref.pos lives in the same
            # unwrapped frame as az_tracker.cum_az_deg and the trajectory can
            # span multiple wraps — diff them directly. Wrapped mode compares
            # against the wrapped measurement with wrap_pm180.
            ref = traj.sample(t_plant_clamped)
            if use_cumulative:
                position_error = ref.pos - az_tracker.cum_az_deg
            else:
                position_error = wrap_pm180(ref.pos - measured_az)

            # Shared FF+FB control law + quantization (device.servo_core).
            # Feedforward inverts the first-order plant lag (v_cmd leads the
            # reference by τ·a; for a 1/(τs+1) plant v_ref + τ·a_ref tracks
            # v_ref exactly, VC_TAU_S = 0.348s from Phase 1 sysid). The command
            # is clamped at the PLANT's max rate (MAIN_RATE_DEGS), not the
            # planner cruise speed (v_max) — the τ·a_ref term can briefly push
            # v_ff above v_max during accel (≈ 0.348 × 4.0 = 1.4°/s); the 6°/s
            # clamp caps at the plant limit and preserves the 1°/s FB headroom.
            # AZ axis: angle 0 (+az) / 180 (−az); fine floor keeps the angle.
            cmd, diag = servo_tick(
                ref_vel_az=ref.vel,
                ref_acc_az=ref.acc,
                err_az=position_error,
                ref_vel_el=0.0,
                ref_acc_el=0.0,
                err_el=0.0,
                kp_pos=kp_pos,
                v_corr_max=v_corr_max,
                tau_s=VC_TAU_S,
                v_limit=MAIN_RATE_DEGS,
                axis_mode=AxisMode.AZ,
                fine_min_speed=VC_FINE_MIN_SPEED,
                dur_sec=VC_CMD_DUR_S,
            )
            v_corr = diag.v_corr_az
            v_ff = diag.v_ff_az
            cmd_vel = diag.v_cmd_az
            speed_cmd = cmd.speed
            angle_cmd = cmd.angle

            previous_rate = _check_tick_path(
                cli,
                cmd,
                clock,
                now,
                measured_az,
                measured_alt,
                previous_rate,
                loc,
                mount_frame,
                limits=az_limits,
                tracker=az_tracker,
            )
            speed_move(cli, speed_cmd, angle_cmd, cmd.dur_sec)
            stats["commands_issued"] += 1

            tracking_errs.append(abs(position_error))
            position_errs_abs.append(abs(position_error))
            if abs(v_corr) > stats["max_v_corr_degs"]:
                stats["max_v_corr_degs"] = abs(v_corr)

            if position_logger is not None:
                position_logger.mark_event(
                    "ff_tick",
                    t_rel=t_rel,
                    fw_t=fw_t_now,
                    t_plant=t_plant,
                    ref_pos=ref.pos,
                    ref_vel=ref.vel,
                    ref_acc=ref.acc,
                    meas_az=measured_az,
                    tracking_err_deg=abs(position_error),
                    position_error_deg=position_error,
                    v_ff_degs=v_ff,
                    v_corr_degs=v_corr,
                    cmd_vel_degs=cmd_vel,
                    cmd_speed=speed_cmd,
                    cmd_angle=angle_cmd,
                )

            tick_dts.append(now - prev_tick_t)
            prev_tick_t = now
            tick_idx += 1

            # Termination — two distinct phases.
            if t_plant < traj.total_duration:
                # Still following the trajectory; keep going.
                pass
            else:
                # Past the trajectory; ref_vel=0 from here on, feedback holds
                # the plant at p_target. Count consecutive converged ticks.
                if t_settle_enter is None:
                    t_settle_enter = now
                if abs(position_error) <= arrive_tolerance_deg:
                    converged_count += 1
                else:
                    converged_count = 0
                if converged_count >= converged_ticks_required:
                    stats["converged"] = True
                    break
                if (now - t_settle_enter) >= settle_max_s:
                    break

            # Deadline-based sleep to next tick.
            next_tick_t = t_wall_start + tick_idx * tick_dt
            sleep_dt = next_tick_t - time.monotonic()
            if sleep_dt > 0:
                time.sleep(sleep_dt)

    # Reached only on clean break — on any exception the motor-stop in
    # _motor_stop_on_exit fires and the exception propagates here.
    stats["commands_issued"] += 1
    wait_for_mount_idle(cli, timeout_s=3.0)
    if settle_s > 0:
        time.sleep(settle_s)

    measured_alt, measured_az = measure_altaz(cli, loc)
    stats["final_residual_deg"] = wrap_pm180(target_az_deg - measured_az)
    if az_tracker is not None:
        az_tracker.update(measured_az)
    stats["ticks"] = tick_idx
    stats["iterations"] = tick_idx  # compat
    if tick_dts:
        reals = tick_dts[1:] if len(tick_dts) > 1 else tick_dts
        stats["tick_dt_mean_s"] = sum(reals) / len(reals)
        stats["tick_dt_max_s"] = max(reals)
        stats["loop_dt_mean_s"] = stats["tick_dt_mean_s"]  # compat
        stats["loop_dt_max_s"] = stats["tick_dt_max_s"]  # compat
    if tracking_errs:
        stats["max_tracking_err_deg"] = max(tracking_errs)
        stats["mean_tracking_err_deg"] = sum(tracking_errs) / len(tracking_errs)
    if position_errs_abs:
        stats["max_position_error_deg"] = max(position_errs_abs)
    if t_settle_enter is not None:
        stats["settle_time_s"] = prev_tick_t - t_settle_enter
    stats["wall_time_s"] = time.monotonic() - t_wall_start

    if position_logger is not None:
        position_logger.mark_event(
            "ff_done",
            final_residual_deg=stats["final_residual_deg"],
            max_tracking_err_deg=stats["max_tracking_err_deg"],
            max_position_error_deg=stats["max_position_error_deg"],
            max_v_corr_degs=stats["max_v_corr_degs"],
            converged=stats["converged"],
            settle_time_s=stats["settle_time_s"],
            ticks=tick_idx,
        )

    # Fallback on large residual.
    if (
        fallback_goto_fn is not None
        and stats["final_residual_deg"] is not None
        and abs(stats["final_residual_deg"]) > fallback_residual_deg
    ):
        logger.info(
            "%s FF: final residual %+.3f° exceeds %s° — falling back to iscope",
            tag,
            stats["final_residual_deg"],
            fallback_residual_deg,
        )
        stats["fallback_goto_used"] = True
        if position_logger is not None:
            position_logger.set_phase("ff_fallback_goto")
            position_logger.mark_event("ff_fallback_issue")
        ok = bool(fallback_goto_fn(cli, target_az_deg, target_alt_deg, loc))
        if ok:
            logger.info("%s FF: fallback iscope arrived", tag)
        measured_alt, measured_az = measure_altaz(cli, loc)
        stats["final_residual_deg"] = wrap_pm180(target_az_deg - measured_az)

    return measured_alt, measured_az, stats


def move_azimuth_to_with_correction(
    cli: MountClient,
    target_az_deg: float,
    cur_az_deg: float,
    loc: EarthLocation,
    target_alt_deg: float,
    tag: str = "",
    position_logger: Any = None,
    arrive_tolerance_deg: float = 0.3,
    v_max: float = PLAN_MAX_RATE_DEGS,
    a_max: float = 4.0,
    j_max: float = 12.0,
    tick_dt: float = 0.5,
    settle_s: float = 1.5,
    cold_start_lag_s: float = 0.0,
    profile: str = "scurve",
    az_forbidden_deg: Optional[float] = None,
    az_limits: Optional[Any] = None,
    az_tracker: Optional[Any] = None,
    kp_pos: float = 0.5,
    v_corr_max: float = 2.0,
    settle_max_s: float = 5.0,
    fallback_residual_deg: float = 2.0,
    fallback_goto_fn: Optional[FallbackGotoFn] = None,
) -> tuple[float, float, dict]:
    """Alias for `move_azimuth_to_ff` with closed-loop feedback enabled.

    Historically this function ran the FF trajectory open-loop then did a
    post-hoc nudge loop to close the residual. The closed-loop variant in
    `move_azimuth_to_ff` (kp_pos > 0) holds the plant at the reference
    during the move AND past the trajectory end, removing the need for a
    separate correction phase.

    Kept as a named entry point so callers passing `arrive_tolerance_deg`
    get the expected convergence semantics.
    """
    return move_azimuth_to_ff(
        cli,
        target_az_deg=target_az_deg,
        cur_az_deg=cur_az_deg,
        loc=loc,
        target_alt_deg=target_alt_deg,
        tag=tag,
        position_logger=position_logger,
        v_max=v_max,
        a_max=a_max,
        j_max=j_max,
        tick_dt=tick_dt,
        settle_s=settle_s,
        cold_start_lag_s=cold_start_lag_s,
        profile=profile,
        az_forbidden_deg=az_forbidden_deg,
        az_limits=az_limits,
        az_tracker=az_tracker,
        kp_pos=kp_pos,
        v_corr_max=v_corr_max,
        arrive_tolerance_deg=arrive_tolerance_deg,
        settle_max_s=settle_max_s,
        fallback_residual_deg=fallback_residual_deg,
        fallback_goto_fn=fallback_goto_fn,
    )


# ---------------------------------------------------------------------------
# Unwind helper (restore cable headroom before dynamic tracking)
# ---------------------------------------------------------------------------


def unwind_azimuth(
    cli: MountClient,
    loc: EarthLocation,
    az_tracker: Any,
    az_limits: Any,
    threshold_deg: float = 180.0,
    tag: str = "[unwind]",
    position_logger: Any = None,
    **move_kwargs: Any,
) -> tuple[float, float, dict]:
    """Move the mount back toward cumulative 0 (cable midpoint) if the
    current cumulative az exceeds ``threshold_deg`` in either direction.

    Why: dynamic tracking (e.g. chasing a plane) can burn cable budget
    fast. Start each such track from near the midpoint so both sides
    have ~full headroom. When already within `threshold_deg` of center,
    no motion is issued and an informational stats dict is returned.

    Drives cumulative az to 0 **explicitly** via `move_to_ff(...,
    force_cum_az_target=0.0)` — the same mechanism `goto_origin` uses to
    recenter. Going through the wrapped-target path (`pick_cum_target`)
    would pick the shorter *wrapped* delta, which from a wound-up state
    (e.g. cum=+300°) lands at ±360° — winding *further* toward a hard stop
    instead of unwinding. Forcing the cumulative target sidesteps that.
    """
    cum_cur = az_tracker.cum_az_deg
    if abs(cum_cur) <= threshold_deg:
        return (
            0.0,
            0.0,
            {
                "controller": "unwind_noop",
                "cum_cur_deg": cum_cur,
                "threshold_deg": threshold_deg,
                "final_residual_deg": 0.0,
                "fallback_goto_used": False,
                "iterations": 0,
                "sign_flips": 0,
                "rate_ceiling_halvings": 0,
                "commands_issued": 0,
                "loop_dt_mean_s": 0.0,
                "loop_dt_max_s": 0.0,
                "stuck_bail": False,
                "wall_time_s": 0.0,
            },
        )
    # Measure to anchor the tracker + read current el so we hold it steady.
    alt_cur, wrapped_cur, _ = measure_altaz_timed(cli, loc)
    az_tracker.update(wrapped_cur)
    # Wrapped az that corresponds to cumulative 0 — used only for residual
    # reporting; the actual planning target is forced to cum=0 below.
    target_wrapped = wrap_pm180(wrapped_cur - az_tracker.cum_az_deg)
    logger.info(
        "%s unwind: cum=%+.3f° -> drive cumulative az to 0 "
        "(wrapped target %+.3f°, cable center)",
        tag,
        az_tracker.cum_az_deg,
        target_wrapped,
    )
    return move_to_ff(
        cli,
        target_az_deg=target_wrapped,
        target_el_deg=alt_cur,  # hold elevation where it is
        cur_az_deg=wrapped_cur,
        cur_el_deg=alt_cur,
        loc=loc,
        tag=tag,
        position_logger=position_logger,
        az_limits=az_limits,
        az_tracker=az_tracker,
        force_cum_az_target=0.0,
        **move_kwargs,
    )


# ---------------------------------------------------------------------------
# Elevation closed-loop FF+FB controller (Phase 4.3)
# ---------------------------------------------------------------------------


def move_elevation_to_ff(
    cli: MountClient,
    target_el_deg: float,
    cur_el_deg: float,
    loc: EarthLocation,
    tag: str = "",
    position_logger: Any = None,
    v_max: float = PLAN_MAX_RATE_DEGS,
    a_max: float = 4.0,
    j_max: float = 12.0,
    tick_dt: float = 0.5,
    settle_s: float = 1.5,
    profile: str = "scurve",
    el_min_deg: Optional[float] = None,
    el_max_deg: Optional[float] = None,
    kp_pos: float = 0.5,
    v_corr_max: float = 2.0,
    arrive_tolerance_deg: float = 0.3,
    settle_max_s: float = 5.0,
    converged_ticks_required: int = 2,
    mount_frame: Any = None,
) -> tuple[float, float, dict]:
    """Closed-loop FF+FB elevation mover.

    Same architecture as `move_azimuth_to_ff` but for the elevation axis:
    - Firmware angles: 90 (up / increasing el) and 270 (down).
    - Position from `scope_get_horiz_coord[0]` (el encoder).
    - No azimuth wrap (el is a bounded joint, not a rotary cable-wrap).
    - Simple `el_min_deg` / `el_max_deg` clamp on target instead of
      cumulative cable-wrap planning.

    Returns `(measured_alt, measured_az, stats)` — note both axes are
    read even though only el is controlled.
    """
    from device.trajectory import scurve_profile, trapezoidal_profile

    if profile not in ("trapezoid", "scurve"):
        raise ValueError(f"unknown profile {profile!r}")

    if el_min_deg is not None and target_el_deg < el_min_deg:
        target_el_deg = el_min_deg
    if el_max_deg is not None and target_el_deg > el_max_deg:
        target_el_deg = el_max_deg

    stats: dict[str, Any] = {
        "controller": "el_ff_fb" if kp_pos > 0 else "el_ff",
        "profile": profile,
        "kp_pos": kp_pos,
        "trajectory_duration_s": 0.0,
        "commands_issued": 0,
        "ticks": 0,
        "final_residual_deg": None,
        "max_position_error_deg": 0.0,
        "max_v_corr_degs": 0.0,
        "converged": False,
        "wall_time_s": 0.0,
        # Compat keys.
        "iterations": 0,
        "sign_flips": 0,
        "rate_ceiling_halvings": 0,
        "loop_dt_mean_s": 0.0,
        "loop_dt_max_s": 0.0,
        "stuck_bail": False,
        "fallback_goto_used": False,
    }

    # Elevation doesn't wrap — use raw delta (wrap_target=False).
    delta = target_el_deg - cur_el_deg
    if abs(delta) < 0.01:
        measured_alt, measured_az = measure_altaz(cli, loc)
        stats["final_residual_deg"] = target_el_deg - measured_alt
        return measured_alt, measured_az, stats

    if profile == "scurve":
        traj = scurve_profile(
            p0=cur_el_deg,
            v0=0.0,
            p_target=target_el_deg,
            v_max=v_max,
            a_max=a_max,
            j_max=j_max,
            tick_dt=tick_dt,
            wrap_target=False,
        )
    else:
        traj = trapezoidal_profile(
            p0=cur_el_deg,
            v0=0.0,
            p_target=target_el_deg,
            v_max=v_max,
            a_max=a_max,
            tick_dt=tick_dt,
            wrap_target=False,
        )
    stats["trajectory_duration_s"] = traj.total_duration

    if position_logger is not None:
        position_logger.set_phase("el_ff_move")
        position_logger.mark_event(
            "el_ff_start",
            target_el=target_el_deg,
            cur_el=cur_el_deg,
            traj_duration_s=traj.total_duration,
            v_max=v_max,
            a_max=a_max,
            profile=profile,
            kp_pos=kp_pos,
        )

    # Prime fw_t baseline.
    _, _, fw_t_start = measure_altaz_timed(cli, loc)
    t_wall_start = time.monotonic()
    clock = _MoveClock(t_wall_start, fw_t_start, traj.total_duration, settle_max_s)

    tick_dts: list[float] = []
    position_errs_abs: list[float] = []
    prev_tick_t = t_wall_start
    tick_idx = 0
    converged_count = 0
    t_settle_enter = None

    # Wrap the FF tick-loop in _motor_stop_on_exit; same rationale as
    # move_azimuth_to_ff (ensures motor-stop runs even on
    # SunSafetyLocked / RPC error mid-loop).
    previous_rate = 0.0
    with _motor_stop_on_exit(cli):
        while True:
            now = time.monotonic()
            t_rel = now - t_wall_start

            measured_alt, measured_az, fw_t_now = measure_altaz_timed(cli, loc)

            t_plant = clock.sample(fw_t_now, t_rel)
            t_plant_clamped = max(0.0, min(t_plant, traj.total_duration))

            ref = traj.sample(t_plant_clamped)
            position_error = ref.pos - measured_alt  # no wrap for el

            # Shared FF+FB control law + quantization (device.servo_core).
            # Feedforward plant-inversion v_cmd = v_ref + τ·a_ref + FB; see the
            # matching call in move_azimuth_to_ff for the derivation. EL axis:
            # angle 90 (+el) / 270 (−el); fine floor keeps the angle.
            cmd, diag = servo_tick(
                ref_vel_az=0.0,
                ref_acc_az=0.0,
                err_az=0.0,
                ref_vel_el=ref.vel,
                ref_acc_el=ref.acc,
                err_el=position_error,
                kp_pos=kp_pos,
                v_corr_max=v_corr_max,
                tau_s=VC_TAU_S,
                v_limit=MAIN_RATE_DEGS,
                axis_mode=AxisMode.EL,
                fine_min_speed=VC_FINE_MIN_SPEED,
                dur_sec=VC_CMD_DUR_S,
            )
            v_corr = diag.v_corr_el
            v_ff = diag.v_ff_el
            cmd_vel = diag.v_cmd_el
            speed_cmd = cmd.speed
            angle_cmd = cmd.angle

            previous_rate = _check_tick_path(
                cli,
                cmd,
                clock,
                now,
                measured_az,
                measured_alt,
                previous_rate,
                loc,
                mount_frame,
                el_min_deg=el_min_deg,
                el_max_deg=el_max_deg,
            )
            speed_move(cli, speed_cmd, angle_cmd, cmd.dur_sec)
            stats["commands_issued"] += 1

            position_errs_abs.append(abs(position_error))
            if abs(v_corr) > stats["max_v_corr_degs"]:
                stats["max_v_corr_degs"] = abs(v_corr)

            if position_logger is not None:
                position_logger.mark_event(
                    "el_ff_tick",
                    t_rel=t_rel,
                    fw_t=fw_t_now,
                    t_plant=t_plant,
                    ref_pos=ref.pos,
                    ref_vel=ref.vel,
                    ref_acc=ref.acc,
                    meas_el=measured_alt,
                    position_error_deg=position_error,
                    v_ff_degs=v_ff,
                    v_corr_degs=v_corr,
                    cmd_vel_degs=cmd_vel,
                    cmd_speed=speed_cmd,
                    cmd_angle=angle_cmd,
                )

            tick_dts.append(now - prev_tick_t)
            prev_tick_t = now
            tick_idx += 1

            if t_plant < traj.total_duration:
                pass
            else:
                if t_settle_enter is None:
                    t_settle_enter = now
                if abs(position_error) <= arrive_tolerance_deg:
                    converged_count += 1
                else:
                    converged_count = 0
                if converged_count >= converged_ticks_required:
                    stats["converged"] = True
                    break
                if (now - t_settle_enter) >= settle_max_s:
                    break

            next_tick_t = t_wall_start + tick_idx * tick_dt
            sleep_dt = next_tick_t - time.monotonic()
            if sleep_dt > 0:
                time.sleep(sleep_dt)

    # Reached only on clean break.
    stats["commands_issued"] += 1
    wait_for_mount_idle(cli, timeout_s=3.0)
    if settle_s > 0:
        time.sleep(settle_s)

    measured_alt, measured_az = measure_altaz(cli, loc)
    stats["final_residual_deg"] = target_el_deg - measured_alt
    stats["ticks"] = tick_idx
    stats["iterations"] = tick_idx
    if tick_dts:
        reals = tick_dts[1:] if len(tick_dts) > 1 else tick_dts
        stats["tick_dt_mean_s"] = sum(reals) / len(reals)
        stats["tick_dt_max_s"] = max(reals)
        stats["loop_dt_mean_s"] = stats["tick_dt_mean_s"]
        stats["loop_dt_max_s"] = stats["tick_dt_max_s"]
    if position_errs_abs:
        stats["max_position_error_deg"] = max(position_errs_abs)
    if t_settle_enter is not None:
        stats["settle_time_s"] = prev_tick_t - t_settle_enter
    stats["wall_time_s"] = time.monotonic() - t_wall_start

    if position_logger is not None:
        position_logger.mark_event(
            "el_ff_done",
            final_residual_deg=stats["final_residual_deg"],
            converged=stats["converged"],
            ticks=tick_idx,
        )

    return measured_alt, measured_az, stats


# ---------------------------------------------------------------------------
# Combined 2-axis controller (Phase 4.4)
# ---------------------------------------------------------------------------


def move_to_ff(
    cli: MountClient,
    target_az_deg: float,
    target_el_deg: float,
    cur_az_deg: float,
    cur_el_deg: float,
    loc: EarthLocation,
    tag: str = "",
    position_logger: Any = None,
    v_max: float = PLAN_MAX_RATE_DEGS,
    a_max: float = 4.0,
    j_max: float = 12.0,
    tick_dt: float = 0.5,
    settle_s: float = 1.5,
    profile: str = "scurve",
    az_limits: Optional[Any] = None,
    az_tracker: Optional[Any] = None,
    el_min_deg: Optional[float] = None,
    el_max_deg: Optional[float] = None,
    kp_pos: float = 0.5,
    v_corr_max: float = 2.0,
    arrive_tolerance_deg: float = 0.3,
    settle_max_s: float = 5.0,
    converged_ticks_required: int = 2,
    force_cum_az_target: Optional[float] = None,
    stop_signal: threading.Event | None = None,
    mount_frame: Any = None,
) -> tuple[float, float, dict]:
    """Closed-loop FF+FB 2-axis mover — az and el simultaneously.

    Plans one S-curve (or trapezoid) projected onto both axes,
    runs a single tick loop, and at every tick composes the two commanded
    velocities into one `scope_speed_move(speed, angle, dur)`:

        speed = |v_vec| · SPEED_PER_DEG_PER_SEC
        angle = atan2(v_el, v_az)   (firmware: 0=+az, 90=+el)

    `v_max` caps the planned rate of the faster axis. The command
    clamps each axis independently at MAIN_RATE_DEGS.

    Convergence: waits until BOTH axes are within `arrive_tolerance_deg`
    for `converged_ticks_required` consecutive ticks, or
    `settle_max_s` expires. A set `stop_signal` interrupts waits and raises
    MotionCancelled after stopping any active move.
    """
    import math
    from device.trajectory import scurve_profile_2d, trapezoidal_profile_2d

    _check_cancelled(stop_signal)
    if profile not in ("trapezoid", "scurve"):
        raise ValueError(f"unknown profile {profile!r}")

    # Clamp el target to limits.
    if el_min_deg is not None and target_el_deg < el_min_deg:
        target_el_deg = el_min_deg
    if el_max_deg is not None and target_el_deg > el_max_deg:
        target_el_deg = el_max_deg

    # Resolve az target (cumulative-aware if limits present).
    # When force_cum_az_target is set, it bypasses pick_cum_target and is
    # used as the cumulative planning target directly — needed for
    # cable-recentering, where the caller wants to unwind to cum=0 even
    # when the short wrapped path would go the other way.
    if az_limits is not None and az_tracker is None:
        raise ValueError("cable limits require an azimuth tracker")
    use_cum = az_limits is not None
    if use_cum:
        p0_az = az_tracker.update(cur_az_deg)
        if force_cum_az_target is not None:
            if not az_limits.contains_cum(force_cum_az_target):
                raise ValueError(
                    f"force_cum_az_target={force_cum_az_target:+.3f}° outside "
                    f"usable cable-wrap range "
                    f"[{az_limits.usable_ccw_cum_deg:+.1f}, "
                    f"{az_limits.usable_cw_cum_deg:+.1f}]"
                )
            p_target_az = force_cum_az_target
        else:
            from device.plant_limits import pick_cum_target

            p_target_az = pick_cum_target(
                p0_az,
                cur_az_deg,
                target_az_deg,
                az_limits,
            )
    else:
        p0_az = cur_az_deg
        p_target_az = target_az_deg

    # 2-D coordinated plan: straight line in (az, el) with both axes
    # arriving simultaneously. Returns a pair of PlannedTrajectory with
    # matched total_duration, so the existing tick loop samples cleanly.
    if profile == "scurve":
        traj_az, traj_el = scurve_profile_2d(
            p0_az=p0_az,
            p0_el=cur_el_deg,
            p_target_az=p_target_az,
            p_target_el=target_el_deg,
            v_max=v_max,
            a_max=a_max,
            j_max=j_max,
            tick_dt=tick_dt,
            wrap_az=not use_cum,
        )
    else:
        traj_az, traj_el = trapezoidal_profile_2d(
            p0_az=p0_az,
            p0_el=cur_el_deg,
            p_target_az=p_target_az,
            p_target_el=target_el_deg,
            v_max=v_max,
            a_max=a_max,
            tick_dt=tick_dt,
            wrap_az=not use_cum,
        )

    # 2-D coordinated plan produces matched durations for both axes; the
    # per-axis duration fields are kept for back-compat with existing log
    # consumers. path_len_deg distinguishes pure-axis vs diagonal moves.
    _delta_az_plan = (
        traj_az.points[-1].pos - traj_az.points[0].pos if traj_az.points else 0.0
    )
    _delta_el_plan = (
        traj_el.points[-1].pos - traj_el.points[0].pos if traj_el.points else 0.0
    )
    _path_len_deg = math.sqrt(
        _delta_az_plan * _delta_az_plan + _delta_el_plan * _delta_el_plan
    )

    stats: dict[str, Any] = {
        "controller": "2d_ff_fb",
        "profile": profile,
        "traj_az_duration_s": traj_az.total_duration,
        "traj_el_duration_s": traj_el.total_duration,
        "traj_path_len_deg": _path_len_deg,
        "commands_issued": 0,
        "ticks": 0,
        "final_residual_az_deg": None,
        "final_residual_el_deg": None,
        "max_pos_err_az_deg": 0.0,
        "max_pos_err_el_deg": 0.0,
        "converged": False,
        "wall_time_s": 0.0,
        # Compat keys.
        "final_residual_deg": None,
        "iterations": 0,
        "sign_flips": 0,
        "rate_ceiling_halvings": 0,
        "loop_dt_mean_s": 0.0,
        "loop_dt_max_s": 0.0,
        "stuck_bail": False,
        "fallback_goto_used": False,
    }

    max_traj_dur = max(traj_az.total_duration, traj_el.total_duration)
    if max_traj_dur == 0.0:
        measured_alt, measured_az, _ = measure_altaz_timed(
            cli, loc, stop_signal=stop_signal
        )
        stats["final_residual_az_deg"] = wrap_pm180(target_az_deg - measured_az)
        stats["final_residual_el_deg"] = target_el_deg - measured_alt
        stats["final_residual_deg"] = stats["final_residual_az_deg"]
        stats["converged"] = (
            max(
                abs(stats["final_residual_az_deg"]), abs(stats["final_residual_el_deg"])
            )
            <= arrive_tolerance_deg
        )
        if az_tracker is not None:
            az_tracker.update(measured_az)
        return measured_alt, measured_az, stats

    if position_logger is not None:
        position_logger.set_phase("2d_ff_move")
        position_logger.mark_event(
            "2d_ff_start",
            target_az=target_az_deg,
            target_el=target_el_deg,
            cur_az=cur_az_deg,
            cur_el=cur_el_deg,
            p_target_az_cum=p_target_az,
            traj_az_dur=traj_az.total_duration,
            traj_el_dur=traj_el.total_duration,
            path_len_deg=_path_len_deg,
            profile=profile,
            kp_pos=kp_pos,
        )

    _, _, fw_t_start = measure_altaz_timed(cli, loc, stop_signal=stop_signal)
    t_wall_start = time.monotonic()
    clock = _MoveClock(t_wall_start, fw_t_start, max_traj_dur, settle_max_s)

    tick_dts: list[float] = []
    prev_tick_t = t_wall_start
    tick_idx = 0
    converged_count = 0
    t_settle_enter = None

    # Wrap the FF tick-loop in _motor_stop_on_exit; same rationale as
    # move_azimuth_to_ff (ensures motor-stop runs even on
    # SunSafetyLocked / RPC error mid-loop).
    previous_rate = 0.0
    with _motor_stop_on_exit(cli):
        while True:
            now = time.monotonic()
            t_rel = now - t_wall_start

            measured_alt, measured_az, fw_t_now = measure_altaz_timed(
                cli, loc, stop_signal=stop_signal
            )
            if az_tracker is not None:
                az_tracker.update(measured_az)

            t_plant = clock.sample(fw_t_now, t_rel)

            # Az reference + feedforward + feedback.
            # When planning in cumulative coords (use_cum), ref_az.pos lives in
            # the same unwrapped frame as az_tracker.cum_az_deg, and the
            # trajectory can span multiple wraps — diff them directly. Wrapped
            # mode compares against the wrapped measurement with wrap_pm180.
            t_az = max(0.0, min(t_plant, traj_az.total_duration))
            ref_az = traj_az.sample(t_az)
            if use_cum:
                err_az = ref_az.pos - az_tracker.cum_az_deg
            else:
                err_az = wrap_pm180(ref_az.pos - measured_az)

            # El reference + error.
            t_el = max(0.0, min(t_plant, traj_el.total_duration))
            ref_el = traj_el.sample(t_el)
            err_el = ref_el.pos - measured_alt

            # Shared FF+FB control law + quantization (device.servo_core).
            # 2-axis vector form: clamp EACH axis independently at
            # MAIN_RATE_DEGS. The firmware clamps per-axis at speed=1440
            # internally, so the total speed CAN exceed 1440 for diagonal moves
            # (e.g. speed=2036 at angle=45° gives each axis its full 6°/s); we
            # mirror that by clamping per-axis rather than the magnitude.
            # Magnitude via sum-of-squares, angle via round(deg(atan2))%360;
            # fine floor keeps the angle.
            cmd, diag = servo_tick(
                ref_vel_az=ref_az.vel,
                ref_acc_az=ref_az.acc,
                err_az=err_az,
                ref_vel_el=ref_el.vel,
                ref_acc_el=ref_el.acc,
                err_el=err_el,
                kp_pos=kp_pos,
                v_corr_max=v_corr_max,
                tau_s=VC_TAU_S,
                v_limit=MAIN_RATE_DEGS,
                axis_mode=AxisMode.VECTOR,
                angle_conv=AngleConv.SIGNED_MOD360,
                mag_fn=MagFn.SUMSQ,
                fine_min_speed=VC_FINE_MIN_SPEED,
                dur_sec=VC_CMD_DUR_S,
            )
            v_ff_az = diag.v_ff_az
            v_ff_el = diag.v_ff_el
            v_cmd_az = diag.v_cmd_az
            v_cmd_el = diag.v_cmd_el
            v_mag = diag.v_mag
            speed_cmd = cmd.speed
            angle_cmd = cmd.angle

            previous_rate = _check_tick_path(
                cli,
                cmd,
                clock,
                now,
                measured_az,
                measured_alt,
                previous_rate,
                loc,
                mount_frame,
                limits=az_limits,
                tracker=az_tracker,
                el_min_deg=el_min_deg,
                el_max_deg=el_max_deg,
                unstowing=cur_el_deg <= -85 and cur_az_deg == target_az_deg,
                homing=use_cum
                and force_cum_az_target == 0
                and p0_az
                in (
                    az_limits.ccw_hard_stop_cum_deg,
                    az_limits.cw_hard_stop_cum_deg,
                ),
            )
            _check_cancelled(stop_signal)
            speed_move(cli, speed_cmd, angle_cmd, cmd.dur_sec)
            stats["commands_issued"] += 1

            if abs(err_az) > stats["max_pos_err_az_deg"]:
                stats["max_pos_err_az_deg"] = abs(err_az)
            if abs(err_el) > stats["max_pos_err_el_deg"]:
                stats["max_pos_err_el_deg"] = abs(err_el)

            if position_logger is not None:
                position_logger.mark_event(
                    "2d_ff_tick",
                    t_rel=t_rel,
                    fw_t=fw_t_now,
                    t_plant=t_plant,
                    ref_az=ref_az.pos,
                    ref_el=ref_el.pos,
                    ref_vel_az=ref_az.vel,
                    ref_vel_el=ref_el.vel,
                    ref_acc_az=ref_az.acc,
                    ref_acc_el=ref_el.acc,
                    meas_az=measured_az,
                    meas_el=measured_alt,
                    err_az=err_az,
                    err_el=err_el,
                    v_ff_az=v_ff_az,
                    v_ff_el=v_ff_el,
                    v_cmd_az=v_cmd_az,
                    v_cmd_el=v_cmd_el,
                    v_mag=v_mag,
                    cmd_speed=speed_cmd,
                    cmd_angle=angle_cmd,
                )

            tick_dts.append(now - prev_tick_t)
            prev_tick_t = now
            tick_idx += 1

            # Convergence: both axes past trajectory AND within tolerance.
            both_past = (
                t_plant >= traj_az.total_duration and t_plant >= traj_el.total_duration
            )
            if both_past:
                if t_settle_enter is None:
                    t_settle_enter = now
                both_ok = (
                    abs(err_az) <= arrive_tolerance_deg
                    and abs(err_el) <= arrive_tolerance_deg
                )
                if both_ok:
                    converged_count += 1
                else:
                    converged_count = 0
                if converged_count >= converged_ticks_required:
                    stats["converged"] = True
                    break
                if (now - t_settle_enter) >= settle_max_s:
                    break

            next_tick_t = t_wall_start + tick_idx * tick_dt
            sleep_dt = next_tick_t - time.monotonic()
            if sleep_dt > 0:
                _wait_motion(sleep_dt, stop_signal)

    # Reached only on clean break.
    stats["commands_issued"] += 1
    wait_for_mount_idle(cli, timeout_s=3.0, stop_signal=stop_signal)
    if settle_s > 0:
        _wait_motion(settle_s, stop_signal)

    measured_alt, measured_az, _ = measure_altaz_timed(
        cli, loc, stop_signal=stop_signal
    )
    stats["final_residual_az_deg"] = wrap_pm180(target_az_deg - measured_az)
    stats["final_residual_el_deg"] = target_el_deg - measured_alt
    stats["final_residual_deg"] = stats["final_residual_az_deg"]
    stats["converged"] = (
        stats["converged"]
        and max(
            abs(stats["final_residual_az_deg"]), abs(stats["final_residual_el_deg"])
        )
        <= arrive_tolerance_deg
    )
    if az_tracker is not None:
        az_tracker.update(measured_az)
    stats["ticks"] = tick_idx
    stats["iterations"] = tick_idx
    if tick_dts:
        reals = tick_dts[1:] if len(tick_dts) > 1 else tick_dts
        stats["tick_dt_mean_s"] = sum(reals) / len(reals)
        stats["tick_dt_max_s"] = max(reals)
        stats["loop_dt_mean_s"] = stats["tick_dt_mean_s"]
        stats["loop_dt_max_s"] = stats["tick_dt_max_s"]
    if t_settle_enter is not None:
        stats["settle_time_s"] = prev_tick_t - t_settle_enter
    stats["wall_time_s"] = time.monotonic() - t_wall_start

    if position_logger is not None:
        position_logger.mark_event(
            "2d_ff_done",
            final_residual_az=stats["final_residual_az_deg"],
            final_residual_el=stats["final_residual_el_deg"],
            converged=stats["converged"],
            ticks=tick_idx,
        )

    return measured_alt, measured_az, stats


# ---------------------------------------------------------------------------
# Goto-origin convenience (end-of-session homing + cable-wrap recenter)
# ---------------------------------------------------------------------------


def goto_origin(
    cli: MountClient,
    loc: EarthLocation,
    *,
    az_limits: Optional[Any] = None,
    position_logger: Any = None,
    tag: str = "[origin]",
    v_max: float = PLAN_MAX_RATE_DEGS,
    a_max: float = 4.0,
    j_max: float = 12.0,
    tick_dt: float = 0.5,
    settle_s: float = 1.5,
    profile: str = "scurve",
    kp_pos: float = 0.5,
    v_corr_max: float = 2.0,
    arrive_tolerance_deg: float = 0.3,
    settle_max_s: float = 5.0,
    converged_ticks_required: int = 2,
    # stop-hit (homing) params
    hard_stop_speed: int = 1440,
    hard_stop_stall_tol_deg: float = 5.0,
    hard_stop_check_dt_s: float = 1.5,
    hard_stop_max_time_s: float = 260.0,
    hard_stop_direction: Optional[str] = None,
) -> tuple[float, float, dict]:
    """Home the mount to (az=0, el=0) via a cable hard stop.

    This is the deterministic homing primitive: it always drives the az
    axis until the cable hits a mechanical stop, uses that known absolute
    cumulative position as the reference, and then commands a precise
    unwind to ``cum_az=0`` simultaneously with an el move to the horizon.
    Any existing ``CumulativeAzTracker`` state is ignored — the hard-stop
    strike is the authoritative reference.

    Direction picking: if ``hard_stop_direction`` is None (default), picks
    whichever stop is closer in **wrapped** az (the axes' quickest possible
    stall, if luck has us on the first turn toward that stop). Otherwise
    pass ``'ccw'`` or ``'cw'`` to force a direction.

    Note: wrapped az alone does not uniquely determine cumulative az (any
    wrapped value matches 2–3 cum positions within the ±450° range), so
    we still need to stall to pin the cum reference exactly. Picking the
    smart direction optimizes the lucky-case motion time; worst case is
    the same as always-one-direction.

    Requires ``AzimuthLimits`` (either passed or loadable from
    ``plant_limits.json``) — without cable geometry we can't compute the
    unwind target.

    Handles ``ensure_scenery_mode``, ``set_tracking(False)``, idle wait,
    stall detection (dithered burst commands), the coordinated 2-D
    unwind via ``move_to_ff``, and tracker ``save()`` at the end. Caller
    only needs ``cli`` and ``loc``.
    """
    import random
    from device.plant_limits import AzimuthLimits, CumulativeAzTracker

    if az_limits is None:
        az_limits = AzimuthLimits.load()
    if az_limits is None:
        raise ValueError(
            "goto_origin requires AzimuthLimits (pass az_limits=... or "
            "populate device/plant_limits.json) — cable-wrap geometry is "
            "needed to compute the unwind from the hard stop."
        )

    ensure_scenery_mode(cli)
    set_tracking(cli, False)
    wait_for_mount_idle(cli, timeout_s=5.0)

    alt_before, az_before, _ = measure_altaz_timed(cli, loc)

    # Pick direction. Distance-in-wrapped to each hard stop:
    d_ccw = abs(wrap_pm180(az_before - az_limits.ccw_hard_stop_wrapped_deg))
    d_cw = abs(wrap_pm180(az_before - az_limits.cw_hard_stop_wrapped_deg))
    if hard_stop_direction is None:
        chosen = "ccw" if d_ccw <= d_cw else "cw"
    elif hard_stop_direction in ("ccw", "cw"):
        chosen = hard_stop_direction
    else:
        raise ValueError(
            f"hard_stop_direction must be 'ccw', 'cw', or None; "
            f"got {hard_stop_direction!r}"
        )
    if chosen == "ccw":
        burst_angle = 180
        stop_cum_ref = az_limits.ccw_hard_stop_cum_deg
        stop_wrapped_ref = az_limits.ccw_hard_stop_wrapped_deg
    else:
        burst_angle = 0
        stop_cum_ref = az_limits.cw_hard_stop_cum_deg
        stop_wrapped_ref = az_limits.cw_hard_stop_wrapped_deg

    logger.info(
        "%s before: az=%+.3f  el=%+.3f  (d_ccw=%.1f°, d_cw=%.1f° — picking %s)",
        tag,
        az_before,
        alt_before,
        d_ccw,
        d_cw,
        chosen.upper(),
    )

    if position_logger is not None:
        position_logger.mark_event(
            "goto_origin_start",
            az_before=az_before,
            alt_before=alt_before,
            d_ccw_wrapped_deg=d_ccw,
            d_cw_wrapped_deg=d_cw,
            chosen_direction=chosen,
        )

    # Stage 1: drive into the chosen hard stop with dithered bursts so
    # the firmware doesn't dedup consecutive identical speed_moves.
    rng = random.Random(0x60710)

    def _dither_dur() -> int:
        return rng.choice([6, 7, 8, 9, 10])

    def _issue() -> None:
        speed_move(cli, hard_stop_speed, burst_angle, _dither_dur())

    t_stage1_start = time.monotonic()
    _issue()
    next_reissue_t = t_stage1_start + rng.uniform(4.5, 5.5)

    prev_wrapped = az_before
    stall_streak = 0
    motion_total = 0.0
    bursts_issued = 1
    # Need ~2 consecutive low-progress windows before declaring stall,
    # but skip the first few seconds (firmware cold-start ramp-up).
    stall_start_warmup_s = 2.5
    while True:
        elapsed = time.monotonic() - t_stage1_start
        if elapsed > hard_stop_max_time_s:
            speed_move(cli, 0, 0, 1)
            wait_for_mount_idle(cli, timeout_s=3.0)
            raise RuntimeError(
                f"goto_origin: stall not detected within "
                f"{hard_stop_max_time_s:.0f}s (moved {motion_total:.0f}° "
                f"total); cable is 900° max — check hardware or "
                f"plant_limits.json"
            )
        time.sleep(hard_stop_check_dt_s)
        if time.monotonic() >= next_reissue_t:
            _issue()
            bursts_issued += 1
            next_reissue_t = time.monotonic() + rng.uniform(4.5, 5.5)
        _, cur_wrapped, _ = measure_altaz_timed(cli, loc)
        delta = wrap_pm180(cur_wrapped - prev_wrapped)
        motion_total += abs(delta)
        prev_wrapped = cur_wrapped
        warming_up = (time.monotonic() - t_stage1_start) < stall_start_warmup_s
        if abs(delta) < hard_stop_stall_tol_deg and not warming_up:
            stall_streak += 1
            if stall_streak >= 2:
                break
        else:
            stall_streak = 0

    speed_move(cli, 0, 0, 1)
    wait_for_mount_idle(cli, timeout_s=3.0)

    _, az_at_stop, _ = measure_altaz_timed(cli, loc)
    drift_from_ref = wrap_pm180(az_at_stop - stop_wrapped_ref)
    t_stage1_elapsed = time.monotonic() - t_stage1_start

    logger.info(
        "%s stalled %s at az=%+.3f  (expected ~%+.3f, drift %+.3f°)  "
        "motion=%.1f°  bursts=%d  t=%.1fs",
        tag,
        chosen.upper(),
        az_at_stop,
        stop_wrapped_ref,
        drift_from_ref,
        motion_total,
        bursts_issued,
        t_stage1_elapsed,
    )

    if position_logger is not None:
        position_logger.mark_event(
            "goto_origin_stalled",
            az_at_stop=az_at_stop,
            drift_from_ref_deg=drift_from_ref,
            motion_total_deg=motion_total,
            bursts_issued=bursts_issued,
            stage1_elapsed_s=t_stage1_elapsed,
        )

    # Stage 2: fresh tracker anchored at the hard stop, unwind to cum=0.
    tracker = CumulativeAzTracker()
    tracker.reset(cum_az_deg=stop_cum_ref, wrapped_az_deg=az_at_stop)
    alt_at_stop, _, _ = measure_altaz_timed(cli, loc)

    logger.info(
        "%s unwind: tracker cum=%+.1f -> 0  (delta %+.1f°)",
        tag,
        stop_cum_ref,
        -stop_cum_ref,
    )

    meas_alt, meas_az, stats = move_to_ff(
        cli,
        target_az_deg=0.0,
        target_el_deg=0.0,
        cur_az_deg=az_at_stop,
        cur_el_deg=alt_at_stop,
        loc=loc,
        tag=tag,
        position_logger=position_logger,
        v_max=v_max,
        a_max=a_max,
        j_max=j_max,
        tick_dt=tick_dt,
        settle_s=settle_s,
        profile=profile,
        az_limits=az_limits,
        az_tracker=tracker,
        kp_pos=kp_pos,
        v_corr_max=v_corr_max,
        arrive_tolerance_deg=arrive_tolerance_deg,
        settle_max_s=settle_max_s,
        converged_ticks_required=converged_ticks_required,
        force_cum_az_target=0.0,
    )

    tracker.save()

    stats["hard_stop_direction"] = chosen
    stats["hard_stop_az_at_stall"] = az_at_stop
    stats["hard_stop_drift_from_ref_deg"] = drift_from_ref
    stats["hard_stop_motion_total_deg"] = motion_total
    stats["hard_stop_elapsed_s"] = t_stage1_elapsed
    return meas_alt, meas_az, stats


# ---------------------------------------------------------------------------
# Astropy coordinate helpers (shared by iscope-goto fallback, the
# position logger, and any CLI that wants to convert between frames).
# ---------------------------------------------------------------------------


def altaz_to_radec(
    alt_deg: float,
    az_deg: float,
    loc: EarthLocation,
    t: Time,
) -> tuple[float, float]:
    altaz = SkyCoord(
        alt=alt_deg * u.deg,
        az=az_deg * u.deg,
        frame=AltAz(obstime=t, location=loc),
    )
    icrs = altaz.icrs
    return float(icrs.ra.hour), float(icrs.dec.deg)


def angular_distance_deg(
    ra1_h: float,
    dec1_d: float,
    ra2_h: float,
    dec2_d: float,
) -> float:
    """Great-circle angular distance (degrees) between two RA/Dec points.

    RA in hours, Dec in degrees. Thin wrapper over
    ``device.geometry.angular_separation_deg`` — the same spherical
    law-of-cosines math on the same sphere; RA hours are scaled to degrees
    at the boundary and Dec maps to the latitude/elevation argument.
    """
    return angular_separation_deg(ra1_h * 15.0, dec1_d, ra2_h * 15.0, dec2_d)


# ---------------------------------------------------------------------------
# Iscope (firmware goto) helpers — used for initial positioning and as the
# fallback path when the velocity loop times out or gets stuck.
# ---------------------------------------------------------------------------


def ensure_scenery_mode(
    cli: MountClient, *, stop_signal: threading.Event | None = None
) -> None:
    """Enter scenery (terrestrial) view mode (no target)."""
    _check_cancelled(stop_signal)
    cli.method_sync("iscope_start_view", {"mode": "scenery"})
    _wait_motion(1.5, stop_signal)


def issue_slew(
    cli: MountClient,
    az_deg: float,
    alt_deg: float,
    loc: EarthLocation,
) -> tuple[float, float]:
    """Send iscope_start_view (scenery + target). Returns the commanded RA/Dec
    so the caller can compute distance-to-target in Python.

    Uses dict-params so the app's verify-injection transform doesn't mangle
    the payload (list-params would be wrapped as [[list], 'verify']).
    """
    ra_h, dec_deg = altaz_to_radec(alt_deg, az_deg, loc, Time.now())
    cli.method_sync(
        "iscope_start_view",
        {
            "mode": "scenery",
            "target_ra_dec": [ra_h, dec_deg],
            "target_name": f"autolevel_az{az_deg:.0f}",
            "lp_filter": False,
        },
    )
    return ra_h, dec_deg


def wait_until_near_target(
    cli: MountClient,
    target_ra_h: float,
    target_dec_d: float,
    tolerance_deg: float = 0.5,
    timeout: float = 90.0,
    poll: float = 0.3,
    stall_threshold_s: float = 5.0,
    stall_delta_deg: float = 0.05,
    nudge_fn: Optional[Callable[[float], Optional[tuple[float, float]]]] = None,
    nudge_multiplier: float = 10.0,
) -> tuple[bool, Optional[float], bool]:
    """Poll actual RA/Dec via scope_get_equ_coord; compute distance in Python.

    Returns (ok, last_dist_deg, stalled).

    - `ok` is True if within `tolerance_deg` of target.
    - `stalled` is True if the scope's reported position hasn't changed by
      more than `stall_delta_deg` over the last `stall_threshold_s` seconds
      (but we also aren't close to target yet) — caller should re-issue slew.

    When `nudge_fn` is provided, it's called exactly once — the first time
    the reported distance falls below `nudge_multiplier * tolerance_deg` but
    is still above `tolerance_deg`. Firmware sometimes decelerates and stops
    just outside tolerance; a second slew command at short range nudges it
    the rest of the way. The callback may return a new (ra_h, dec_d) tuple
    (because the fresh altaz→radec conversion uses a later timestamp), in
    which case we switch our distance comparison to that new target.
    """
    deadline = time.time() + timeout
    last_dist: Optional[float] = None
    last_move_t = time.time()
    last_pos: Optional[tuple[float, float]] = None
    nudge_threshold = tolerance_deg * nudge_multiplier
    nudged = False
    tgt_ra, tgt_dec = target_ra_h, target_dec_d
    while time.time() < deadline:
        try:
            resp = cli.method_sync("scope_get_equ_coord")
            ra = float(resp["result"]["ra"])
            dec = float(resp["result"]["dec"])
        except Exception:
            time.sleep(poll)
            continue
        dist = angular_distance_deg(ra, dec, tgt_ra, tgt_dec)
        last_dist = dist
        if dist <= tolerance_deg:
            return True, dist, False

        if not nudged and dist <= nudge_threshold and nudge_fn is not None:
            nudged = True
            new_target = nudge_fn(dist)
            if new_target is not None:
                tgt_ra, tgt_dec = new_target
            # reset stall clock after the nudge — scope about to accelerate again
            last_move_t = time.time()
            last_pos = None

        if last_pos is not None:
            moved = angular_distance_deg(ra, dec, last_pos[0], last_pos[1])
            if moved >= stall_delta_deg:
                last_move_t = time.time()
        last_pos = (ra, dec)
        if time.time() - last_move_t > stall_threshold_s:
            return False, dist, True

        time.sleep(poll)
    return False, last_dist, False


_FALLBACK_GOTO_TOL_DEG = 3.0
_FALLBACK_GOTO_TIMEOUT_S = 60


def iscope_fallback_goto(
    cli: MountClient,
    target_az_deg: float,
    target_alt_deg: float,
    loc: EarthLocation,
) -> bool:
    """Standard iscope-goto fallback for the velocity loop.

    Matches `FallbackGotoFn` — pass it directly as `fallback_goto_fn=` to
    `move_azimuth_to_ff`. Uses the default 3°/60 s tolerance.
    """
    tgt_ra, tgt_dec = issue_slew(cli, target_az_deg, target_alt_deg, loc)
    ok, _dist, _ = wait_until_near_target(
        cli,
        target_ra_h=tgt_ra,
        target_dec_d=tgt_dec,
        tolerance_deg=_FALLBACK_GOTO_TOL_DEG,
        timeout=_FALLBACK_GOTO_TIMEOUT_S,
        stall_threshold_s=5.0,
    )
    return bool(ok)


# ---------------------------------------------------------------------------
# Position logger — background thread that samples mount position to a
# JSONL file so tuning runs can be visualized on the /velocity_controller
# page. Annotated via set_target / set_phase / mark_event from the main
# thread.
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class PositionLogger:
    """Background thread that samples mount position every `poll_interval_s`
    and appends each sample as a JSONL record.

    The main thread annotates state via `set_target(az, alt)` and
    `set_phase(name, step=...)`; those values are copied into each poll
    record. Also exposes `mark_event(name, **extra)` to write one-off
    event records interleaved with the polled samples.

    Position source: `scope_get_horiz_coord` → raw motor encoder
    `[alt, az]`. This is always live (unlike `scope_get_equ_coord`
    which goes stale without plate-solve alignment). Polling at 0.5 s
    is safe — probed at 0.3 s without cancelling scope_speed_move.
    """

    def __init__(
        self,
        cli: MountClient,
        loc: EarthLocation,
        path: str | os.PathLike,
        poll_interval_s: float = 0.5,
    ):
        self.cli = cli
        self.loc = loc
        self.path = Path(path)
        self.poll_interval = poll_interval_s
        self._commanded_az: Optional[float] = None
        self._commanded_alt: Optional[float] = None
        self._phase: str = "init"
        self._step: Optional[int] = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._file = None
        self._write_lock = threading.Lock()

    def start(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("a", buffering=1)  # line-buffered
        self._write(
            {
                "t": _now_iso(),
                "kind": "header",
                "poll_interval_s": self.poll_interval,
            }
        )
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="PositionLogger",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        if self._file is not None:
            self._write({"t": _now_iso(), "kind": "footer"})
            self._file.close()
            self._file = None

    def set_target(
        self,
        az_deg: Optional[float],
        alt_deg: Optional[float],
    ) -> None:
        with self._lock:
            self._commanded_az = az_deg
            self._commanded_alt = alt_deg

    def set_phase(self, phase: str, step: Optional[int] = None) -> None:
        with self._lock:
            self._phase = phase
            if step is not None:
                self._step = step

    def mark_event(self, event: str, **extra) -> None:
        if self._file is None:
            return
        with self._lock:
            snapshot = {
                "phase": self._phase,
                "step": self._step,
                "commanded_az_deg": self._commanded_az,
                "commanded_alt_deg": self._commanded_alt,
            }
        rec = {
            "t": _now_iso(),
            "kind": "event",
            "event": event,
            **snapshot,
            **extra,
        }
        self._write(rec)

    def _write(self, rec: dict) -> None:
        if self._file is None:
            return
        with self._write_lock:
            try:
                self._file.write(json.dumps(rec) + "\n")
            except Exception:
                pass

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                rec = self._sample()
                self._write(rec)
            except Exception as e:
                self._write(
                    {
                        "t": _now_iso(),
                        "kind": "error",
                        "error": repr(e),
                    }
                )
            if self._stop_event.wait(self.poll_interval):
                break

    def _sample(self) -> dict:
        resp = self.cli.method_sync("scope_get_horiz_coord")
        if not isinstance(resp, dict) or "result" not in resp:
            raise RuntimeError(f"scope_get_horiz_coord bad response: {resp!r}")
        result = resp["result"]
        alt = float(result[0])
        az = wrap_pm180(float(result[1]))
        ts_raw = resp.get("Timestamp")
        fw_t: Optional[float] = None
        if ts_raw is not None:
            try:
                fw_t = float(ts_raw)
            except (TypeError, ValueError):
                fw_t = None
        with self._lock:
            phase = self._phase
            step = self._step
            cmd_az = self._commanded_az
            cmd_alt = self._commanded_alt
        return {
            "t": _now_iso(),
            "fw_t": fw_t,
            "kind": "sample",
            "phase": phase,
            "step": step,
            "alt_deg": alt,
            "az_deg": az,
            "commanded_az_deg": cmd_az,
            "commanded_alt_deg": cmd_alt,
        }
