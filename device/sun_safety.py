"""Sun-avoidance safety primitives.

Pure helpers + dataclass used by the `SunSafetyMonitor` (see follow-up
module) and by the pre-flight guards in `live_tracker`,
`rotation_calibration`, and `seestar_device`. Kept dependency-free
beyond `ephem` so tests can run without a mount or Alpaca.

Conventions:
- Az is measured east of north, in degrees, in the range [0, 360).
- Altitude (el) is measured from the horizon, in degrees, in [-90, 90].
- "Pointing" is the (az, el) of the optical axis; "sun" is the (az, alt)
  of the sun's center as seen from the observer at a given instant.

The sun-altitude threshold defaults to -10° (sun must be at least 10°
below the horizon to short-circuit the check). The exclusion cone
defaults to 30° angular separation between the optical axis and the
sun's center.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Callable, Iterable, Optional

import ephem

from device.geometry import angular_separation_deg, wrap_pm180


logger = logging.getLogger(__name__)


# Defaults match `[sun_avoidance]` in `device/config.toml`. Re-read via
# `Config` at startup; these constants exist so the helpers stay usable
# from contexts without a populated Config (tests, scripts).
DEFAULT_MIN_SEPARATION_DEG = 30.0
DEFAULT_ALT_THRESHOLD_DEG = -10.0


@dataclass(frozen=True)
class SafetyTrip:
    """Snapshot of a sun-safety violation, displayed in the UI banner."""

    when_utc: datetime
    sun_az_deg: float
    sun_alt_deg: float
    mount_az_deg: float
    mount_el_deg: float
    separation_deg: float
    cone_deg: float
    jog_angle_deg: int
    jog_speed: int
    jog_duration_s: int
    message: str = (
        "Sun safety triggered: mount jogged away from sun and tracking aborted."
    )


@dataclass
class _Site:
    lat_deg: float
    lon_deg: float


def _site_from_config_or(lat_deg: Optional[float], lon_deg: Optional[float]) -> _Site:
    """Resolve site lat/lon, falling back to `Config` if not supplied.

    Imported lazily so this module is importable in environments where
    `device.config` cannot be loaded (e.g. minimal test contexts).
    """
    if lat_deg is not None and lon_deg is not None:
        return _Site(float(lat_deg), float(lon_deg))
    from device.config import Config

    return _Site(float(Config.init_lat), float(Config.init_long))


# Both lat and lon within this many degrees of 0 is the "location not set"
# sentinel: Config.init_lat/init_long default to 0/0, and no real observer
# sits within ~0.1 m of Null Island. When the site is unset we cannot trust
# the computed sun position, so the guard must fail CLOSED rather than open
# (see `is_sun_safe` and `SunSafetyMonitor._tick`).
_UNSET_LOCATION_EPS_DEG = 1e-6


def _location_is_unset(lat_deg: float, lon_deg: float) -> bool:
    return (
        not -90 <= lat_deg <= 90
        or not -180 <= lon_deg <= 180
        or (
            abs(lat_deg) < _UNSET_LOCATION_EPS_DEG
            and abs(lon_deg) < _UNSET_LOCATION_EPS_DEG
        )
    )


def scope_site(telescope_id, frame=None):
    """Prefer the startup site for this scope over shared installation defaults."""
    from device.scope_state import scope_config
    from device.config import Config

    location = frame if hasattr(frame, "lat") else getattr(frame, "location", None)
    if location is not None:
        return _Site(float(location.lat.deg), float(location.lon.deg))
    cfg = scope_config(telescope_id)
    return _Site(
        float(cfg.get("init_lat", Config.init_lat)),
        float(cfg.get("init_long", Config.init_long)),
    )


def sun_options(site):
    from device.config import Config

    return dict(
        lat_deg=site.lat_deg,
        lon_deg=site.lon_deg,
        min_separation_deg=float(Config.sun_avoidance_min_sep_deg),
        alt_threshold_deg=float(Config.sun_avoidance_alt_threshold_deg),
    )


def monitor_options(telescope_id):
    """Use the same runtime site and thresholds in a managed session."""
    monitor = get_sun_monitor(telescope_id)
    if monitor is None or monitor._site_reader is None:
        return {}
    return sun_options(monitor._site_reader())


def command_sun_options(telescope_id, frame, loc=None):
    """Use the session observer, falling back to the managed monitor/site."""
    options = monitor_options(telescope_id)
    site = getattr(frame, "site", None)
    if site is not None:
        scoped = sun_options(site)
        for key in ("lat_deg", "lon_deg"):
            if key in options and not abs(scoped[key] - options[key]) <= 1e-5:
                raise ValueError("observer differs from solar monitor site")
        return scoped | options
    if not options and loc is not None and hasattr(loc, "lat"):
        options = sun_options(scope_site(telescope_id, loc))
    return options


def rotate_pointing(frame, az_deg, el_deg, *, to_mount=False):
    """Rotate ENU unit vectors. A proper rotation preserves angular distance."""
    import numpy as np

    if not math.isfinite(az_deg) or not -90 <= el_deg <= 90:
        raise ValueError("invalid pointing")
    r = np.asarray(frame.topo_to_mount, dtype=float)
    if (
        r.shape != (3, 3)
        or not np.isfinite(r).all()
        or not np.allclose(r.T @ r, np.eye(3), atol=1e-8, rtol=0)
        or np.linalg.det(r) <= 0
    ):
        raise ValueError("invalid calibration rotation")
    az, el = map(math.radians, (az_deg, el_deg))
    east, north, up = (r if to_mount else r.T) @ (
        math.cos(el) * math.sin(az),
        math.cos(el) * math.cos(az),
        math.sin(el),
    )
    return math.degrees(math.atan2(east, north)) % 360, math.degrees(
        math.atan2(up, math.hypot(east, north))
    )


def angular_separation(
    a_az_deg: float, a_el_deg: float, b_az_deg: float, b_el_deg: float
) -> float:
    """Great-circle angular separation between two (az, el) directions.

    Returns degrees in [0, 180]. Public name kept for existing callers;
    delegates to :func:`device.geometry.angular_separation_deg`, the single
    source of truth for this math.
    """
    return angular_separation_deg(a_az_deg, a_el_deg, b_az_deg, b_el_deg)


def compute_sun_altaz(
    *,
    lat_deg: Optional[float] = None,
    lon_deg: Optional[float] = None,
    when: Optional[datetime] = None,
) -> tuple[float, float]:
    """Sun (az, alt) in degrees as seen from the given site at `when`.

    `when` defaults to UTC now. `lat_deg` / `lon_deg` default to the
    Config-configured observer site. Uses the `ephem` library, which
    is already a project dependency (see `front/app.py`).
    """
    site = _site_from_config_or(lat_deg, lon_deg)
    obs = ephem.Observer()
    obs.lat = str(site.lat_deg)
    obs.lon = str(site.lon_deg)
    if when is None:
        when = datetime.now(tz=timezone.utc)
    elif when.tzinfo is None:
        # Treat naive datetimes as UTC for predictability.
        when = when.replace(tzinfo=timezone.utc)
    # ephem expects naive UTC; strip tzinfo after converting.
    obs.date = when.astimezone(timezone.utc).replace(tzinfo=None)
    sun = ephem.Sun()
    sun.compute(obs)
    return math.degrees(float(sun.az)), math.degrees(float(sun.alt))


def is_sun_safe(
    target_az_deg: float,
    target_el_deg: float,
    *,
    lat_deg: Optional[float] = None,
    lon_deg: Optional[float] = None,
    when: Optional[datetime] = None,
    min_separation_deg: float = DEFAULT_MIN_SEPARATION_DEG,
    alt_threshold_deg: float = DEFAULT_ALT_THRESHOLD_DEG,
) -> tuple[bool, str]:
    """Return ``(safe, reason)`` for pointing the optical axis at ``(az, el)``.

    Always safe when the sun is below ``alt_threshold_deg`` (default
    -10°). Otherwise returns False if the angular separation between
    the pointing and the sun is below ``min_separation_deg``.

    The ``reason`` string is empty when safe and includes the numbers
    (separation, cone, sun alt) when unsafe so callers can log it.

    Fails CLOSED when the observer site is the unset 0,0 sentinel: the sun
    position cannot be trusted there (the real sun may be well up while the
    Null-Island computation puts it below the threshold), so we refuse the
    motion and tell the operator to set their location rather than silently
    allowing a sun-pointing slew.
    """
    site = _site_from_config_or(lat_deg, lon_deg)
    if (
        not math.isfinite(target_az_deg)
        or not -90 <= target_el_deg <= 90
        or not 0 < min_separation_deg <= 180
        or not -90 <= alt_threshold_deg <= 90
    ):
        return False, "sun_avoidance: invalid pointing or protection settings"
    if _location_is_unset(site.lat_deg, site.lon_deg):
        return False, (
            "sun_avoidance: observer location is not set (lat/long = 0,0); "
            "set your site location before slewing so the sun position can "
            "be computed"
        )
    sun_az, sun_alt = compute_sun_altaz(
        lat_deg=site.lat_deg,
        lon_deg=site.lon_deg,
        when=when,
    )
    if not math.isfinite(sun_az) or not -90 <= sun_alt <= 90:
        return False, "sun_avoidance: invalid sun position"
    if sun_alt < alt_threshold_deg:
        return True, ""
    sep = angular_separation(target_az_deg, target_el_deg, sun_az, sun_alt)
    if sep < min_separation_deg:
        return False, (
            f"sun_avoidance: separation {sep:.1f}° < cone {min_separation_deg:.1f}° "
            f"(sun alt {sun_alt:.1f}°, sun az {sun_az:.1f}°)"
        )
    return True, ""


# Upper bound on the number of samples `sample_azel_segment` will produce.
# A legitimate slew or jog is at most a few hundred degrees (a few hundred
# samples at the default 2° step); anything beyond this is a bad input, and
# raising lets callers fail closed instead of looping for a long time.
_MAX_PATH_SAMPLES = 20000


def sample_azel_segment(
    start_az_deg: float,
    start_el_deg: float,
    d_az_deg: float,
    d_el_deg: float,
    *,
    step_deg: float = 2.0,
) -> list[tuple[float, float]]:
    """Sample a straight (az, el) segment, endpoints included.

    The segment starts at ``(start_az_deg, start_el_deg)`` and moves by the
    SIGNED deltas ``d_az_deg`` / ``d_el_deg``, so the caller picks the
    azimuth direction (e.g. the wrap-aware delta a trajectory planner
    chose). Consecutive samples are at most ``step_deg`` apart in each
    coordinate. Returned az is wrapped to [0, 360); el is clamped to
    [-90, 90].

    Pure helper: raises ``ValueError`` on a non-finite input, a
    non-positive ``step_deg`` or an absurdly long segment, so a caller
    doing a safety check can fail closed.
    """
    values = (
        float(start_az_deg),
        float(start_el_deg),
        float(d_az_deg),
        float(d_el_deg),
        float(step_deg),
    )
    if not all(math.isfinite(v) for v in values):
        raise ValueError(f"sample_azel_segment: non-finite input {values!r}")
    az0, el0, d_az, d_el, step = values
    if step <= 0.0:
        raise ValueError(f"sample_azel_segment: step_deg must be > 0, got {step}")
    n = max(1, int(math.ceil(max(abs(d_az), abs(d_el)) / step)))
    if n > _MAX_PATH_SAMPLES:
        raise ValueError(
            f"sample_azel_segment: segment needs {n} samples "
            f"(> {_MAX_PATH_SAMPLES}); refusing"
        )
    points: list[tuple[float, float]] = []
    for i in range(n + 1):
        frac = i / n
        az = (az0 + d_az * frac) % 360.0
        el = max(-90.0, min(90.0, el0 + d_el * frac))
        points.append((az, el))
    return points


def path_is_sun_safe(
    points: Iterable[tuple[float, float]],
    *,
    lat_deg: Optional[float] = None,
    lon_deg: Optional[float] = None,
    when: Optional[datetime] = None,
    min_separation_deg: float = DEFAULT_MIN_SEPARATION_DEG,
    alt_threshold_deg: float = DEFAULT_ALT_THRESHOLD_DEG,
) -> tuple[bool, str]:
    """Return ``(safe, reason)`` for a whole path of sky ``(az_deg, alt_deg)``.

    Same keyword parameters and return convention as :func:`is_sun_safe`,
    which it calls for every point (so it fails CLOSED on an unset site the
    same way, and propagates the same exceptions). The path is unsafe if
    ANY point is unsafe; the reason names the first offending point.
    ``when`` is pinned once (default UTC now) so every point is judged
    against the same sun position.

    Also fails closed (returns unsafe) on an empty path or a non-finite
    point: there is nothing trustworthy to verify.
    """
    pts = list(points)
    if not pts:
        return False, "sun_avoidance: empty path; nothing to verify"
    if when is None:
        when = datetime.now(tz=timezone.utc)
    for az, el in pts:
        az_f = float(az)
        el_f = float(el)
        if not (math.isfinite(az_f) and math.isfinite(el_f)):
            return False, f"sun_avoidance: non-finite path point ({az!r}, {el!r})"
        safe, reason = is_sun_safe(
            az_f % 360.0,
            el_f,
            lat_deg=lat_deg,
            lon_deg=lon_deg,
            when=when,
            min_separation_deg=min_separation_deg,
            alt_threshold_deg=alt_threshold_deg,
        )
        if not safe:
            where = f"az={az_f % 360.0:.1f}° el={el_f:.1f}°"
            return False, f"{reason} at path point {where}"
    return True, ""


class SunSafetyLocked(RuntimeError):
    """Raised by the speed_move wrapper while the emergency jog is in progress.

    Tracking / calibration loops should catch this, log it, and exit
    cleanly — do NOT keep retrying. The monitor owns the mount while the
    lockout event is set.
    """


# Firmware speed→rate constant (mirrors device.velocity_controller).
# Duplicated here so the monitor module has no import-time dependency on
# the velocity controller (which pulls in astropy and other heavy deps).
_SPEED_PER_DEG_PER_SEC = 237.0


def jog_path_points(
    az_deg: float,
    el_deg: float,
    angle_deg: float,
    speed: float,
    dur_s: float,
    *,
    step_deg: float = 2.0,
) -> list[tuple[float, float]]:
    """Forward-simulate one ``scope_speed_move`` burst as sampled (az, el) points.

    Uses the same model as :func:`compute_jog_angle`: travel
    ``speed / 237 * dur_s`` degrees along ``angle_deg`` (0° = +az,
    90° = +el), starting at ``(az_deg, el_deg)``. Points come from
    :func:`sample_azel_segment` (start and end included).

    A negative travel (negative speed or duration) has no documented
    firmware meaning, so the path in BOTH directions is returned; a safety
    check over it is then conservative. Raises ``ValueError`` on bad input
    (see :func:`sample_azel_segment`).
    """
    travel = float(speed) / _SPEED_PER_DEG_PER_SEC * float(dur_s)
    rad = math.radians(float(angle_deg))
    d_az = abs(travel) * math.cos(rad)
    d_el = abs(travel) * math.sin(rad)
    points = sample_azel_segment(az_deg, el_deg, d_az, d_el, step_deg=step_deg)
    if travel < 0.0:
        points += sample_azel_segment(az_deg, el_deg, -d_az, -d_el, step_deg=step_deg)
    return points


def check_command_path(
    az,
    el,
    angle,
    speed,
    duration,
    *,
    frame=None,
    options=None,
    limits=None,
    el_min_deg=None,
    el_max_deg=None,
    age_s=0.0,
    previous_rate=0.0,
    sun_checker=None,
    encoder_az=None,
    unstowing=False,
    homing=False,
):
    """Check a quantized velocity through expiry, including intervening points.

    Use cumulative azimuth with limits. Supply encoder_az separately if
    the cable datum was set by homing or a saved offset. Solar settings are
    separate so a site with protection off still enforces joint travel.
    Return (failure code or None, operator message). A stop never needs
    authorization from this guard.
    """
    if not all(
        math.isfinite(x) for x in (az, el, angle, speed, duration, age_s, previous_rate)
    ) or not (0 <= age_s <= 2 and 0 <= speed and 0 < duration <= 10):
        return "mount_error", "stale encoder or invalid speed command"

    # Estimate coasting from the fitted warm-motor time constant. The
    # previous velocity can point in a different direction, so allow its
    # displacement during measurement and braking in *any* direction.
    # Include 1% speed scale uncertainty on the new command.
    brake_s = 0.35
    margin = abs(previous_rate) * (age_s + brake_s)
    travel = speed / _SPEED_PER_DEG_PER_SEC * (duration + brake_s) * 1.01
    rad = math.radians(angle)
    da, de = travel * round(math.cos(rad), 14), travel * round(math.sin(rad), 14)
    low = -90.0 if el_min_deg is None else el_min_deg
    high = 90.0 if el_max_deg is None else el_max_deg
    if limits is not None:
        az_lo = limits.usable_ccw_cum_deg
        az_hi = limits.usable_cw_cum_deg
        # A verified origin search starts on a hard stop. While returning
        # inward, only the opposite bound can be approached.
        leaving_low = homing and da > 0 and az >= limits.ccw_hard_stop_cum_deg
        leaving_high = homing and da < 0 and az <= limits.cw_hard_stop_cum_deg
        if not (
            (leaving_low or az_lo <= min(az, az + da) - margin)
            and (leaving_high or max(az, az + da) + margin <= az_hi)
        ):
            return (
                "cable_wrap",
                f"command from {az:+.3f}° to {az + da:+.3f}° exceeds cable travel",
            )
        low = max(low, limits.el_usable_down_deg)
        high = min(high, limits.el_usable_up_deg)
    if not (
        # The stow position can be below the ordinary elevation band.
        # Only an explicitly upward vertical escape may leave it.
        (
            (unstowing and da == 0 and de > 0 and el >= -90)
            or -90 <= low <= min(el, el + de) - margin
        )
        and max(el, el + de) + margin <= high <= 90
    ):
        return (
            "elevation_limit",
            f"elevation {el:+.3f}° to {el + de:+.3f}° outside usable range",
        )
    if options is None:
        return None, ""

    try:
        if frame is not None:
            from device.target_frame import MountFrame

            if isinstance(frame, MountFrame):
                frame.check_current()
        points = sample_azel_segment(
            az if encoder_az is None else encoder_az, el, da, de, step_deg=0.5
        )
        # Sky distance along this curve cannot exceed encoder-plane distance.
        # Inflate the cone by half a step to cover even a grazing crossing,
        # plus the Sun's motion (~15°/hour) during command execution.
        half_step = travel / (2 * (len(points) - 1))
        solar_motion = 0.005 * (duration + age_s + brake_s)
        opts = dict(options)
        cone = opts.get("min_separation_deg", DEFAULT_MIN_SEPARATION_DEG)
        threshold = opts.get("alt_threshold_deg", DEFAULT_ALT_THRESHOLD_DEG)
        if not 0 < cone <= 180 or not -90 <= threshold <= 90:
            return "sun_avoidance", "invalid solar protection settings"
        opts["min_separation_deg"] = cone + margin + half_step + solar_motion
        opts["alt_threshold_deg"] = max(-90.0, threshold - solar_motion)
        check = sun_checker or is_sun_safe
        for a, h in points:
            if frame is not None:
                a, h = rotate_pointing(frame, a, h)
            safe, reason = check(a, h, **opts)
            if not safe:
                return "sun_avoidance", f"{reason} (command path)"
    except Exception as exc:
        return "sun_avoidance", f"sun_avoidance: command path check failed: {exc}"
    return None, ""


def compute_jog_angle(
    mount_az_deg: float,
    mount_el_deg: float,
    sun_az_deg: float,
    sun_alt_deg: float,
    *,
    jog_speed: int = 1440,
    jog_duration_s: float = 6.0,
    min_separation_deg: float = DEFAULT_MIN_SEPARATION_DEG,
    safety_margin_deg: float = 5.0,
    cumulative_az_deg: float | None = 0.0,
    az_bounds: tuple[float, float] = (-435, 435),
    el_bounds: tuple[float, float] = (-85, 85),
) -> int | None:
    """Plan in encoder coordinates, with the Sun rotated into the same frame.

    Bound the entire sweep, including the initial tangent. Never clip an
    endpoint to a limit. If cable position is unknown only vertical motion
    is eligible. Return None when even a partial escape cannot be verified.
    """
    if not (
        0 < jog_speed <= 1440
        and 0 < jog_duration_s
        and 0 < min_separation_deg <= 180
        and math.isfinite(mount_az_deg)
        and math.isfinite(sun_az_deg)
        and el_bounds[0] <= mount_el_deg <= el_bounds[1]
        and -90 <= sun_alt_deg <= 90
    ):
        return None
    step = jog_speed / _SPEED_PER_DEG_PER_SEC * jog_duration_s
    if step >= 180:
        return None
    daz = wrap_pm180(mount_az_deg - sun_az_deg)
    delta_el = mount_el_deg - sun_alt_deg
    candidates = []
    if math.hypot(daz, delta_el) > 1e-6:
        candidates.append(round(math.degrees(math.atan2(delta_el, daz))) % 360)
    candidates.extend((90, 270, 0, 180))
    candidates.extend(range(0, 360, 15))
    best = None
    best_sep = angular_separation(mount_az_deg, mount_el_deg, sun_az_deg, sun_alt_deg)
    solar_el = math.radians(sun_alt_deg)
    for angle in dict.fromkeys(candidates):
        a = math.radians(angle)
        x, y = round(math.cos(a), 14), round(math.sin(a), 14)
        el_end = mount_el_deg + step * y
        if not el_bounds[0] <= el_end <= el_bounds[1]:
            continue
        if x and (
            cumulative_az_deg is None
            or not az_bounds[0] <= cumulative_az_deg <= az_bounds[1]
            or not az_bounds[0] <= cumulative_az_deg + step * x <= az_bounds[1]
        ):
            continue

        # d(cos(separation))/d(travel) must be nonpositive. Along a
        # single axis it is sinusoidal, so endpoints suffice for <180°.
        # For diagonal paths, bracket each short interval by the second
        # derivative bound |d²(dot)/dt²| <= 3 (radians).
        n = max(2, math.ceil(step / 0.25)) if x and y else 1
        margin = 1.5 * math.radians(step / n) if n > 1 else 0
        for i in range(n + 1):
            el = math.radians(mount_el_deg + step * y * i / n)
            az = math.radians(daz + step * x * i / n)
            slope = y * math.cos(el) * math.sin(solar_el) - math.cos(solar_el) * (
                y * math.sin(el) * math.cos(az) + x * math.cos(el) * math.sin(az)
            )
            if slope > 1e-12 - margin:
                break
        else:
            sep = angular_separation(
                mount_az_deg + step * x, el_end, sun_az_deg, sun_alt_deg
            )
            if sep > best_sep + 1e-7:
                best, best_sep = angle, sep
                if sep >= min_separation_deg + safety_margin_deg:
                    return angle
    return best


# ---------- SunSafetyMonitor ---------------------------------------------


# A raw reader returns encoder (az_deg, alt_deg) or
# None if the reading is unavailable / untrustworthy this tick (e.g. mount
# disconnected, not plate-solved). Factoring this out keeps the monitor
# independent of AlpacaClient/astropy at import time and testable with a
# fake.
AltazReader = Callable[[], Optional[tuple[float, float]]]

# Signature of a "raw jog commander". Receives (speed, angle, dur_sec)
# and commands the firmware to execute one `scope_speed_move` burst.
# Intentionally bypasses any lockout-aware wrapper — the monitor is the
# one source authorized to move during the emergency window.
RawJogCommand = Callable[[int, int, int], None]


class SunSafetyMonitor:
    """Always-on daemon that trips when the mount points inside the sun cone.

    Each telescope has its own sensor, calibration and motion lockout.
    Preempt before issuing a bounded emergency command. After aborting
    managers, verify with fresh readings before any further command.
    Only a confirmed safe observation can restore control.
    """

    def __init__(
        self,
        *,
        altaz_reader: AltazReader,
        jog_command: RawJogCommand,
        abort_active: Optional[Callable[[], None]] = None,
        lat_deg: Optional[float] = None,
        lon_deg: Optional[float] = None,
        min_separation_deg: float = DEFAULT_MIN_SEPARATION_DEG,
        alt_threshold_deg: float = DEFAULT_ALT_THRESHOLD_DEG,
        jog_speed: int = 1440,
        jog_duration_s: int = 6,
        tick_interval_active_s: float = 2.0,
        tick_interval_dormant_s: float = 60.0,
        enabled: bool = True,
        jog_telescope_id: Optional[int] = None,
        frame_reader=None,
        site_reader=None,
        travel_reader=None,
        preempt=None,
    ) -> None:
        self._altaz_reader = altaz_reader
        self._frame_reader = frame_reader
        self._travel_reader = travel_reader
        self._site_reader = site_reader
        self._preempt = preempt
        self._last_observation = None
        self._verified_until = 0.0
        self._fault = None
        self._dormant = False
        self._jog_command = jog_command
        self._abort_active = abort_active
        # Which telescope the jog_command drives (the monitor senses and
        # jogs a single scope). None = unknown -> jog-window queries match
        # every telescope (conservative).
        self._jog_telescope_id = (
            int(jog_telescope_id) if jog_telescope_id is not None else None
        )
        self._lat_deg = lat_deg
        self._lon_deg = lon_deg

        self._min_separation_deg = float(min_separation_deg)
        self._alt_threshold_deg = float(alt_threshold_deg)
        self._jog_speed = int(jog_speed)
        self._jog_duration_s = int(jog_duration_s)
        self._tick_active = float(tick_interval_active_s)
        self._tick_dormant = float(tick_interval_dormant_s)
        self._enabled = bool(enabled)

        self._stop_evt = threading.Event()
        self._emergency_lockout = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_trip: Optional[SafetyTrip] = None
        self._trip_dismissed: bool = False
        self._lock = threading.Lock()
        # End of the currently-executing emergency jog window (0 = none).
        # Guarded by _lock; see is_jog_in_progress().
        self._jog_until_ts: float = 0.0
        # Bounded re-jog attempts when a session teardown's direct motor
        # stop truncates the jog; the periodic tick is the final backstop.
        self._max_jog_attempts: int = 3
        # Timestamp of the last "location not set" hard warning; rate-limits
        # the log so a blind monitor doesn't flood at the active cadence.
        self._last_unset_warn_ts: float = 0.0

    # ---------- lifecycle ----------

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(
            target=self._loop,
            name="SunSafetyMonitor",
            daemon=True,
        )
        self._thread.start()
        logger.info(
            "SunSafetyMonitor started: cone=%.1f° alt_thr=%.1f° jog=speed=%d dur=%ds",
            self._min_separation_deg,
            self._alt_threshold_deg,
            self._jog_speed,
            self._jog_duration_s,
        )

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def reload(
        self,
        *,
        min_separation_deg: Optional[float] = None,
        alt_threshold_deg: Optional[float] = None,
        jog_speed: Optional[int] = None,
        jog_duration_s: Optional[int] = None,
        enabled: Optional[bool] = None,
    ) -> None:
        """Update thresholds in place without stopping the monitor thread."""
        with self._lock:
            if min_separation_deg is not None:
                self._min_separation_deg = float(min_separation_deg)
            if alt_threshold_deg is not None:
                self._alt_threshold_deg = float(alt_threshold_deg)
            if jog_speed is not None:
                self._jog_speed = int(jog_speed)
            if jog_duration_s is not None:
                self._jog_duration_s = int(jog_duration_s)
            if enabled is not None:
                self._enabled = bool(enabled)

    # ---------- public state ----------

    def is_locked_out(self) -> bool:
        return self._enabled and (
            self._emergency_lockout.is_set()
            or (
                self._frame_reader is not None
                and time.monotonic() >= self._verified_until
            )
        )

    @property
    def fault(self):
        return self._fault

    @property
    def telescope_id(self):
        return self._jog_telescope_id

    def last_trip(self) -> Optional[SafetyTrip]:
        with self._lock:
            if self._trip_dismissed:
                return None
            return self._last_trip

    def dismiss_last_trip(self) -> None:
        with self._lock:
            self._trip_dismissed = True

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def min_separation_deg(self) -> float:
        return self._min_separation_deg

    # ---------- loop ----------

    def _loop(self) -> None:
        while not self._stop_evt.is_set():
            try:
                self._tick()
            except Exception:
                logger.exception("SunSafetyMonitor tick raised")
            wait = self._tick_dormant if self._dormant else self._tick_active
            self._stop_evt.wait(timeout=wait)

    def _warn_location_unset(self) -> None:
        """Log a rate-limited hard warning that the guard is blind."""
        now = time.time()
        if now - self._last_unset_warn_ts < 300.0:
            return
        self._last_unset_warn_ts = now
        logger.error(
            "SUN SAFETY BLIND: observer location is not set (lat/long = 0,0). "
            "The sun-avoidance monitor cannot compute the sun position and is "
            "NOT protecting the mount — set your site location in config."
        )

    def _observe(self):
        self._dormant = False
        site = (
            self._site_reader()
            if self._site_reader
            else _site_from_config_or(self._lat_deg, self._lon_deg)
        )
        if _location_is_unset(site.lat_deg, site.lon_deg):
            self._warn_location_unset()
            raise ValueError("observer location is not set or invalid")
        sun = compute_sun_altaz(lat_deg=site.lat_deg, lon_deg=site.lon_deg)
        if not (
            math.isfinite(sun[0])
            and -90 <= sun[1] <= 90
            and 0 < self._min_separation_deg <= 180
            and -90 <= self._alt_threshold_deg <= 90
        ):
            raise ValueError("invalid sun or protection settings")
        if sun[1] < self._alt_threshold_deg:
            # Stay on the active cadence near sunrise.
            self._dormant = sun[1] < self._alt_threshold_deg - 1
            return None
        # Production always supplies a calibrated frame. Pure geometry
        # callers may supply readings that are already in the sky frame.
        solar_encoder = (
            rotate_pointing(self._frame_reader(), *sun, to_mount=True)
            if self._frame_reader
            else sun
        )
        start = time.monotonic()
        point = self._altaz_reader()
        if (
            point is None
            or time.monotonic() - start > 2
            or not math.isfinite(point[0])
            or not -90 <= point[1] <= 90
        ):
            raise ValueError("missing, invalid or stale encoder reading")
        self._last_observation = start
        return point, sun, solar_encoder, angular_separation(*point, *solar_encoder)

    def _verified(self):
        interval = self._tick_dormant if self._dormant else self._tick_active
        self._verified_until = time.monotonic() + interval + 2.0
        self._fault = None
        self._emergency_lockout.clear()

    def _tick(self) -> None:
        if not self._enabled:
            return
        try:
            observation = self._observe()
        except Exception as exc:
            if self._verified_until and not self._emergency_lockout.is_set():
                self._emergency_lockout.set()
                self._preempt_motion()
                self._stop_and_alarm(str(exc))
                self._abort()
            if self._fault is None:
                self._fault = str(exc)
            self._verified_until = 0.0
            return
        if observation is None or observation[-1] >= self._min_separation_deg:
            self._verified()
        elif not self._emergency_lockout.is_set():
            self._trigger_emergency(observation)

    def _preempt_motion(self):
        if self._preempt:
            try:
                self._preempt()
            except Exception:
                logger.exception("Emergency preemption failed")

    def _abort(self):
        if self._abort_active:
            try:
                self._abort_active()
            except Exception:
                logger.exception("abort_active callback failed")

    def _stop_and_alarm(self, reason):
        with self._lock:
            self._jog_until_ts = 0
        try:
            self._jog_command(0, 0, 1)
        except Exception:
            logger.exception("Emergency motor stop was not confirmed")
            reason += " (motor stop unconfirmed)"
        self._fault = reason
        message = f"Sun safety locked out: {reason}. Check the mount immediately."
        logger.error(message)
        with self._lock:
            if self._last_trip:
                self._last_trip = replace(self._last_trip, message=message)
                self._trip_dismissed = False

    def _trigger_emergency(self, observation):
        self._emergency_lockout.set()
        self._preempt_motion()
        aborted = False
        try:
            for attempt in range(self._max_jog_attempts):
                point, sun, solar_encoder, sep = observation
                travel = self._travel_reader(point[0]) if self._travel_reader else {}
                angle = compute_jog_angle(
                    *point,
                    *solar_encoder,
                    jog_speed=self._jog_speed,
                    jog_duration_s=self._jog_duration_s,
                    min_separation_deg=self._min_separation_deg,
                    **travel,
                )
                trip = SafetyTrip(
                    datetime.now(timezone.utc),
                    *sun,
                    *point,
                    sep,
                    self._min_separation_deg,
                    angle if angle is not None else 0,
                    self._jog_speed if angle is not None else 0,
                    self._jog_duration_s,
                )
                with self._lock:
                    self._last_trip = trip
                    self._trip_dismissed = False
                if (
                    self._stop_evt.is_set()
                    or time.monotonic() - self._last_observation > 2.0
                ):
                    self._stop_and_alarm(
                        "monitor stopped or escape observation expired"
                    )
                    return
                if angle is None:
                    self._stop_and_alarm("no verified escape within travel limits")
                    return
                logger.error(
                    "SUN SAFETY TRIP scope=%s sep=%.2f angle=%d attempt=%d",
                    self._jog_telescope_id,
                    sep,
                    angle,
                    attempt + 1,
                )
                with self._lock:
                    self._jog_until_ts = time.monotonic() + self._jog_duration_s + 0.5
                self._jog_command(self._jog_speed, angle, self._jog_duration_s)
                if not aborted:
                    self._abort()
                    aborted = True
                # Never replay a stale escape after a potentially slow abort.
                if self._stop_evt.wait(max(0, self._jog_until_ts - time.monotonic())):
                    self._stop_and_alarm("monitor stopping during escape")
                    return
                with self._lock:
                    self._jog_until_ts = 0
                observation = self._observe()
                if observation is None or observation[-1] >= self._min_separation_deg:
                    self._verified()
                    return
            self._stop_and_alarm("still inside the cone after bounded escape attempts")
        except Exception as exc:
            self._stop_and_alarm(f"escape unverified ({exc})")
        finally:
            if not aborted:
                self._abort()

    def is_jog_in_progress(self, telescope_id: Optional[int] = None) -> bool:
        """True while an emergency jog command is executing on the mount.

        Session-exit direct motor-stops (which deliberately bypass the
        lockout-aware wrapper) consult this so they don't cancel the
        in-flight jog — the jog's own firmware dur_sec bounds it, so
        skipping the stop cannot leave the motor running.

        The monitor jogs exactly one scope (``jog_telescope_id``). Pass the
        telescope the stop targets so a jog on the primary does not suppress
        motor stops on OTHER mounts; ``None`` (caller's scope unknown) and an
        unknown jog scope both match conservatively.
        """
        with self._lock:
            if time.monotonic() >= self._jog_until_ts:
                return False
            return (
                telescope_id is None
                or self._jog_telescope_id is None
                or int(telescope_id) == self._jog_telescope_id
            )


class EncoderClock:
    """Check one continuous encoder stream against host monotonic time.

    Firmware without a Timestamp field remains supported. Once observed,
    the timestamp must stay present and advance, allowing short duplicate
    intervals on mounts reporting whole seconds.
    """

    MAX_SKEW_S = 2.0

    def __init__(self):
        self.last_fw = None
        self.first_fw = None
        self.start = self.last_progress = 0.0

    @staticmethod
    def parse(raw) -> float | None:
        if raw is None:
            return None
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("invalid firmware timestamp") from exc
        if isinstance(raw, bool) or not math.isfinite(value):
            raise ValueError("invalid firmware timestamp")
        return value

    def observe(self, fw_t, now: float) -> None:
        fw = self.parse(fw_t)
        if fw is None:
            if self.last_fw is not None:
                raise ValueError("firmware timestamp disappeared")
            return
        if self.last_fw is None:
            self.first_fw = self.last_fw = fw
            self.start = self.last_progress = now
            return
        if fw < self.last_fw:
            raise ValueError("firmware timestamp went backwards")
        if fw == self.last_fw and now - self.last_progress >= self.MAX_SKEW_S:
            raise ValueError("firmware timestamp stalled")
        if abs((fw - self.first_fw) - (now - self.start)) > self.MAX_SKEW_S:
            raise ValueError("firmware timestamp out of sync with host")
        if fw > self.last_fw:
            self.last_progress, self.last_fw = now, fw


def encoder_angles(reply) -> tuple[float, float] | None:
    """Validate a raw horizontal reply, returning encoder (alt, az)."""
    if (
        not isinstance(reply, dict)
        or reply.get("error") is not None
        or reply.get("code", 0) != 0
        or not isinstance(reply.get("result"), (list, tuple))
    ):
        return None
    result = reply["result"]
    try:
        if isinstance(result[0], bool) or isinstance(result[1], bool):
            return None
        alt, az = float(result[0]), float(result[1])
    except (TypeError, ValueError, IndexError, OverflowError):
        return None
    if not (-90 <= alt <= 90 and math.isfinite(az)):
        return None
    return alt, az


def make_scope_altaz_reader(method_sync: Callable[..., object]) -> AltazReader:
    """Return fresh (az, el) in encoder coordinates, never sky coordinates."""

    clock = EncoderClock()

    def _read() -> Optional[tuple[float, float]]:
        try:
            start = time.monotonic()
            resp = method_sync("scope_get_horiz_coord")
            now = time.monotonic()
            angles = encoder_angles(resp)
            if now - start > 2.0 or angles is None:
                return None
            clock.observe(resp.get("Timestamp"), now)
        except Exception:
            logger.debug("scope_get_horiz_coord failed", exc_info=True)
            return None
        alt, az = angles
        return az % 360.0, alt

    return _read


_MONITORS: dict[int | None, SunSafetyMonitor] = {}
_MONITOR_LOCK = threading.Lock()


def get_sun_monitor(telescope_id=None):
    with _MONITOR_LOCK:
        if telescope_id is not None:
            return _MONITORS.get(int(telescope_id), _MONITORS.get(None))
        monitors = list(_MONITORS.values())
    # The existing global banner should surface an alarm on any scope.
    return next(
        (m for m in monitors if m.last_trip() or m.fault),
        monitors[0] if monitors else None,
    )


def set_sun_monitor(monitor, telescope_id=None):
    with _MONITOR_LOCK:
        if telescope_id is None:
            _MONITORS.clear()
        if monitor is not None:
            _MONITORS[telescope_id] = monitor
        else:
            _MONITORS.pop(telescope_id, None)


def sun_safety_is_locked_out(telescope_id=None):
    if telescope_id is None:
        with _MONITOR_LOCK:
            return any(m.is_locked_out() for m in _MONITORS.values())
    m = get_sun_monitor(telescope_id)
    return m is not None and m.is_locked_out()


def sun_safety_jog_in_progress(telescope_id=None):
    if telescope_id is None:
        with _MONITOR_LOCK:
            return any(m.is_jog_in_progress() for m in _MONITORS.values())
    m = get_sun_monitor(telescope_id)
    return m is not None and m.is_jog_in_progress(telescope_id)


__all__ = [
    "DEFAULT_ALT_THRESHOLD_DEG",
    "DEFAULT_MIN_SEPARATION_DEG",
    "AltazReader",
    "EncoderClock",
    "check_command_path",
    "command_sun_options",
    "encoder_angles",
    "RawJogCommand",
    "SafetyTrip",
    "SunSafetyLocked",
    "SunSafetyMonitor",
    "angular_separation",
    "compute_jog_angle",
    "compute_sun_altaz",
    "get_sun_monitor",
    "is_sun_safe",
    "jog_path_points",
    "make_scope_altaz_reader",
    "path_is_sun_safe",
    "sample_azel_segment",
    "set_sun_monitor",
    "sun_safety_is_locked_out",
    "sun_safety_jog_in_progress",
]
