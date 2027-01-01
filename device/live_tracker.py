"""Live tracker session manager.

Wraps `streaming_controller.track()` in a background thread with mutable,
thread-safe offset knobs so a browser UI can start/stop a track and nudge
the reference mid-run without restarting the loop.

Scope:
- `AtomicOffsets`: bounded, lock-protected offset store, consumed each
  tick by `track()` via its `offset_provider` hook.
- `LiveTrackSession`: one active track per telescope; owns its logger,
  stop event, thread, and latest `TickInfo`.
- `LiveTrackManager`: module-level registry keyed by telescope id.
- `TargetCatalog`: per-device file listing and live ADS-B provider factory.
- `load_session_mount_frame()`: validate and pin the site, mount identity
  and rotation used for the session. A missing rotation is allowed for
  relative operation outside strict mode.
"""

from __future__ import annotations

import json
import logging
import math
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import requests
from astropy.coordinates import EarthLocation

from device.config import Config
from device.geometry import unwrap_az_series, wrap_pm180
from device.mount_client import get_mount_client
from device.plant_limits import AzimuthLimits, CumulativeAzTracker, pick_cum_target
from device.reference_provider import (
    DEFAULT_EXTRAPOLATION_S,
    JsonlECEFProvider,
    ReferenceProvider,
    ReferenceSample,
    starting_cumulative_azimuth,
)
from device.streaming_controller import (
    LATENCY_S,
    TICK_DT_S,
    OffsetSnapshot,
    TickInfo,
    _mount_azel_to_sky,
    _sun_check_sky_azel,
    pre_check,
    track,
)
from device.target_frame import MountFrame
from device.trajectory import scurve_profile_2d
from device.velocity_controller import (
    PLAN_MAX_RATE_DEGS,
    MotionCancelled,
    PositionLogger,
    ensure_scenery_mode,
    measure_altaz_timed,
    move_to_ff,
)
from scripts.trajectory.fetch_aircraft import (
    MAX_ALT_M,
    RawSample,
    extract_sample_adsbfi,
    poll_once_adsbfi,
)
from scripts.trajectory.observer import (
    ObserverSite,
    build_site,
    ecef_array_to_topo,
    lla_to_ecef,
)


logger = logging.getLogger(__name__)


class PreCheckFailed(ValueError):
    """Raised when a live-track trajectory fails its feasibility pre-check.

    The message is a human-readable reason (elevation-band or cable-wrap
    hard-stop violation). ``front/app.py`` catches
    ``device.live_tracker.PreCheckFailed`` and maps it to an HTTP 400 so the
    UI can surface the reason instead of silently commanding an infeasible
    slew.
    """


# ---------- bounds ----------------------------------------------------

AZ_BIAS_BOUND_DEG = 5.0
EL_BIAS_BOUND_DEG = 5.0
ALONG_BOUND_DEG = 5.0
CROSS_BOUND_DEG = 5.0
TIME_OFFSET_BOUND_S = 30.0


# ---------- ADS-B feed sanitizing -------------------------------------

# adsb.fi "hex" is a 24-bit ICAO address (6 hex digits), prefixed with "~"
# for non-ICAO (TIS-B) targets. "flight" is a callsign of up to 8
# alphanumerics, space padded.
_ICAO24_RE = re.compile(r"^~?[0-9A-Fa-f]{6}$")
_CALLSIGN_RE = re.compile(r"^[A-Za-z0-9 ]{0,8}$")


def _sanitize_icao24(value) -> str | None:
    """Return the feed's hex id if it is a plain ICAO address, else None."""
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value if _ICAO24_RE.match(value) else None


def _sanitize_callsign(value) -> str:
    """Return the stripped callsign if it is plain alphanumerics, else ''."""
    if not isinstance(value, str):
        return ""
    value = value.strip()
    return value if _CALLSIGN_RE.match(value) else ""


def _clamp(x: float, lo: float, hi: float) -> float:
    # NaN compares false against every bound, so a naive min/max lets it
    # slip through into the snapshot and then into the streaming loop,
    # where it poisons the mount command. Reject explicitly so the
    # endpoint handler can surface a 400 to the caller.
    if math.isnan(x):
        raise ValueError("offset value must be a finite number")
    return lo if x < lo else (hi if x > hi else x)


# ---------- AtomicOffsets --------------------------------------------


@dataclass
class AtomicOffsets:
    """Thread-safe, bounded offset store.

    `get()` returns an immutable `OffsetSnapshot` under a lock so the
    streaming loop always sees a consistent set of fields per tick.
    `set(**kwargs)` accepts any subset of fields, clamps each to its bound,
    and returns the updated snapshot.
    """

    _snapshot: OffsetSnapshot = field(default_factory=OffsetSnapshot)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def get(self) -> OffsetSnapshot:
        with self._lock:
            return self._snapshot

    def set(self, **kwargs) -> OffsetSnapshot:
        with self._lock:
            patch: dict[str, float] = {}
            if "time_offset_s" in kwargs:
                patch["time_offset_s"] = _clamp(
                    float(kwargs["time_offset_s"]),
                    -TIME_OFFSET_BOUND_S,
                    TIME_OFFSET_BOUND_S,
                )
            if "az_bias_deg" in kwargs:
                patch["az_bias_deg"] = _clamp(
                    float(kwargs["az_bias_deg"]),
                    -AZ_BIAS_BOUND_DEG,
                    AZ_BIAS_BOUND_DEG,
                )
            if "el_bias_deg" in kwargs:
                patch["el_bias_deg"] = _clamp(
                    float(kwargs["el_bias_deg"]),
                    -EL_BIAS_BOUND_DEG,
                    EL_BIAS_BOUND_DEG,
                )
            if "along_deg" in kwargs:
                patch["along_deg"] = _clamp(
                    float(kwargs["along_deg"]),
                    -ALONG_BOUND_DEG,
                    ALONG_BOUND_DEG,
                )
            if "cross_deg" in kwargs:
                patch["cross_deg"] = _clamp(
                    float(kwargs["cross_deg"]),
                    -CROSS_BOUND_DEG,
                    CROSS_BOUND_DEG,
                )
            self._snapshot = replace(self._snapshot, **patch)
            return self._snapshot

    def reset_azel(self) -> OffsetSnapshot:
        with self._lock:
            self._snapshot = replace(self._snapshot, az_bias_deg=0.0, el_bias_deg=0.0)
            return self._snapshot

    def reset_alongcross(self) -> OffsetSnapshot:
        with self._lock:
            self._snapshot = replace(self._snapshot, along_deg=0.0, cross_deg=0.0)
            return self._snapshot

    def reset_all(self) -> OffsetSnapshot:
        with self._lock:
            self._snapshot = OffsetSnapshot()
            return self._snapshot


# ---------- calibration loader ---------------------------------------


_REPO_ROOT = Path(__file__).resolve().parents[1]
_CAL_PATH = _REPO_ROOT / "device" / "mount_calibration.json"


def _revision(path: Path):
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_ino, stat.st_mtime_ns, stat.st_size


def _coordinates(site: ObserverSite) -> tuple[float, float, float]:
    return site.lat_deg, site.lon_deg, site.alt_m


def load_session_mount_frame(
    telescope_id=None, *, required=False, use_calibration=True
) -> MountFrame:
    """Bind the session to a device, observer and calibration revision.

    Preserve offline use without a telescope id. On a managed mount, a
    relocated observer must recalibrate before reusing the old orientation.
    """
    from device.scope_state import observer_site, scope_key, scope_path

    if telescope_id is None:
        if required or (use_calibration and _CAL_PATH.exists()):
            return MountFrame.from_calibration_json(_CAL_PATH)
        return MountFrame.from_identity_enu()

    key = scope_key(telescope_id)
    path = scope_path(_CAL_PATH, telescope_id)
    version = _revision(path)
    cal = None
    alt = None
    if required or (use_calibration and version is not None):
        with path.open(encoding="utf-8") as stream:
            cal = json.load(stream)
        if not isinstance(cal, dict):
            raise ValueError("expected calibration object")
        if "observer" in cal:
            obs = cal["observer"]
            if (
                not isinstance(obs, dict)
                or not {"lat_deg", "lon_deg", "alt_m"} <= obs.keys()
            ):
                raise ValueError("incomplete calibration observer")
            alt = float(obs["alt_m"])

    site = observer_site(telescope_id, alt_m=alt)
    if alt is not None:
        # Allow round-off at the last saved decimal place (~1 metre).
        if not (
            abs(float(obs["lat_deg"]) - site.lat_deg) <= 1e-5
            and abs(float(obs["lon_deg"]) - site.lon_deg) <= 1e-5
            and abs(alt - site.alt_m) <= 1.0
        ):
            raise ValueError("observer differs from calibration site; recalibrate")

    def verify():
        if (
            scope_key(telescope_id) != key
            or scope_path(_CAL_PATH, telescope_id) != path
            or _revision(path) != version
            or _coordinates(observer_site(telescope_id, alt_m=alt))
            != _coordinates(site)
        ):
            raise ValueError(
                "device, observer or calibration changed; restart tracking"
            )

    frame = (
        MountFrame.from_calibration_data(cal, site=site)
        if cal is not None
        else MountFrame.from_identity_enu(site)
    )
    verify()
    return replace(frame, verify_session=verify)


# ---------- TargetCatalog --------------------------------------------


@dataclass
class CachedTarget:
    path: Path
    id: str  # stem of the file, used as the UI id
    display_name: str
    kind: str  # "aircraft" or "satellite" (derived from subdir)
    source: str  # header "source" field if present
    duration_s: float
    peak_el_deg: float
    min_slant_m: float
    n_samples: int


_DEFAULT_TRAJ_DIR = _REPO_ROOT / "data" / "trajectories"


# ---------- LiveADSBProvider -----------------------------------------


@dataclass
class _LiveSample:
    t_unix: float
    ecef: tuple[float, float, float]


class _LiveBuffer:
    """Per-aircraft rolling buffer of ECEF samples keyed by icao24.

    Thread-safe: the catalog's poller appends from the background thread
    while `LiveADSBProvider` reads under the same lock to build its
    spline snapshot.
    """

    def __init__(self, icao24: str, callsign: str, maxlen: int = 1200):
        self.icao24 = icao24
        self.callsign = callsign
        self._samples: deque[_LiveSample] = deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self._gen = 0  # monotonically bumped on each append
        self.last_sample_t: float = 0.0
        # Latest instantaneous geometry (topocentric, from the most recent
        # poll). Used by list_live() for UI ranking and display; not by the
        # spline-based LiveADSBProvider.
        self.current_az_deg: float = 0.0
        self.current_el_deg: float = -90.0
        self.current_slant_m: float = 0.0
        self.current_heading_deg: float = 0.0
        self.current_alt_m: float = 0.0
        self.current_velocity_mps: float = 0.0
        self.current_az_rate_degs: float = 0.0
        self.current_el_rate_degs: float = 0.0
        # Previous sample's topocentric az/el (for finite-diff rates).
        self._prev_topo_t: float = 0.0
        self._prev_az_deg: float = 0.0
        self._prev_el_deg: float = 0.0

    def append(self, t_unix: float, ecef_xyz: tuple[float, float, float]) -> None:
        with self._lock:
            # Keep the buffer strictly monotonic in t_unix. Samples are now
            # backdated by the feed's per-aircraft position age (seen_pos),
            # so re-polling a stale position yields the same (or an earlier)
            # timestamp — drop those. np.interp and the unwrap downstream
            # assume a sorted, non-duplicated time axis, so an equal/backdated
            # stamp must not be appended.
            if not math.isfinite(t_unix) or not all(map(math.isfinite, ecef_xyz)):
                return
            if self._samples and t_unix <= self._samples[-1].t_unix:
                return
            self._samples.append(_LiveSample(t_unix=t_unix, ecef=ecef_xyz))
            self._gen += 1
            self.last_sample_t = t_unix

    def snapshot(self) -> tuple[int, np.ndarray, np.ndarray]:
        with self._lock:
            gen = self._gen
            n = len(self._samples)
            t = np.empty(n, dtype=float)
            ecef = np.empty((n, 3), dtype=float)
            for i, s in enumerate(self._samples):
                t[i] = s.t_unix
                ecef[i] = s.ecef
            return gen, t, ecef

    def __len__(self) -> int:
        with self._lock:
            return len(self._samples)


class LiveADSBProvider:
    """ReferenceProvider over a live-updating `_LiveBuffer`.

    Uses **linear interpolation** on mount-frame az/el between ADS-B
    samples (with 3-sample smoothing on velocity), and **constant-velocity
    extrapolation** past the tail using the smoothed velocity at the
    last sample. Rebuilds on a gated cadence as the buffer grows.

    Why not JsonlECEFProvider's cubic spline? Sparse live samples (~2–5 s
    apart while aircraft move 1–3°/s) plus cubic boundary derivatives
    cause ~10° jumps at each rebuild — the reference trajectory looked
    smooth interpolating, but rebuild shifted the spline's tail
    derivative every time a new sample landed. Linear + tail-velocity
    extrapolation has no derivative-of-derivative to swing around, so
    rebuilds produce sub-degree discontinuities even at low sample rates.
    """

    # Live/growing provider: its valid_range() extends as new ADS-B samples
    # arrive. The streaming controller uses this to treat hitting the
    # extrapolation horizon as a stall (buffer stopped advancing) rather than
    # a clean end-of-track.
    is_live = True

    def __init__(
        self,
        buffer: _LiveBuffer,
        mount_frame: MountFrame,
        rebuild_s: float = 2.0,
        extrapolation_s: float = DEFAULT_EXTRAPOLATION_S,
    ) -> None:
        self._buffer = buffer
        self._mount_frame = mount_frame
        self._rebuild_s = float(rebuild_s)
        # Stored as a plain instance attribute (not a property) so the
        # controller's `provider.__dict__.get("extrapolation_s", ...)` lookup
        # in streaming_controller.track() finds it.
        self.extrapolation_s = float(extrapolation_s)
        self._gen: int = -1
        self._last_build_t: float = 0.0
        self._rebuild_lock = threading.Lock()
        # Interpolation tables; populated by _rebuild().
        self._t_arr: np.ndarray = np.zeros(0)
        self._az_cum: np.ndarray = np.zeros(0)
        self._el: np.ndarray = np.zeros(0)
        self._v_az: np.ndarray = np.zeros(0)
        self._v_el: np.ndarray = np.zeros(0)
        self._a_az: np.ndarray = np.zeros(0)
        self._a_el: np.ndarray = np.zeros(0)
        self._rebuild()

    def _rebuild(self) -> None:
        gen, t, ecef = self._buffer.snapshot()
        if gen == self._gen and self._t_arr.size:
            return
        if len(t) < 2:
            return
        # Align on an observation common to the old and new windows. A
        # fresh unwrap starts at the wrapped bearing of the new head, which
        # changes by a whole turn when a north crossing is evicted. Neither
        # the physical mount nor the tracker's anchor changes at eviction.
        prior_az = None
        if self._t_arr.size:
            idx = int(np.searchsorted(self._t_arr, t[0]))
            if idx == len(self._t_arr) or self._t_arr[idx] != t[0]:
                # The entire buffer rolled over without a shared observation.
                # Inter-window travel is unknowable. Invalidate this session.
                raise ValueError("lost continuous azimuth across live buffer gap")
            prior_az = self._az_cum[idx]
        try:
            traj = (
                self._mount_frame.ecef_traj_to_mount(
                    ecef,
                    t,
                )
                if len(t) >= 4
                else None
            )
        except Exception:
            traj = None
        if traj is not None:
            # Use the smoothed per-sample rates from target_frame (central
            # differences + 3-sample box filter — matches replay.py).
            self._t_arr = np.asarray(traj["t_unix"], dtype=float)
            self._az_cum = np.asarray(traj["az_cum_deg"], dtype=float)
            self._el = np.asarray(traj["el_deg"], dtype=float)
            self._v_az = np.asarray(traj["v_az_degs"], dtype=float)
            self._v_el = np.asarray(traj["v_el_degs"], dtype=float)
            self._a_az = np.asarray(traj["a_az_degs2"], dtype=float)
            self._a_el = np.asarray(traj["a_el_degs2"], dtype=float)
        else:
            # Too few samples for rate smoothing; still build a usable
            # linear-interp table with forward-diff velocities. Use the
            # guarded device.geometry.unwrap_az_series so a single non-finite
            # az reading (degenerate ECEF->ENU) is rejected at the boundary
            # instead of silently poisoning the whole interpolation table.
            az, el, _slant = self._mount_frame.ecef_array_to_mount(ecef)
            try:
                az_cum = np.asarray(unwrap_az_series(az.tolist()), dtype=float)
            except ValueError as exc:
                logger.warning(
                    "LiveADSBProvider._rebuild: unwrap_az_series rejected a "
                    "non-finite az sample (%s); skipping this rebuild",
                    exc,
                )
                return
            self._t_arr = np.asarray(t, dtype=float)
            self._az_cum = az_cum
            self._el = el
            n = len(t)
            v_az = np.zeros(n)
            v_el = np.zeros(n)
            if n >= 2:
                v_az[:-1] = np.diff(az_cum) / np.diff(t)
                v_el[:-1] = np.diff(el) / np.diff(t)
                v_az[-1] = v_az[-2]
                v_el[-1] = v_el[-2]
            self._v_az = v_az
            self._v_el = v_el
            self._a_az = np.zeros(n)
            self._a_el = np.zeros(n)
        if prior_az is not None:
            self._az_cum += 360.0 * round((prior_az - self._az_cum[0]) / 360.0)
        self._gen = gen
        self._last_build_t = time.monotonic()

    def _ensure_inner(self) -> None:
        if (
            self._t_arr.size == 0
            or (time.monotonic() - self._last_build_t) >= self._rebuild_s
        ):
            self._rebuild()

    def valid_range(self) -> tuple[float, float]:
        with self._rebuild_lock:
            self._ensure_inner()
            if self._t_arr.size == 0:
                now = time.time()
                return (now, now)
            return (float(self._t_arr[0]), float(self._t_arr[-1]))

    def sample(self, t_unix: float) -> ReferenceSample:
        # A time-trim request can refresh the tables concurrently. Read the
        # timestamp, positions and derivatives from the same generation.
        with self._rebuild_lock:
            self._ensure_inner()
            return self._sample(t_unix)

    def _sample(self, t_unix: float) -> ReferenceSample:
        if self._t_arr.size < 2:
            return ReferenceSample(
                t_unix=float(t_unix),
                az_cum_deg=0.0,
                el_deg=45.0,
                v_az_degs=0.0,
                v_el_degs=0.0,
                a_az_degs2=0.0,
                a_el_degs2=0.0,
                stale=True,
                extrapolated=True,
            )

        t = float(t_unix)
        t_arr = self._t_arr
        t_head, t_tail = float(t_arr[0]), float(t_arr[-1])

        if t < t_head:
            # Before the buffer — extrapolate backward at head velocity.
            dt = t - t_head
            return ReferenceSample(
                t_unix=t,
                az_cum_deg=float(self._az_cum[0] + self._v_az[0] * dt),
                el_deg=float(self._el[0] + self._v_el[0] * dt),
                v_az_degs=float(self._v_az[0]),
                v_el_degs=float(self._v_el[0]),
                a_az_degs2=0.0,
                a_el_degs2=0.0,
                stale=(abs(dt) > self.extrapolation_s),
                extrapolated=True,
            )

        if t <= t_tail:
            # Linear interpolation between samples; carry rates from the
            # smoothed per-sample arrays without additional derivative
            # estimation (avoids the cubic-spline boundary artefacts).
            az = float(np.interp(t, t_arr, self._az_cum))
            el = float(np.interp(t, t_arr, self._el))
            v_az = float(np.interp(t, t_arr, self._v_az))
            v_el = float(np.interp(t, t_arr, self._v_el))
            a_az = float(np.interp(t, t_arr, self._a_az))
            a_el = float(np.interp(t, t_arr, self._a_el))
            return ReferenceSample(
                t_unix=t,
                az_cum_deg=az,
                el_deg=el,
                v_az_degs=v_az,
                v_el_degs=v_el,
                a_az_degs2=a_az,
                a_el_degs2=a_el,
                stale=False,
                extrapolated=False,
            )

        # Past the tail — constant-velocity extrapolation.
        dt = t - t_tail
        v_az_t = float(self._v_az[-1])
        v_el_t = float(self._v_el[-1])
        return ReferenceSample(
            t_unix=t,
            az_cum_deg=float(self._az_cum[-1] + v_az_t * dt),
            el_deg=float(self._el[-1] + v_el_t * dt),
            v_az_degs=v_az_t,
            v_el_degs=v_el_t,
            a_az_degs2=0.0,
            a_el_degs2=0.0,
            stale=(dt > self.extrapolation_s),
            extrapolated=True,
        )


class TargetCatalog:
    """Enumerate trajectory targets available to the live tracker.

    - Pre-recorded JSONL files under `data/trajectories/` (cached).
    - Live adsb.fi feed polled in a background daemon thread; each
      aircraft's samples accumulate in a `_LiveBuffer`. `make_provider("live", ...)`
      wraps one in a `LiveADSBProvider`.
    """

    LIVE_POLL_INTERVAL_S = 5.0
    LIVE_MIN_SAMPLES = 4
    LIVE_BUFFER_TTL_S = 300.0
    # Stop polling adsb.fi if `list_live()` hasn't been called for this
    # long — the UI is not watching, so no point hammering the upstream.
    # `list_live()` auto-restarts the poller on the next call.
    LIVE_IDLE_TIMEOUT_S = 600.0
    # Keep aircraft from wheels-up onward (loaded heavy climbs ~6 m/s; at
    # 10 m we catch the rotation within ~2 s of liftoff). The
    # `extract_sample_adsbfi` layer above already drops adsb.fi's "ground"
    # surface-position messages, so we don't need to re-filter taxiing aircraft.
    LIVE_MIN_ALT_M = 10.0
    # Live-provider extrapolation budget. Tail is always at least one poll
    # interval stale, so needs to cover at least that plus controller latency
    # + a safety margin. 30 s works for aircraft at adsb.fi cadence: heading
    # is near-constant over that window so linear extrapolation is accurate.
    LIVE_EXTRAPOLATION_S = 30.0
    LIVE_REBUILD_S = 2.0

    def __init__(
        self,
        trajectory_root: Path | None = None,
        *,
        live_enabled: bool = True,
        session: requests.Session | None = None,
        site: ObserverSite | None = None,
    ) -> None:
        self.root = Path(trajectory_root) if trajectory_root else _DEFAULT_TRAJ_DIR
        self._live_enabled = bool(live_enabled)
        self._session = session or requests.Session()
        self._site = site
        self._live_buffers: dict[str, _LiveBuffer] = {}
        self._live_lock = threading.Lock()
        self._live_thread: threading.Thread | None = None
        self._live_stop = threading.Event()
        # Deferred start: the adsb.fi poller does not run until the
        # first `list_live()` call. This keeps the catalog cheap to
        # instantiate at startup (see `device/live_tracker_service.py`).
        # After that, the loop shuts itself down if `list_live()`
        # hasn't been called for `LIVE_IDLE_TIMEOUT_S`.
        self._last_access_t: float = 0.0

    # ---------- cached files ----------

    def list_cached(self) -> list[CachedTarget]:
        if not self.root.exists():
            return []
        out: list[CachedTarget] = []
        for sub in sorted(self.root.iterdir()):
            if not sub.is_dir():
                continue
            kind = sub.name.rstrip("s")  # "aircraft" or "satellite"
            for p in sorted(sub.glob("*.jsonl")):
                meta = _read_header(p)
                if meta is None:
                    continue
                out.append(
                    CachedTarget(
                        path=p,
                        id=p.stem,
                        display_name=(
                            meta.get("name")
                            or meta.get("callsign")
                            or meta.get("id")
                            or p.stem
                        ),
                        kind=kind,
                        source=str(meta.get("source", "")),
                        duration_s=float(meta.get("duration_s", 0.0)),
                        peak_el_deg=float(meta.get("peak_el_deg", 0.0)),
                        min_slant_m=float(meta.get("min_slant_m", 0.0)),
                        n_samples=int(meta.get("n_samples", 0)),
                    )
                )
        return out

    # ---------- live ADS-B ----------

    def _start_live_poller(self) -> None:
        self._live_stop.clear()
        self._live_thread = threading.Thread(
            target=self._live_loop,
            name="TargetCatalog.adsbfi",
            daemon=True,
        )
        self._live_thread.start()

    def _ensure_poller_running(self) -> None:
        """Spin the adsb.fi poller up if it is not already running.

        Called from `list_live()` — the UI hit is the signal that the
        user wants live targets. Idempotent and cheap when the thread
        is alive.
        """
        if not self._live_enabled:
            return
        with self._live_lock:
            alive = self._live_thread is not None and self._live_thread.is_alive()
        if not alive:
            self._start_live_poller()

    def close(self) -> None:
        self._live_stop.set()

    def _site_lazy(self) -> ObserverSite:
        if self._site is None:
            self._site = build_site()
        return self._site

    def _live_loop(self) -> None:
        backoff_s = 0.0
        while not self._live_stop.is_set():
            # Idle shutdown: if the UI hasn't asked for live targets in
            # a while, stop polling to be kind to adsb.fi. The next
            # `list_live()` call will restart us.
            if (
                self._last_access_t > 0.0
                and (time.time() - self._last_access_t) > self.LIVE_IDLE_TIMEOUT_S
            ):
                break
            t0 = time.time()
            ok = False
            try:
                ok = self._poll_once()
            except Exception:
                pass
            if ok:
                backoff_s = 0.0
            else:
                # Exponential backoff on failures (adsb.fi returns 429
                # when polled too aggressively). Caps at 60 s.
                backoff_s = min(60.0, max(backoff_s * 2, self.LIVE_POLL_INTERVAL_S))
            self._prune_stale_buffers()
            wait = max(self.LIVE_POLL_INTERVAL_S, backoff_s) - (time.time() - t0)
            if wait > 0:
                self._live_stop.wait(timeout=wait)

    def _poll_once(self) -> bool:
        """Poll adsb.fi once and fold the result into the live buffers.

        Returns True on a successful fetch+parse — including an empty but
        valid response (no aircraft currently overhead). Returns False only
        on a genuine fetch failure (``poll_once_adsbfi`` returns ``None`` on
        HTTP/JSON errors), which is what drives the caller's exponential
        backoff. Falling through the success path used to return ``None``,
        so every good poll looked like a failure and backed the poller off
        from 5 s to 60 s.
        """
        site = self._site_lazy()
        # 100 km ≈ 54 nm radius around the observer. adsb.fi's endpoint
        # takes a radius in nautical miles, not km.
        ac_list = poll_once_adsbfi(
            self._session,
            site.lat_deg,
            site.lon_deg,
            dist_nm=54.0,
        )
        if ac_list is None:
            # Genuine fetch failure (HTTP error / bad JSON) → back off.
            return False
        t_now = time.time()
        for ac in ac_list:
            parsed = extract_sample_adsbfi(ac)
            if parsed is None:
                # extract_sample_adsbfi drops ground aircraft (alt_baro
                # == "ground"). For live tracking we want to see them so
                # we can watch for departures. Fall back to a manual
                # extraction with alt_m = field elevation (~30 m for LAX).
                parsed = self._extract_ground_aircraft(ac, t_now)
            if parsed is None:
                continue
            icao24, callsign, s = parsed
            # Third-party feed: drop records whose hex id is not a plain
            # ICAO address and blank callsigns that are not plain
            # alphanumerics. Both end up in the UI (display_name, id).
            icao24 = _sanitize_icao24(icao24)
            if icao24 is None:
                continue
            callsign = _sanitize_callsign(callsign)
            if s.alt_m > MAX_ALT_M:
                continue
            # Backdate the sample by the feed's reported position age so the
            # buffer timestamp reflects when the aircraft was actually there,
            # not when we polled. adsb.fi's seen_pos runs 2-15 s on a busy
            # feed; ignoring it makes the mount trail the target by degrees.
            raw_seen = ac.get("seen_pos")
            try:
                seen_pos = float(raw_seen) if raw_seen is not None else None
            except (TypeError, ValueError):
                seen_pos = None
            t_sample = (
                t_now - seen_pos
                if (seen_pos is not None and seen_pos >= 0.0)
                else t_now
            )
            ecef = tuple(float(x) for x in lla_to_ecef(s.lat, s.lon, s.alt_m))
            with self._live_lock:
                buf = self._live_buffers.get(icao24)
                if buf is None:
                    buf = _LiveBuffer(icao24=icao24, callsign=callsign)
                    self._live_buffers[icao24] = buf
                elif callsign and not buf.callsign:
                    buf.callsign = callsign
            buf.append(t_sample, ecef)
            # Cache instantaneous geometry for ranking + UI display.
            try:
                arr = np.asarray([ecef], dtype=float)
                az, el, slant = ecef_array_to_topo(arr, site)
                new_az = float(az[0])
                new_el = float(el[0])
                # Finite-diff az/el rates against the previous poll.
                if buf._prev_topo_t > 0:
                    dt = t_now - buf._prev_topo_t
                    if dt > 0:
                        # Unwrap azimuth delta through the ±180° boundary.
                        d_az = ((new_az - buf._prev_az_deg + 540.0) % 360.0) - 180.0
                        d_el = new_el - buf._prev_el_deg
                        buf.current_az_rate_degs = d_az / dt
                        buf.current_el_rate_degs = d_el / dt
                buf._prev_topo_t = t_now
                buf._prev_az_deg = new_az
                buf._prev_el_deg = new_el
                buf.current_az_deg = new_az
                buf.current_el_deg = new_el
                buf.current_slant_m = float(slant[0])
                buf.current_alt_m = float(s.alt_m)
                if s.velocity_mps is not None:
                    buf.current_velocity_mps = float(s.velocity_mps)
                if s.heading_deg is not None:
                    buf.current_heading_deg = float(s.heading_deg)
            except Exception as exc:
                logger.debug("live geometry cache update failed: %s", exc)
        # Successful fetch+parse (an empty ac_list is still a success — the
        # sky was simply clear). Signal success so the poller does not back
        # off on a healthy but quiet feed.
        return True

    @staticmethod
    def _extract_ground_aircraft(
        ac: dict,
        t_now: float,
    ) -> tuple[str, str, RawSample] | None:
        """Parse an adsb.fi dict for a ground aircraft that
        `extract_sample_adsbfi` would have dropped (alt_baro == "ground").
        Uses field elevation (~30 m for LAX area) as the altitude."""
        icao24 = ac.get("hex")
        if not icao24:
            return None
        lat = ac.get("lat")
        lon = ac.get("lon")
        if lat is None or lon is None:
            return None
        alt_geom = ac.get("alt_geom")
        if alt_geom is not None and alt_geom != "ground":
            try:
                alt_m = float(alt_geom) * 0.3048
            except (TypeError, ValueError):
                alt_m = 30.0
        else:
            alt_m = 30.0
        callsign = (ac.get("flight") or "").strip()
        gs_kts = ac.get("gs")
        velocity_mps = float(gs_kts) * 0.514444 if gs_kts is not None else 0.0
        heading = ac.get("track")
        heading_deg = float(heading) if heading is not None else None
        return (
            icao24,
            callsign,
            RawSample(
                t_unix=t_now,
                lat=float(lat),
                lon=float(lon),
                alt_m=alt_m,
                velocity_mps=velocity_mps,
                heading_deg=heading_deg,
                vertical_rate_mps=0.0,
            ),
        )

    def _prune_stale_buffers(self) -> None:
        cutoff = time.time() - self.LIVE_BUFFER_TTL_S
        with self._live_lock:
            for k in list(self._live_buffers.keys()):
                if self._live_buffers[k].last_sample_t < cutoff:
                    del self._live_buffers[k]

    def list_live(self) -> list[dict]:
        # Touch first: mark the UI as interested, so the idle-shutdown
        # branch in `_live_loop` won't hit right after we spin up.
        self._last_access_t = time.time()
        self._ensure_poller_running()
        with self._live_lock:
            bufs = list(self._live_buffers.values())
        bufs = [b for b in bufs if len(b) >= self.LIVE_MIN_SAMPLES]
        # Rank by current elevation (higher first).
        bufs.sort(key=lambda b: b.current_el_deg, reverse=True)
        return [
            {
                "id": b.icao24,
                "icao24": b.icao24,
                "display_name": (b.callsign or b.icao24).strip() or b.icao24,
                "current_az_deg": float(b.current_az_deg),
                "current_el_deg": float(b.current_el_deg),
                "current_slant_m": float(b.current_slant_m),
                "current_heading_deg": float(b.current_heading_deg),
                "current_alt_m": float(b.current_alt_m),
                "current_velocity_mps": float(b.current_velocity_mps),
                "current_az_rate_degs": float(b.current_az_rate_degs),
                "current_el_rate_degs": float(b.current_el_rate_degs),
                "n_samples": len(b),
                "age_s": float(time.time() - b.last_sample_t),
            }
            for b in bufs
        ]

    def make_provider(
        self,
        kind: str,
        target_id: str,
        mount_frame: MountFrame,
    ) -> ReferenceProvider:
        """Build a provider for a target identified by UI (kind, id)."""
        if kind == "file":
            for t in self.list_cached():
                if t.id == target_id:
                    return JsonlECEFProvider(t.path, mount_frame)
            raise KeyError(f"cached target not found: {target_id}")
        if kind == "live":
            with self._live_lock:
                buf = self._live_buffers.get(target_id)
            if buf is None:
                raise KeyError(f"live target not found: {target_id}")
            if len(buf) < self.LIVE_MIN_SAMPLES:
                raise ValueError(
                    f"live target {target_id} has only {len(buf)} sample(s); "
                    f"need ≥ {self.LIVE_MIN_SAMPLES}"
                )
            return LiveADSBProvider(
                buf,
                mount_frame,
                rebuild_s=self.LIVE_REBUILD_S,
                extrapolation_s=self.LIVE_EXTRAPOLATION_S,
            )
        raise ValueError(f"unknown target kind: {kind}")


def _read_header(path: Path) -> dict | None:
    try:
        with path.open("r", encoding="utf-8") as f:
            first = f.readline().strip()
            if not first:
                return None
            rec = json.loads(first)
            if rec.get("kind") != "header":
                return None
            return rec
    except Exception:
        return None


# ---------- LiveTrackSession -----------------------------------------


@dataclass
class SessionStatus:
    active: bool
    target_kind: str | None
    target_id: str | None
    target_display_name: str | None
    phase: str
    elapsed_s: float
    exit_reason: str | None
    # Derived from last tick.
    heading_deg: float | None
    heading_locked: bool
    d_az_deg: float
    d_el_deg: float
    eff_ref_az_cum_deg: float | None
    eff_ref_el_deg: float | None
    cur_cum_az_deg: float | None
    cur_el_deg: float | None
    err_az_deg: float | None
    err_el_deg: float | None
    tick: int
    errors: list[str] = field(default_factory=list)
    absolute_mode: bool = False
    acquisition_error_deg: float | None = None
    sky_err_rms: float | None = None
    sky_err_peak: float | None = None


_LOG_DIR = _REPO_ROOT / "auto_level_logs"
# Share motion and timing parameters between the intercept calculation and
# the actual mover. A disagreement here is a systematic acquisition error.
_ACQUISITION_PROFILE = dict(
    v_max=PLAN_MAX_RATE_DEGS, a_max=4.0, j_max=12.0, tick_dt=TICK_DT_S
)
_ACQUISITION_SETTLE_S = 1.5


class LiveTrackSession:
    """One live tracking run for a telescope.

    Spawns a daemon thread that calls `streaming_controller.track()`
    with this session's offsets + a tick callback. `status()` reflects
    the most recent tick under a short lock.
    """

    def __init__(
        self,
        telescope_id: int,
        target_kind: str,
        target_id: str,
        target_display_name: str,
        provider: ReferenceProvider,
        offsets: AtomicOffsets,
        *,
        dry_run: bool = False,
        alpaca_host: str = "127.0.0.1",
        alpaca_port: int | None = None,
        log_dir: Path | None = None,
        az_limits: AzimuthLimits | None = None,
        auto_slew: bool = True,
    ) -> None:
        self.telescope_id = int(telescope_id)
        self.target_kind = target_kind
        self.target_id = target_id
        self.target_display_name = target_display_name
        self._provider = provider
        self.offsets = offsets
        self.dry_run = bool(dry_run)
        self._alpaca_host = alpaca_host
        self._alpaca_port = (
            int(alpaca_port) if alpaca_port is not None else int(Config.port)
        )
        self._log_dir = Path(log_dir) if log_dir else _LOG_DIR
        self._az_limits = az_limits
        self._auto_slew_enabled = bool(auto_slew)
        # Auto-acquisition has an absolute reference only with a saved
        # rotation. Manual engagement preserves the operator's chosen offset.
        self.absolute_mode = bool(
            auto_slew and getattr(self.mount_frame, "calibrated", False)
        )
        self._result = None

        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._t_start = 0.0
        self._last_tick: TickInfo | None = None
        self._phase = "init"
        self._exit_reason: str | None = None
        self._errors: list[str] = []
        self._log_path: Path | None = None
        self._position_logger: PositionLogger | None = None

    # ---------- public ----------

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("session already running")
        self._stop_evt.clear()
        self._t_start = time.time()
        self._phase = "starting"
        self._thread = threading.Thread(
            target=self._run,
            name=f"LiveTrackSession({self.telescope_id})",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def status(self) -> SessionStatus:
        with self._lock:
            tick = self._last_tick
            result_stats = dict(
                absolute_mode=self.absolute_mode,
                acquisition_error_deg=getattr(
                    self._result, "acquisition_error_deg", None
                ),
                sky_err_rms=getattr(self._result, "sky_err_rms", None),
                sky_err_peak=getattr(self._result, "sky_err_peak", None),
            )
            elapsed = (time.time() - self._t_start) if self._t_start else 0.0
            if tick is None:
                return SessionStatus(
                    active=self.is_alive(),
                    target_kind=self.target_kind,
                    target_id=self.target_id,
                    target_display_name=self.target_display_name,
                    phase=self._phase,
                    elapsed_s=elapsed,
                    exit_reason=self._exit_reason,
                    heading_deg=None,
                    heading_locked=True,
                    d_az_deg=0.0,
                    d_el_deg=0.0,
                    eff_ref_az_cum_deg=None,
                    eff_ref_el_deg=None,
                    cur_cum_az_deg=None,
                    cur_el_deg=None,
                    err_az_deg=None,
                    err_el_deg=None,
                    tick=0,
                    errors=list(self._errors),
                    **result_stats,
                )
            return SessionStatus(
                active=self.is_alive(),
                target_kind=self.target_kind,
                target_id=self.target_id,
                target_display_name=self.target_display_name,
                phase=self._phase,
                elapsed_s=elapsed,
                exit_reason=self._exit_reason,
                heading_deg=None if tick.heading_locked else tick.heading_deg,
                heading_locked=tick.heading_locked,
                d_az_deg=tick.d_az_deg,
                d_el_deg=tick.d_el_deg,
                eff_ref_az_cum_deg=tick.eff_ref_az_cum_deg,
                eff_ref_el_deg=tick.eff_ref_el_deg,
                cur_cum_az_deg=tick.cur_cum_az_deg,
                cur_el_deg=tick.cur_el_deg,
                err_az_deg=tick.err_az_deg,
                err_el_deg=tick.err_el_deg,
                tick=tick.tick,
                errors=list(self._errors),
                **result_stats,
            )

    @property
    def mount_frame(self) -> MountFrame | None:
        return getattr(self._provider, "mount_frame", None) or getattr(
            self._provider, "_mount_frame", None
        )

    def set_offsets(self, **kwargs) -> OffsetSnapshot:
        """Reject unavailable sample times before changing any trim."""
        if "time_offset_s" in kwargs:
            trim = _clamp(
                float(kwargs["time_offset_s"]),
                -TIME_OFFSET_BOUND_S,
                TIME_OFFSET_BOUND_S,
            )
            if trim != 0:
                head, tail = self._provider.valid_range()
                horizon = getattr(
                    self._provider, "extrapolation_s", DEFAULT_EXTRAPOLATION_S
                )
                now = time.time() + LATENCY_S
                if not head <= now + trim <= tail + horizon:
                    raise ValueError(
                        f"time trim outside available reference range "
                        f"[{head - now:+.1f}, {tail + horizon - now:+.1f}] s"
                    )
        return self.offsets.set(**kwargs)

    @property
    def log_path(self) -> Path | None:
        return self._log_path

    # ---------- thread body ----------

    def _on_tick(self, info: TickInfo) -> None:
        with self._lock:
            self._last_tick = info
            self._phase = "track"

    def _stop_requested_during_preslew(self) -> bool:
        """Return True and record stop state if stop was requested.

        Called at each substep boundary inside `_auto_slew` to bail out
        before committing to the next `move_to_ff`. The `_run` loop also
        rechecks after `_auto_slew` returns, so setting the exit reason
        here is belt-and-suspenders — harmless if set twice.
        """
        if not self._stop_evt.is_set():
            return False
        with self._lock:
            if self._exit_reason is None:
                self._exit_reason = "stop_signal"
            self._phase = "stopped"
        return True

    def _preslew_reference(
        self, cur_az=None, cur_el=None, az_limits=None, az_tracker=None
    ) -> ReferenceSample | None:
        """Find a fresh intercept including motion, settling and prediction.

        Require the existing five-second reserve before unstowing. With a
        known start pose, solve lead = duration(target(now + lead)) plus
        handoff time, using the same cable branch and profile as move_to_ff.
        Stop if the solution falls outside the source's valid horizon.
        """
        try:
            start, end = self._provider.valid_range()
            horizon = getattr(
                self._provider, "extrapolation_s", DEFAULT_EXTRAPOLATION_S
            )
            now = time.time()
            if (
                not all(math.isfinite(x) for x in (start, end, horizon))
                or start > end
                or horizon < 0
            ):
                raise ValueError("invalid reference time range")
            if now > end and not getattr(self._provider, "is_live", False):
                raise ValueError("stale target")

            lower = max(0.0, start - now)
            upper = end + horizon - now
            lead = 5.0
            # A bounded bisection when fixed-point iteration overshoots
            # keeps even a fast approaching aircraft from oscillating.
            for _ in range(20):
                if not lower <= lead <= upper:
                    raise ValueError(
                        "stale target or intercept outside reference window"
                    )
                sample = self._provider.sample(now + lead)
                if sample.stale or not all(
                    math.isfinite(x) for x in (sample.az_cum_deg, sample.el_deg)
                ):
                    raise ValueError("stale or invalid target at intercept")
                if cur_az is None:
                    return sample
                p0 = (
                    az_tracker.cum_az_deg
                    if az_limits is not None and az_tracker is not None
                    else cur_az
                )
                dest = pick_cum_target(
                    p0, cur_az, wrap_pm180(sample.az_cum_deg), az_limits
                )
                plan, _ = scurve_profile_2d(
                    p0,
                    cur_el,
                    dest,
                    max(-30.0, min(85.0, sample.el_deg)),
                    wrap_az=False,
                    **_ACQUISITION_PROFILE,
                )
                # One extra convergence tick plus the mover's 1.5 s settling
                # delay. An already-positioned move skips both.
                arrival = plan.total_duration
                if arrival:
                    arrival += TICK_DT_S + _ACQUISITION_SETTLE_S
                predicted = arrival + LATENCY_S
                if abs(predicted - lead) <= 0.05:
                    return sample
                if predicted > lead:
                    lower = lead
                else:
                    upper = lead
                if lower < predicted < upper:
                    lead = predicted
                else:
                    lead = (lower + upper) / 2
            raise ValueError("no reachable intercept before reference becomes stale")
        except Exception as exc:
            self._fail_preslew(f"pre-slew sample failed: {exc}")
            return None

    def _auto_slew(
        self,
        cli,
        loc,
        *,
        az_limits: AzimuthLimits | None = None,
        az_tracker: CumulativeAzTracker | None = None,
    ) -> None:
        """Point the mount at the target's current sky position before
        engaging the streaming loop. Two steps:

        1. If the mount is below el=-30° (stowed/near-floor), raise to
           el=-30° first at the current encoder az. Seestar's goto path
           silently refuses to drive the mount from the el=-90° mechanical
           limit; un-stowing with a direct velocity move bypasses that.

        2. Slew to the plane's current mount-frame (az, el). Same
           pattern as scripts/auto_level.py — `move_to_ff` uses raw
           encoder feedback via scope_get_horiz_coord / speed_move, so no
           plate-solve alignment is required. The provider's `az_cum_deg`
           comes from the session's MountFrame (identity ENU for
           uncalibrated; full SE(3) when calibration.json is loaded), so
           the target az is a mount-encoder target.

        Scenery view mode is entered first so the imager can display the
        live camera while the loop runs (a failure there is only logged).
        A failed measure, unstow, provider sample or move_to_ff, or a
        slew that does not converge, is terminal
        (``exit_reason='pre_slew_failed'``, see ``_fail_preslew``).
        Both the target and the straight-line path to it are checked
        against the sun before the slew is issued.

        The stop event interrupts scenery setup, unstow and pre-slew
        waits. A stop during an encoder read prevents the next move.

        `az_limits` + `az_tracker` are threaded into every pre-slew
        `move_to_ff` so its cumulative-aware planner keeps the path inside
        the ±450° cable-wrap hard stop. Without them `move_to_ff` plans in
        wrapped az and can drive across the hard stop while un-stowing or
        acquiring the target.
        """
        with self._lock:
            self._phase = "pre_slew"

        if self._stop_requested_during_preslew():
            return

        # --- 0. Enter scenery mode so the camera is live the whole time.
        try:
            ensure_scenery_mode(cli, stop_signal=self._stop_evt)
        except MotionCancelled:
            self._stop_requested_during_preslew()
            return
        except Exception as exc:
            with self._lock:
                self._errors.append(f"ensure_scenery_mode failed: {exc}")

        if self._stop_requested_during_preslew():
            return

        # --- 1. Measure current mount position.
        try:
            cur_el, cur_az_wrapped, _ = measure_altaz_timed(
                cli, loc, stop_signal=self._stop_evt
            )
        except MotionCancelled:
            self._stop_requested_during_preslew()
            return
        except Exception as exc:
            self._fail_preslew(f"pre-slew measure_altaz failed: {exc}")
            return

        # Anchor the cumulative-az tracker to the encoder reading before any
        # cumulative-aware move_to_ff runs. move_to_ff reads its starting
        # cumulative az from az_tracker.cum_az_deg; an unanchored (fresh)
        # tracker would report 0 and desync the plan from the real mount.
        if az_tracker is not None:
            try:
                az_tracker.update(cur_az_wrapped)
            except Exception as exc:
                self._fail_preslew(f"pre-slew azimuth state unavailable: {exc}")
                return

        sun_mount_frame = self.mount_frame

        # --- 2. Unstow if below -30° elevation (scenery mode cannot reliably
        #       command gotos from the -90° mechanical floor).
        if cur_el < -30.0:
            if self._preslew_reference() is None:
                return
            # A negative encoder elevation need not be below the horizon
            # once we apply the telescope's rotation calibration.
            safe, reason = self._preslew_path_sun_safe(
                sun_mount_frame,
                cur_az_wrapped,
                cur_el,
                cur_az_wrapped,
                -30.0,
                telescope_id=self.telescope_id,
                az_limits=az_limits,
                az_tracker=az_tracker,
            )
            if not safe:
                self._refuse_preslew_sun(
                    reason, cur_az_wrapped, -30.0, "unstow_refused_sun_path"
                )
                return
            with self._lock:
                self._phase = "unstow"
            if self._stop_requested_during_preslew():
                return
            if self._position_logger is not None:
                try:
                    self._position_logger.mark_event(
                        "unstow_start",
                        cur_az_deg=cur_az_wrapped,
                        cur_el_deg=cur_el,
                        target_el_deg=-30.0,
                    )
                except Exception:
                    pass
            try:
                new_el, new_az, _stats = move_to_ff(
                    cli,
                    target_az_deg=cur_az_wrapped,
                    target_el_deg=-30.0,
                    cur_az_deg=cur_az_wrapped,
                    cur_el_deg=cur_el,
                    loc=loc,
                    tag="[unstow]",
                    mount_frame=sun_mount_frame,
                    stop_signal=self._stop_evt,
                    position_logger=self._position_logger,
                    az_limits=az_limits,
                    az_tracker=az_tracker,
                    el_min_deg=-85.0,
                    el_max_deg=85.0,
                    arrive_tolerance_deg=1.0,
                )
                if self._stop_requested_during_preslew():
                    return
                if not _stats.get("converged") and abs(new_el + 30.0) > 1.0:
                    self._fail_preslew(
                        f"unstow did not converge (final el={new_el:+.2f}°)"
                    )
                    return
                cur_el, cur_az_wrapped = new_el, new_az
            except MotionCancelled:
                self._stop_requested_during_preslew()
                return
            except Exception as exc:
                self._fail_preslew(f"unstow failed: {exc}")
                return
            if self._position_logger is not None:
                try:
                    self._position_logger.mark_event(
                        "unstow_done",
                        cur_az_deg=cur_az_wrapped,
                        cur_el_deg=cur_el,
                    )
                except Exception:
                    pass

        # --- 3. Sample the provider ahead of the expected slew duration,
        #       then move the mount to that (az, el) via move_to_ff.
        with self._lock:
            self._phase = "pre_slew"
        if self._stop_requested_during_preslew():
            return
        first = self._preslew_reference(cur_az_wrapped, cur_el, az_limits, az_tracker)
        if first is None:
            return

        target_az_wrapped = ((first.az_cum_deg + 180.0) % 360.0) - 180.0
        target_el = max(-30.0, min(85.0, first.el_deg))

        # Pre-flight sun-avoidance check. The provider's (az, el) is in the
        # mount frame; sun-safety is defined in the sky (topocentric) frame.
        # For an identity/uncalibrated frame the two coincide, so treating
        # mount az/el as sky is exact there — but once the frame carries a
        # real rotation calibration (topo_to_mount != I) the raw mount az/el
        # is the WRONG sky direction. Un-rotate mount->sky first, exactly as
        # the per-tick net in streaming_controller.track does, so the refusal
        # keys off the true sky pointing in both cases.
        from device.sun_safety import is_sun_safe as _is_sun_safe, command_sun_options

        if sun_mount_frame is not None:
            try:
                sun_check_az, sun_check_el = _mount_azel_to_sky(
                    sun_mount_frame, target_az_wrapped % 360.0, float(target_el)
                )
            except Exception as exc:
                self._refuse_preslew_sun(
                    f"invalid mount frame: {exc}",
                    target_az_wrapped,
                    target_el,
                    "pre_slew_refused_sun",
                )
                return
        else:
            sun_check_az, sun_check_el = target_az_wrapped % 360.0, float(target_el)

        try:
            sun_safe, sun_reason = _is_sun_safe(
                sun_check_az,
                sun_check_el,
                **command_sun_options(self.telescope_id, sun_mount_frame),
            )
        except Exception as exc:
            sun_safe, sun_reason = (
                False,
                f"sun_avoidance: pre-slew check failed ({exc})",
            )
        if not sun_safe:
            self._refuse_preslew_sun(
                sun_reason, target_az_wrapped, target_el, "pre_slew_refused_sun"
            )
            return

        # The endpoint can be safe while the straight-line (az, el) move to
        # it sweeps through the sun cone. Sample the path move_to_ff will
        # plan (same az direction) and refuse if any point is unsafe.
        path_safe, path_reason = self._preslew_path_sun_safe(
            sun_mount_frame,
            cur_az_wrapped,
            cur_el,
            target_az_wrapped,
            target_el,
            telescope_id=self.telescope_id,
            az_limits=az_limits,
            az_tracker=az_tracker,
        )
        if not path_safe:
            self._refuse_preslew_sun(
                path_reason, target_az_wrapped, target_el, "pre_slew_refused_sun_path"
            )
            return

        if self._position_logger is not None:
            try:
                self._position_logger.mark_event(
                    "pre_slew_issued",
                    target_az_deg=target_az_wrapped,
                    target_el_deg=target_el,
                    cur_az_deg=cur_az_wrapped,
                    cur_el_deg=cur_el,
                )
            except Exception:
                pass
        if self._stop_requested_during_preslew():
            return
        try:
            new_el, new_az, stats = move_to_ff(
                cli,
                target_az_deg=target_az_wrapped,
                target_el_deg=target_el,
                cur_az_deg=cur_az_wrapped,
                cur_el_deg=cur_el,
                loc=loc,
                tag="[pre_slew]",
                mount_frame=sun_mount_frame,
                stop_signal=self._stop_evt,
                position_logger=self._position_logger,
                az_limits=az_limits,
                az_tracker=az_tracker,
                el_min_deg=-85.0,
                el_max_deg=85.0,
                arrive_tolerance_deg=0.8,
                settle_s=_ACQUISITION_SETTLE_S,
                **_ACQUISITION_PROFILE,
            )
        except MotionCancelled:
            self._stop_requested_during_preslew()
            return
        except Exception as exc:
            self._fail_preslew(f"pre-slew move_to_ff failed: {exc}")
            return
        if self._stop_requested_during_preslew():
            return
        if self._position_logger is not None:
            try:
                self._position_logger.mark_event(
                    "pre_slew_done",
                    new_az_deg=new_az,
                    new_el_deg=new_el,
                    converged=stats.get("converged"),
                )
            except Exception:
                pass
        # move_to_ff's zero-length-plan early return never sets "converged",
        # so also accept a final position measured within the arrive
        # tolerance of the target.
        try:
            arrived = (
                abs(((new_az - target_az_wrapped + 180.0) % 360.0) - 180.0) <= 0.8
                and abs(new_el - target_el) <= 0.8
            )
        except Exception:
            arrived = False
        if not (stats.get("converged") or arrived):
            self._fail_preslew(
                f"pre-slew did not converge (final az={new_az:+.2f}° el={new_el:+.2f}°)"
            )

    def _fail_preslew(self, message: str) -> None:
        """Terminal pre-slew failure (measure / unstow / sample / move_to_ff
        error, or the slew did not converge).

        Relative tracking after failed acquisition would absorb an unknown
        bias. Absolute tracking could issue immediate correction at the
        rate limit. Record the failure, set
        ``exit_reason='pre_slew_failed'`` and the stop event so ``_run``
        does not fall through into ``track()``.
        """
        with self._lock:
            self._errors.append(message)
            if self._exit_reason is None:
                self._exit_reason = "pre_slew_failed"
            self._phase = "error"
        self._stop_evt.set()
        if self._position_logger is not None:
            try:
                self._position_logger.mark_event("pre_slew_failed", reason=message)
            except Exception:
                pass

    def _refuse_preslew_sun(
        self,
        reason: str,
        target_az_deg: float,
        target_el_deg: float,
        event: str,
    ) -> None:
        """Terminal pre-slew sun refusal (``exit_reason='sun_avoidance'``)."""
        with self._lock:
            self._errors.append(reason)
            self._exit_reason = "sun_avoidance"
            self._phase = "refused"
        # Terminal: signal stop so nothing downstream re-enters the
        # tracking loop and clobbers this refusal. `_run` also detects
        # the already-set exit_reason and returns without overwriting
        # phase/exit_reason.
        self._stop_evt.set()
        if self._position_logger is not None:
            try:
                self._position_logger.mark_event(
                    event,
                    target_az_deg=target_az_deg,
                    target_el_deg=target_el_deg,
                    reason=reason,
                )
            except Exception:
                pass

    @staticmethod
    def _preslew_path_sun_safe(
        mount_frame,
        cur_az_wrapped: float,
        cur_el: float,
        target_az_wrapped: float,
        target_el: float,
        *,
        telescope_id: int | None = None,
        az_limits: AzimuthLimits | None = None,
        az_tracker: CumulativeAzTracker | None = None,
    ) -> tuple[bool, str]:
        """Sun check for the whole straight-line pre-slew path.

        Uses the az direction ``move_to_ff`` will plan: the cable-wrap-aware
        ``pick_cum_target`` when limits and a tracker are given, else the
        short way. If that direction cannot be determined, both ways are
        checked. Each mount-frame point is converted to sky with the same
        transform and fallback as the endpoint check. Any error while
        checking returns unsafe (fail closed).
        """
        from device import sun_safety as _ss

        try:
            short_delta = wrap_pm180(float(target_az_wrapped) - float(cur_az_wrapped))
            d_az_options = [short_delta]
            if az_limits is not None and az_tracker is not None:
                try:
                    cum0 = float(az_tracker.cum_az_deg)
                    d_az_options = [
                        pick_cum_target(
                            cum0, cur_az_wrapped, target_az_wrapped, az_limits
                        )
                        - cum0
                    ]
                except Exception:
                    long_delta = (
                        short_delta - 360.0 if short_delta >= 0 else short_delta + 360.0
                    )
                    d_az_options = [short_delta, long_delta]
            d_el = float(target_el) - float(cur_el)
            for d_az in d_az_options:
                mount_pts = _ss.sample_azel_segment(cur_az_wrapped, cur_el, d_az, d_el)
                sky_pts = [
                    _sun_check_sky_azel(mount_frame, az, el) for az, el in mount_pts
                ]
                ok, reason = _ss.path_is_sun_safe(
                    sky_pts, **_ss.command_sun_options(telescope_id, mount_frame)
                )
                if not ok:
                    return False, reason
        except Exception as exc:
            return False, (
                f"sun_avoidance: pre-slew path could not be verified ({exc}); refusing"
            )
        return True, ""

    def _resolve_az_limits(self) -> AzimuthLimits | None:
        """Never downgrade an invalid configured limit to unbounded motion."""
        if self._az_limits is not None:
            return self._az_limits
        return AzimuthLimits.for_telescope(self.telescope_id)

    def pre_check_feasibility(self) -> "Any":  # noqa: F821 (PreCheckResult)
        """Frame-independent pre-launch feasibility gate.

        Verifies the whole planned trajectory stays inside the elevation
        band (and reports FF/rate saturation) before any motion is
        commanded. Raised as PreCheckFailed by LiveTrackManager.start when
        infeasible.

        Cable-wrap enforcement is deliberately NOT done here: the provider's
        ``az_cum_deg`` is topocentric and only reconciles with the mount's
        cumulative encoder budget once the runtime anchor offset is applied
        (see ``streaming_controller.track``). Comparing the raw az_cum
        against the cable budget before that anchor is known produces both
        false rejects and false accepts, so the cable-wrap check is deferred
        to the session thread (``_runtime_cable_wrap_check``), which runs it
        against the measured anchor.
        """
        return pre_check(self._provider, az_limits=None)

    def _runtime_cable_wrap_check(
        self,
        cli,
        loc,
        tracker: CumulativeAzTracker,
        az_limits: AzimuthLimits | None,
    ) -> bool:
        """Deferred cable-wrap feasibility gate, run once the mount's
        cumulative-az anchor can be measured.

        ``pre_check_feasibility`` intentionally skips cable-wrap enforcement
        because the provider's topocentric az_cum does not share the mount's
        cumulative encoder datum until the runtime anchor offset is applied.
        Here we measure that anchor (``cur_cum_az``) and walk the whole
        trajectory with ``starting_cum_az_deg=cur_cum_az`` so a track that
        would cross the ±cable-wrap hard stop from the mount's current
        wound-up state is refused before the loop commits to it.

        Returns True if the session must abort (records
        ``exit_reason='cable_wrap'`` and sets the stop event); False to
        proceed.
        """
        if az_limits is None:
            return False
        # Fail CLOSED: origin/main refused infeasible tracks synchronously
        # before any motion; deferring the gate must not turn a transient
        # measurement error into an unchecked launch. (The in-track
        # contains_cum check remains the last-resort backstop.)
        try:
            _cur_el, cur_az_wrapped, _fw_t = measure_altaz_timed(cli, loc)
            cur_cum_az = tracker.update(cur_az_wrapped)
            starting_cum = starting_cumulative_azimuth(
                self._provider,
                cur_cum_az,
                time.time() + LATENCY_S,
                absolute_mode=self.absolute_mode,
                encoder_az=cur_az_wrapped,
            )
            pre = pre_check(
                self._provider,
                az_limits=az_limits,
                starting_cum_az_deg=starting_cum,
            )
        except Exception as exc:
            reason = f"cable-wrap feasibility could not be verified: {exc}"
            logger.warning("runtime cable-wrap check failed closed: %s", reason)
            with self._lock:
                self._errors.append(reason)
                self._exit_reason = "cable_wrap_unverified"
                self._phase = "refused"
            self._stop_evt.set()
            return True
        if pre.cable_wrap_violations > 0:
            reason = (
                f"trajectory crosses the cable-wrap hard stop "
                f"({pre.cable_wrap_violations} tick(s)) from "
                f"cum_az={cur_cum_az:+.1f}° "
                f"[usable {az_limits.usable_ccw_cum_deg:+.1f}, "
                f"{az_limits.usable_cw_cum_deg:+.1f}]"
            )
            with self._lock:
                self._errors.append(f"cable-wrap pre-check failed: {reason}")
                self._exit_reason = "cable_wrap"
                self._phase = "refused"
            self._stop_evt.set()
            if self._position_logger is not None:
                try:
                    self._position_logger.mark_event(
                        "cable_wrap_pre_check_refused",
                        cur_cum_az_deg=cur_cum_az,
                        cable_wrap_violations=pre.cable_wrap_violations,
                    )
                except Exception:
                    pass
            return True
        return False

    def _run(self) -> None:
        from device.mount_client import motion_session

        try:
            cli = get_mount_client(
                self.telescope_id, host=self._alpaca_host, port=self._alpaca_port
            )
            with motion_session(cli, enabled=not self.dry_run):
                self._run_owned(cli)
        except Exception as exc:
            with self._lock:
                self._errors.append(f"tracking session failed: {exc}")
                self._exit_reason = "session_error"
                self._phase = "error"

    def _run_owned(self, cli) -> None:
        frame = self.mount_frame
        if frame is not None:
            frame.check_current()
        site = frame.site if frame is not None else build_site()
        loc = EarthLocation.from_geodetic(
            lon=site.lon_deg,
            lat=site.lat_deg,
            height=site.alt_m,
        )
        self._log_dir.mkdir(parents=True, exist_ok=True)
        run_tag = time.strftime("%Y-%m-%dT%H-%M-%S", time.localtime())
        self._log_path = (
            self._log_dir / f"{run_tag}.live_tracker-{self.target_id}.jsonl"
        )
        try:
            self._position_logger = PositionLogger(cli, loc, self._log_path)
            self._position_logger.start()
            self._position_logger.set_phase("live_track_init")
            self._position_logger.mark_event(
                "live_track_start",
                target_kind=self.target_kind,
                target_id=self.target_id,
                target_display_name=self.target_display_name,
                absolute_mode=self.absolute_mode,
                dry_run=self.dry_run,
            )
        except Exception as exc:
            with self._lock:
                self._errors.append(f"PositionLogger start failed: {exc}")
            self._position_logger = None

        try:
            # Never overwrite a saved turn after a failed startup read.
            # Limit travel to what every plausible current turn can permit.
            try:
                az_limits = self._resolve_az_limits()
                _el_now, az_now_wrapped, _ = measure_altaz_timed(cli, loc)
                tracker = CumulativeAzTracker.for_telescope(
                    self.telescope_id, az_now_wrapped, limits=az_limits
                )
                az_limits = tracker.effective_limits(az_limits)
            except Exception as exc:
                with self._lock:
                    self._errors.append(f"cable-wrap state unavailable: {exc}")
                    self._exit_reason = "cable_wrap_unverified"
                    self._phase = "refused"
                self._stop_evt.set()
                return

            if (
                self._auto_slew_enabled
                and not self.dry_run
                and not self._stop_evt.is_set()
            ):
                self._auto_slew(cli, loc, az_limits=az_limits, az_tracker=tracker)

            # A terminal pre-slew outcome (e.g. sun refusal) has already set
            # exit_reason/phase; do not fall through into track() and clobber
            # them.
            with self._lock:
                already_terminal = self._exit_reason is not None
            if already_terminal:
                return

            # If stop was requested during pre-slew (either detected by a
            # checkpoint inside _auto_slew, or arriving after it returned),
            # skip the tracking loop entirely.
            if self._stop_evt.is_set():
                with self._lock:
                    if self._exit_reason is None:
                        self._exit_reason = "stop_signal"
                    self._phase = "stopped"
                return

            # Deferred cable-wrap feasibility: now that the mount's
            # cumulative-az anchor can be measured, refuse a trajectory that
            # would cross the cable-wrap hard stop from the current wound
            # state. The pre-launch gate (pre_check_feasibility) only enforces
            # the frame-independent elevation band.
            if self._runtime_cable_wrap_check(cli, loc, tracker, az_limits):
                return

            with self._lock:
                self._phase = "track"

            try:
                result = track(
                    cli,
                    self._provider,
                    absolute_mode=self.absolute_mode,
                    az_limits=az_limits,
                    az_tracker=tracker,
                    position_logger=self._position_logger,
                    stop_signal=self._stop_evt,
                    dry_run=self.dry_run,
                    offset_provider=self.offsets.get,
                    tick_callback=self._on_tick,
                )
            except Exception as exc:
                with self._lock:
                    self._exit_reason = "session_error"
                    self._errors.append(f"track() raised: {exc}")
                    self._phase = "error"
            else:
                with self._lock:
                    self._result = result
                    self._exit_reason = result.exit_reason
                    if result.errors:
                        self._errors.extend(result.errors)
                    self._phase = "error" if not getattr(result, "ok", True) else "done"
        finally:
            if self._position_logger is not None:
                try:
                    self._position_logger.mark_event(
                        "live_track_end",
                        exit_reason=self._exit_reason,
                    )
                    self._position_logger.stop()
                except Exception:
                    pass
            # Both move_to_ff and track own their checked final stop. Sending
            # another here would also write on refusals before any movement.


# ---------- LiveTrackManager -----------------------------------------


class LiveTrackManager:
    """Process-singleton registry of live-track sessions, keyed by telescope id."""

    def __init__(self) -> None:
        self._sessions: dict[int, LiveTrackSession] = {}
        self._lock = threading.Lock()

    def get(self, telescope_id: int) -> LiveTrackSession | None:
        with self._lock:
            return self._sessions.get(int(telescope_id))

    def start(self, session: LiveTrackSession) -> LiveTrackSession:
        tid = int(session.telescope_id)
        # Hold the shared per-telescope start-lock across the entire
        # sequence (cross-check + registry write + session.start()) so
        # that concurrent CalibrationManager.start / LiveTrackManager.start
        # calls on the same scope cannot both pass their respective
        # cross-checks. Without this shared lock, each manager only
        # locks its own registry → TOCTOU between the two.
        from device._scope_start_lock import get_scope_start_lock

        with get_scope_start_lock(tid):
            # Refuse if a calibration session is driving the same mount.
            # Lazy import keeps this module independent of
            # `device.rotation_calibration` at import time.
            try:
                from device.rotation_calibration import get_calibration_manager

                if get_calibration_manager().is_running(tid):
                    raise RuntimeError(
                        f"telescope {tid} is calibrating; stop the calibration first"
                    )
            except ImportError:
                pass
            # Refuse if the calibrate page has a continuous-motion session
            # running on this telescope. Both the live tracker and the motion
            # session command speed_move every tick; running them concurrently
            # would have them overwriting each other's commands.
            try:
                from device.calibrate_motion import get_calibrate_motion_manager

                if get_calibrate_motion_manager().is_running(tid):
                    raise RuntimeError(
                        f"telescope {tid} is in calibrate-motion mode; stop "
                        "the calibrate page first"
                    )
            except ImportError:
                pass
            # Refuse if a visibility-map run owns this mount.
            try:
                from device.visibility_mapper import get_visibility_manager

                if get_visibility_manager().is_running(tid):
                    raise RuntimeError(
                        f"telescope {tid} is running a visibility map; stop it first"
                    )
            except ImportError:
                pass
            # Refuse if a nighttime auto-run owns this mount. The auto manager
            # may not expose is_running() yet (added in tandem), so fall back
            # to get()/is_alive().
            try:
                from device.nighttime_calibration import get_nighttime_auto_manager

                auto_mgr = get_nighttime_auto_manager()
                if hasattr(auto_mgr, "is_running"):
                    auto_running = auto_mgr.is_running(tid)
                else:
                    runner = auto_mgr.get(tid)
                    auto_running = runner is not None and runner.is_alive()
                if auto_running:
                    raise RuntimeError(
                        f"telescope {tid} has a nighttime auto-run in flight; "
                        "stop it first"
                    )
            except ImportError:
                pass
            # Refuse if an interactive nighttime calibration session owns this
            # mount. It slews to reference stars while the operator nudges the
            # scope; a concurrent live-track would fight it for the mount. This
            # mirrors NighttimeCalibrationManager.start, which already refuses
            # to start while the tracker is running — closing the interactive
            # nighttime <-> live-track exclusion so it holds in both directions.
            try:
                from device.nighttime_calibration import get_nighttime_manager

                if get_nighttime_manager().is_running(tid):
                    raise RuntimeError(
                        f"telescope {tid} is in interactive nighttime calibration; "
                        "stop it first"
                    )
            except ImportError:
                pass
            # Feasibility gate: refuse a trajectory that would leave the
            # elevation band (or saturate the FF rate) before any motion is
            # commanded. front/app.py maps PreCheckFailed → HTTP 400. Cable-wrap
            # is deliberately NOT enforced here — it is deferred to the session
            # thread (_runtime_cable_wrap_check), which walks the trajectory
            # against the mount's measured cum-az anchor. Guarded by getattr so
            # non-session test doubles skip it.
            check = getattr(session, "pre_check_feasibility", None)
            if callable(check):
                pre = check()
                if pre is not None and not pre.feasible:
                    reason = "; ".join(pre.notes) or "trajectory infeasible"
                    raise PreCheckFailed(
                        f"telescope {tid} track pre-check failed: {reason}"
                    )
            with self._lock:
                existing = self._sessions.get(tid)
                if existing is not None and existing.is_alive():
                    raise RuntimeError(f"telescope {tid} already tracking; stop first")
                # Start the thread inside the lock so the is_alive() check,
                # thread spawn, and registry write are atomic. Otherwise two
                # concurrent /track POSTs can both pass the check (the first
                # session is registered but its thread hasn't been .start()-ed
                # yet, so is_alive() returns False), and each spawns its own
                # tracking thread. The losing session gets overwritten in the
                # registry but its thread keeps running — orphaned from stop().
                session.start()
                self._sessions[tid] = session
        return session

    def stop(self, telescope_id: int) -> SessionStatus | None:
        with self._lock:
            s = self._sessions.get(int(telescope_id))
        if s is None:
            return None
        s.stop()
        return s.status()

    def status(self, telescope_id: int) -> SessionStatus | None:
        s = self.get(telescope_id)
        return s.status() if s is not None else None

    def set_offsets(
        self,
        telescope_id: int,
        **kwargs,
    ) -> OffsetSnapshot | None:
        s = self.get(telescope_id)
        if s is None:
            return None
        return s.set_offsets(**kwargs)

    def reset_offsets(
        self,
        telescope_id: int,
        scope: str = "all",
    ) -> OffsetSnapshot | None:
        s = self.get(telescope_id)
        if s is None:
            return None
        if scope == "azel":
            return s.offsets.reset_azel()
        if scope == "alongcross":
            return s.offsets.reset_alongcross()
        return s.offsets.reset_all()


_MANAGER: LiveTrackManager | None = None
_MANAGER_LOCK = threading.Lock()


def get_manager() -> LiveTrackManager:
    global _MANAGER
    with _MANAGER_LOCK:
        if _MANAGER is None:
            _MANAGER = LiveTrackManager()
        return _MANAGER


_CATALOGS: dict[int | None, TargetCatalog] = {}
_CATALOG_LOCK = threading.Lock()


def get_catalog(telescope_id=None) -> TargetCatalog:
    """Keep polling and ranking attached to the same observer as tracking."""
    tid = None if telescope_id is None else int(telescope_id)
    site = load_session_mount_frame(tid).site if tid is not None else build_site()
    with _CATALOG_LOCK:
        catalog = _CATALOGS.get(tid)
        if catalog is None or _coordinates(catalog._site_lazy()) != _coordinates(site):
            if catalog is not None:
                catalog.close()
            catalog = _CATALOGS[tid] = TargetCatalog(site=site)
        return catalog


# Silence "imported but unused" for types only referenced in annotations.
_ = (Callable, Optional)
