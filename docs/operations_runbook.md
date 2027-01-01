# Operations runbook — Seestar S50 (seestar_alp fork)

> **Safety warning**
> Avoid daylight motion and unattended operation until supervised hardware
> validation is complete. Tests check command ordering and predicted travel.
> Real optical paths and stopping distances remain unverified. A stationary
> mount inside the solar cone can still suffer optical damage.

A concise field guide for running the mount: what the process is, how to set up
a site, how to calibrate at dusk and at night, how to track aircraft, and how
to react when the telescope's wifi uplink saturates. Every route, UI label, and
config key below is quoted from the current tree.

---

## 1. Architecture in brief

The whole stack runs in **one process** (`root_app.py`) as **four runners**:

| Runner | Entry point | Listens on | Role |
|---|---|---|---|
| ALP device server | `DeviceMain` (`device/app.py`) | TCP `Config.port` (default **5555**) | Alpaca/Falcon device API; owns the RPC socket to the mount firmware. |
| Front UI | `FrontMain` (`front/app.py`) | TCP `Config.uiport` (default **5432**) | The web UI you point a browser at. |
| LiveTracker service | `LiveTrackerMain` (`device/live_tracker_service.py`) | no socket | Always-on background service: loads the live-track manager + target catalog (both lazy) and starts a **sun-safety monitor per telescope**. |
| Imaging web server | inline Flask/waitress in `root_app.py` | TCP `Config.imgport` (default **7556**) | Serves the MJPEG video (`/<dev>/vid`), the SSE status/event streams. |

The mount firmware itself exposes three telescope-side TCP ports over wifi:
**4700** (RPC/commands), **4800** (raw preview/stack frames), **4554** (RTSP
H.264 video). All three share the telescope's single wifi uplink — see §6.

**Motion sessions.** Feature managers coordinate sessions with their own
worker threads. These include live tracking (`device/live_tracker.py`), rotation calibration
(`device/rotation_calibration.py`), calibrate-motion
(`device/calibrate_motion.py`), nighttime calibration
(`device/nighttime_calibration.py`, including its hands-free auto-runner), and
the sky-visibility mapper (`device/visibility_mapper.py`, which slews between
sample cells). Only one should own the mount at a time.

**Motion transport.** The live tracker, rotation calibration and calibration
motion sessions use `get_mount_client`. For a connected local telescope on
the configured Alpaca port, they can call the device directly. Those calls
skip HTTP logging and the `action_*` user hooks. To restore HTTP, set
`force_http = true` in `[mount_client]`, reload configuration and restart
the session. Other endpoints always use HTTP. Both paths use the same
`servo_tick` control math. The transport change leaves the tick rate unchanged.

A worker first reserves a single device. HTTP workers use `begin_motion`
and `end_motion` and include the returned `motion_session` in each
`method_sync` envelope. Upgrade the server and worker together. An older
server that cannot grant a reservation will refuse a new worker. Stop the
current owner before switching between tracking, calibration, a schedule
and a manual goto. HTTP reservations expire after 60 seconds without
session traffic. If a client dies, confirm the mount is stationary before
taking over. A raw goto that could not be stopped blocks new operations.
After checking the hardware, retry the stop to confirm firmware idle.

**If a schedule reports an unconfirmed stop**, check the actual firmware
view and issue a checked stack stop before restarting. A missing start reply
triggers a fresh view-state read. The driver retries an explicit rejection,
but will not replay an ambiguous restart and erase a running stack.

**Sun-safety watchdog.** Each telescope has an independent monitor. When
the Sun is above the activation threshold the monitor reads the encoder
on the local device and rotates the Sun into that mount's calibrated frame.
A missing calibration, invalid site, invalid reading or expired observation
blocks new movement. Loss of a previously valid reading triggers a stop.
Zero-speed stops remain available except during a bounded emergency jog.

A planned move must advance on a valid clock and finish within a separate
monotonic deadline. Streaming explicitly stops on a transition to zero.
Before a velocity refresh, the controller projects the quantized command
through the requested hold and a braking allowance. It checks joint travel
and solar clearance, including the previous velocity and encoder age.
A blocked move may now stop earlier than an older installation.

The model assumes 1% rate uncertainty, a 0.35 s braking allowance and
0.005°/s of solar motion. It rejects readings older than two seconds.
**These assumptions require validation for each firmware and mount.**
Do not rely on them for unattended or daylight work. Use a protected test
setup well away from the Sun and simulate hazards. Verify actual hold expiry,
stopping distance, diagonal speed clamping, angle 360° and loss of telemetry.
A firmware goto exposes the destination but does not expose its full path.

On a trip the device invalidates outstanding commands, cancels its schedule,
requests an active goto stop and checks the entire predicted escape against
solar separation, elevation and cable limits. Unknown cable position permits
only vertical escape. After a jog the monitor measures again before deciding
whether to try another direction. It attempts at most three jogs. If escape
cannot be verified it requests a stop and shows an alarm. **Check the mount
immediately.** Dismissing a banner leaves the lockout in place. The monitor
must verify safe pointing before restoring control.

**Motion ownership.** The physical writer checks its generation under the
same lock used to change ownership. Local sessions and scheduled workers
carry the generation from admission. A stop invalidates prior work, even if
it was waiting for reconnect. An unconfirmed goto may stay busy pending a
terminal event or an explicit force stop. Check actual mount state before
intervening. `MotionAuthority` is an incremental step toward the
[central service](../plans/mountservice_migration.md). Feature managers
still own session lifetimes and HTTP callers cannot recall commands already
accepted by the firmware.

---

## 2. Site setup (latitude / longitude)

Set your observing site in `config.toml` under `[seestar_initialization]`:

```toml
[seestar_initialization]
lat = 37.12      # decimal degrees; set to 0 to guess from IP address
long = -123.45   # decimal degrees; set to 0 to guess from IP address
```

The monitor uses each telescope's startup location when available. Before
startup it uses `init_lat` and `init_long` on that `[[seestars]]` entry if
configured, otherwise the installation defaults above. Verify the actual
observer location before use. An unset site (`0,0`) blocks protected goto
and jog requests. Initial calibration without a verified frame requires
conditions below the activation threshold.

**Device identity and state.** Set a unique, stable `state_id` per telescope
in `[[seestars]]` before calibration. Otherwise the configured hostname or IP
address identifies the mount. A reassigned IP can associate data with the
wrong hardware. Changing the identifier creates a new namespace. Back up
the prior files and verify the cable datum after a power cycle.

Device-list changes are saved for the next process start. The running service
keeps the original device numbering, identities and per-device settings.
Stop sessions before restarting. Set `init_lat`, `init_long` and `init_alt`
for each site in degrees north, degrees east and metres respectively.
After relocation or remounting, collect a new calibration. A change of
observer or calibration during tracking invalidates the session.

The web service keys `mount_calibration.<key>.json` and
`plant_limits_state.<key>.json` by this identity. Supply verified
`plant_limits.<key>.json` for each mount. Only set
`use_shared_limits = true` for a mount whose travel has independently
been verified against the installation limits in `plant_limits.json`.
Missing or invalid required travel data blocks motion. To print the
key for device 1 from the project root, run
`python -c "from device.scope_state import scope_key; print(scope_key(1))"`.
An existing single-device legacy file stays in use with a sibling `.owner`
marker. With multiple telescopes the service leaves unmarked legacy data
unassigned. Verify the physical mount before migrating any file.

A wrapped reading cannot establish the number of cable turns after a reboot.
The controller uses travel common to all physically possible initial turns.
For example, with ±450° hard stops and 15° padding, a wrapped zero could
be −360°, 0° or +360°. Only ±75° is common to all three. If the controller
reports an ambiguous position near a stop, verify the physical cable datum
and re-home. Deleting the state file does not establish a known turn.

The `[sun_avoidance]` section tunes the guard (all optional):
`enabled`, `min_separation_deg` (default 30°), `alt_threshold_deg`
(default −10°, i.e. active once the sun is within 10° of the horizon),
`jog_speed`, `jog_duration_s`.

---

## 3. Dusk calibration — FAA landmarks (3-DOF)

Route: **`/{telescope_id}/calibrate_rotation`** (e.g. `/1/calibrate_rotation`;
there is a "Calibrate Mount →" link from the Live Tracker page).

For a supervised calibration with **FAA obstruction landmarks**, first
confirm a valid site and that protected motion is available. Held jog controls
renew every 250 ms. After a second without renewal the session expires and
requests a stop. Reload the page to start a new session. A command already
accepted by firmware can run for the rest of its one-second lifetime.

1. Pick the **`☀️ Daytime (FAA landmarks)`** mode button.
2. Use the **unified target picker** — the page states it accepts *"any
   combination of FAA landmarks, celestial bright stars/planets, and
   plate-solve free-aim"* targets. FAA entries live under the
   **`📍 FAA landmarks`** heading.
3. The default FAA target is the **Hyperion primary beacon stack**
   (`HYPERION_06_000301`, the first entry in `DEFAULT_LANDMARKS`,
   `scripts/trajectory/faa_dof.py`) — the closest lit primary calibration
   target for the reference Dockweiler site. Substitute your own local
   landmarks if you observe elsewhere.
4. Sight each landmark by clicking it in the live view crosshair
   (`<img id="cal-vid">`), which streams from the imaging server.

**Choosing sightings.** Collect at least three directions spread over both
axes. One or two observations use yaw only with seeded tilt. The full fit
uses a rigid rotation of unit vectors. The solver checks angular diversity
both on the complete set and after omitting each ray. For a pair of rays
the conditioning threshold corresponds to 5° of separation, including
distance from antipodal alignment. Each omitted direction must be predicted
within 1° before promotion. These are conservative software defaults.
A low axis RMS alone cannot establish that a fit is useful. Investigate
outliers, reacquire stale observations and confirm on an independent target.

---

## 4. Night auto-calibrate — onboard plate solver

Same page, **`🌙 Nighttime (plate solve)`** mode. Once it's dark enough to
solve fields:

- Start the interactive nighttime session before choosing **Auto-calibrate**.
  Only the current session may delegate. A competing tracker blocks startup.
- The header reads **`Sightings: 0/3`** — it needs
  `MIN_SIGHTINGS_FOR_APPLY = 3` solved points before it will apply a solution
  (the 3-DOF fit is ill-conditioned below three).
- Solutions are **refraction-corrected**: astropy applies atmospheric
  refraction in the AltAz transform (`device/nighttime_calibration.py`),
  which matters increasingly below ~60° elevation. The auto-runner keeps
  sightings above `MIN_SIGHTING_ALTITUDE_DEG = 10°`.
- Press **`📷 Capture sighting`** (`#cal-night-capture`) to add
  points manually. Wait for the mount to settle. A live capture requires
  confirmed idle and a new encoder reading. Existing images require
  encoder coordinates recorded with the image.
- Automatic and visibility slews share tracked `ScopeGoto` handling. The
  application hands off RA hours and declination degrees in FK5 of date,
  matching its numeric preflight convention. Check the firmware convention
  using a known field. After a timeout, verify idle before retrying.

---

## 5. Live plane tracking + AVI recording

Route: **`/{telescope_id}/live_tracker`** (e.g. `/1/live_tracker`).

**Pick a target.** The **Target** card has two tabs:

- **Live** — aircraft from the **adsb.fi** feed, polled in the background by
  `LiveADSBProvider` (`device/live_tracker.py`). Each row shows az/el, range,
  altitude, ground speed, and az/el rates.
- **Cached** — pre-recorded trajectories from `data/trajectories/*.jsonl`.

Filter by callsign/id, click a target, then **`Start track`**. Toggles:
**`auto-slew`** (acquire the target first) and **`dry-run`** (compute only).
Disabling auto-slew alone still permits motor commands.

With a calibrated automatic acquisition the tracker estimates arrival time
from the planned motion and aligns only whole azimuth turns. Manual acquisition
keeps its initial pointing offset. The trajectory CLI defaults to relative
tracking and offers `--absolute` with a valid calibration. The status API
reports `absolute_mode`, initial `acquisition_error_deg`, `sky_err_rms`
and `sky_err_peak` when available. These angles compare encoders with the
reference. Verify actual image centering independently.

Live prediction uses time-aware terminal slopes and zero acceleration during
constant-rate extrapolation. Time trim must fit the available prediction
window. An out-of-range offset and an expired feed require different fixes.
Keep the merged gain settings (τ = 0.348 s, Kp = 0.5 s⁻¹) until recorded
telemetry can separate observer, transport and actuator lag.

**Offsets** (fine-aim while tracking; all live sliders that POST to
`/api/{id}/live_tracker/offsets`):

- **Time offset** — `Δt` lead/lag in seconds.
- **Spatial offset** — either the **Az / El** basis (`Az`, `El` sliders) or the
  **Along / Cross** basis (along-track / cross-track relative to the target's
  heading). The 2-D pad shows the combined bias; **Reset Az/El**,
  **Reset Along/Cross**, and **Reset all** zero them.

The live **Tracking status** card shows the phase pill, target, elapsed time,
reference az/el, and az/el error, plus a rolling error chart.

**AVI recording.** The **Recording** card (top-left of the page) hosts the
record control; it loads `partials/live_video_record.html` via
`{{ root }}/live/video` and toggles firmware recording with the
`start_record_avi` / `stop_record_avi` RPCs (`front/app.py`). Use it to capture
a pass to disk on the telescope while you track.

> The live video `<img id="lt-vid">` self-heals: if the MJPEG stream closes
> (e.g. the mount was idle at connect time) the page re-opens it on a 3 s
> throttle, and the page kicks the firmware into scenery view on load
> (guarded — it never tears down an active star-imaging session).

---

## 6. Network stats + stream-quality controls (this PR)

The telescope's **single wifi uplink carries both the video** (RTSP on 4554 /
preview on 4800) **and the mount RPCs** (4700). When live video is heavy, the
video can starve the command channel, so mount commands arrive late. Two new
pieces on the **Live Tracker** page help you see and manage this.

### 6a. Network readout (`partials/net_stats.html`)

The **Network** card polls `/api/{id}/netstats` every 3 s (plain fetch, no DOM
swap) and shows four numbers:

- **video** — bytes/s served to *this* browser (rolling ~10 s window).
- **fps** — distinct frames/s served.
- **rpc p50** / **rpc p95** — median / 95th-percentile **round-trip latency of
  mount RPCs** over the recent command history (`dev.rpc_rtt_stats()`).

**Reading it:** rising **rpc p95** *at the same time as* a heavy **video**
byte-rate is the fingerprint of the uplink saturating and delaying mount
commands. If RPC latency is fine, the uplink is not your problem.

### 6b. Stream-quality knobs (`Stream quality` card)

The sliders use `GET` and `POST /api/{id}/stream_quality`. Settings
persist in `[stream_quality_<key>]` for that telescope. The shared
`[stream_quality]` table supplies defaults for scopes without overrides.

- **FPS** — `max_stream_fps`: cap on frames/s served to the browser
  (`0` = uncapped, the default).
- **JPEG** — `jpeg_quality`: JPEG encode quality of served frames
  (10–100; `95` = OpenCV default = historical behavior).

```toml
[stream_quality]
max_stream_fps = 0    # 0 = uncapped
jpeg_quality = 95     # 10-100
```

> **What these DO and DON'T do — read this before you reach for them.**
> They are **browser-hop only**, but **shared and persistent**: they shape the
> MJPEG stream this imaging server re-encodes for *every* viewer and live page
> of this telescope (fewer frames, smaller JPEGs), and the setting persists in
> `config.toml` across restarts.
> They do **not** change what the *telescope* pushes over its wifi uplink — the
> RTSP H.264 bitrate is fixed by firmware and there is **no** app-level or
> firmware knob for its bitrate/resolution/fps. So lowering FPS/JPEG helps a
> weak laptop, a slow laptop→browser link, or CPU on the imaging host, but it
> will **not** cut mount-command latency from a saturated telescope uplink.

**When wifi saturates and mount commands lag — what actually helps:**

1. **Stop live video.** The only application-level lever that relieves the
   *telescope* uplink is to reduce what the telescope sends: stop the live
   view / recording so the firmware stops pushing RTSP/preview frames over
   wifi. Then RPC latency (watch **rpc p95**) should recover.
2. **Move the telescope closer to the router / reduce interference.** The
   uplink is a physical-layer resource; the application cannot QoS or
   prioritize RPC over video on it.
3. Use the FPS / JPEG sliders only to fix a *browser-side* or *host-CPU*
   bottleneck — not an uplink one.

There is intentionally **no** "stream bitrate/resolution/codec" control here:
the firmware does not expose one, and this fork does not invent it.
