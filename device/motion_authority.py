"""Invalidate in-flight and queued commands at the physical writer.

The same lock serializes generation changes and the final check + socket
write. Never hold it across a reconnect, a preflight or a reply wait.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from threading import RLock
import time
from uuid import uuid4


def motion_kind(message):
    method = message.get("method")
    params = message.get("params")
    if method == "scope_speed_move":
        if isinstance(params, list) and params:
            params = params[0]
        if isinstance(params, dict) and params.get("speed") == 0:
            return "stop"
        return "jog"
    if method in (
        "scope_goto",
        "scope_park",
        "scope_move",
        "scope_move_to_horizon",
        "iscope_start_auto_goto",
    ):
        return "slew"
    if method == "iscope_start_view":
        if isinstance(params, list) and params:
            params = params[0]
        if (
            isinstance(params, dict)
            and params.get("mode") in ("preview", "scenery")
            and "target_ra_dec" not in params
        ):
            return None
        return "slew"
    return None


class MotionAuthority:
    def __init__(self, telescope_id):
        self.telescope_id = telescope_id
        self.lock = RLock()
        self.require_monitor = False
        self._epoch = 0
        self._reservation = None
        self._remote_deadline = None
        self._stop_id = None
        self._idle_pending = False
        self._jog_until = 0.0
        self._jog_rate = 0.0
        self._owner = ContextVar("motion_owner", default=None)
        self._emergency = ContextVar("emergency_motor_writer", default=None)

    def capture(self):
        owner = self._owner.get()
        with self.lock:
            return (self._epoch, None) if owner is None else owner

    def _expire_remote(self):
        # Only remote workers can disappear without running their finally.
        # A minute exceeds both the HTTP timeout and every velocity hold.
        if (
            self._remote_deadline is not None
            and time.monotonic() >= self._remote_deadline
        ):
            self._remote_deadline = None
            self._reservation = None
            self._epoch += 1

    def require_idle(self, pending):
        """Latch raw goto cancellation until a firmware idle read succeeds."""
        with self.lock:
            self._idle_pending = pending

    def claim(self, *, remote=False):
        """One server-side reservation covers an entire move, including idle ticks."""
        with self.lock:
            self._expire_remote()
            if (
                self._idle_pending
                or self._reservation is not None
                or time.monotonic() < self._jog_until
                or self.capture() != (self._epoch, None)
            ):
                raise RuntimeError("Mount is busy or operation is stale")
            self._epoch += 1
            self._reservation = (self._epoch, uuid4().hex)
            if remote:
                self._remote_deadline = time.monotonic() + 60
            return self._reservation[1]

    def owns_operation(self):
        with self.lock:
            return (
                self.capture() == self._reservation
                and self._reservation[0] == self._epoch
            )

    def release(self, operation):
        with self.lock:
            if self._reservation is None or self._reservation[1] != operation:
                return False
            self._reservation = None
            self._remote_deadline = None
            self._epoch += 1
            return True

    @contextmanager
    def operation(self, operation, *, stop=False):
        """Bind a request to the original generation, never to a new owner's."""
        with self.lock:
            self._expire_remote()
            owner = self._reservation
            if (
                owner is None
                or owner[1] != operation
                or (not stop and owner[0] != self._epoch)
            ):
                raise RuntimeError("Motion session expired or cancelled")
            if self._remote_deadline is not None:
                self._remote_deadline = time.monotonic() + 60
        token = self._owner.set(owner)
        try:
            yield
        finally:
            self._owner.reset(token)

    def note_velocity_write(self, kind, message):
        """Called under the writer lock, in the same order as actual sends."""
        self._stop_id = None
        if kind == "stop":
            self._stop_id = message.get("id")
            return
        self._note_jog(message)

    def _note_jog(self, message):
        """Keep the last velocity hold reserved until a stop is acknowledged."""
        params = message.get("params", {})
        if isinstance(params, list):
            params = params[0] if params else {}
        try:
            duration = float(params.get("dur_sec", 10))
        except (ValueError, TypeError, AttributeError):
            duration = 10
        with self.lock:
            self._jog_until = time.monotonic() + min(10.0, max(1.0, duration))
            try:
                self._jog_rate = abs(float(params["speed"])) / 237.0
            except (KeyError, TypeError, ValueError):
                self._jog_rate = 9.0

    def jog_rate(self):
        with self.lock:
            return self._jog_rate if time.monotonic() < self._jog_until else 0.0

    def stopped(self, command_id):
        with self.lock:
            if self._stop_id is not None and command_id == self._stop_id:
                self._stop_id = None
                self._jog_until = 0.0

    def preempt(self):
        with self.lock:
            self._epoch += 1

    def bind(self, target):
        owner = self.capture()

        @wraps(target)
        def run(*args, **kwargs):
            token = self._owner.set(owner)
            try:
                return target(*args, **kwargs)
            finally:
                self._owner.reset(token)

        return run

    @contextmanager
    def emergency(self):
        """Local watchdog only. No privilege is accepted from RPC parameters."""
        token = self._emergency.set(time.monotonic() + 2.0)
        try:
            yield
        finally:
            self._emergency.reset(token)

    def allowed(self, kind, owner):
        from device.sun_safety import (
            sun_safety_is_locked_out,
            sun_safety_jog_in_progress,
        )

        if kind is None:
            return True
        deadline = self._emergency.get()
        if deadline is not None:
            return kind == "stop" or (kind == "jog" and time.monotonic() < deadline)
        self._expire_remote()
        if kind == "stop":
            # An operator may stop any operation. A worker may finish a
            # preempted stop only until its own reservation ends.
            return (
                owner[1] is None or owner == self._reservation
            ) and not sun_safety_jog_in_progress(self.telescope_id)
        if self.require_monitor:
            from device.config import Config
            from device.sun_safety import get_sun_monitor

            if (
                Config.sun_avoidance_enabled
                and get_sun_monitor(self.telescope_id) is None
            ):
                return False
        if kind == "jog":
            from device.calibrate_motion import calibration_jog_permitted

            if not calibration_jog_permitted(self.telescope_id):
                return False
        with self.lock:
            expected = self._reservation or (self._epoch, None)
            return (
                not self._idle_pending
                and owner == expected
                and owner[0] == self._epoch
                and not sun_safety_is_locked_out(self.telescope_id)
            )
