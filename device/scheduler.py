"""State for one scheduled exposure, independent of the saved schedule."""

from threading import Event
from time import monotonic


class Exposure:
    """Count only time spent stacking, excluding pause and restart RPCs.

    The device admission lock protects transitions. The worker waits for
    an outstanding pause or resume outside that lock before final cleanup.
    """

    def __init__(self, seconds: float):
        self._remaining = seconds
        self._started: float | None = None
        self.transition_done = Event()
        self.transition_done.set()
        self.closing = False

    def resume(self):
        self._started = monotonic()

    def pause(self):
        self._remaining = self.remaining()
        self._started = None

    def remaining(self) -> float:
        if self._started is None:
            return self._remaining
        return max(0.0, self._remaining - (monotonic() - self._started))
