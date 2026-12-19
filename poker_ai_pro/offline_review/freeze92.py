"""Detect long runs of identical desktop pixels without inferring a disconnect."""


class FreezeMonitor:
    """One producer per session. Retain at most two distinct encoded RGB canvases."""

    def __init__(self, *, hold_ns=8_000_000_000, max_gap_ns=2_000_000_000):
        if any(type(n) is not int or n <= 0 for n in (hold_ns, max_gap_ns)):
            raise ValueError("Expected positive nanoseconds")
        self.hold_ns, self.max_gap_ns = hold_ns, max_gap_ns
        self._last = self._anchor = self._source = None
        self._start = self._stamp = None
        self._blocked = self._pending = False

    def check(self, frame, capture_ns, region=None):
        """Take an immutable copy before the queue can drop or close the PIL frame."""
        was_blocked = self._blocked

        def report(status, reason, duration_ns=0):
            return dict(status=status, reason=reason, still_ms=duration_ns/1e6,
                        blocked=self._blocked, gap=self._blocked and not was_blocked)

        if (type(capture_ns) is not int or capture_ns < 0 or
                self._stamp is not None and capture_ns <= self._stamp):
            if not was_blocked:
                self._anchor = self._last
            self._blocked, self._pending = True, False
            return report("invalid", "non_monotonic_capture")

        image = (frame.mode, frame.size, frame.tobytes())
        continuous = (self._stamp is not None and capture_ns-self._stamp < self.max_gap_ns
                      and self._source == region)
        same = continuous and image == self._last
        if not same:
            self._start = capture_ns
            self._last = image
        self._source, self._stamp = region, capture_ns
        duration = capture_ns-self._start

        if was_blocked:
            # A transient overlay followed by the frozen image is not recovery.
            if image == self._anchor or duration >= self.hold_ns:
                self._pending = False
                return report("frozen", "identical_pixels", duration)
            if not self._pending or not continuous or same:
                self._pending = True
                return report("recovering", "await_another_change", duration)
            self._blocked = self._pending = False
            self._anchor = None
            return report("recovered", "two_new_images")
        if duration >= self.hold_ns:
            self._anchor, self._blocked = self._last, True
            return report("frozen", "identical_pixels", duration)
        if same:
            return report("still", "identical_pixels", duration)
        return report("moving", "pixels_changed" if continuous else "new_run")
