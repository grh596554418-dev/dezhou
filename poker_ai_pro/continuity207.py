"""Separate camera continuity from the availability of a usable hand state."""
from collections import deque

CAPTURE = "capture_gap"
RECOGNITION = "recognition_gap"
INCOMPLETE = "unverified_gap"


class Timeline:
    """Per-hand diagnostic. Unbound frames never become action rows."""

    def __init__(self):
        self.events = []
        self.anchor = None
        self.pending = deque(maxlen=8)
        self.last = None
        self.problem = None
        self.max_interval_ns = 0

    def sample(self, frame, observation, state, ttl_ns, *, bound):
        item = frame, observation, state
        stamp = observation.capture_ns
        invalid = (type(stamp) is not int or stamp < 0 or type(frame) is not int
                   or type(ttl_ns) is not int or ttl_ns <= 0)
        if self.last is not None and not invalid:
            prior_frame, prior_obs, _ = self.last
            if type(prior_obs.capture_ns) is not int or type(prior_frame) is not int:
                invalid = True
            else:
                interval = stamp-prior_obs.capture_ns
                self.max_interval_ns = max(self.max_interval_ns,interval)
                if interval <= 0 or interval >= ttl_ns or frame <= prior_frame:
                    self.problem = CAPTURE
                elif frame != prior_frame+1 or observation.source_id != prior_obs.source_id:
                    self.problem = self.problem or INCOMPLETE
        if invalid:
            self.problem = CAPTURE
        self.last = item
        if not bound:
            if len(self.pending) == self.pending.maxlen:
                self.problem = self.problem or INCOMPLETE
            self.pending.append(item)
            return None
        result = None
        if self.anchor is not None:
            i, first, _ = self.anchor
            duration = (stamp-first.capture_ns if not invalid and type(first.capture_ns) is int else None)
            if duration is None or duration >= ttl_ns or self.problem is not None:
                category = self.problem or (RECOGNITION if self.pending else CAPTURE)
                event = dict(kind=category, first=i, last=frame, elapsed_ns=duration,
                             max_interval_ns=self.max_interval_ns,
                             intermediate_frames=len(self.pending), recovered=False)
                self.events.append(event)
                result = (event, (self.anchor, *self.pending, item))
        self.anchor = item
        self.pending.clear()
        self.problem = None
        self.max_interval_ns = 0
        return result
