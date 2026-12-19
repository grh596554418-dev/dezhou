"""Per-controller job telemetry. Store no private cards or player names."""
from collections import deque
from concurrent.futures import CancelledError
from threading import Lock
from time import perf_counter_ns


class Jobs:
    def __init__(self):
        self.lock = Lock()
        self.counts = dict.fromkeys(("started","reused","cancelled","completed","adopted","expired"),0)
        self.events = deque(maxlen=1024)
        self.last = None
        self.number = 0
        self.seen = set()

    def snapshot(self):
        with self.lock:
            return dict(counts=dict(self.counts), last=self.last and dict(self.last))

    def drain(self):
        with self.lock:
            rows = list(self.events)
            self.events.clear()
            return rows

    def log(self, event, reason, frame=None, *, number=None):
        with self.lock:
            if event=="started":
                self.number += 1
                self.seen.clear()
            if number is not None and number!=self.number:
                return
            if event!="reused" and event in self.seen:
                return
            if event=="completed" and "cancelled" in self.seen:
                return
            self.seen.add(event)
            self.counts[event]+=1
            self.last=dict(event=event,reason=reason,job=self.number,frame=frame,at_ns=perf_counter_ns())
            self.events.append(dict(self.last))
            return self.number

    def finish(self, future, number, frame):
        if future.done() and not future.cancelled():
            error = future.exception()
            if not isinstance(error,CancelledError):
                self.log("completed",type(error).__name__ if error else "worker_returned",
                         frame,number=number)
