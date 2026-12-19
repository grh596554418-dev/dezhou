"""Single owned desktop recognition job. No Tk calls and no queued frame backlog."""
from copy import copy
from threading import Event, Lock, Thread
from time import perf_counter_ns

from ..vision import LegacyVision


class Reader90:
    """A fresh session owns a reader with independent mutable replay state."""

    def __init__(self, vision):
        self._template = vision
        self._reader = copy(vision)
        if isinstance(vision, LegacyVision) and hasattr(vision, "room_boundary"):
            self._reader.room_boundary = type(vision.room_boundary)()
        self._lock = Lock()
        self._wake = Event()
        self._closed = self._busy = False
        self._incoming = self._outgoing = self._error = None
        self._thread = Thread(target=self._run, name="full-read90", daemon=True)

    def start(self):
        self._thread.start()
        return self

    @property
    def busy(self):
        with self._lock:
            return self._busy

    def submit(self, item, timing, canonical=None):
        """Transfer ownership of item[2] even on rejection. Never queue a second OCR."""
        try:
            seats = getattr(self._template, "nickname_seats", None)
            requested = set(seats) if isinstance(seats, (set, frozenset)) else None
            with self._lock:
                if self._closed or self._busy:
                    raise RuntimeError("桌面读图任务已关闭或仍在处理中")
                self._incoming = item, dict(timing, submitted_ns=perf_counter_ns()), canonical, requested
                self._busy = True
                self._wake.set()
        except Exception:
            item[2].close()
            raise

    def _read(self, item, timing, canonical, requested):
        index, stamp, image, source, _ = item
        if requested is not None:
            self._reader.nickname_seats = requested
        timing["reader_start_ns"] = perf_counter_ns()
        args = image, f"{source}:{index}", "desktop", stamp
        if canonical is not None and isinstance(self._reader, LegacyVision):
            obs = self._reader.read(*args, canonical=canonical)
        else:
            obs = self._reader.read(*args)
        timing["reader_done_ns"] = perf_counter_ns()
        if (obs.frame_id != args[1] or obs.capture_ns != stamp or obs.source_id != "desktop"
                or stamp != timing["capture_ns"]):
            raise ValueError("读图结果与原始帧不匹配")
        return item, timing, obs

    def _run(self):
        while True:
            self._wake.wait()
            with self._lock:
                if self._closed:
                    return
                self._wake.clear()
                work, self._incoming = self._incoming, None
            try:
                result = self._read(*work)
            except Exception as exc:
                work[0][2].close()
                with self._lock:
                    if not self._closed:
                        self._error = f"{type(exc).__name__} · {exc}"
                return
            del work
            with self._lock:
                if self._closed:
                    result[0][2].close()
                    return
                self._outgoing = result
            del result

    def poll(self):
        """Once returned, item[2] is the consumer's responsibility."""
        with self._lock:
            if self._closed:
                return None
            if self._error is not None:
                raise RuntimeError(self._error)
            if self._outgoing is None:
                return None
            result, self._outgoing = self._outgoing, None
            self._busy = False
        result[1]["reader_polled_ns"] = perf_counter_ns()
        return result

    def close(self):
        with self._lock:
            self._closed = True
            self._busy = False
            pending = self._incoming or self._outgoing
            self._incoming = self._outgoing = self._error = None
            self._wake.set()
        if pending is not None:
            pending[0][2].close()

    def wait_closed(self, timeout):
        if self._thread.ident is not None:
            self._thread.join(timeout)
        return not self._thread.is_alive()

