"""Small, process-local cache for successful, immutable image reads only."""

from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock


class RegionCache:
    """Compare all input bytes. Never store a frame, field, seat or temporal state."""

    def __init__(self, max_entries=256, max_bytes=1 << 20):
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self._disabled = ContextVar("roi85_disabled", default=False)
        self._lock = Lock()
        self._generation = 0
        self.clear()

    @contextmanager
    def disabled(self):
        token = self._disabled.set(True)
        try:
            yield
        finally:
            self._disabled.reset(token)

    def clear(self):
        with self._lock:
            self._generation += 1
            self._data = OrderedDict()
            self._bytes = 0
            self._counts = {}

    def stats(self):
        with self._lock:
            counts = {name: row.copy() for name, row in self._counts.items()}
            return dict(hits=sum(row["hits"] for row in counts.values()),
                        misses=sum(row["misses"] for row in counts.values()),
                        by_reader=counts, entries=len(self._data), pixel_bytes=self._bytes,
                        max_entries=self.max_entries, max_bytes=self.max_bytes)

    def read(self, name, regions, context, compute):
        if self._disabled.get():
            return compute()
        size = sum(area.nbytes for area in regions)
        if (not size or size > min(self.max_bytes, 16384) or self.max_entries <= 0
                or any(area.dtype.hasobject or not area.size for area in regions)):
            return compute()
        key = (name, context, tuple((a.shape, a.dtype.str, a.tobytes()) for a in regions))
        with self._lock:
            counts = self._counts.setdefault(name, dict(hits=0, misses=0))
            if key in self._data:
                self._data.move_to_end(key)
                counts["hits"] += 1
                return self._data[key][0]
            counts["misses"] += 1
            generation = self._generation
        # OCR can block or fail. Never hold the cache lock across the call.
        value = compute()
        if value is None or (isinstance(value, tuple) and (not value or None in value)):
            return value
        with self._lock:
            if generation == self._generation and key not in self._data:
                self._data[key] = value, size
                self._bytes += size
                while len(self._data) > self.max_entries or self._bytes > self.max_bytes:
                    _, (_, removed) = self._data.popitem(last=False)
                    self._bytes -= removed
        return value


CACHE = RegionCache()
