"""Bounded work scheduling for simulator advice. Other engine users do not opt in."""
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextvars import ContextVar
from threading import Event, Lock
from time import monotonic

_stop = ContextVar("advice_stop", default=None)
_budget248 = ContextVar("live_training_budget", default=None)


def run248(deadline, func, *args):
    """Include queue time in the single training budget, scoped to this request."""
    token = _budget248.set(deadline)
    try:
        checkpoint()
        result = func(*args)
        checkpoint()
        return result
    finally:
        _budget248.reset(token)


def defer_optional248(samples, target):
    """Forecast regular optional draws only, leaving one second for review and display."""
    deadline = _budget248.get()
    if deadline is None:
        return False
    elapsed = max(0.,monotonic()-(deadline-8.))
    return elapsed*target >= 7.*samples


def checkpoint():
    event = _stop.get()
    if event is not None and event.is_set():
        raise CancelledError("Training request was superseded")
    deadline = _budget248.get()
    if deadline is not None and monotonic()>=deadline:
        raise CancelledError("Training deadline expired")


class Latest:
    """One running job and one replaceable slot, even during rapid frame changes."""

    def __init__(self):
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="training-ev")
        self._lock = Lock()
        self._pending = self._active = None
        self._draining = self._closed = False

    def _replace(self, item):
        if self._active is not None:
            self._active.set()
        old, self._pending = self._pending, item
        return old

    def submit(self, func, *args):
        future = Future()
        with self._lock:
            if self._closed:
                raise RuntimeError("Training worker is closed")
            old = self._replace((future, func, args))
            if not self._draining:
                self._pool.submit(self._drain)
                self._draining = True
        # Future callbacks may submit work. Never invoke them under the lock.
        if old is not None:
            old[0].cancel()
        return future

    def _drain(self):
        while True:
            with self._lock:
                if self._pending is None:
                    self._draining = False
                    return
                item, self._pending = self._pending, None
                event = self._active = Event()
            try:
                self._execute(event, *item)
            finally:
                del item
                with self._lock:
                    self._active = None

    @staticmethod
    def _execute(event, future, func, args):
        if not future.set_running_or_notify_cancel():
            return
        token = _stop.set(event)
        try:
            checkpoint()
            result = func(*args)
            checkpoint()
        except BaseException as exc:
            future.set_exception(exc)
        else:
            future.set_result(result)
        finally:
            _stop.reset(token)

    def discard(self):
        with self._lock:
            old = self._replace(None)
        if old is not None:
            old[0].cancel()

    def shutdown(self, *, wait=False, cancel_futures=True):
        with self._lock:
            self._closed = True
        if cancel_futures:
            self.discard()
        self._pool.shutdown(wait=wait, cancel_futures=cancel_futures)
