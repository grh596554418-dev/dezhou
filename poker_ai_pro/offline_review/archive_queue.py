"""Ordered archive writes outside the Tk frame calculation."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor


class ArchiveQueue:
    def __init__(self, archive):
        self.archive = archive
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="replay-archive")
        self.pending = deque()
        self.errors = []
        self.finished = False
        self.closed = False
        self.import_result = None
        self.pending_count = None

    def capture(self, index, observation, state, identities=None):
        if not self.finished:
            options = {} if identities is None else {"identities": identities}
            self.pending.append(self.worker.submit(self.archive.capture, index, observation, state, **options))

    def correct_names(self, index, hand_id, identities):
        if not self.finished:
            self.pending.append(self.worker.submit(self.archive.correct_names, index, hand_id, identities))

    def finish(self, destination=None):
        if not self.finished:
            self.finished = True
            self.pending.append(self.worker.submit(self.archive.finish))
            if destination is not None:
                self.pending.append(self.worker.submit(self.import_history, destination))

    def import_history(self, destination):
        from ..history.pending_replays import sync_pending
        from ..history.replay_import import import_verified

        self.pending_count = sync_pending(self.archive.db)

        self.import_result = import_verified(self.archive.db, destination,
                                             [event["id"] for event in self.archive.events
                                              if event["status"] == "verified"])

    def collect(self, *, wait=False):
        while self.pending and (wait or self.pending[0].done()):
            future = self.pending.popleft()
            try:
                future.result()
            except Exception as exc:
                self.errors.append(f"{type(exc).__name__}: {exc}")

    def close(self, *, finish=True):
        if self.closed:
            return
        if finish:
            self.finish()
        self.worker.shutdown(wait=True)
        self.collect(wait=True)
        self.closed = True
