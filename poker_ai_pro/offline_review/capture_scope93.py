"""Keep sealed recording identity separate from uninterrupted table evidence."""
from bisect import bisect_right
from copy import copy
from dataclasses import replace
import json

from ..history.store import digest
from ..observation import Field
from ..replay_cues import RoomBoundary
from ..vision import normalized
from .seat179 import Seats, without_ribbons


class CaptureScope:
    """A new state tracker and archive window per observed capture boundary."""

    def __init__(self, archive, state, tracker_factory):
        self.base = archive
        self.log_hash = state["frames_sha256"]
        self.tracker_factory = tracker_factory
        self.starts, self.segments, self.clock = [], [], []
        self.current = None
        self.cause = "initial"
        self._reset()

    def _reset(self):
        self.room = self.layout = None
        self.seats179 = Seats()
        self.anchor = RoomBoundary()
        self.last_surface_ns = None

    def _close(self, reason):
        if self.current is not None:
            window = self.current.active
            if window and window["observations"]:
                end = (window["terminal_frames"] or [window["observations"][-1]["frame"]])[0]
                self.current.save(end, "capture93_"+reason)
            self.segments[-1]["stop"] = len(self.clock)-1
            self.current = None
        self.cause = reason
        self._reset()

    def capture(self, index, frame, observation, identities, *, canonical=None):
        def read(k):
            return self.base.value(observation, k)

        self.clock.append(observation.capture_ns)
        if (self.current is not None
                and observation.capture_ns-self.last_surface_ns >= 2_000_000_000):
            self._close("capture_gap")
        if observation.status == "table_layout_unconfirmed":
            self.seats179.cover()
            # A transient hidden ribbon proves neither departure nor continuity.
            # Keep the original index gap for the strict action/receipt clock.
            if self.current is not None:
                self.tracker.apply(observation)
                if self.current.watching_banner is not None or self.current.receipt_candidates:
                    self._close("receipt_obscured")
            return
        if observation.status != "ok" or read("surface") != "table":
            self._close("left_table" if observation.status == "lobby" else "surface_unconfirmed")
            return
        room = read("table_id") or read("identity.table_id")
        layout = read("layout.table_variant")
        identities=without_ribbons(identities)
        image=(normalized(frame) if canonical is None else canonical) if layout in ("compact","full") else None
        glyph_change=image is not None and self.anchor.changed(image,layout)
        boundary=self.seats179.observe(identities,self.base.canonical_names,read,image,layout)
        if self.current is not None:
            if room and self.room and room != self.room:
                self._close("room_changed")
            elif read("identity.room_change") is True or glyph_change:
                self._close("room_glyphs_changed")
            elif layout and self.layout and layout != self.layout:
                self._close("layout_changed")
            elif boundary:
                self._close(boundary)
            if self.current is None:
                self.seats179.observe(identities,self.base.canonical_names,read,image,layout)
        if self.current is None:
            # The base archive remains pristine. Only the append-only list of
            # events and immutable setup are shared, never a banner or receipt.
            self.current = copy(self.base)
            self.current.receipt_candidates = []
            self.tracker = self.tracker_factory()
            self.starts.append(index)
            key = "capture:"+self.base.sha256+(f":{index}" if index else "")
            self.segments.append(dict(start=index, key=key, reason=self.cause))
            if index and layout in ("compact", "full"):
                self.anchor.changed(normalized(frame) if canonical is None else canonical, layout)
        self.last_surface_ns = observation.capture_ns
        self.room, self.layout = room or self.room, layout or self.layout
        segment = self.segments[-1]
        key = Field(segment["key"], 1., reason="recording_table_segment")
        observation = replace(observation, fields={**observation.fields, "table_id": key})
        self.current.capture(index, observation, self.tracker.apply(observation), identities=identities)
        if self.current.active:
            self.current.active["capture93"] = dict(segment, frames_sha256=self.log_hash, room=self.room)

    def finish(self):
        if self.current:
            self.current.finish()
            self.segments[-1]["stop"] = len(self.clock)

    def check(self, source, hand, origin):
        """Run inside the live import transaction, before updating history or identities."""
        raw = json.loads(hand["raw_json"])
        start, frames = raw["start"], raw["evidence_frames"]
        pos = bisect_right(self.starts, start)-1
        if pos < 0:
            raise ValueError("Missing archive segment.")
        segment = self.segments[pos]
        scope = raw.get("capture93")
        if (origin["sha256"] != self.base.sha256 or raw["sha256"] != origin["sha256"]
                or digest(raw) != hand["content_hash"] or hand["table_key"] != segment["key"]
                or raw["table"] != [segment["key"], hand["button_seat"]]
                or not frames or any(type(i) is not int or not segment["start"] <= i < segment["stop"]
                                     for i in frames)
                or scope is not None and (scope.get("frames_sha256") != self.log_hash
                    or scope.get("start") != segment["start"] or scope.get("key") != segment["key"])):
            raise ValueError("Hand evidence crosses a recording or table boundary.")
        settlement = json.loads(hand["settlement_json"])
        undealt = settlement.get("undealt", [])
        seats = set(range(1, 10)) - set(undealt)
        roster = list(source.execute("SELECT ordinal, seat, dealt, observed_name FROM roster WHERE hand_id=?",
                                     (hand["id"],)))
        if (len(seats) < 2 or len(undealt) != 9-len(seats)
                or any(type(s) is not int or not 1 <= s <= 9 for s in undealt)
                or {r["ordinal"] for r in roster} != seats or len(roster) != len(seats)
                or any(r["ordinal"] != r["seat"] or r["dealt"] != 1 or not r["observed_name"] for r in roster)
                or len({self.base.canonical_names.get(r["observed_name"], r["observed_name"])
                        for r in roster}) != len(seats)):
            raise ValueError("Unconfirmed or repeated roster in recorded hand.")
        proof = raw.get("proof93")
        if proof and proof.get("status") == "resolved":
            clock = [[i, self.clock[i]] for i in range(start, raw["receipt_frames"][-1]+1)]
            if proof.get("clock") != clock or proof.get("dealt") != sorted(seats):
                raise ValueError("Resolved actions disagree with the recorded time or roster.")
