"""Fast H5 change signals for invalidation only. Never a decision or action ledger."""
from time import perf_counter_ns

import cv2
import numpy as np

from . import h5_831 as h5
from .calibration import H5_ENCODED_SIZE, REFERENCE_SIZE
from .money85 import balanced
from .replay_cues import RoomBoundary, TERMINAL
from .replay_evidence import (ACTION_CENTERS, ROOM, action_labels, compressed_wager_mask, cue_templates, detail,
                              gray_crop, recover_encoded_money, room_number)
from .vision import TURN_BUTTON_RECT, compact_turn, felt_fraction, normalized, score_template


def _slots(geometry):
    top = 425 if geometry == "full" else 408
    return [(x-2, top-3, x+48, top+71) for x in h5.BOARD_X]


def _board_count(frame, geometry):
    """Use H5 panel/empty predicates, without inferring ranks or an unseen street."""
    count = 0
    for i, rect in enumerate(_slots(geometry)):
        slot = h5.crop(frame, rect)
        mask = cv2.inRange(slot, (181, 181, 181), (255, 255, 255))
        stats = cv2.connectedComponentsWithStats(mask)[2]
        faces = sum(1 for _, _, w, h, area in stats[1:]
                    if 38 <= w <= 49 and 57 <= h <= 71 and area >= 1200)
        if faces == 1 and count == i:
            count += 1
        elif faces or felt_fraction(slot) < .77:
            return None
    return count if count in (0, 3, 4, 5) else None


def _regions(frame, geometry):
    """Byte-exact canonical crops, including both ribbon edges and shifted pot plates."""
    def area(box):
        return h5.crop(frame, box).tobytes()

    compact = geometry == "compact"
    total, base = (h5.COMPACT_TOTAL, h5.COMPACT_BASE) if compact else (h5.TOTAL, h5.BASE)
    if compact:
        x, y, right, bottom = total
        total = x, y-3, right, bottom+3
        x, y, right, bottom = base
        base = x-5, y-3, right+5, bottom
    x, y, right, bottom = ROOM[geometry]
    result = {"pot.total": area(total), "pot.collected": area(base), "hero.to_act": area(TURN_BUTTON_RECT),
              "terminal": area(TERMINAL[geometry]), "room": area((x-17, y, right, bottom))}
    result["board.count"] = tuple(area(rect) for rect in _slots(geometry))
    for s, rect in enumerate(h5.COMPACT_WAGERS if compact else h5.WAGERS, 1):
        result[f"seat.{s}.bet"] = area(rect)
    for s, (x, badge, face) in enumerate(ACTION_CENTERS[geometry], 1):
        result[f"seat.{s}.action"] = (area((x-20, badge-10, x+21, badge+11)),
                                     area((x-19, face-11, x+20, face+12)))
    return result


def _money(frame, geometry, *, regions=None):
    proposal = recover_encoded_money(frame, geometry, regions=regions)
    total, base = (h5.COMPACT_TOTAL, h5.COMPACT_BASE) if geometry == "compact" else (h5.TOTAL, h5.BASE)
    reads = tuple(h5.white_number(h5.crop(frame, rect)) for rect in (total, base))
    if all(v is not None for v in reads) and reads[0] < reads[1]:
        return "conflict", None
    if proposal is None:
        return "missing", None
    if not balanced(proposal) or any(v is not None and v != n for v, n in zip(reads, proposal)):
        return "conflict", None
    return "ok", (proposal[0], proposal[1], tuple(proposal[2]))


def _unreadable_ink(frame, geometry):
    """An unresolved amount stays unknown. Revoke again on changed digit evidence."""
    compact = geometry == "compact"
    pots = (h5.COMPACT_TOTAL, h5.COMPACT_BASE) if compact else (h5.TOTAL, h5.BASE)
    digits = [tuple((g.shape, g.tobytes()) for g in h5.white_glyphs(h5.crop(frame, box))) for box in pots]
    for box in h5.COMPACT_WAGERS if compact else h5.WAGERS:
        region = h5.crop(frame, box)
        digits.append((h5.gold_digits(region).tobytes(), compressed_wager_mask(region).tobytes()))
    return digits


class _RegionReads:
    """Only immutable pixel classifications from one scanner, never a ledger or frame."""

    def __init__(self, previous, changed, stamp):
        # FastScan resets on a source, room, geometry, capture or settlement
        # boundary. A changed lock/room crop also forces a complete pass.
        if (previous is None or "room" in changed or previous.frames >= 20
                or stamp - previous.start >= 1_000_000_000):
            self.start, self.frames, self.values = stamp, 1, {}
        else:
            self.start, self.frames = previous.start, previous.frames + 1
            self.values = previous.values.copy()
            for key in changed:
                self.values.pop(key, None)

    def read(self, key, reader, *args):
        # Keys are exactly those compared byte for byte in _regions.
        # An empty candidate set or absent label remains empty.
        if key not in self.values:
            self.values[key] = reader(*args)
        return self.values[key]


class FastScan:
    """One per capture thread. Retain at most the last crop group, never the PIL image."""

    def __init__(self, ttl_ns=2_000_000_000, *, reuse_regions=True):
        self.reuse_regions = reuse_regions
        self.ttl_ns = ttl_ns
        self.reset()

    def reset(self):
        self._source = self._layout = self._stamp = self._seq = self._room = None
        self._boundary = RoomBoundary()
        self._areas = {}
        self._reads = None
        self._values = {}
        self._ink = None

    def read(self, image, capture_ns, *, source="desktop", seq=None, frame=None):
        """Supply one encoded PIL image, or frame=canonical BGR with image=None."""
        start = perf_counter_ns()
        report = dict(seq=seq, capture_ns=capture_ns, geometry=None, action_labels=None,
                      pot=None, collected=None, contributions=None, hero_to_act=None, board_count=None,
                      regions=(), changed=(), refresh=True, clear=True)

        def finish(status, reason):
            report.update(status=status, reason=reason, elapsed_ms=(perf_counter_ns()-start)/1e6)
            return report

        if (type(capture_ns) is not int or capture_ns < 0 or
                seq is not None and (type(seq) is not int or seq < 0)):
            self.reset()
            return finish("clock_error", "invalid_capture")
        boundary = None
        if self._stamp is None:
            boundary = "initial"
        elif self._source != source:
            boundary = "source_change"
        elif capture_ns <= self._stamp or seq is not None and self._seq is not None and seq <= self._seq:
            self.reset()
            return finish("clock_error", "non_monotonic_capture")
        elif (capture_ns-self._stamp >= self.ttl_ns or
              seq is not None and self._seq is not None and seq != self._seq+1):
            boundary = "capture_gap"
        if frame is None and getattr(image, "size", None) == H5_ENCODED_SIZE:
            frame = normalized(image)
        if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or
                frame.shape != (*REFERENCE_SIZE[::-1], 3) or
                felt_fraction(frame[315:375, 170:385]) < .70 or felt_fraction(frame[640:674, 190:365]) < .45):
            self.reset()
            return finish("layout_mismatch", "surface_unconfirmed")
        geometry = h5.table_geometry(frame)
        if geometry is None:
            self.reset()
            return finish("layout_mismatch", "geometry_unconfirmed")
        report["geometry"] = geometry
        if not boundary and geometry != self._layout:
            boundary = "layout_change"
        if boundary:
            self.reset()
        if score_template(detail(gray_crop(frame, TERMINAL[geometry])), cue_templates()[f"settlement_{geometry}"]) >= .88:
            self.reset()
            return finish("settlement", "settlement_banner")
        room, score = room_number(frame, geometry, cue_templates())
        room = room if score >= .78 else None
        if self._boundary.changed(frame, geometry) or room and self._room and room != self._room:
            boundary = "room_change"
            self.reset()
        self._room = room or self._room
        areas = _regions(frame, geometry)
        regions = tuple(key for key, crop in areas.items() if crop != self._areas.get(key))
        reads = _RegionReads(self._reads, regions, capture_ns) if self.reuse_regions else None
        labels = action_labels(frame, geometry, regions=reads)
        turn = compact_turn(frame)[0]
        board_count = (_board_count(frame, geometry) if reads is None else
                       reads.read("board.count", _board_count, frame, geometry))
        # Pot reads, candidate reconciliation and the full clear/refresh
        # decision are performed anew even for byte-identical seats.
        status, money = _money(frame, geometry, regions=reads)
        total, base, wagers = money or (None, None, None)
        values = {"pot.total": total, "pot.collected": base, "hero.to_act": turn,
                  "board.count": board_count, "status": status}
        for s, label in enumerate(labels, 1):
            values[f"seat.{s}.action"] = label
            values[f"seat.{s}.bet"] = wagers[s-1] if wagers else None
        changed = tuple(k for k, v in values.items() if self._values and self._values[k] != v)
        # Recheck a pixel-only change without withdrawing a valid read solely
        # for compression noise. An unresolved monetary change invalidates it.
        ink = _unreadable_ink(frame, geometry) if status != "ok" else None
        money_change = ink is not None and self._ink != ink
        self._ink = ink
        clear = bool(changed or boundary not in (None, "initial")
                     or money_change)
        report.update(action_labels=labels, pot=total, collected=base, contributions=wagers,
                      hero_to_act=turn, board_count=board_count, regions=regions, changed=changed,
                      clear=clear, refresh=bool(boundary or regions or clear))
        self._stamp, self._seq, self._source, self._layout = capture_ns, seq, source, geometry
        self._areas, self._values, self._reads = areas, values, reads
        return finish(status, boundary or ("money_"+status if status != "ok" else
                                         "change" if changed else "pixels" if regions else "unchanged"))
