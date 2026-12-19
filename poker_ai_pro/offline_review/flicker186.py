"""Bounded lifetime for unaffected, already visible desktop cells.

FastScan may only remove evidence. This token contains no cards, amounts,
suggestions or player labels and can never be fed back into OCR or decisions.
"""
from dataclasses import dataclass

from ..money85 import balanced

SETTLE_NS = 125_000_000


@dataclass(frozen=True)
class Visible:
    seq: int
    stamp: int
    until: int
    geometry: str
    boundary: tuple
    occupied: tuple
    board: int

    @classmethod
    def from_frame(cls, capture, payload, deadline):
        fast = capture.get("fast90") or {}
        readings = payload.get("table_readings") or {}
        boundary = tuple(readings.get("boundary") or ())
        occupied = tuple(readings.get("occupied") or ())
        stamp = capture["capture_ns"]
        if (not readings.get("current") or readings.get("capture_ns") != stamp
                or readings.get("surface") != "table" or readings.get("status") != "ok"
                or readings.get("state_status") != "ok" or readings.get("money_conflict")
                or len(boundary) != 4 or not boundary[0] or not boundary[2]
                or len(occupied) != 9 or fast.get("status") != "ok"
                or fast.get("seq") != capture.get("seq") or fast.get("capture_ns") != stamp
                or fast.get("geometry") not in ("full","compact")
                or type(fast.get("board_count")) is not int
                or {"preflop":0,"flop":3,"turn":4,"river":5}.get(boundary[3]) != fast["board_count"]):
            return None
        # Only keep already verified numbers. A fast "ok" does not entitle
        # the display to reuse a conflicting OCR value or a partial ledger.
        ledger = _money(fast)
        if not ledger or len(readings.get("seats") or ()) != 9:
            return None
        for key in ("pot.total","pot.collected"):
            item = readings.get("table",{}).get(key,{})
            if item.get("status") == "known" and item.get("value") != ledger[key]:
                return None
        for row in readings["seats"]:
            item = row["bet"]
            key = f"seat.{row['seat']}.bet"
            if item.get("status") == "known" and item.get("value") != ledger.get(key):
                return None
        expiry = readings.get("valid_until_ns")
        if type(expiry) is int:
            deadline = min(deadline, expiry)
        return cls(fast["seq"],stamp,deadline,fast["geometry"],boundary,occupied,fast["board_count"])

    def matches(self, observation, state):
        return (state.status == "ok" and observation.status == "ok"
                and state.evidence == observation.frame_id
                and self.boundary == (observation.source_id,state.table_id,state.hand_id,state.street)
                and self.occupied == tuple(state.seats or ()) and not state.money_conflict)

    def affected(self, notice, previous, now):
        """Accumulate every changed seat since the displayed OCR frame.

        Sequence numbers of fast events need not be consecutive. Their chain
        of *clear* events must, however, be complete, including boundaries.
        """
        history = notice.get("revocations186")
        last = notice.get("last_clear_seq")
        if not self.stamp <= now < self.until or type(last) is not int or last <= self.seq:
            return None
        if history is None:
            if previous != last-1 or notice.get("seq") != last:
                return None
            history = (dict(notice,previous_clear_seq=self.seq),)
        if not isinstance(history,(list,tuple)) or len(history)>24:
            return None
        seats = set()
        hide_board = hide_pot = False
        tail = None
        stamp = self.stamp
        for event in history:
            if not isinstance(event,dict) or type(event.get("seq")) is not int:
                return None
            seq = event["seq"]
            if seq <= self.seq:
                continue
            prior = event.get("previous_clear_seq")
            if (type(prior) is not int or (prior > self.seq if tail is None else prior != tail)
                    or seq <= prior or type(event.get("capture_ns")) is not int
                    or not stamp < event["capture_ns"] <= now):
                return None
            changes = self._event(event)
            if changes is None:
                return None
            seats_changed, pot_changed = changes
            hide_pot |= pot_changed
            hide_board |= 'board.count' in (event.get('regions') or ())
            seats.update(seats_changed)
            tail, stamp = seq, event["capture_ns"]
        if tail != last:
            return None
        return frozenset(seats), hide_board, hide_pot

    def _event(self, event):
        signal = event.get("freeze92") or {}
        if (not event.get("clear") or event.get("geometry") != self.geometry
                or event.get("board_count") != self.board or signal.get("blocked") or signal.get("gap")
                or "room" in (event.get("regions") or ())):
            return None
        changed = set(event.get("changed") or ())
        if "board.count" in changed:
            return None
        if event.get("reason") == "money_missing" and event.get("status") == "missing":
            return ALL_SEATS, True
        if event.get("status") != "ok" or event.get("reason") != "change" or not changed:
            return None
        # FastScan._money checks every amount before reporting "ok". The
        # camera stores just this status and the complete changed-field list.
        # A replay can additionally supply the original monetary observations.
        if any(k in event for k in MONEY) and not _money(event):
            return None
        if not changed <= KNOWN_CHANGES:
            return None
        if changed & {"status","pot.collected"}:
            return ALL_SEATS, True
        seats = {s for k,s in BET_FIELDS.items() if k in changed}
        pot = "pot.total" in changed
        if pot and not seats:
            return ALL_SEATS, True
        # An empty set revokes advice only. A label or turn change is not a
        # changed bet when the same pot and nine wagers have been reconciled.
        return seats, pot


MONEY = ("pot","collected","contributions")
ALL_SEATS = frozenset(range(1,10))
BET_FIELDS = {f"seat.{s}.bet":s for s in ALL_SEATS}
KNOWN_CHANGES = (set(BET_FIELDS) | {f"seat.{s}.action" for s in ALL_SEATS}
                 | {"hero.to_act","pot.total","pot.collected","status"})


def _money(report):
    return balanced(tuple(report.get(k) for k in MONEY))
