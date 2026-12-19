"""UI-only cache lifecycle. No held text is accessible through a decision payload."""
from math import ceil

from ..money85 import balanced
from .flicker186 import ALL_SEATS, BET_FIELDS, KNOWN_CHANGES, Visible
from .display187 import FIELDS, LEGEND, POT, COUNTER, MAX_AGE


def localized198(token, notice, previous, now):
    """Narrow a whole-ledger dropout only after validating the original chain.

    A missing fast ledger changes all nine values to None at once. Its
    changed list then describes availability, not the seats moving chips.
    Regions are the camera's byte-exact crop differences. They can trigger
    withdrawal, never a new value or an extension of any cell's deadline.
    """
    mask = token.affected(notice, previous, now)
    events = notice.get("revocations186")
    if not mask or mask[0] != ALL_SEATS or not events:
        return mask
    seats = set()
    for event in events:
        if event["seq"] <= token.seq:
            continue
        changed = set(event.get("changed") or ())
        if event["status"] == "missing" or "status" in changed:
            regions = set(event.get("regions") or ())
            if not regions or not changed <= KNOWN_CHANGES:
                return mask
            # Fail closed for an unlocated monetary transition. An ordinary
            # action label may also change during an existing gap.
            moving = {BET_FIELDS[key] for key in regions if key in BET_FIELDS}
            if not moving and not regions.intersection(("pot.total","pot.collected")):
                if not changed or "status" in changed or any(k in BET_FIELDS for k in changed):
                    return mask
            seats.update(moving)
        else:
            # A genuine, balanced change (including a collection) keeps
            # the original revocation policy, even in a mixed chain.
            seats.update(token._event(event)[0])
    return frozenset(seats), mask[1], mask[2]


def fast_hold(notice, previous_clear, now):
    """Grey through continuous animations only. Never bridge missing notifications."""
    history = notice.get("revocations186")
    if not isinstance(history, (list, tuple)) or not 1 <= len(history) <= 24:
        return None
    prior, stamp = previous_clear, -1
    street = candidate = False
    for event in history:
        if not isinstance(event, dict) or type(event.get("seq")) is not int:
            return None
        if event["seq"] <= previous_clear:
            continue
        freeze = event.get("freeze92") or {}
        current = event.get("capture_ns")
        if (event.get("previous_clear_seq") != prior or event["seq"] <= prior
                or type(current) is not int or not stamp < current <= now
                or not event.get("clear") or freeze.get("gap") or freeze.get("blocked")
                or event.get("geometry") not in ("full", "compact")):
            return None
        prior, stamp = event["seq"], current
        pair = event.get("status"), event.get("reason")
        if pair == ("settlement", "settlement_banner"):
            candidate = True
        elif pair not in (("ok", "change"), ("missing", "money_missing"),
                          ("conflict", "money_conflict")):
            # Explicit layout, source, room, time or capture transitions are hard stops.
            return None
        changed = event.get("changed") or ()
        if "board.count" in changed:
            if event.get("board_count") == 0:  # potential new hand
                return None
            street = True
    if prior != notice["last_clear_seq"] or prior == previous_clear:
        return None
    return dict(street=street, candidate=candidate)


class DisplayClock:
    """One Tk wake-up for all cells, independent of active frame/advice timers."""
    def __init__(self, root, view, clock):
        self.root, self.view, self.clock = root, view, clock
        self.timer = self.deadline = self.ticket = None
        self.money_verified = False
        self.boundary = self.independent = self.token198 = None
        view.enable187(clock=clock)

    def cancel(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
        self.timer = self.deadline = self.ticket = None

    def reset(self):
        self.cancel()
        self.money_verified = False
        self.boundary = self.independent = self.token198 = None
        self.view.reset187()

    def remember198(self, capture, readings):
        """Anchor an already rendered table while FastScan lacks a full sum."""
        self.token198 = None
        history = getattr(self.view, "history187", None)
        if not capture or not history or not history.hand or history.settled or history.candidate:
            return
        fast = capture.get("fast90") or {}
        stamp, seq = capture.get("capture_ns"), capture.get("seq")
        boundary = tuple(readings.get("boundary") or ())
        occupied = tuple(readings.get("occupied") or ())
        board, geometry = fast.get("board_count"), fast.get("geometry")
        freeze = capture.get("freeze92") or fast.get("freeze92") or {}
        if (not readings.get("current") or readings.get("surface") != "table"
                or readings.get("status") != "ok" or readings.get("state_status") != "ok"
                or readings.get("money_conflict") or freeze.get("gap") or freeze.get("blocked")
                or len(boundary) != 4 or not boundary[0] or not boundary[2] or len(occupied) != 9
                or boundary != (*history.hand, history.street)
                or type(stamp) is not int or type(seq) is not int or stamp != history.stamp
                or stamp != readings.get("capture_ns") or stamp != fast.get("capture_ns")
                or fast.get("seq") != seq or type(history.until) is not int
                or (fast.get("status"),fast.get("reason")) != ("missing","money_missing")
                or type(board) is not int or geometry not in ("full","compact")
                or {"preflop":0, "flop":3, "turn":4, "river":5}.get(boundary[3]) != board):
            return
        until = min(stamp + MAX_AGE, history.until)
        if stamp <= self.clock() < until:
            self.token198 = Visible(seq, stamp, until, geometry, boundary, occupied, board)

    def mask198(self, notice, now):
        token = self.token198
        history = self.view.history187
        if (not token or history.stamp != token.stamp or history.candidate or history.settled
                or token.boundary[:3] != history.hand or token.boundary[3] != history.street):
            return None
        return localized198(token, notice, None, now)

    def remember_direct(self, capture, readings):
        """Keep only a display token, never the actual money or cards."""
        self.remember198(capture, readings)
        self.independent = None
        self.money_verified = False
        until = getattr(getattr(self.view, "history187", None), "independent_until", None)
        if not capture or type(until) is not int:
            return
        fast = capture.get("fast90") or {}
        boundary = tuple(readings.get("boundary") or ())
        stamp, seq = capture.get("capture_ns"), capture.get("seq")
        board, geometry = fast.get("board_count"), fast.get("geometry")
        if (len(boundary) != 4 or not boundary[0] or all(boundary[2:])
                or type(stamp) is not int or type(seq) is not int
                or stamp != readings.get("capture_ns") or stamp != fast.get("capture_ns")
                or fast.get("seq") != seq or not stamp <= self.clock() < until
                or fast.get("status") not in ("ok", "missing") or readings.get("money_conflict")
                or board is not None and (type(board) is not int or board not in (0, 3, 4, 5))
                or geometry not in ("full", "compact")):
            return
        self.independent = Visible(seq, stamp, until, geometry, boundary, (), board)
        # Partial ledgers may keep only unrelated labels and badges. Never
        # retain any wager through a notice unless both readers agreed.
        ledger = balanced((fast.get("pot"), fast.get("collected"), fast.get("contributions")))
        seats = readings.get("seats") or ()
        if board is None or fast.get("status") != "ok" or not ledger or len(seats) != 9:
            return
        table = readings.get("table") or {}
        known = {key:table.get(key,{}) for key in ("pot.total","pot.collected")}
        known.update({f"seat.{r['seat']}.bet":r["bet"] for r in seats})
        self.money_verified = known.keys() == ledger.keys() and all(
            item.get("status") == "known" and item.get("value") == ledger[k]
            for k,item in known.items())

    def direct_mask(self, notice, street):
        """Called only after fast_hold has checked continuity, time and freezes."""
        token = self.independent
        history = getattr(self.view, "history187", None)
        now = self.clock()
        if (not token or getattr(history, "independent_until", None) != token.until
                or not token.stamp <= now < token.until):
            return None
        events = [e for e in notice["revocations186"] if e["seq"] > token.seq]
        if not events:
            return None
        if street:
            # Only an isolated board transition may keep unrelated badges
            # and stacks. Never bridge a room, geometry or hand reset.
            if any(e["capture_ns"] <= token.stamp or e["geometry"] != token.geometry
                   # FastScan classifies a verified room change separately.
                   # Pixel churn near the board alone cannot retain wagers.
                   or "room" in (e.get("regions") or ()) and e.get("board_count") not in (3, 4, 5)
                   or e.get("board_count") not in (None, 3, 4, 5)
                   or e["status"] != "ok" or set(e.get("changed") or ()) != {"board.count"}
                   for e in events):
                return None
            return frozenset(), True, True, True
        if token.board is None:
            return None
        mask = token.affected(notice, None, now)
        if mask is None:
            return None
        seats, hide_board, hide_pot = mask
        # A monetary gap removes every wager, never individual badges.
        if not self.money_verified or seats == ALL_SEATS:
            # A failed sum makes every wager uncertain, not every stack.
            # Pixel noise does not establish that a stack changed.
            touched = {seat for seat in ALL_SEATS
                       if any(f"seat.{seat}.bet" in (e.get("changed") or ())
                              and "status" not in e["changed"] for e in events)}
            # No cross-street carry. A stable board with a pure action or
            # single bet change can keep unaffected direct digits in grey.
            local = (not hide_board and token.board in (3,4,5)
                     and all(e["status"]=="ok" and "status" not in e["changed"]
                             and "pot.collected" not in e["changed"]
                             and ("pot.total" not in e["changed"]
                                  or any(key.endswith(".bet") for key in e["changed"]))
                             for e in events))
            ink = any(any(k.endswith(".bet") for k in (e.get("regions") or ())) for e in events)
            keep_idle = (ink or bool(touched)) and token.board in (3, 4, 5) and all(
                "board.count" not in e["changed"] and e.get("board_count") == token.board
                for e in events)
            return frozenset(touched), hide_board, True, not local, keep_idle
        preserve_empty = (bool(seats) or any("board.count" in (e.get("regions") or ())
                                                and any(key.endswith(".bet") for key in e["regions"])
                                                and "board.count" not in e["changed"] for e in events)) and token.board in (3, 4, 5)
        return seats, hide_board, hide_pot or bool(seats) or hide_board, hide_board, preserve_empty

    def revoke_direct(self, seats, hide_board, hide_pot, hide_wagers, keep_idle=False):
        """Leave only already visible independent captions at the original TTL."""
        view = self.view
        if hide_wagers:
            # Retain only previously empty, untouched chip areas in grey
            # within the original deadline. No positive bet can cross a deal.
            view.hide_wagers196(seats if keep_idle else None)
        if not hide_wagers:
            # Do not retain an unconfirmed chip candidate or supplemental
            # reading on a revoked frame.
            seats = set(seats)
            for seat, row in zip(view.seat_order, view.values):
                if row[1].get() != "—" and not row[1].get().isdigit():
                    seats.add(seat)
        view.revoke186(seats, hide_pot=hide_pot)
        if hide_board:
            view.hide_board186()
        history = view.history187
        if history.independent_until is None:
            return
        for seat, values in zip(view.seat_order, view.values):
            for field, value in zip(FIELDS, values[1:4]):
                text = value.get()
                history.shade((seat,field), text.isdigit() or text in ("有","无"))
        for key, cell in zip((POT, COUNTER), view.header_cells[2:]):
            history.shade(key, any(c.isdigit() for c in cell.get()))
        if view.source.get() != LEGEND:
            view.source.set(LEGEND)

    def poll(self):
        now = self.clock()
        deadline = self.view.expire187(now)
        if self.independent and now >= self.independent.until:
            self.independent = None
        if self.token198 and now >= self.token198.until:
            self.token198 = None
        if self.deadline == deadline:
            return
        self.cancel()
        if deadline is not None:
            self.deadline = deadline
            self.ticket = object()
            delay = max(1, ceil((deadline-now)/1_000_000))
            self.timer = self.root.after(delay, self._expire, self.ticket)

    def _expire(self, ticket):
        if self.ticket is ticket:
            self.timer = self.deadline = self.ticket = None
            self.poll()

    def observe(self, observation, state, identities, isolated):
        """Classify a completed OCR even when a newer scan suppresses its payload."""
        boundary = observation.source_id, state.table_id, state.hand_id, state.street
        token = self.independent
        old = self.boundary or (token.boundary if token else None)
        if token and token.boundary != boundary:
            self.independent = None
        changed = getattr(identities, "changed_seats", None)
        hard = (isolated or observation.status != "ok" or state.status == "lobby"
                or getattr(identities, "room_changed", False)
                or old and (old[0] != boundary[0] or old[1] != boundary[1]
                            or boundary[2] is not None and old[2] != boundary[2]))
        if self.token198 and (changed or not self.token198.matches(observation, state)):
            self.token198 = None
        if hard:
            self.reset()
        elif changed:
            self.independent = None
            self.view.forget187(changed)
        if isolated or observation.status != "ok" or state.status == "lobby":
            return True, None
        # Keep origin and room even when the tracker does not yet know a hand.
        # A transient missing hand within an established one must not erase
        # the last confirmed hand boundary.
        if old is None or hard or state.hand_id is not None or old[2] is None:
            self.boundary = boundary
        elif state.street:
            self.boundary = (*old[:3], state.street)
        if hard:
            return True, None
        return False, dict(street=bool(old and state.street and old[3] != state.street),
                           candidate=state.status == "settlement_candidate",
                           settled=state.status == "hand_settled")
