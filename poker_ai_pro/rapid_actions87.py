"""Resolve tied action ribbons only when the intervening chip ledger is unique."""
from itertools import groupby

from .seat_rules import after, blind_seats, raise_increment, reopened


STREETS = ("preflop", "flop", "turn", "river")
SEATS = tuple(range(1, 10))


def _require(condition):
    if not condition:
        raise ValueError("Incomplete or contradictory action evidence")


def _chips(value):
    return type(value) is int and value >= 0


class _Queue:
    """Replay the verified prefix before binding any newly tied movements."""

    def __init__(self, dealt, dealer, unit, first, prefix):
        self.dealt = set(dealt)
        _require(len(self.dealt) == len(dealt) and type(unit) is int and unit in (2, 3))
        self.dealer = dealer
        sb, bb = blind_seats(dealer, self.dealt)
        self.big = 2*unit
        self.street = "preflop"
        self.paid = [0]*9
        self.paid[sb-1], self.paid[bb-1] = unit, self.big
        self.pot = unit*(len(dealt)+3)
        self.live = set(self.dealt)
        stacks = first["stack_candidates"]
        _require(first["street"] == self.street and len(stacks) == 9
                 and all(_chips(stacks[s-1]) for s in self.dealt))
        self.left = {s: stacks[s-1] for s in self.dealt}
        for entry in prefix:
            _require(entry.street == self.street and entry.kind in ("fold", "call"))
            self.left[entry.seat] += entry.amount or 0
        self.begin(bb)
        for entry in prefix:
            self.play(entry.seat, entry.kind, entry.amount)
        self.verify(first)

    def begin(self, anchor):
        self.pending = {s for s in self.live if self.left[s]}
        self.cursor = anchor
        self.acted = {}
        self.increment = self.big

    def next_seat(self):
        if sum(self.left[s] > 0 for s in self.live) <= 1:
            self.pending = {s for s in self.pending if self.paid[s-1] < max(self.paid)}
        return next((s for s in after(self.cursor, self.dealt) if s in self.pending), None)

    def advance(self, street):
        if self.street == street:
            return
        _require(STREETS.index(street) == STREETS.index(self.street)+1
                 and self.next_seat() is None and len(self.live) >= 2
                 and self.paid.count(max(self.paid)) >= 2)
        self.street = street
        self.paid = [0]*9
        self.begin(self.dealer)

    def verify(self, row, *, previously_live=None):
        bets, stacks = row["contributions"], row["stack_candidates"]
        _require(row["street"] == self.street and len(bets) == len(stacks) == 9
                 and all(_chips(n) for n in (*bets, row["pot"], row["collected"]))
                 and list(bets) == self.paid and row["pot"] == self.pot == row["collected"]+sum(bets))
        for s in self.live if previously_live is None else previously_live:
            if self.left[s] == 0 and s in row.get("all_in220",()) and stacks[s-1] is None:
                continue
            _require(_chips(stacks[s-1]) and stacks[s-1] == self.left[s])

    def play(self, seat, kind, amount):
        _require(type(seat) is int and len(self.live) >= 2 and self.next_seat() == seat)
        paid = self.paid[seat-1]
        high = max(self.paid)
        if kind in ("check", "fold"):
            _require(amount is None or type(amount) is int and amount == 0)
            if kind == "fold":
                self.live.remove(seat)
            else:
                _require(paid == high)
        else:
            # observed_route expresses raises as a street target, other actions as increments.
            _require(_chips(amount))
            debit = amount-paid if kind == "raise" else amount
            _require(0 < debit <= self.left[seat])
            if kind == "call":
                _require(debit == min(self.left[seat], high-paid))
            else:
                _require(kind == ("bet" if high == 0 else "raise")
                         and reopened(seat, self.acted, high, self.increment)
                         and any(s != seat and self.left[s] for s in self.live))
                self.increment = raise_increment(high, paid+debit, self.increment, paid+self.left[seat])
                self.pending.update(s for s in self.live if self.left[s])
            self.left[seat] -= debit
            self.paid[seat-1] += debit
            self.pot += debit
        self.acted[seat] = max(self.paid)
        self.pending.discard(seat)
        self.cursor = seat


def _bind(queue, before, now, group):
    """One adjacent pair, with no unobserved ribbons or unaccounted movements."""
    left, right = before["frame"], now["frame"]
    _require(_chips(left) and _chips(right) and right == left+1)
    if before.get("capture_ns") is not None or now.get("capture_ns") is not None:
        _require(_chips(now["capture_ns"]) and _chips(before["capture_ns"])
                 and 0 < now["capture_ns"]-before["capture_ns"] < before.get("ttl_ns", 2_000_000_000))
    queue.verify(before)
    previously_live = queue.live.copy()
    _require(before.get("board") == now.get("board")
             and len(now.get("board") or ()) == (0, 3, 4, 5)[STREETS.index(queue.street)])
    old, new = before["action_labels"], now["action_labels"]
    _require(len(old) == len(new) == 9)
    by_seat = {e["seat"]: e for e in group}
    _require(2 <= len(group) == len(by_seat) and set(by_seat) <= queue.dealt)
    _require({s for s in SEATS if new[s-1] and old[s-1] != new[s-1]} == set(by_seat))
    deltas = [y-x for x, y in zip(before["contributions"], now["contributions"], strict=True)]
    _require(all(d >= 0 and (not d or s in by_seat) for s, d in enumerate(deltas, 1)))
    # At least one still-funded seat must remain pending outside this block.
    # Otherwise a player may have acted twice, overwriting the earlier ribbon.
    untouched = queue.pending - set(by_seat)
    _require(untouched)
    ordered = []
    while by_seat:
        s = queue.next_seat()
        event = by_seat.pop(s)
        kind = event["kind"]
        _require(type(event["seat"]) is int and new[s-1] == kind and event["street"] == queue.street
                 and event["frame"] == right and event.get("money_frame", right) == right
                 and event.get("prior_money_frame", left) == left
                 and event.get("pot_before", queue.pot) == queue.pot)
        target = now["contributions"][s-1]
        amount = target if kind == "raise" else deltas[s-1]
        _require(event.get("amount") is None or _chips(event["amount"]) and event["amount"] == amount)
        _require(event.get("street_total", target) == target)
        fixed = dict(event, amount=amount, prior_money_frame=left, money_frame=right,
                     pot_before=queue.pot, basis=f'{event["basis"]}+rapid87_stack_pot_from_{left}')
        if amount:
            fixed["street_total"] = target
        queue.play(s, kind, amount)
        ordered.append(fixed)
    queue.verify(now, previously_live=previously_live)
    _require(queue.next_seat() is not None and untouched & queue.pending)
    return ordered


def resolve_rapid_actions(rows, events, unordered, positions, dealer, unit, first_money, reconstructed):
    """Return fresh ordered events on complete proof, otherwise the untouched route and ties."""
    if not unordered or reconstructed is None or first_money is None:
        return events, unordered
    try:
        start = first_money["frame"]
        pending = {frame for frame in unordered if frame > start}
        if not pending:
            return events, unordered
        index = {row["frame"]: i for i, row in enumerate(rows)}
        _require(len(index) == len(rows) and list(index) == sorted(index) and rows[index[start]] == first_money)
        queue = _Queue(positions, dealer, unit, first_money, reconstructed)
        fixed = list(events)
        _require([e["frame"] for e in events] == sorted(e["frame"] for e in events))
        for frame, items in groupby(enumerate(events), key=lambda p: p[1]["frame"]):
            if frame <= start:
                continue
            if not pending:
                break
            entries = list(items)
            queue.advance(entries[0][1]["street"])
            if frame in pending:
                i = index[frame]
                _require(i > 0)
                ordered = _bind(queue, rows[i-1], rows[i], [e for _, e in entries])
                for (slot, _), event in zip(entries, ordered, strict=True):
                    fixed[slot] = event
                pending.remove(frame)
            else:
                for _, event in entries:
                    _require(event["street"] == queue.street
                             and event.get("money_frame", frame) < min(pending))
                    queue.play(event["seat"], event["kind"], event["amount"])
        _require(not pending)
        return fixed, {f for f in unordered if f <= start}
    except (ValueError, IndexError, KeyError, TypeError, AttributeError):
        return events, unordered
