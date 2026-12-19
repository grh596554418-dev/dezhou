"""Recheck an incomplete archived route against a contiguous, same-hand chip ledger."""
from .rapid_actions87 import STREETS, _Queue, resolve_rapid_actions
from .replay_actions import observed_route
from .seat_rules import blind_seats


def _need(ok, reason):
    if not ok:
        raise ValueError(reason)


def _chips(n):
    return type(n) is int and n >= 0


def _replay(rows, route, dealt, dealer, unit, through):
    """Replay every debit against that frame. Raises are street targets in observed_route."""
    first = rows[0]
    events = route["actions"]
    sb, bb = blind_seats(dealer, dealt)
    _need(not route["unordered_frames"] and
          [(e["frame"], e["seat"], e["kind"], e["amount"]) for e in events[:2]] ==
          [(first["frame"], sb, "blind", unit), (first["frame"], bb, "blind", 2*unit)], "opening")
    queue = _Queue(dealt, dealer, unit, first, [])
    cursor = 2
    for row in rows:
        frame = row["frame"]
        while cursor < len(events) and events[cursor]["frame"] == frame:
            event = events[cursor]
            if event["street"] != row["street"]:
                _need(event["street"] == queue.street and event["basis"] in
                      ("collection_check93", "collection_call93")
                      and event["prior_money_frame"] == frame-1 and event["money_frame"] == frame,
                      "unproved_collection")
            else:
                queue.advance(row["street"])
            seat, kind = event["seat"], event["kind"]
            _need(event.get("money_frame", frame) == frame, "detached_movement")
            if event["street"] == row["street"]:
                _need(row["action_labels"][seat-1] == kind, "unobserved_action")
            queue.play(seat, kind, event["amount"])
            cursor += 1
        queue.advance(row["street"])
        queue.verify(row)
        if frame == through:
            _need(cursor == len(events) or events[cursor]["frame"] > through, "action_order")
            if through == rows[-1]["frame"]:
                _need(cursor == len(events), "action_after_window")
            return queue
    raise ValueError("missing_frame")


def lone_pending(rows, route, dealt, dealer, unit, prior_money_frame):
    """A closing action is eligible only if exactly one funded player remains to act."""
    try:
        queue = _replay(rows, route, dealt, dealer, unit, prior_money_frame)
        seat = queue.next_seat()
        if seat is not None and queue.pending == {seat} and len(queue.live) >= 2:
            return seat
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        return None


class Proof:
    """Retain private per-frame snapshots until a receipt or an interruption arrives."""

    def __init__(self, source, hand, table):
        self.source, self.hand, self.table = source, hand, table
        self.rows, self.clock = [], []
        self.reason = None
        self.first_failure = None
        self._terminal_started = False
        self.route = self.audit = None
        self.external180 = False

    def _tick(self, index, obs):
        stamp = obs.capture_ns
        _need(obs.source_id == self.source and self.source and obs.status == "ok", "source")
        _need(_chips(index) and _chips(stamp), "clock")
        for key in ("hand.squid_settlement_animation", "hand.external_transfers"):
            item = obs.fields.get(key)
            if item and item.value:
                self.external180 = True
                _need(not any("bridge180" in r for r in self.rows), "external_motion180")
        if self.clock:
            prior, when = self.clock[-1]
            _need(index == prior+1 and 0 < stamp-when < 2_000_000_000, "capture_gap")
        self.clock.append((index, stamp))

    def terminal(self, index, obs):
        self._terminal_started = True
        if self.reason is None:
            try:
                self._tick(index, obs)
            except ValueError as exc:
                self.reason = str(exc)
                self.first_failure = index

    def observe(self, index, obs, state):
        if self.reason is not None:
            return

        def value(key):
            f = obs.fields.get(key)
            return f.value if f and .78 <= f.confidence <= 1 and "conflict" not in f.reason else None

        try:
            _need(not self._terminal_started, "interrupted_banner")
            self._tick(index, obs)
            _need(state.hand_id == self.hand and state.status in ("ok","amount_unconfirmed") and state.evidence == obs.frame_id
                  and (state.table_id, state.dealer) == self.table and not state.money_conflict,
                  "hand_binding")
            _need(state.street in STREETS and isinstance(state.visible_cards, (list, tuple))
                  and len(state.visible_cards) == (0, 3, 4, 5)[STREETS.index(state.street)], "board")
            board = tuple(state.visible_cards)
            prior = self.rows[-1]["board"] if self.rows else ()
            _need(board[:len(prior)] == prior, "board_change")
            total, base = value("pot.total"), value("pot.collected")
            bets = tuple(value(f"seat.{s}.bet") for s in range(1, 10))
            stacks = tuple(value(f"seat.{s}.stack") for s in range(1, 10))
            _need(tuple(state.stacks or ()) == stacks, "stack_binding")
            labels = value("hand.action_labels")
            _need(isinstance(labels, (tuple, list)) and len(labels) == 9 and all(
                x in (None, "call", "check", "fold", "bet", "raise") for x in labels), "ribbons")
            excluded = tuple(i for i in range(1, 10) if value(f"seat.{i}.not_dealt") is True)
            from . import bridge180
            patch = None
            if total is None or None in bets:
                _need(not self.external180, "external_motion180")
                total, bets, patch = bridge180.propose(
                    self.rows, obs, state, total, base, bets, stacks, tuple(labels), excluded)
            else:
                _need(state.status=="ok" and all(_chips(n) for n in (total, base, *bets))
                      and state.pot == total == base+sum(bets)
                      and tuple(state.contributions or ()) == bets, "amount")
            row = dict(frame=index, capture_ns=obs.capture_ns, street=state.street, board=board,
                       contributions=bets, pot=total, pot_display_candidate=total, collected=base,
                       stack_candidates=stacks, action_labels=tuple(labels), excluded=excluded,
                       showdown_seats=value("hand.showdown_seats"))
            if patch:
                row["bridge180"] = patch
            elif self.rows and "bridge180" in self.rows[-1]:
                bridge180.confirm(self.rows, row)
            self.rows.append(row)
        except ValueError as exc:
            self.reason = str(exc)
            self.first_failure = index
            self.rows.clear()
        except (TypeError, IndexError, KeyError, AttributeError):
            self.reason = "invalid_evidence"
            self.first_failure = index
            self.rows.clear()

    def resolve(self):
        """Try only after the unchanged settlement path could not verify this hand."""
        from .closing93 import close_streets

        if self.reason is not None or not self.rows:
            return None
        try:
            rows, dealer = self.rows, self.table[1]
            first = rows[0]
            posts = {s: n for s, n in enumerate(first["contributions"], 1) if n}
            _need(first["street"] == "preflop" and not any(first["action_labels"])
                  and len(posts) == 2, "opening_posts")
            # Every member must post or have a visible action. A portrait or stack
            # alone cannot establish that the player received cards.
            dealt = set(posts)
            for row in rows:
                dealt.update(s for s, label in enumerate(row["action_labels"], 1) if label)
            _need(dealer in dealt and not any(dealt.intersection(r["excluded"]) for r in rows), "dealt")
            unit = min(posts.values())
            sb, bb = blind_seats(dealer, dealt)
            _need(unit in (2, 3) and posts == {sb:unit, bb:unit*2}
                  and first["collected"] == len(dealt)*unit, "ante_or_order")
            for row in rows:
                row["dealt"] = tuple(sorted(dealt))
            route = observed_route(rows, dealer, dealt=dealt)
            actions, ties = resolve_rapid_actions(rows, route["actions"], route["unordered_frames"],
                                                   dealt, dealer, unit, first, [])
            _need(not ties, "ambiguous_order")
            route = close_streets(rows, dict(actions=actions, unordered_frames=[]), dealt, dealer, unit)
            rapid = sorted({e["frame"] for e in route["actions"] if "+rapid87_" in e["basis"]})
            closing = sorted({e["frame"] for e in route["actions"] if e["basis"].startswith("collection_")})
            from .bridge180 import certify
            repairs = certify(rows, route["actions"], dealt)
            _need(rapid or closing or repairs, "no_supported_repair")
            _need({e["seat"] for e in route["actions"]} == dealt, "unconfirmed_dealt")
            queue = _replay(rows, route, dealt, dealer, unit, rows[-1]["frame"])
            _need(len(queue.live) == 1 or queue.next_seat() is None, "open_action")
            self.audit = dict(status="resolved", dealt=sorted(dealt), fast_frames=rapid,
                              closing_frames=closing, unit=unit)
            if repairs:
                self.audit["bridges180"] = repairs
            self.route = route
            return route
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            self.reason = "route_unconfirmed"
            return None
