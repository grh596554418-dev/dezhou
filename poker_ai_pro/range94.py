"""Live history identity, position and pre-action price evidence for Base 1.0."""

from collections import Counter

from .seat_rules import blind_seats, positions_by_seat, rotate_after


def reviewed_ids(replay, dealt):
    """A malformed or conflicting link removes that player's personalization.

    Do not throw away a valid public action prefix just because a name vanished.
    A second use outside the current dealt set can also indicate a stale seat.
    """
    raw = replay.get("reviewed_player_ids")
    evidence = replay.get("history_evidence")
    evidence = evidence if isinstance(evidence, dict) else {}
    ids, issues = {}, {}
    if not isinstance(raw, dict):
        return ids, issues
    counts = Counter(p for p in raw.values() if type(p) is int and p > 0)
    for s in dealt:
        keys = [k for k in raw if (type(k) is str and k == str(s)) or (type(k) is int and k == s)]
        if not keys:
            continue
        p = raw[keys[0]]
        prior = evidence.get(str(s), {})
        if p is None:
            continue
        if type(p) is not int or p <= 0:
            issues[s] = "malformed_player"
        elif len(keys) != 1 or counts[p] != 1:
            issues[s] = "ambiguous_seat"
        elif (not isinstance(prior, dict) or prior.get("status") in
                ("IDENTITY_CONFLICT", "IDENTITY_UNCONFIRMED", "PLAYER_ID_NOT_FOUND")
                or "player_id" in prior and (type(prior["player_id"]) is not int or prior["player_id"] != p)):
            issues[s] = "identity_conflict"
        else:
            ids[s] = p
    return ids, issues


def positions_for_history(button, order):
    """The database distinguishes heads-up button/SB from a multiway SB."""
    return positions_by_seat(button, order, ring=order, heads_up_button="BTN/SB")


def action_evidence(bound, route, dealer, order, historical, preflop, postflop):
    """Replay only the public prefix to distinguish position from actual turn order.

    The effective remaining stack is the smaller of the caller's after paying
    and the aggressor's at that decision. It is undefined for an unopened pot.
    """
    stacks = dict(bound.snapshot.starting_stacks)
    unknown_depth = {int(s) for s,p in bound.provenance.get("folded217",{}).items() if not p["exact"]}
    live = set(stacks)
    sb, bb = blind_seats(dealer, order, ring=order)
    old_street = None
    out = {}
    i = 0
    for entry in bound.ledger.entries:
        seat = entry.seat
        if entry.street != old_street:
            old_street = entry.street
            anchor = bb if old_street == "preflop" else dealer
            pending = live.copy()
        if entry.kind in ("ante", "blind", "refund"):
            stacks[seat] -= -entry.amount if entry.kind == "refund" else entry.amount
            continue
        a = route[i]
        before = [s for s in rotate_after(order, anchor) if s in pending and stacks[s] > 0]
        if not before or before[0] != seat:
            raise ValueError("Position evidence disagrees with the acting seat")
        if a.kind == "fold":
            live.remove(seat)
        else:
            c = (preflop if old_street == "preflop" else postflop)[i]
            if c["active"] != len(live) or c["last"] != (len(before) == 1):
                raise ValueError("Position evidence disagrees with the active players")
            price = c["facing"]
            effective = (min(stacks[seat]-c["due"], stacks[price[2]])
                         if price and seat not in unknown_depth and price[2] not in unknown_depth else None)
            out[a.sequence] = dict(button=dealer, small_blind=sb, big_blind=bb,
                                   dealt_count=len(order), history_position=historical[seat],
                                   pending=before, closes_if_passive=c["last"],
                                   contestable_before=c["total"], amount_due=c["due"],
                                   aggressor=price[2] if price else None,
                                   matched_increase=price[0] if price else None,
                                   before_increase=price[1] if price else None,
                                   effective_after_call=effective)
            if a.kind in ("raise", "bet"):
                pending = live.copy()
        pending.discard(seat)
        stacks[seat] -= entry.amount
        anchor = seat
        i += 1
    return out
