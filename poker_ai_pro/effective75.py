"""Per-responder prices. All wagers here exclude the separate ante tranche."""


def contestable(wagers, limit):
    """Gross chips already in layers reachable by a player with this capacity."""
    return sum(x if x < limit else limit for x in wagers.values())


def facing_for(facing, high, ceiling, before, limit):
    """Project the latest street increase and the pot just before it.

    high and ceiling are street totals. limit includes prior streets.
    If an earlier increase already covered this seat, none of the latest
    increase reaches it. Other players may still contest the side pot.
    """
    if not facing or high <= ceiling:
        return facing
    increase, pot, aggressor = facing
    delta = increase - (high - ceiling)
    if delta < 0 and before is not None:
        pot = contestable(before, limit)
    return max(0, delta), pot, aggressor


def initial_wagers(ledger, street, initial):
    """Rebuild the observed price from verified increments, including refunds.

    Record pre-increase wagers separately: later callers can change today's
    pot but never the pot at the time of that raise.
    """
    wagers = dict.fromkeys(ledger.dealt, 0)
    posted = wagers.copy()
    facing = before = None
    high = raises = callers = 0
    for event in ledger.entries:
        if event.kind == "ante":
            continue
        seat = event.seat
        delta = -event.amount if event.kind == "refund" else event.amount
        if event.street == street:
            posted[seat] += delta
            target = posted[seat]
            if event.kind == "blind":
                high = max(high, target)
            elif event.kind == "wager":
                if target > high:
                    before = wagers.copy()
                    facing = (target - high, sum(before.values()), seat)
                    high = target
                    raises += 1
                    callers = 0
                else:
                    callers += 1
        wagers[seat] += delta
    if high != initial["high"] or posted != initial["committed"]:
        raise ValueError("Street price disagrees with the verified ledger")
    initial.update(raises=raises, callers=callers, facing=facing, facing_wagers=before)
    return wagers
