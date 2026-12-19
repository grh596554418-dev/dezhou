"""Audit a single closing decision across two consecutive replay frames.

Never replace a frame's recorded pot or wagers. The post-collection amount
belongs to the next street and is separately checked at settlement.
"""

from .history.reviewed import PLAYER_SEATS, STREETS


BASES = {"collection_call93", "collection_check93"}
LENGTHS = dict(zip(STREETS, (0, 3, 4, 5)))


def _money(row):
    pot, collected = row.get("pot"), row.get("collected")
    wagers = row.get("contributions")
    if (not isinstance(wagers, (list, tuple)) or len(wagers) != 9
            or any(type(v) is not int or v < 0 for v in (pot, collected, *wagers))
            or pot != collected + sum(wagers)):
        return False
    shown = row.get("pot_display_candidate", pot)
    return type(shown) is int and shown == pot


def _ledger(events, dealt, street):
    """Replay wager increments so equal aggregate pots cannot hide a seat swap."""
    wagers = [0]*9
    active = set(dealt)
    prior = None
    paid = 0
    for event in events:
        seat, amount, kind = event["seat"], event["amount"], event["kind"]
        if type(seat) is not int or seat not in active or type(amount) is not int or amount < 0:
            return None
        if event["street"] != prior:
            wagers = [0]*9
            prior = event["street"]
        if kind == "fold":
            active.remove(seat)
        delta = amount - wagers[seat-1] if kind == "raise" else amount
        if delta < 0:
            return None
        wagers[seat-1] += delta
        paid += delta
    if prior != street or len(active) < 2:
        return None
    return tuple(wagers), active, paid


def _boundary(rows, route, dealt, dealer, unit, before, after):
    street, following = before["street"], after["street"]
    if (street not in STREETS[:-1] or following != STREETS[STREETS.index(street)+1]
            or any(type(row.get(key)) is not int or row[key] < 0
                   for row in (before, after) for key in ("frame", "capture_ns"))
            or after["frame"] != before["frame"] + 1
            or not 0 < after["capture_ns"]-before["capture_ns"] < 2_000_000_000
            or not _money(before) or not _money(after) or any(after["contributions"])
            or any(row.get("occlusion_start") is not None or row.get("departed_contributions")
                   or row.get("recovered_wagers") or row.get("showdown_seats")
                   or row.get("gap") or row.get("blocked_reason")
                   or row.get("dealt") is not None and set(row["dealt"]) != set(dealt)
                   for row in (before, after))):
        return None
    for row in (before, after):
        if (not isinstance(row.get("board"), (list, tuple))
                or len(row["board"]) != LENGTHS[row["street"]]
                or any(not isinstance(row.get(key), (list, tuple)) or len(row[key]) != 9
                       for key in ("stack_candidates", "action_labels"))):
            return None
    if tuple(after["board"][:len(before["board"])]) != tuple(before["board"]):
        return None
    # The boundary must be free of other actions, including unresolved labels.
    if any(event["frame"] == after["frame"] for event in route["actions"]):
        return None
    prefix = [event for event in route["actions"] if event["frame"] <= before["frame"]]
    if len(prefix) < 2:
        return None
    opening = next((row for row in rows if row["frame"] == prefix[0]["frame"]), None)
    ledger = _ledger(prefix, dealt, street)
    if not ledger or not opening or not _money(opening):
        return None
    wagers, active, paid = ledger
    if (wagers != tuple(before["contributions"]) or paid + opening["collected"] != before["pot"]
            or opening["pot"] != opening["collected"] + 3*unit):
        return None
    from .archive93 import lone_pending
    seat = lone_pending(rows, route, dealt, dealer, unit, before["frame"])
    if type(seat) is not int or seat not in active:
        return None
    high = max(wagers)
    delta = high - wagers[seat-1]
    if (after["collected"] != before["pot"] + delta
            or any(wagers[s-1] != high for s in active - {seat})):
        return None
    for s in dealt:
        old, new = (row["stack_candidates"][s-1] for row in (before, after))
        if (type(old) is not int or type(new) is not int or old < 0 or new < 0
                or (s in active and new == 0) or old-new != (delta if s == seat else 0)):
            return None
        left, right = (row["action_labels"][s-1] for row in (before, after))
        if (right and right != left) or (s in active and left in ("fold", "allin", "all_in")):
            return None
    kind = "call" if delta else "check"
    return dict(frame=after["frame"], street=street, seat=seat, kind=kind, amount=delta,
                street_total=high, basis=f"collection_{kind}93", prior_money_frame=before["frame"],
                money_frame=after["frame"], pot_before=before["pot"], collected_after=after["collected"],
                stack_before=before["stack_candidates"][seat-1], stack_after=after["stack_candidates"][seat-1])


def close_streets(rows, route, dealt, dealer, unit):
    """Preserve the original observations and route, including unresolved ties."""
    if (not route.get("actions") or route.get("unordered_frames") != []
            or type(unit) is not int or unit not in (2, 3)
            or dealer not in dealt or not set(dealt) <= PLAYER_SEATS or len(set(dealt)) != len(dealt)):
        return route
    updated = route
    for before, after in zip(rows, rows[1:]):
        if before["street"] == after["street"]:
            continue
        event = _boundary(rows, updated, dealt, dealer, unit, before, after)
        if event:
            ordered = sorted([*updated["actions"], event], key=lambda e: e["frame"])
            updated = dict(updated, actions=ordered)
    return updated


def checked_boundaries(rows, route, dealt, dealer, unit):
    """Re-prove each proposed collection independently before accepting a settlement."""
    actions = route["actions"]
    marked = [e for e in actions if e.get("basis") in BASES]
    if not marked:
        return {}
    # The earlier boundary alone is insufficient. Reject a changed later
    # debit or newly missing frame even if the closing pot still matches.
    from .archive93 import _replay
    try:
        _replay(rows, route, dealt, dealer, unit, rows[-1]["frame"])
        if any(a["frame"] + 1 != b["frame"] or not 0 < b["capture_ns"]-a["capture_ns"] < 2_000_000_000
               for a, b in zip(rows, rows[1:])):
            return None
    except (AttributeError, KeyError, TypeError, IndexError, ValueError):
        return None
    stripped = dict(route, actions=[e for e in actions if e.get("basis") not in BASES])
    rebuilt = close_streets(rows, stripped, dealt, dealer, unit)
    if rebuilt["actions"] != actions or len({e["street"] for e in marked}) != len(marked):
        return None
    return {e["street"]: dict(e, index=i) for i, e in enumerate(actions, 1) if e.get("basis") in BASES}
