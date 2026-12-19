"""Extra display check for a chip overlay contradicting the last confirmed street."""
from .display187 import POT


def check_overlay(history, view):
    """Require a second observation for an implausible single-frame chip move.

    The normal stabilizer already checks primary reads. Only a display195
    supplement can skip that check. Never feed this filter back to it.
    """
    previous = getattr(history, "pending203", {})
    history.pending203 = pending = {}
    boundary = tuple(view.get("boundary") or ())
    stamp, frame = view.get("capture_ns"), view.get("frame")
    if (not view.get("display195") or len(boundary) != 4 or not all(boundary[2:])
            or history.hand != boundary[:3] or history.street != boundary[3]
            or history.independent_until is not None or history.candidate or history.settled
            or not frame or stamp != history.stamp or type(stamp) is not int):
        return

    pot = history.saved.get(POT)
    total = view["table"]["pot.total"]
    same_pot = (pot and total.get("status") == "known" and not total.get("held")
                and total.get("frame") == frame and pot.text == f"总底池 {total['value']}")
    guarded = None
    for index, row in enumerate(view["seats"]):
        bet = row["bet"]
        if bet.get("source") != "pixels195":
            continue
        key = row["seat"], "bet"
        old, n = history.saved.get(key), bet["value"]
        if not old or not old.text.isdigit() or not old.stamp < stamp < old.until:
            continue
        before = int(old.text)
        # A normal increase with a changing pot stays immediate. If the same
        # total was observed with the old wager, an apparent redistribution
        # between seats needs an independent second read.
        if n == before or n > before and not (same_pot and pot.stamp == old.stamp):
            continue
        prior = previous.get(key)
        if (prior and prior[0] is old and prior[1] == n
                and prior[2] != frame and prior[3] < stamp):
            continue
        pending[key] = (old,n,frame,stamp)
        if guarded is None:
            guarded = list(view["seats"])
        guarded[index] = dict(row,bet={"status":"unknown","value":None})
    if guarded is not None:
        # Only the overlay's isolated UI copy is modified. History will
        # render the grey confirmed text at its original absolute deadline.
        view["seats"] = guarded
