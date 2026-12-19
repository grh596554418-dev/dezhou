"""Presentation-only isolated chip digits, without promoting them to the ledger."""
def partial(original, view, pending):
    table = original["table"]
    frame = original["frame"]
    stamp = original["capture_ns"]
    boundary = original["boundary"]
    pair = [table[k] for k in ("pot.total", "pot.collected")]
    if (original.get("money_conflict") or not all(boundary[2:])
            or any(it.get("status") != "known" or type(it["value"]) is not int
                   or it.get("frame") != frame or it["value"] < 0 for it in pair)):
        pending.clear()
        return view
    available = pair[0]["value"] - pair[1]["value"]
    if available <= 0:
        pending.clear()
        return view
    digits = {}
    fixed = 0
    for row in original["seats"]:
        bet = row["bet"]
        if bet.get("status") == "known" and type(bet.get("value")) is int:
            fixed += bet["value"]
            continue
        candidate = bet.get("candidate") or {}
        n = candidate.get("value")
        if (bet.get("frame") == frame and not bet.get("held") and not bet.get("prior_contribution")
                and bet.get("raw",{}).get("reason") == "seat_amount_unreconciled"
                and candidate.get("reason") == "unreconciled_visible_digits"
                and .78 <= candidate.get("confidence",0) <= 1 and type(n) is int and n > 0):
            digits[row["seat"]] = n
    if not digits or fixed + sum(digits.values()) > available:
        pending.clear()
        return view
    next_pending = {}
    output = list(view["seats"])
    for seat, n in digits.items():
        key = (boundary, n, pair[1]["value"])
        prior = pending.get(seat)
        if (prior and prior[0] == key and prior[1] != frame
                and 0 < stamp - prior[2] < 1_000_000_000):
            row = output[seat-1]
            output[seat-1] = dict(row, bet=dict(value=n,status="known",source="digits189"))
        next_pending[seat] = key, frame, stamp
    pending.clear()
    pending.update(next_pending)
    return dict(view, seats=output)

