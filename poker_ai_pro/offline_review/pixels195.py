"""Join the unique chip pattern to the display copy, never the action stream."""
def overlay(original, view):
    amounts = original["display195"]
    total, collected = (original["table"][k] for k in ("pot.total", "pot.collected"))
    if (original.get("money_conflict") or len(amounts) != 9
            or any(type(n) is not int or n < 0 for n in amounts)
            or any(p.get("status") != "known" or p.get("frame") != original["frame"]
                   or type(p["value"]) is not int or p["value"] < 0 for p in (total,collected))
            or not sum(amounts) or sum(amounts)+collected["value"] != total["value"]):
        return view
    rows = []
    for src, dst, n in zip(original["seats"],view["seats"],amounts):
        bet = src["bet"]
        if bet.get("frame") != original["frame"] or bet.get("prior_contribution"):
            return view
        if bet.get("value") is not None:
            if bet["value"] != n:
                return view
        if bet.get("value") is not None and bet.get("source","frame")=="frame":
            rows.append(dst)
        else:
            rows.append(dict(dst,bet=dict(status="known",source="pixels195",value=n)))
    return dict(view,seats=rows)

