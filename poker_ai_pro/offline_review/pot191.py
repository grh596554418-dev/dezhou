"""The displayed pot has its own digits. Never present an inferred sum as observed."""
def current_total(original, view):
    if not original.get("money_conflict"):
        return view
    total = original["table"]["pot.total"]
    raw = total.get("raw") or {}
    number = total.get("value")
    if (total.get("status") != "known" or total.get("source") != "frame"
            or total.get("frame") != original["frame"] or total.get("evidence") != original["frame"]
            or type(number) is not int or number < 0 or raw.get("value") != number
            or total.get("held") or not .78 <= raw.get("confidence",0) <= 1
            or "conflict" in raw.get("reason","")):
        return view
    item = dict(total,source="pot191")
    return dict(view,table={**view["table"],"pot.total":item})

