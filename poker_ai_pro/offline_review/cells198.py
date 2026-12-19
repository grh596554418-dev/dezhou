"""Cell-scoped renewal of direct readings. UI only, never used for action state."""


def fresh(stable, v):
    return (v and v.get("state_status") in ("ok", "amount_unconfirmed")
            and not v.get("money_conflict") and stable.boundary == tuple(v["boundary"])
            and v["frame"] != stable.frame and stable.capture_ns is not None
            and stable.capture_ns < v["capture_ns"] < stable.valid_until_ns)


def direct(item, frame):
    return (item and item.get("status")=="known" and item.get("source")=="frame"
            and item.get("evidence")==frame and not item.get("held")
            and not item.get("prior_contribution") and type(item.get("value")) is int
            and item["value"] >= 0)


def renewed(stable, v):
    if not fresh(stable, v):
        return ()
    keep = []
    for key in stable.withdrawn:
        if isinstance(key,tuple):
            seat, kind = key
            if kind not in ("bet","stack"):
                continue
            item = v["seats"][seat-1][kind]
        elif key in ("pot.total","pot.collected"):
            item = v["table"][key]
        else:
            continue
        old = stable.accepted.get(key)
        if (direct(old,stable.frame) and direct(item,v["frame"])
                and old["value"] == item["value"]):
            keep.append(key)
    return keep


def debit(stable, v):
    """Corroborate a pot change with one exactly matching stack debit."""
    if not fresh(stable, v):
        return ()
    amounts = v["display195"]
    table = v["table"]
    old = stable.accepted
    pots = ("pot.total","pot.collected")
    if (len(amounts)!=9 or not all(type(n) is int and n>=0 for n in amounts)
            or not all(direct(table[k],v["frame"]) and direct(old.get(k),stable.frame) for k in pots)
            or table["pot.collected"]["value"] != old["pot.collected"]["value"]
            or table["pot.total"]["value"] != sum(amounts)+table["pot.collected"]["value"]):
        return ()
    delta = table["pot.total"]["value"] - old["pot.total"]["value"]
    if delta <= 0:
        return ()
    changes = []
    for seat, n in enumerate(amounts,1):
        bet = old.get((seat,"bet"))
        if not direct(bet,stable.frame):
            return ()
        if bet["value"]!=n:
            changes.append((seat,n-bet["value"]))
    if len(changes)!=1 or changes[0][1]!=delta:
        return ()
    seat=changes[0][0]
    stack = v["seats"][seat-1]["stack"]
    prev=old.get((seat,"stack"))
    if direct(stack,v["frame"]) and direct(prev,stable.frame) and prev["value"]-stack["value"]==delta:
        return ("pot.total",(seat,"stack"))
    return ()

