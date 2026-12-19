"""Table-only transition filters. No changes to observations or ledger state."""

def matching_canvas(panel, frame, timestamp):
    pending = getattr(panel, "_canonical197", None)
    panel._canonical197 = None
    if pending is not None:
        owner, stamp, canvas = pending
        if owner is frame and stamp == timestamp and canvas is not None:
            return canvas
    return frame


def dealing(raw):
    if raw.get("state_status") == "board_in_transition":
        return True
    if raw.get("state_status") not in ("key_field_unconfirmed","awaiting_confirmation"):
        return False
    board = [raw["table"][f"board.{k}"] for k in range(1,6)]
    faces = sum(item.get("status")=="known" and isinstance(item.get("value"),str)
                for item in board)
    # A covered card on a later street is not a new deal. Positive
    # independently verified wagers remain usable on a stable board.
    pot,base = (raw["table"][k] for k in ("pot.total","pot.collected"))
    active = all(type(i.get("value")) is int and i["status"]=="known" for i in (pot,base)) and pot["value"]>base["value"]
    if (faces == 0 and not raw["boundary"][2] and not raw["boundary"][3]
            and all(i.get("value") is False for i in board)
            and type(pot.get("value")) is int and pot["value"] == base.get("value")):
        return True
    return not active and faces in (1,2) and not raw["boundary"][3]



def matching_recovery(stable, raw):
    """An unchanged full money snapshot is a second read, even after a scan revocation."""
    stamp = raw.get("capture_ns")
    if (not raw or raw.get("state_status") != "ok" or raw.get("money_conflict")
            or stable.boundary != tuple(raw["boundary"]) or raw["frame"] == stable.frame
            or not stable.capture_ns or not stable.capture_ns < stamp < stable.valid_until_ns):
        return ()
    items = {k:raw["table"][k] for k in ("pot.total","pot.collected")}
    for row in raw["seats"]:
        for kind in ("bet","stack"):
            items[row["seat"],kind] = row[kind]
    if len(items)!=20:
        return ()
    for k,item in items.items():
        before = stable.accepted.get(k)
        if (not before or before.get("status")!="known" or item.get("status")!="known"
                or before.get("value")!=item.get("value") or type(item.get("value")) is not int
                or item.get("value")<0 or item.get("held") or item.get("prior_contribution")
                or item.get("source")!="frame" or item.get("evidence")!=raw["frame"]
                or before.get("source")!="frame" or before.get("evidence")!=stable.frame):
            return ()
    if items["pot.total"]["value"] != items["pot.collected"]["value"] + sum(
            items[i,"bet"]["value"] for i in range(1,10)):
        return ()
    return tuple(items)
