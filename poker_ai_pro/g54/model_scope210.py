"""Evidence labels only. Never enable an action or alter a range here."""


def describe(rows, used, responses=()):
    """Separate missing linkage, missing comparable samples and actual use.

    Rows are either the formal evaluator's per-seat diagnostics or the
    simulator's range audit. A database ID by itself is not personalization.
    """
    personal = set()
    for item in responses:
        if (item.get("personal_weight",0) and any(b.get("included") for b in item.get("action_uses",()))):
            personal.add(str(item["seat"]))
    seats = {}
    for seat, row in rows.items():
        key = str(seat)
        status = row.get("profile_status",row.get("status"))
        player = row.get("player_id")
        consumed = key in used
        if row.get("identity_issue") or status in ("IDENTITY_CONFLICT","PLAYER_ID_NOT_FOUND"):
            reason = "identity_conflict"
        elif type(player) is not int or player <= 0:
            reason = "identity_missing"
        elif status in ("PROFILE_PARSE_ERROR","LOOKUP_ERROR","PROFILE_DISABLED_FOR_COMPARISON"):
            reason = "profile_unavailable"
        elif consumed and (status == "USED" or row.get("opportunities") or row.get("show_samples")
                           or row.get("calibrated_models") or key in personal):
            reason = "personal_evidence"
        elif status == "TRANSMITTED_NOT_USED":
            reason = "not_used"
        else:
            reason = "no_comparable_samples"
        mode = ("not_run" if not consumed else
                "personal" if reason == "personal_evidence" else "generic")
        seats[key] = dict(mode=mode,reason=reason)
    generic = sum(v["mode"] == "generic" for v in seats.values())
    specific = sum(v["mode"] == "personal" for v in seats.values())
    level = ("mixed" if specific and generic else "personal" if specific else
             "generic" if generic else "not_run")
    text = {"mixed":"部分对手使用通用模型", "personal":"已使用对手历史",
            "generic":"通用模型，未使用个人历史", "not_run":"未运行对手范围模型"}[level]
    return dict(scope=level,seats=seats,generic=generic,personal=specific,summary=text)


def simulation(result):
    rows = result.get("ranges") or {}
    return describe(rows, {str(s) for s in rows}, (result.get("history_responses") or {}).values())
