"""Read-only decision audit for training121 reports, independent of realized wins."""
from collections import Counter, defaultdict
from math import isclose, isfinite

from .pf_ranges import hand_class

VISIBLE = dict(preflop=0,flop=3,turn=4,river=5)


def spots(report):
    """Extract only public decision prefixes and the acting player's cards."""
    for unit in report["units"]:
        seat = unit["seat"]
        for game in unit["games"]:
            events = game["events"]
            own = [i for i,e in enumerate(events) if e["seat"]==seat]
            for index,row in zip(own,game["log"],strict=True):
                e = events[index]
                if (row["status"]!="ready" or row["verification"]!="verified"
                        or (row["seat"],row["decision_index"],row["street"],row["action"],row["target"])
                        != (seat,index,e["street"],e["kind"],e["target"])
                        or tuple(row.get("holders") or ())!=tuple(game.get("holders") or ())):
                    raise ValueError("Unverified or misaligned training decision")
                bb = row["bb"]
                values = row["actions"]
                if bb not in (4,6) or any(not isfinite(a["total_ev"]) or not isclose(
                        a["total_ev"],a["chip_ev"]+a["squid_ev"],abs_tol=1e-6) for a in values):
                    raise ValueError("Inconsistent candidate EV")
                selected = [a for a in values if a["action"]==e["kind"] and
                            (e["kind"]=="FOLD" or a["target"]==e["target"])]
                if len(selected)!=1 or not isclose(selected[0]["total_ev"],row["total_ev"],abs_tol=1e-6):
                    raise ValueError("Recorded action was not in the EV table")
                yield dict(seed=unit["seed"],recipe=unit["recipe"],hand=game["hand"],
                           seat=seat,position=e["position"],index=index,street=e["street"],
                           button=game["button"],bb=bb,hero_cards=tuple(game["hero_cards"]),
                           board=tuple(game["board"][:VISIBLE[e["street"]]]),
                           holders=game.get("holders"),history=events[:index],
                           stacks=tuple(unit.get("stacks") or [100*bb]*9),
                           actual=(e["kind"],e["target"]),row=row)


def identity(s):
    return {k:s[k] for k in ("seed","recipe","hand","seat","index","street","position","actual")}


def analyze(report):
    groups = defaultdict(Counter)
    flags = []
    count = 0
    for s in spots(report):
        count += 1
        row = s["row"]
        stability = row.get("stability110") or {}
        sample = stability.get("sampling",{})
        model = stability.get("model") or {}
        neutral = max(row["actions"],key=lambda a:a["total_ev"])
        gap = (neutral["total_ev"]-row["total_ev"])/s["bb"]
        if "neutral_gap" in stability and abs(stability["neutral_gap"]-gap*s["bb"])>1e-6:
            raise ValueError("Neutral opportunity loss does not reconcile")
        reasons = []
        if sample.get("status") in ("overlap","no_variation","unavailable","inconsistent",None):
            reasons.append("sampling_unresolved")
        if sample.get("status")=="behind":
            reasons.append("neutral_loss_supported")
        if gap*s["bb"]>1e-8:
            reasons.append("neutral_tradeoff")
        if model.get("disagreement"):
            reasons.append("scenario_split")
        if reasons:
            flags.append(dict(identity(s),reasons=reasons,neutral_gap_bb=gap,
                              neutral=[neutral["action"],neutral["target"]],
                              samples=row["samples"],sample_status=sample.get("status"),
                              model_worst=model.get("worst"),digest=row["input_sha256"]))
        for key in (("recipe",s["recipe"]),("position",s["position"]),("street",s["street"]),
                    ("action",s["actual"][0]),("hand_class",hand_class(s["hero_cards"])),
                    ("precision",row["precision"])):
            g = groups[key]
            g.update(reasons)
            g["n"]+=1
            g["gap"]+=gap
            g["samples"]+=row["samples"]
    flags.sort(key=lambda f:("neutral_loss_supported" not in f["reasons"],-f["neutral_gap_bb"]))
    return dict(decisions=count,flags=flags,groups=[
        dict(axis=k,value=v,mean_neutral_gap_bb=g.pop("gap")/g["n"],**g)
        for (k,v),g in sorted(groups.items())],
        scope="Neutral EV tradeoffs and model sensitivity, not realized loss or a verdict on strategy.")
