"""One extra legal root size, chosen from public chip boundaries before dealing."""


def expand(plan, rule, initial, hero):
    """Keep all existing candidates and add at most one missing boundary.

    Compare street totals, not whole-hand contributions. A shorter player's
    cap is especially useful when another opponent can still call above it.
    If there are several boundaries, prefer the largest uncovered distance
    in chips from the current high and the existing aggressive options.
    """
    if rule is None or not plan.get("targets") or "sizing106" in plan:
        return plan
    lo,hi,step = rule["min_amount"],rule["max_amount"],rule["step"]
    high = initial["high"]
    paid,behind = initial["committed"],initial["remaining"]
    top = paid[hero]+behind[hero]
    caps = {paid[s]+behind[s] for s in initial["active"]-{hero} if behind[s]>0}
    if not caps:
        return plan
    targets = plan["targets"]
    ceiling = min(top,max(caps))
    missing = [c for c in caps if lo<=c<=hi and c<ceiling and
               (c-lo)%step==0 and c not in targets]
    if missing:
        anchors = [high,*targets,ceiling]
        choice = max(missing,key=lambda c:(min(abs(c-a) for a in anchors),-c))
        reason = "short_stack_cap"
    elif (rule["action_type"]=="RAISE" and initial["raises"] and paid[hero]<high
          and high<lo<=min(hi,ceiling) and min(targets)-high>=2*(lo-high)):
        # Opening bets and forced blinds do not by themselves trigger expansion.
        choice,reason = lo,"minimum_raise"
    else:
        return plan
    return dict(plan, targets=sorted([*targets,choice]),
                sizing106=dict(original=list(targets),added=choice,reason=reason,
                               high=high,minimum=lo,step=step,matchable_to=ceiling))
