"""Read-only audit of closed calls against all-in opponents, in chip units."""
from math import fsum


def closed(initial, hero, choices):
    """No player may face another decision, including on later streets."""
    if initial["pending"] != {hero} or sorted(a for a,t in choices) != ["CALL","FOLD"]:
        return False
    opponents = initial["active"] - {hero}
    high, paid, left = initial["high"], initial["committed"], initial["remaining"]
    if not any(paid[s] == high and left[s] == 0 for s in opponents):
        return False
    target = next(t for a,t in choices if a == "CALL")
    return (paid[hero] < target <= high and
            sum(left[s] > 0 for s in opponents) + (target-paid[hero] < left[hero]) <= 1)


def capture(hero, pots, fees, cost, refund):
    """Observe the actual settled call once. Unmatched chips are already removed."""
    layers = [dict(gross=p.gross, rake=f, eligible=hero in p.eligible)
              for p,f in zip(pots,fees,strict=True)]
    gross = sum(p["gross"] for p in layers if p["eligible"])
    rake = sum(p["rake"] for p in layers if p["eligible"])
    return dict(cost=cost, uncalled_return=refund, layers=layers,
                contestable_gross=gross, contestable_rake=rake, contestable_net=gross-rake)


def report(geometry, rows, *, baseline=None, samples=0, exact=None):
    """Use fold-relative EV as published. Never reapply fees or squid transfers."""
    if not geometry or any(r["total_ev"] is None for r in rows):
        return {}
    call = next(i for i,r in enumerate(rows) if r["action"] == "CALL")
    fold = 1-call
    row = rows[call]
    chip, squid, delta = row["chip_ev"], row["squid_ev"], row["total_ev"]
    net, cost = geometry["contestable_net"], geometry["cost"]
    # Net payout fraction (including odd chips) is not outright win probability.
    audit = dict(**geometry, reference="FOLD", chip_delta=chip, squid_delta=squid,
                 total_delta=delta, expected_net_payout=chip+cost,
                 expected_net_share=(chip+cost)/net, chip_break_even_share=cost/net,
                 samples=samples, diagnostic_only=True)
    if exact is not None:
        audit.update(method="conditional_enumeration", outcomes=dict(exact["outcomes"]),
                     enumerated_combos=exact["enumerated_combos"])
    else:
        audit.update(method="paired_rollout", groups=baseline.get("sampling",{}).get("groups"))
        if samples > 1:
            margin = row["mc95"]
            audit.update(mc95_interval=[delta-margin,delta+margin],
                         sampling_overlaps_fold=abs(delta) <= margin)
        dual = baseline.get("solution",{}).get("dual")
        matrix = baseline["payoff"]
        gaps = [a-b for a,b in zip(matrix[call],matrix[fold],strict=True)]
        # The dual distribution is a worst-case mixture, not empirical frequency.
        weights = dual if dual is not None else [None]*len(gaps)
        audit.update(scenarios=[dict(column=list(label),delta=g,dual_weight=w)
                                for label,g,w in zip(baseline["columns"],gaps,weights,strict=True)],
                     scenario_bounds=[min(gaps),max(gaps)],
                     scenario_crosses_fold=min(gaps) < 0 < max(gaps))
        if dual is not None:
            audit["dual_delta"] = fsum(g*w for g,w in zip(gaps,dual,strict=True))
    return {"call107":audit}
