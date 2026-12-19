"""Offline calibration of public action probabilities with no result-card access."""
from math import fsum, isfinite, log
from random import Random

from .counter126 import category, probability, sample, weights
from .hand112 import play
from .jam127 import FACTORS
from .quality125 import spots, identity
from .table111 import SEATS


def reweight(mapping,power):
    """Temper the formal physical-combo weights, preserving support and order."""
    if power not in FACTORS or not mapping:
        raise ValueError("Unknown likelihood power or empty support")
    top = max(mapping.values())
    if not isfinite(top) or top<=0 or any(not 0<=v<=top for v in mapping.values()):
        raise ValueError("Invalid likelihood mass")
    return {k:(v/top)**power for k,v in mapping.items()}


def integral_reweight(mapping,power):
    """Integer tickets for the joint blocker sampler, preserving exact zeros.

    A Hold'em support has at most 1326 combos. 1326 * 2**40 < 2**53, so
    even the engine's floating-point cumulative sums remain exact integers.
    """
    if (type(power) not in (int,float) or power not in FACTORS or not mapping
            or len(mapping)>1326 or any(type(v) is not int or v<0 for v in mapping.values())
            or not any(mapping.values())):
        raise ValueError("Expected nonnegative integer combo counts with positive support")
    if power==1:
        return dict(mapping)
    relative = reweight(mapping,power)
    return {k:max(1,round(relative[k]*(1<<40))) if v else 0 for k,v in mapping.items()}


class _Reached(Exception):
    pass


def _predict(s,prefix,draws,seed):
    # Stop BEFORE the next action. Its class and all subsequent events are
    # absent from this interface. Hero's already observed cards are blockers.
    rng = Random(f"ranges128/{seed}/{s['row']['input_sha256']}")
    logs,dist = [],[]
    for _ in range(draws):
        likelihood = 0.
        def policy(v):
            nonlocal likelihood
            i = len(v.history)
            if i==len(prefix):
                if v.street!=s["street"] or v.seat==s["seat"]:
                    raise ValueError("No same-street opponent response")
                logs.append(likelihood)
                dist.append(probability(v))
                raise _Reached
            e = prefix[i]
            if (e["seat"],e["street"],e["pot"])!=(v.seat,v.street,v.pot):
                raise ValueError("Unreplayable prefix")
            if v.seat!=s["seat"]:
                likelihood+=log(probability(v)[category(e)])
            return e["kind"],e["target"]
        try:
            play(sample(s,rng),policy,stacks=dict(zip(SEATS,s["stacks"],strict=True)))
        except _Reached:
            continue
        raise ValueError("Missing decision")
    for power in (0.,*FACTORS):
        w,ess = weights([x*power for x in logs])
        probs = [fsum(a*b for a,b in zip(w,values)) for values in zip(*dist)]
        yield dict(power=power,ess=ess,probabilities=probs)


def analyze(report,*,draws=32,limit=3,seed=126):
    if type(limit) is not int or limit<1 or type(draws) is not int or draws<1:
        raise ValueError("Expected positive calibration limits")
    cases,failed = [],[]
    stream = spots(report)
    for u in report["units"]:
        for game in u["games"]:
            if len(cases)+len(failed)>=limit:
                break
            events = game["events"]
            for row in game["log"]:
                s = next(stream)
                i = s["index"]+1
                if i==len(events) or events[i]["street"]!=s["street"] or events[i]["seat"]==s["seat"]:
                    continue
                try:
                    predictions = list(_predict(s,events[:i],draws,seed))
                except (ValueError,ArithmeticError) as err:
                    failed.append(dict(identity(s),reason=str(err)))
                else:
                    observed = category(events[i])
                    for r in predictions:
                        p = r["probabilities"]
                        r.update(brier=fsum((v-int(j==observed))**2 for j,v in enumerate(p)),
                                 log_loss=-log(p[observed]))
                    cases.append(dict(identity(s),response_seat=events[i]["seat"],
                                      observed=observed,predictions=predictions))
                if len(cases)+len(failed)>=limit:
                    break
    scores = []
    if cases:
        for j,power in enumerate((0.,*FACTORS)):
            scores.append(dict(power=power,**{k:fsum(c["predictions"][j][k] for c in cases)/len(cases)
                                             for k in ("brier","log_loss")}))
    return dict(cases=cases,failed=failed,status="partial" if failed else "ok" if cases else "no_cases",
                evidence=dict(seed=seed,draws=draws,scores=scores,classes=["fold","passive","increase"],
                              axis="range_power",scope="First same-street reply, heuristic likelihood model. "
                              "Power 0 is the uniform reference. Not a holdout endorsement."))
