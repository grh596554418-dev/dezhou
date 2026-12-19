"""Preflop shove response sensitivity and opt-in self-play experiment hooks."""
from .quality125 import identity, spots
from .counter126 import evaluate, moves

FACTORS = (.8,1.,1.25)
SIZES = ("baseline","narrow","wide")


def settings(raw):
    """Freeze the requested experiment. Later axes require their own module."""
    if raw is None:
        return {}
    if not isinstance(raw,dict):
        raise ValueError("Expected a mapping of experiment switches")
    result = {}
    for key,value in raw.items():
        if key in ("range_power","squid_odds","jam_odds"):
            if type(value) not in (int,float) or value not in FACTORS:
                raise ValueError("Unsupported response experiment")
            if value!=1:
                result[key]=float(value)
        elif key in ("preflop","postflop","river"):
            if value not in SIZES:
                raise ValueError("Unsupported size experiment")
            if value!="baseline":
                result[key]=value
        else:
            raise ValueError("Unknown experiment axis")
    return result


def tilt(mix,factor):
    """Adjust continue/fold odds, preserving the ratio of calls to raises."""
    fold,call,raise_p = mix
    z = fold+factor*(call+raise_p)
    return fold/z,factor*call/z,factor*raise_p/z


def collect(report, choose, *, limit, evidence, priority=None):
    if type(limit) is not int or limit<1:
        raise ValueError("Expected a positive case limit")
    cases,failed = [],[]
    stream = spots(report)
    if priority is not None:
        stream = sorted(stream,key=lambda s:not priority(s))
    for s in stream:
        try:
            case = choose(s)
            if case is not None:
                cases.append(dict(identity(s),**case))
        except (ValueError,ArithmeticError) as err:
            failed.append(dict(identity(s),reason=str(err)))
        if len(cases)+len(failed)>=limit:
            break
    return dict(status="partial" if failed else "ok" if cases else "no_cases",
                cases=cases,failed=failed,evidence=evidence)


def analyze(report,*,draws=32,limit=3,seed=126):
    def one(s):
        if s["street"]!="preflop":
            return
        jam = ("ALL_IN",s["row"]["ceiling"])
        if jam not in moves(s):
            return
        # A short all-in call is not a shove. Determine the live street high
        # from the public prefix, even when the last bettor has since folded.
        high = max([s["bb"]]+[e["target"] for e in s["history"]])
        if jam[1]<=high:
            return
        options = list(dict.fromkeys([s["actual"],jam,("FOLD",0) if s["row"]["due"] else ("CHECK",high)]))
        curves = []
        for factor in FACTORS:
            r = evaluate(s,draws=draws,seed=seed,candidates=options,odds=factor)
            item = next(x for x in r["rows"] if tuple(x["move"])==jam)
            reference=next(x for x in r["rows"] if tuple(x["move"])!=jam)
            residual=max(0.,1-item["all_fold"]-item["one_call"]-item["multi_call"])
            curves.append(dict(item,odds=factor,ess=r["ess"],existing_only=residual,comparison=reference))
        return dict(shove=list(jam),scenarios=curves)
    def shoved(s):
        kind,target = s["actual"]
        return (s["street"]=="preflop" and kind=="ALL_IN" and
                target>max([s["bb"]]+[e["target"] for e in s["history"]]))
    return collect(report,one,limit=limit,priority=shoved,evidence=dict(seed=seed,draws=draws,axis="jam_odds",
        factors=list(FACTORS),scope="Same cards and draws. Opponent continuation sensitivity, not observed frequencies."))
