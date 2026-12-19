"""Separate chip and squid incentives, with opt-in late-round response stress."""
from random import Random

from .base73 import digest
from .counter126 import evaluate, sample, value
from .engine121 import policy, snapshot
from .hand112 import play
from .jam127 import FACTORS,collect
from .table111 import SEATS


def pressure(holders,seat,factor):
    """Only players still seeking one of the last two awards are stressed."""
    return factor if len(holders) in (6,7) and seat not in holders else 1.


class _Boundary(Exception):
    pass


def _view(s):
    # Recover the exact public boundary without passing a deal to the solver.
    # Stop before any alternative or later street. Opponent placeholders are
    # never visible to the acting seat.
    def prefix(v):
        if len(v.history)==s["index"]:
            if digest(snapshot(v,s["holders"])["input_snapshot"])!=s["row"]["input_sha256"]:
                raise ValueError("Unverified late-round prefix")
            raise _Boundary(v)
        e=s["history"][len(v.history)]
        return e["kind"],e["target"]
    try:
        play(sample(s,Random(131)),prefix,stacks=dict(zip(SEATS,s["stacks"],strict=True)))
    except _Boundary as found:
        return found.args[0]
    raise ValueError("No decision at prefix")


def review(s,draws,seed):
    if s["holders"] is None:
        return
    held,hero = set(s["holders"]),s["seat"]
    left = 8-len(held)
    base = value(held,(),hero)
    peer = min(set(SEATS)-held-{hero})
    q = evaluate(s,draws=draws,seed=seed)
    chip_best = max(q["rows"],key=lambda x:x["chip_delta_bb"])
    scenarios = []
    if left<=2:
        v = _view(s)
        for factor in FACTORS:
            log=[]
            act = policy(holders=held,experiment=dict(squid_odds=factor),seed=seed,
                         samples=draws,log=log)(v)
            data=log[0]
            scenarios.append(dict(factor=factor,move=list(act),samples=data["samples"],
                                  adjustments=data.get("experiment_adjustments",0),
                                  total_bb=data["total_ev"]/v.bb,verification=data["verification"]))
    return dict(remaining=left,hero_holds=hero in held,ess=q["ess"],rows=q["rows"],
                neutral_transfer_bb=base,hero_award_delta_bb=value(held,(hero,),hero)-base,
                rival_award_delta_bb=value(held,(peer,),hero)-base,
                chip_best=chip_best["move"],total_best=q["best"],
                chip_best_trails_bb=max(x["delta_bb"] for x in q["rows"])-chip_best["delta_bb"],
                scenarios=scenarios)


def analyze(report,*,draws=32,limit=3,seed=126):
    return collect(report,lambda s:review(s,draws,seed),
                   priority=lambda s:len(s["holders"] or ())>=6,
                   limit=limit,evidence=dict(axis="squid_odds",seed=seed,draws=draws,
                   scope="Equal future award rates. Independent action contrasts in BB. "
                         "Last two awards also use three verified engine response stresses, "
                         "with one shared fixed pilot seed. No new payment rules."))
