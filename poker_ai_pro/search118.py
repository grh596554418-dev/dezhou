"""Bounded common-deal search over simulation policies only. No engine writes."""
from math import fsum
from pathlib import Path

from . import batch115,duel116
from .bots113 import parameters

TRAIN = (("nit","tag"), ("lag",), ("station",))


def candidates():
    return [parameters(),parameters(tightness=.055,aggression=.76,bluff=.035,pursuit=.20),
            parameters(tightness=-.04,aggression=.72,bluff=.09,pursuit=.34)]


def groups(seed,hands,recipe,lineups,*,squid,workers,bb,max_hands):
    rows = []
    for i,others in enumerate(lineups):
        pair = duel116.compare(seed+i*hands,hands,left=recipe,right="balanced",
                               others=others,squid=squid,workers=workers,bb=bb,max_hands=max_hands)
        rows.append({k:pair[k] for k in ("seed","units","complete","incomplete","hands",
                                         "others","mean_bb","se","ci95","rules")})
    return rows


def assess(rows):
    # A truncated match cannot improve a candidate by dropping adverse seeds.
    if any(r["incomplete"] or r["complete"]!=r["units"] for r in rows):
        return dict(mean_bb=None,worst_bb=None,score=None)
    means = [r["mean_bb"] for r in rows]
    average = fsum(means)/len(means)
    return dict(mean_bb=average,worst_bb=min(means),score=(average+min(means))/2)


def winner(trials):
    viable = [i for i,t in enumerate(trials) if t["score"] is not None]
    return max(viable,key=lambda i:trials[i]["score"],default=0)


def reserve(ledger,role,start,stop,identity):
    """Immutable local reservations. A concurrent publisher must rescan.

    Training can reuse training. A holdout can only be replayed for the
    identical frozen report and the identical interval. Failed jobs retain
    their reservations to avoid reusing a partially observed sample.
    """
    folder = Path(ledger) if ledger is not None else batch115.home()/"holdout119"
    folder.mkdir(exist_ok=True,parents=True)
    entry = dict(role=role,start=start,stop=stop,identity=identity)
    index = 0
    while True:
        path = folder/f"reservation-{index:09d}.json"
        if path.exists():
            old = batch115.read(path)
            if old==entry:
                return
            if (role=="holdout" or old["role"]=="holdout") and start<old["stop"] and old["start"]<stop:
                raise ValueError("Reserved seeds overlap a different holdout or earlier training")
            index += 1
            continue
        try:
            batch115.publish(path,entry)
            return
        except FileExistsError:
            continue


def search(seed,hands,*,squid=False,workers=1,bb=6,max_hands=128,ledger=None):
    """hands counts pairs *per lineup*. Identical deals for all candidates."""
    batch115.configuration(seed,hands,squid,None,bb,None,max_hands,1)
    batch115.integer("workers",workers)
    reserve(ledger,"train",seed,seed+len(TRAIN)*hands,None)
    trials = []
    for recipe in candidates():
        rows = groups(seed,hands,recipe,TRAIN,squid=squid,workers=workers,bb=bb,max_hands=max_hands)
        trials.append(dict(recipe=recipe,groups=rows,**assess(rows)))
    index = winner(trials)
    data = dict(schema=118,seed=seed,hands=hands,squid=squid,bb=bb,max_hands=max_hands,
                stop_seed=seed+len(TRAIN)*hands,trials=trials,selected=index,
                candidate=dict(trials[index]["recipe"]),baseline="balanced",
                score_rule="half mean plus half worst group gap, BB per paired unit",
                training_complete=all(t["score"] is not None for t in trials),
                simulation_only=True)
    return dict(data,digest=batch115._digest(data))
