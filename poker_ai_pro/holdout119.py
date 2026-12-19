"""Single frozen candidate, disjoint deals and opponent pools. Offline only."""
from math import fsum,sqrt

from . import batch115,search118

HOLDOUT = (("bluffer",), ("trapper","short_stack"), ("loose_passive","squid"))
MIN_PAIRS = 90


def _check(training):
    body = dict(training)
    digest = body.pop("digest",None)
    if body.get("schema")!=118 or digest!=batch115._digest(body):
        raise ValueError("Changed training report")
    trials = body["trials"]
    index = search118.winner(trials)
    if ([t["recipe"] for t in trials]!=search118.candidates() or
            body["selected"]!=index or body["candidate"]!=trials[index]["recipe"] or
            body["stop_seed"]!=body["seed"]+len(search118.TRAIN)*body["hands"]):
        raise ValueError("Candidate does not match frozen search")
    for t in trials:
        if any(t[k]!=v for k,v in search118.assess(t["groups"]).items()):
            raise ValueError("Inconsistent training score")


def _decision(rows):
    gaps = [r["mean_bb"] for r in rows]
    reasons = []
    if any(r["incomplete"] for r in rows):
        reasons.append("incomplete_pairs")
    if any(r["complete"]<MIN_PAIRS for r in rows):
        reasons.append("insufficient_pairs")
    if any(g is not None and g<0 for g in gaps):
        reasons.append("negative_group")
    mean = None if None in gaps else fsum(gaps)/len(gaps)
    interval = None
    if mean is not None and all(r["se"] is not None for r in rows):
        # Three independent, equally weighted strata. The normal interval
        # describes paired simulation variability, not real-world performance.
        margin = 1.96*sqrt(fsum(r["se"]**2 for r in rows))/len(rows)
        interval = [mean-margin,mean+margin]
    if interval is None or interval[0]<=0:
        reasons.append("no_positive_lower_bound")
    return mean,interval,reasons


def evaluate(training,seed,hands,*,workers=1,max_hands=None,ledger=None):
    """Use a new contiguous range of seeds. Never reselect using holdout data."""
    _check(training)
    batch115.integer("seed",seed,0)
    batch115.integer("hands",hands)
    stop = seed+len(HOLDOUT)*hands
    if seed<training["stop_seed"] and training["seed"]<stop:
        raise ValueError("Training and holdout seed ranges overlap")
    if max_hands is not None and max_hands!=training["max_hands"]:
        raise ValueError("Keep the original round cutoff")
    batch115.integer("workers",workers)
    search118.reserve(ledger,"train",training["seed"],training["stop_seed"],None)
    search118.reserve(ledger,"holdout",seed,stop,training["digest"])
    recipe = dict(training["candidate"])
    rows = search118.groups(seed,hands,recipe,HOLDOUT,squid=training["squid"],
                            workers=workers,bb=training["bb"],max_hands=training["max_hands"])
    train = [r for t in training["trials"] for r in t["groups"]]
    if len({r["rules"] for r in train+rows})!=1:
        raise ValueError("Simulation rules changed")
    if {s for r in train for s in r["others"]} & {s for r in rows for s in r["others"]}:
        raise ValueError("Opponent pool reused")
    mean,interval,reasons = _decision(rows)
    if not training["training_complete"]:
        reasons.append("incomplete_training")
    if training["selected"]==0:
        reasons.append("unchanged_baseline")
    return dict(schema=119,seed=seed,hands=hands,stop_seed=stop,squid=training["squid"],
                bb=training["bb"],candidate=recipe,training_digest=training["digest"],
                accepted=not reasons,reasons=reasons,groups=rows,mean_bb=mean,ci95=interval,
                min_pairs_per_group=MIN_PAIRS,simulation_only=True)
