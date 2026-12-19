"""Source-disjoint chronological replay of verified actions, without profit claims."""
from collections import defaultdict
from math import fsum,log
from statistics import mean

from . import profiles132 as profiles


def _scores(probabilities,action):
    index=profiles.ACTIONS.index(action)
    return (fsum((p-int(i==index))**2 for i,p in enumerate(probabilities)),
            -log(probabilities[index]))


def _replay(rows):
    # Freeze two most recent independent source components. The earliest
    # holdout timestamp also removes ties and overlapping tails from training.
    sources=defaultdict(list)
    for row in rows:
        sources[row["source"]].append(row["at"])
    if len(sources)<4:
        return dict(status="insufficient",reason="independent_sources",metrics=None,replay=[])
    start=sorted(min(times) for times in sources.values())[-2]
    held={s for s,times in sources.items() if min(times)>=start}
    earlier=[r for r in rows if r["source"] not in held and r["at"]<start]
    held_rows=[r for r in rows if r["source"] in held]
    def hands(items):
        return {r["hand"] for r in items}
    if hands(earlier)&hands(held_rows):
        raise ValueError("Conflicting hand/source assignment")
    counts=dict(train_hands=len(hands(earlier)),train_sources=len({r["source"] for r in earlier}),
                train_opportunities=len(earlier),holdout_hands=len(hands(held_rows)),
                holdout_opportunities=len(held_rows),sources=len(held),
                excluded_late_or_tied=len(rows)-len(held_rows)-len(earlier))
    model=profiles.fit(earlier)
    if not model:
        return dict(status="insufficient",reason="training_prefix",metrics=counts,replay=[])
    assert max(r["at"] for r in earlier)<min(r["at"] for r in held_rows)
    scores=defaultdict(list)
    reliability=defaultdict(list)
    replay=[]
    # No revealed cards, subsequent actions, or settlement values enter a forecast.
    for row in sorted(held_rows,key=lambda r:(r["at"],r["hand"],r["seq"])):
        key,p=profiles.predict(model,row)
        target=row["action"]
        ref=profiles.PRIOR
        a,b=_scores(ref,target)
        c,d=_scores(p,target)
        scores[row["source"],row["hand"]].append((a,b,c,d))
        for name,probability in zip(profiles.ACTIONS,p):
            reliability[name].append((probability,int(name==target)))
        replay.append(dict(street=row["street"],size=row["size"],kind=row["kind"],
                           forecast=p,actual=target,level=key,brier=c,logloss=d))
    # Each hand contributes one vote per source, then each source one vote.
    by_source=defaultdict(list)
    for (source,_),items in scores.items():
        by_source[source].append(tuple(map(mean,zip(*items))))
    means=[tuple(map(mean,zip(*values))) for values in by_source.values()]
    a,b,c,d=map(mean,zip(*means))
    counts.update(baseline_brier=a,baseline_logloss=b,candidate_brier=c,candidate_logloss=d,
                  improved_sources=sum(x>z and y>w for x,y,z,w in means),
                  action_rates={k:dict(predicted=mean(x),observed=mean(y))
                                for k,items in reliability.items() for x,y in [zip(*items)]})
    return dict(status="screened",metrics=counts,replay=replay,
                enough_evidence=counts["train_hands"]>=24 and counts["holdout_hands"]>=12
                  and counts["holdout_opportunities"]>=50 and counts["improved_sources"]==len(held),
                scope="Earlier disjoint sources only. Hand/source balanced scores, raw opportunity rates.")


def audit(db,*,squid=False,bb=6,cutoff=None):
    profiles._scope(squid,bb)
    info=dict(schema=133,squid=squid,bb=bb,actions=list(profiles.ACTIONS),
              reference=list(profiles.PRIOR),basis="observed_history_replay",auto_deploy=False)
    if db is None:
        return dict(info,status="not_provided",metrics=None,replay=[])
    rows,summary=profiles._snapshot(db,squid,bb,cutoff)
    return dict(info,summary=summary,**_replay(rows))
