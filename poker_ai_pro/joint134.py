"""Frozen finite joint search in the real offline solver. No panel parameter writes.

The anonymous historical pool is a training stress only. Validation uses
unseen bot families, disjoint deals, the frozen candidate and full precision.
"""
from hashlib import sha256
import json
from pathlib import Path
from statistics import NormalDist

from . import batch115 as batch, bots113, engine121, hand112, holdout119, profiles132
from . import round114, search118, table111, training121 as core
from .g54.poker_math.squid_round import SquidRound
from .jam127 import settings


# Keep three distinct training environments and the frozen unseen families.
TRAIN253=(("nit","tag","holder_conservative","profile","nit","tag","nit","tag"),
          ("lag","chaser_aggressive","lag","profile","lag","chaser_aggressive","lag","lag"),
          ("station","unorthodox","station","profile","station","unorthodox","station","balanced"))


def candidates(squid,focus=None):
    """Two preregistered alternatives. Only the selected topic varies across them."""
    key=focus or "preflop"
    switches=dict(preflop=("narrow","wide"),postflop=("narrow","wide"),
                  river=("narrow","wide"),jam_odds=(.8,1.25),range_power=(.8,1.25))
    if squid:
        switches["squid_odds"]=(.8,1.25)
    if key not in switches:
        raise ValueError("Unsupported search focus for this game")
    # Two axes in common, plus a focus contrast. A matched baseline controls
    # for the combination. This does not identify individual causal effects.
    common=dict(preflop="narrow",range_power=.8)
    if key in common:
        common["postflop"]="narrow"
    return {"baseline":{},**{name:settings({**common,key:value})
            for name,value in zip(("lower","upper"),switches[key])}}


def _game(config,index,name,number,holders):
    seed=config["seed"]+index
    bb=config["bb"]
    button=1+(-(index%config["hands"]))%9
    deal=table111.deal(seed,number,bb=bb,button=button)
    log=[]
    experiment=config["experiments"][name]
    def choose(v):
        # Prefix-independent common draws. Bot RNG is local to seat + action.
        key=f"solver134/{config['mode']}/{index}/{number}/{len(log)}"
        stream=int.from_bytes(sha256(key.encode()).digest()[:8],"big")
        return engine121.policy(recipe="baseline",experiment=experiment,holders=holders,
                                samples=config["samples"],seed=stream,log=log,
                                styles251={i+2:pool[i%len(pool)] for i in range(8)})(v)
    pool=config["pools"][index//config["hands"]]
    lineup=[choose]
    profiles=[]
    for i in range(8):
        style=pool[i%len(pool)]
        if style=="profile":
            style=profiles132.profiled253((config["pool"] or {}).get("profile253",{}),
                       seed=seed,hand=number,holders=holders,records=profiles)
        elif config["pool"] is not None:
            style=profiles132.opponent(config["pool"]["model"],style,seed=seed,hand=number,holders=holders)
        lineup.append(style)
    policy=bots113.build_policy(lineup,seed=seed,hand=number,holders=holders)
    result=hand112.play(deal,policy,evidence251=True,holders251=holders)
    played=[(e.kind,e.target) for e in result.events if e.seat==1]
    if (played!=[(r["action"],r["target"]) for r in log] or
            any(r["verification"]!="verified" or r["status"]!="ready"
                or r.get("experiment",{})!=experiment for r in log)):
        raise RuntimeError("Missing, changed or unverified solver decision")
    if sum(result.net.values())!=-result.rake:
        raise ArithmeticError("Unbalanced training pot")
    payment=0
    after=None
    if holders is not None:
        state,_=round114.advance(SquidRound(frozenset(holders),bb),result)
        after=sorted(state.holders)
        payment=state.transfers[1] if state.transfers else None
    return dict(deal=batch._digest([deal.holes,deal.board,deal.button]),button=deal.button,
                hand=number,after=after,transfer=payment,chips=result.net[1],rake=result.rake,
                actions=len(played),evidence251=result.evidence251,engine_seat251=1,
                decisions=json.loads(batch._json(log)),profiles253=profiles)


def _play(c,checkpoint,progress,should_stop):
    folder=Path(checkpoint) if checkpoint is not None else None
    key=batch._digest(c)
    if folder:
        folder.mkdir(parents=True,exist_ok=True)
        core._saved(folder/"config.json",key,lambda:c)
    units=[]
    total=c["stop_seed"]-c["seed"]
    for i in range(total):
        for name in c["recipes"]:
            games=[]
            holders=() if c["squid"] else None
            chain=batch._digest([key,i,name])
            for n in range(c["max_hands"] if c["squid"] else 1):
                file=folder/f"{i}-{name}-{n}.json" if folder else None
                def calculate():
                    return _game(c,i,name,n,holders)
                row=core._hand251(file,chain,calculate)
                games.append(row)
                if should_stop and should_stop():
                    raise TimeoutError("Stopped at committed hand boundary")
                if row["transfer"] is not None:
                    break
                holders=tuple(row["after"])
                chain=batch._digest([chain,row])
            complete=games[-1]["transfer"] is not None
            net=sum(x["chips"] for x in games)+games[-1]["transfer"] if complete else None
            units.append(dict(seed=c["seed"]+i,recipe=name,complete=complete,net=net,
                              others=c["pools"][i//c["hands"]],games=games))
            if progress:
                progress(len(units),total*len(c["recipes"]))
    result=dict(c,units=units,actual_hands=sum(len(u["games"]) for u in units),
                decisions=sum(len(g["decisions"]) for u in units for g in u["games"]),
                incomplete=sum(not u["complete"] for u in units))
    _pairs(result)
    return result


def _pairs(data):
    """Check every shared hand even when two squid rounds finish at different times."""
    units=data["units"]
    size=len(data["recipes"])
    if len(units)!=size*(data["stop_seed"]-data["seed"]):
        raise ValueError("Invalid number of arms")
    checked={}
    for offset,u in enumerate(units):
        i,j=divmod(offset,size)
        base=units[offset-j]
        games=u["games"]
        if (u["seed"]!=data["seed"]+i or u["recipe"]!=data["recipes"][j]
                or u["others"]!=data["pools"][i//data["hands"]]
                or not games or u["complete"]!=(games[-1]["transfer"] is not None)
                or len(games)>(data["max_hands"] if data["squid"] else 1)
                or any(a["deal"]!=b["deal"] for a,b in zip(base["games"],games))
                or any(g["transfer"] is not None for g in games[:-1])
                or any(g["actions"]!=len(g["decisions"]) or any(d["verification"]!="verified"
                       for d in g["decisions"]) for g in games)):
            raise ValueError("Unpaired or unverified decision stream")
        for n,game in enumerate(games):
            if (i,n) not in checked:
                d=table111.deal(u["seed"],n,bb=data["bb"],button=1+(-(i%data["hands"]))%9)
                checked[i,n]=batch._digest([d.holes,d.board,d.button])
            if game["hand"]!=n or game["deal"]!=checked[i,n]:
                raise ValueError("Recorded deal differs from assigned seed")
        net=sum(g["chips"] for g in games)+games[-1]["transfer"] if u["complete"] else None
        if u["net"]!=net:
            raise ValueError("Unit settlement changed")


def _configuration(mode,seed,hands,squid,samples,bb,max_hands,focus,pool,candidate=None):
    presets=candidates(squid,focus)
    if mode=="search":
        families=TRAIN253
        names=list(presets)
    else:
        families=core.UNSEEN
        names=["baseline"] if candidate=="baseline" else ["baseline",candidate]
    if pool is not None:
        profiles132.checked(pool,squid,bb)
    if {s for group in TRAIN253 for s in group}&{s for group in core.UNSEEN for s in group}:
        raise ValueError("Opponent pool overlap")
    c=core._config(mode,seed,hands,squid,samples,bb,max_hands,1,["baseline"],families)
    return dict(c,schema=134,recipes=names,experiments={n:presets[n] for n in names},
                focus=focus,pool=pool,opponents="historical_stress_simulation" if pool else "synthetic",
                auto_deploy=False)


def _selection(data):
    trials=[core._trial(data,name) for name in data["recipes"]]
    # No selection if any paired unit was lost. Never cherry-pick complete arms.
    chosen=0 if data["incomplete"] else search118.winner(trials)
    return dict(trials=trials,candidate=trials[chosen]["recipe"],training_complete=not data["incomplete"])


def search(seed,hands,*,squid=False,bb=6,samples=None,max_hands=128,focus=None,pool=None,
           ledger=None,checkpoint=None,progress=None,should_stop=None):
    c=_configuration("search",seed,hands,squid,samples,bb,max_hands,focus,pool)
    search118.reserve(ledger,"train",seed,c["stop_seed"],None)
    result=_play(c,checkpoint,progress,should_stop)
    result.update(_selection(result))
    return dict(result,digest=batch._digest(result))


def _validate(training):
    body=dict(training)
    digest=body.pop("digest",None)
    if digest!=batch._digest(body):
        raise ValueError("Training evidence changed")
    config=_configuration("search",body["seed"],body["hands"],body["squid"],body["samples"],
                         body["bb"],body["max_hands"],body["focus"],body["pool"])
    if any(body[k]!=v for k,v in config.items()):
        raise ValueError("Training settings or code changed")
    _pairs(body)
    if (body["incomplete"]!=sum(not u["complete"] for u in body["units"]) or
            any(body[k]!=v for k,v in _selection(body).items())):
        raise ValueError("Frozen selection mismatch")


def _gates(training,rows):
    mean,interval,reasons=holdout119._decision(rows)
    selected=next(x for x in training["trials"] if x["recipe"]==training["candidate"])
    if not training["training_complete"]:
        reasons.append("incomplete_training")
    if training["hands"]<holdout119.MIN_PAIRS:
        reasons.append("insufficient_training")
    if training["samples"] is not None:
        reasons.append("fixed_precision")
    if training["candidate"]=="baseline":
        reasons.append("unchanged_baseline")
    if selected["worst_bb"] is None or selected["worst_bb"]<0:
        reasons.append("training_not_robust")
    # One frozen policy, three disjoint opponent groups. Require a positive
    # one-sided Bonferroni-adjusted lower bound independently in each group.
    z=NormalDist().inv_cdf(1-.05/len(rows))
    floors=[r["mean_bb"]-z*r["se"] if r["se"] is not None else None for r in rows]
    if any(x is None or x<=0 for x in floors):
        reasons.append("familywise_floor")
    return dict(mean_bb=mean,ci95=interval,group_lower_bounds=floors,
                accepted=not reasons,reasons=reasons,min_pairs_per_group=holdout119.MIN_PAIRS)


def evaluate(training,seed,hands,*,ledger=None,checkpoint=None,progress=None,should_stop=None):
    _validate(training)
    c=_configuration("evaluate",seed,hands,training["squid"],training["samples"],training["bb"],
                     training["max_hands"],training["focus"],None,training["candidate"])
    c.update(training_digest=training["digest"],candidate=training["candidate"])
    ledger=Path(ledger) if ledger is not None else batch.home()/"holdout119"
    search118.reserve(ledger,"train",training["seed"],training["stop_seed"],None)
    search118.reserve(ledger,"holdout",seed,c["stop_seed"],training["digest"])
    # A frozen training run can replay only its original holdout panel.
    core._saved(ledger/("holdout134-"+training["digest"]+".json"),batch._digest(c),
                lambda:dict(seed=seed,hands=hands))
    result=_play(c,checkpoint,progress,should_stop)
    rows=core._trial(result,c["candidate"])["groups"]
    gates=_gates(training,rows)
    if not any(d!=0 for row in rows for d in row["deltas_bb"]):
        gates["reasons"].append("no_exposure")
        gates["accepted"]=False
    return dict(result,groups=rows,**gates)
