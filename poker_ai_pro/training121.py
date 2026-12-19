"""One real panel policy versus eight simulated seats, never writing policy data.

The paired unit is a whole ordinary hand or completed classic squid round.
Keep the starting seat fixed, rotate the button and change only the engine
recipe across arms. Checkpoint at completed hand boundaries, including inside
a squid round. Simulation outputs never change live defaults.
"""
from dataclasses import asdict
import ast
from functools import lru_cache
from hashlib import sha256
import json
from math import sqrt, fsum
from pathlib import Path
from statistics import stdev

from . import batch115, bots113, engine121, hand112, holdout119, round114, search118, table111
from . import __path__ as package_roots
from .g54.poker_math.squid_round import SquidRound

BASE = "baseline"
TRAIN = search118.TRAIN
UNSEEN = holdout119.HOLDOUT
MIX = (("nit","tag","lag","station","squid","trapper","bluffer","balanced"),)


@lru_cache(maxsize=384)
def _dependencies250(name, source):
    """Include lazy imports without importing UI modules or opening any database."""
    deps = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node,ast.ImportFrom):
            if node.level:
                prefix = name.split(".")[:-node.level]
                if node.module:
                    prefix.extend(node.module.split("."))
                base = ".".join(prefix)
            elif node.module and node.module.split(".")[0]=="poker_ai_pro":
                base = node.module.partition(".")[2]
            else:
                continue
            deps.add(base)
            deps.update((base+"." if base else "")+a.name for a in node.names)
        elif isinstance(node,ast.Import):
            deps.update(a.name.partition(".")[2] for a in node.names if a.name.startswith("poker_ai_pro."))
    return deps


def _rules():
    """Hash offline training dependencies, independently of the installed panel release."""
    from .report135 import TOPICS
    files = {}
    for root in map(Path,package_roots):
        for path in root.rglob("*.py"):
            files.setdefault(".".join(path.relative_to(root).with_suffix("").parts),path)
    # Review topics are dispatched dynamically, so include them explicitly.
    roots = {"engine121","training121","train135","random124","joint134","profiles132","dynamic252",
             "replay133","quality125","report135",*TOPICS}
    # CLI labels, archival indexes and display release numbers are not policy inputs.
    skip = {"live_panel_version","console120","console121","archive250","vision","h5_831","h5_stacks",
            "offline_review.panel","offline_review.training_capture"}
    pending = (roots & files.keys()) or set(files)
    sources = {}
    while pending:
        name = pending.pop()
        if name in sources or name in skip or name not in files:
            continue
        content = files[name].read_bytes().replace(b"\r\n",b"\n")
        sources[name] = sha256(content).hexdigest()
        pending.update((_dependencies250(name,content) & files.keys()) - sources.keys())
        parts = name.split(".")
        pending.update(".".join((*parts[:n],"__init__")) for n in range(1,len(parts)))
    return batch115._digest(["offline-training-v1",sources,engine121.RECIPES])


def _config(mode,seed,hands,squid,samples,bb,max_hands,seat,recipes,pools):
    batch115.configuration(seed,hands,squid,None,bb,None,max_hands,1)
    batch115.integer("seat",seat,1,9)
    if samples is not None:
        batch115.integer("samples",samples,1,30000)
    if any(r not in engine121.RECIPES for r in recipes):
        raise ValueError("Unknown engine recipe")
    return dict(schema=121,mode=mode,seed=seed,hands=hands,stop_seed=seed+len(pools)*hands,
                squid=squid,samples=samples,bb=bb,max_hands=max_hands,seat=seat,
                recipes=list(recipes),pools=[list(x) for x in pools],rules=_rules(),
                simulation_only=True)


def _game(c,recipe,index,hand,owners):
    # No seed, cards or deck state from the deal are used to seed rollouts.
    # Same hand index across arms -> identical independent sampling stream.
    stream = f"rollout121/{c['mode']}/{index}/{hand}"
    sampler = int.from_bytes(sha256(stream.encode()).digest()[:4],"big")
    seat = c["seat"]
    d = table111.deal(c["seed"]+index,hand,button=1+(-(index%c["hands"]))%9,bb=c["bb"])
    pool = c["pools"][index//c["hands"]]
    lineup = [pool[i%len(pool)] for i in range(8)]
    log = []
    def policy(view):
        seed = int.from_bytes(sha256(f"{sampler}/{len(log)}".encode()).digest()[:8],"big")
        return engine121.policy(recipe=recipe,holders=owners,samples=c["samples"],seed=seed,log=log,
                                styles251=dict(enumerate(lineup,1)))(view)

    lineup.insert(seat-1,policy)
    act = bots113.build_policy(lineup,seed=d.seed,hand=hand,holders=owners)
    result = hand112.play(d,act,evidence251=True,holders251=owners)
    if (len(log)!=sum(e.seat==seat for e in result.events) or
            any(r["status"]!="ready" or r["verification"]!="verified" for r in log)):
        raise RuntimeError("Missing or unverified engine decision")
    if sum(result.net.values())!=-result.rake:
        raise ArithmeticError("Unbalanced hand")
    award = payments = later = None
    if owners is not None:
        state,award = round114.advance(SquidRound(frozenset(owners),c["bb"]),result)
        payments = state.transfers
        later = sorted(state.holders)
    external = payments[seat] if payments else (0 if owners is None else None)
    seats = bots113.SEATS
    record = dict(hand=hand,button=d.button,position=d.positions[seat-1],holders=owners,engine_seat251=seat,
                  hero_cards=d.holes[seat-1],board=result.board,log=log,sampler=sampler,evidence251=result.evidence251,
                  events=[asdict(e) for e in result.events],chips=result.net[seat],
                  net_by_seat=[result.net[s] for s in seats],transfers=external,
                  payments_by_seat=[payments[s] for s in seats] if payments else None,
                  rake=result.rake,main_winners=result.main_winners,award=award,after=later)
    return json.loads(json.dumps(record,allow_nan=False))


def _saved(path,identity,compute):
    if path is None:
        return compute()
    if not path.exists():
        data = compute()
        try:
            batch115.publish(path,dict(identity=identity,data=data))
            return data
        except FileExistsError:
            pass
    entry = batch115.read(path)
    if entry["identity"]!=identity:
        raise ValueError("Checkpoint configuration or hand sequence changed")
    return entry["data"]


def _hand251(path,identity,compute):
    from .trace251 import attempt, verify
    def checked(game):
        verdict = verify(game)
        if verdict["status"]!="verified":
            raise ValueError("Training decision replay failed: "+verdict["reason"])
        return game
    with attempt(path,identity):
        if path is not None and path.exists():
            return checked(_saved(path,identity,compute))
        return _saved(path,identity,lambda:checked(compute()))


def _unit(c,recipe,index,folder,key):
    games = []
    owners = () if c["squid"] else None
    chain = batch115._digest([key,recipe,index])
    for number in range(c["max_hands"] if c["squid"] else 1):
        path = folder/f"{index}-{recipe}-{number}.json" if folder else None
        game = _hand251(path,chain,lambda:_game(c,recipe,index,number,owners))
        games.append(game)
        if game["transfers"] is not None:
            break
        owners = tuple(game["after"])
        chain = batch115._digest([chain,game])
    chips = sum(g["chips"] for g in games)
    transfer = games[-1]["transfers"]
    pool = c["pools"][index//c["hands"]]
    return dict(recipe=recipe,seed=c["seed"]+index,seat=c["seat"],button=games[0]["button"],
                others=[pool[i%len(pool)] for i in range(8)],complete=transfer is not None,
                net=chips+transfer if transfer is not None else None,chips=chips,transfers=transfer,
                rake=sum(g["rake"] for g in games),games=games)


def _play(c,checkpoint,progress):
    folder = Path(checkpoint) if checkpoint is not None else None
    key = batch115._digest(c)
    if folder:
        folder.mkdir(parents=True,exist_ok=True)
        _saved(folder/"config.json",key,lambda:c)
    units = []
    size = c["stop_seed"]-c["seed"]
    for i in range(size):
        for recipe in c["recipes"]:
            units.append(_unit(c,recipe,i,folder,key))
            if progress:
                progress(len(units),size*len(c["recipes"]))
    return dict(c,units=units,incomplete=sum(not u["complete"] for u in units),
                actual_hands=sum(len(u["games"]) for u in units),
                decisions=sum(len(g["log"]) for u in units for g in u["games"]))


def _stats(values,count):
    n = len(values)
    mean = fsum(values)/n if n else None
    se = stdev(values)/sqrt(n) if n>=2 else None
    return dict(units=count,complete=n,incomplete=count-n,mean_bb=mean,se=se,
                ci95=[mean-1.96*se,mean+1.96*se] if se is not None else None)


def run(seed,hands,*,recipe=BASE,squid=False,samples=400,bb=6,max_hands=128,seat=1,
        progress=None,checkpoint=None,ledger=None):
    c = _config("run",seed,hands,squid,samples,bb,max_hands,seat,[recipe],MIX)
    search118.reserve(ledger,"train",seed,c["stop_seed"],None)
    out = _play(c,checkpoint,progress)
    stats = _stats([u["net"]/bb for u in out["units"] if u["complete"]],hands)
    stats.pop("units")
    return dict(out,recipe=recipe,**stats)


def _trial(data,recipe):
    n = data["hands"]
    lookup = {(u["seed"],u["recipe"]):u for u in data["units"]}
    rows = []
    for start in range(data["seed"],data["stop_seed"],n):
        deltas = []
        for seed in range(start,start+n):
            a,b = lookup[seed,recipe],lookup[seed,BASE]
            if a["complete"] and b["complete"]:
                deltas.append((a["net"]-b["net"])/data["bb"])
        rows.append(dict(seed=start,others=lookup[start,recipe]["others"],deltas_bb=deltas,
                         **_stats(deltas,n)))
    # Disjoint seeds by opponent stratum. All groups receive equal weight.
    average,interval,_ = holdout119._decision(rows)
    scores = search118.assess(rows)
    return dict(recipe=recipe,groups=rows,ci95=interval,mean_bb=average,
                worst_bb=scores["worst_bb"],score=scores["score"])


def search(seed,hands,*,squid=False,samples=400,bb=6,max_hands=128,progress=None,
           checkpoint=None,ledger=None):
    recipes = [BASE]+sorted(set(engine121.RECIPES)-{BASE})
    c = _config("search",seed,hands,squid,samples,bb,max_hands,1,recipes,TRAIN)
    search118.reserve(ledger,"train",seed,c["stop_seed"],None)
    out = _play(c,checkpoint,progress)
    trials = [_trial(out,r) for r in recipes]
    selected = search118.winner(trials)
    out.update(trials=trials,candidate=recipes[selected],training_complete=not out["incomplete"])
    return dict(out,digest=batch115._digest(out))


def _check(training):
    body = dict(training)
    digest = body.pop("digest",None)
    if (digest!=batch115._digest(body) or body.get("schema")!=121 or
            body.get("mode")!="search" or body["rules"]!=_rules()):
        raise ValueError("Frozen search report or simulator changed")
    recipes = [BASE]+sorted(set(engine121.RECIPES)-{BASE})
    if (body["recipes"]!=recipes or body["pools"]!=[list(p) for p in TRAIN] or
            body["stop_seed"]!=body["seed"]+len(TRAIN)*body["hands"]):
        raise ValueError("Invalid search configuration")
    trials = [_trial(body,r) for r in recipes]
    if (trials!=body["trials"] or body["candidate"]!=recipes[search118.winner(trials)] or
            body["training_complete"]!=all(u["complete"] for u in body["units"])):
        raise ValueError("Candidate selection did not reconcile")


def evaluate(training,seed,hands,*,progress=None,checkpoint=None,ledger=None):
    _check(training)
    recipe = training["candidate"]
    recipes = [BASE] if recipe==BASE else [BASE,recipe]
    c = _config("evaluate",seed,hands,training["squid"],training["samples"],training["bb"],
                training["max_hands"],1,recipes,UNSEEN)
    c["training_digest"] = training["digest"]
    if {s for x in TRAIN for s in x} & {s for x in UNSEEN for s in x}:
        raise ValueError("Opponent pool reused")
    search118.reserve(ledger,"train",training["seed"],training["stop_seed"],None)
    search118.reserve(ledger,"holdout",seed,c["stop_seed"],training["digest"])
    out = _play(c,checkpoint,progress)
    trial = _trial(out,recipe)
    mean,interval,reasons = holdout119._decision(trial["groups"])
    if not training["training_complete"]:
        reasons.append("incomplete_training")
    if training["hands"]<holdout119.MIN_PAIRS:
        reasons.append("insufficient_training")
    if training["samples"] is not None:
        reasons.append("fixed_precision")
    if recipe==BASE:
        reasons.append("unchanged_baseline")
    return dict(out,candidate=recipe,groups=trial["groups"],accepted=not reasons,reasons=reasons,
                mean_bb=mean,ci95=interval,min_pairs_per_group=holdout119.MIN_PAIRS)
