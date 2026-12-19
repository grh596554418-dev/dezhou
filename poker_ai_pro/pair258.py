"""Offline paired counterfactuals. One cash hand or one full classic round per arm."""
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns

from . import (archive123, base73, batch115 as batch, bots113, engine121, hand112,
               joint134, table111, trace251, training121)

POLICIES = ("baseline","narrow","wide","lower","upper","always_fold")
STYLES = dict(train=("nit","lag","station"),validation=("tag","balanced","unorthodox"),
              test=("bluffer","trapper","loose_passive"))
DEPTHS = (18,35,75,150,300,500)
LOSS_BB = 20


def _settings(name,squid):
    if name not in POLICIES:
        raise ValueError("Unregistered comparison policy")
    if name in ("lower","upper"):
        return "baseline",joint134.candidates(squid)[name]
    return name,{}


def _common(cfg,index):
    mode = cfg["mode"]
    if mode=="mixed":
        mode = "squid" if index%2 else "normal"
    k = index//2 if cfg["mode"]=="mixed" else index
    # Shift the button and depth relative to styles on each repetition.
    button = 1+(k+k//9)%9
    depth = DEPTHS[(k+k//6)%len(DEPTHS)]
    return dict(seed=cfg["seed"]+index,bb=cfg["bb"],mode=mode,button=button,depth_bb=depth,
                initial_holders=[] if mode=="squid" else None,style=STYLES[cfg["split"]][index%3])


def _stream(seed,number,local):
    return int(batch._digest(["paired258",seed,number,local])[:15],16)


def _hand(common,name,number,owners,samples,prior=None):
    """When checking a stored hand, replay the bots and verify the recorded decision prefix."""
    seed,bb = common["seed"],common["bb"]
    recipe,experiment = _settings(name,owners is not None)
    deal = table111.deal(seed,number,bb=bb,button=common["button"])
    stacks = dict.fromkeys(table111.SEATS,common["depth_bb"]*bb)
    styles = {s:common["style"] for s in range(2,10)}
    log,timings,moves = [],[],[]
    control = name=="always_fold"
    def choose(v):
        index = len(moves)
        stream = _stream(seed,number,index)
        start = perf_counter_ns()
        if control:
            # Diagnostic negative control. Never pass it off as a certified solver decision.
            move = ("FOLD",0) if v.due else ("CHECK",v.call)
        elif prior is not None:
            note = prior["decisions"][index]
            raw = engine121.snapshot(v,owners)["input_snapshot"]
            if (note["seed"]!=stream or note["recipe"]!=recipe or note.get("experiment",{})!=experiment
                    or note["requested_samples"]!=samples or note["input_sha256"]!=base73.digest(raw)
                    or note["opponents"]!={str(s):style for s,style in styles.items()}):
                raise ValueError("Stored strategy, lineup or prefix mismatch")
            log.append(note)
            move = note["action"],note["target"]
        else:
            policy = engine121.policy(recipe=recipe,experiment=experiment,holders=owners,seed=stream,
                                      samples=samples,log=log,styles251=styles)
            move = policy(v)
        elapsed = perf_counter_ns()-start if prior is None else prior["decision_ns"][index]
        if type(elapsed)!=int or elapsed<0:
            raise ValueError("Invalid decision timing")
        timings.append(elapsed)
        moves.append(list(hand112._decision(v,move)))
        return move

    # bots113 keys independent random streams by deal, hand, seat and local action number.
    lineup = [choose]+list(styles.values())
    policy = bots113.build_policy(lineup,seed=seed,hand=number,holders=owners)
    result = hand112.play(deal,policy,stacks=stacks,evidence251=True,holders251=owners)
    if sum(result.net.values())!=-result.rake:
        raise ArithmeticError("Unbalanced matched hand")
    row = dict(policy=name,engine_seat251=None if control else 1,decisions=log,decision_ns=timings,
               moves=moves,evidence251=result.evidence251,position=deal.positions[0],
               world=batch._digest([seed,number,deal.holes,deal.board,deal.button,stacks,styles]))
    if prior is not None and batch._digest(prior)!=batch._digest(row):
        raise ValueError("Paired record differs from verified hand replay")
    return row


def _arm(folder,common,cfg,arm,sealed,should_stop):
    name = cfg[arm]
    owners = common["initial_holders"]
    chain = batch._digest([cfg,common,arm])
    chips = rake = losses = max_loss = 0
    worlds,decisions,estimates,positions = [],[],[],{}
    transfer = None
    if not sealed:
        folder.mkdir(exist_ok=True)
    for n in range(cfg["max_hands"] if owners is not None else 1):
        if should_stop and should_stop():
            raise TimeoutError("Paired comparison paused at hand boundary")
        path = folder/f"hand-{n:04d}.json"
        if sealed and not path.exists():
            raise ValueError("Missing sealed comparison hand")
        def compute():
            return json.loads(batch._json(_hand(common,name,n,owners,cfg["samples"])))
        cached = path.exists()
        hand = training121._hand251(path,chain,compute)
        if cached:
            _hand(common,name,n,owners,cfg["samples"],hand)
        chain = batch._digest([chain,hand])
        worlds.append(hand["world"])
        decisions.extend(t/1e6 for t in hand["decision_ns"])
        estimates.extend([None]*len(hand["moves"]) if name=="always_fold" else
                         [note["total_ev"] for note in hand["decisions"]])
        result = hand["evidence251"]["settlement"]
        net = result["chips"]["1"]
        chips += net
        rake += result["rake"]
        max_loss = max(max_loss,-net)
        large = int(net<=-LOSS_BB*common["bb"])
        losses += large
        p = positions.setdefault(hand["position"],dict(hands=0,chips=0,large_losses=0))
        p["hands"] += 1
        p["chips"] += net
        p["large_losses"] += large
        owners = result["holders_after"]
        if result["transfers"] is not None:
            transfer = result["transfers"]["1"]
            break
    if len(worlds)!=sum(1 for _ in folder.glob("hand-*.json")) or len(decisions)!=len(estimates):
        raise ValueError("Unexpected paired hand or decision count")
    return dict(policy=name,hands=len(worlds),worlds=worlds,chain=chain,complete=transfer is not None,
                net=chips+transfer if transfer is not None else None,chips=chips,transfer=transfer,
                rake=rake,large_losses=losses,max_loss_bb=max_loss/common["bb"],positions=positions,
                decision_ms=decisions,decision_ev=estimates,legal=True,control=name=="always_fold")


def _pair(folder,cfg,index,should_stop):
    common = _common(cfg,index)
    path = folder/"result.json"
    sealed = path.exists()
    folder.mkdir(exist_ok=True)
    # Alternate execution order so the candidate does not always benefit from a warm cache.
    order = ("new","old") if index%2 else ("old","new")
    arms = {side:_arm(folder/side,common,cfg,side,sealed,should_stop) for side in order}
    old,new = arms["old"],arms["new"]
    if not all(a==b for a,b in zip(old["worlds"],new["worlds"])):
        raise ArithmeticError("Matched deals diverged")
    complete = old["complete"] and new["complete"]
    delta = (new["net"]-old["net"])/cfg["bb"] if complete else None
    first = table111.deal(common["seed"],button=common["button"],bb=cfg["bb"])
    row = dict(**common,position=first.positions[0],old=old,new=new,complete=complete,
               delta_bb=delta,split=cfg["split"],paired_hands=min(old["hands"],new["hands"]))
    if not sealed:
        batch.publish(path,row)
    if batch._digest(batch.read(path))!=batch._digest(row):
        raise ValueError("Paired summary mismatch")
    return row


def simulate(seed,count,*,split,candidate,bb=6,samples=None,checkpoint,baseline="baseline",
             mode="mixed",max_hands=128,should_stop=None,progress=None):
    """Compare registered policies without reading/writing live play or importing real results."""
    batch.integer("seed",seed,0)
    batch.integer("count",count)
    batch.integer("max_hands",max_hands,1,10000)
    if samples is not None:
        batch.integer("samples",samples,1,30000)
    if (split not in STYLES or mode not in ("normal","squid","mixed")
            or type(bb)!=int or bb not in (4,6)):
        raise ValueError("Invalid comparison settings")
    for name in (baseline,candidate):
        _settings(name,mode!="normal")
    version = sha256(Path(__file__).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    cfg = dict(schema=258,split=split,old=baseline,new=candidate,bb=bb,mode=mode,
               seed=seed,count=count,samples=samples,max_hands=max_hands,loss_bb=LOSS_BB,
               rules=batch._digest([training121._rules(),version]))
    root = Path(checkpoint)
    rows = []
    with archive123.exclusive(root):
        path = root/"settings.json"
        if not path.exists():
            batch.publish(path,cfg)
        if batch.read(path)!=cfg:
            raise ValueError("Changed comparison settings or solver")
        for index in range(count):
            rows.append(_pair(root/f"pair-{index:06d}",cfg,index,should_stop))
            if progress:
                progress(index+1,count)
    return rows
