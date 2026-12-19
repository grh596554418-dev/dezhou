"""Hand-granular checkpoints for synthetic dynamic classic squid rounds."""
from collections import Counter
from pathlib import Path

from . import archive123, audit168, batch115 as batch, dynamic167, trace251, training121
from .round162 import Round


def _equal(actual, expected):
    if batch._json(actual) != batch._json(expected):
        raise ValueError("Dynamic round checkpoint or accounting mismatch")


def _commit(path, data, readonly):
    if not readonly and not path.exists():
        batch.publish(path,data)
    _equal(batch.read(path),data)


def _awards(state, slots, pots):
    # Side pots never award a badge. A split or repeat main winner changes nothing.
    winners = pots[0]["winners"]
    if not winners or len(set(winners)) != len(winners) or not set(winners)<=slots.keys():
        raise ValueError("Invalid main pot")
    if len(winners)!=1 or slots[winners[0]] in state.holders:
        return []
    added = {slots[winners[0]]}
    left = state.players - state.holders - added
    if len(left)==2 and len(left & state.away)==1:
        added.update(left-state.away)
    return sorted(added)


def _check_hand(row, seed, slots, state, button, engine, samples):
    audit = trace251.verify(row)
    if audit["status"]!="verified":
        raise ValueError(str(audit))
    _equal(row["engine_seat251"],1 if engine else None)
    for note in row["engine"]:
        _equal(note["requested_samples"],samples)
    hand = row["evidence251"]
    _equal([hand["deal"]["seed"],hand["rules"]["round"],hand["rules"]["players"]],
           [seed,state.as_dict(),slots])
    end = hand["settlement"]
    _equal([end["chips"],end["main_winners"],end["awards"]],[row["net"],row["main_winners"],
           _awards(state,slots,end["pots"])])
    keys = ("seat","street","kind","target","paid")
    _equal([[a[k] for k in keys] for a in hand["actions"]],
           [[a[k] for k in keys] for a in row["actions"]])
    # Independently reconstruct the deal, every legal action, contributions and engine inputs.
    return audit168._replay(row,seed,slots,button,state,engine,Counter())


def _round(folder,cfg,index,readonly,should_stop):
    seed = 2*(cfg["seed"]+index)+int(cfg["stream"]=="holdout")
    mode = cfg["mode"]
    if mode=="mixed":
        mode = dynamic167.MODES[index%len(dynamic167.MODES)]
    chain = batch._digest([cfg,index])
    if not readonly:
        folder.mkdir(exist_ok=True)
    sealed = readonly or (folder/"result.json").exists()
    count = 0
    chips = Counter()
    rake = decisions = 0

    def play(number,slots,state,button,*,engine,samples):
        nonlocal count,chain,rake,decisions
        if should_stop and should_stop():
            raise TimeoutError("Dynamic round paused at hand boundary")
        path = folder/f"hand-{count:04d}.json"
        if not sealed and not path.exists():
            with trace251.attempt(path,chain):
                _,row = dynamic167.simulate(number,slots,state,button,engine=engine,samples=samples)
                import json
                row = json.loads(batch._json(row))
                after = _check_hand(row,number,slots,state,button,engine,samples)
                batch.publish(path,dict(previous=chain,game=row))
        else:
            entry = batch.read(path)
            _equal(entry["previous"],chain)
            row = entry["game"]
            after = _check_hand(row,number,slots,state,button,engine,samples)
        chain = batch._digest([chain,row])
        decisions += len(row["engine"])
        rake += row["rake"]
        for s,net in row["net"].items():
            chips[row["seats"][s]] += net
        count += 1
        return after,row

    unit = dynamic167.episode(seed,mode,_play252=play,_retain=False,
                             **{k:cfg[k] for k in ("bb","limit","engine","samples")})
    _equal(len(list(folder.glob("hand-*.json"))),count)
    state = Round.from_dict(unit["last"])
    unit.pop("hands")
    for p in state.players:
        chips.setdefault(p,0)
    _equal(sum(chips.values())+rake,0)
    combined = None
    if state.complete:
        paid = {p:6*state.bb*(1 if p in state.holders else -state.total) for p in state.players}
        _equal(unit["transfers"],paid)
        _equal(sum(paid.values()),0)
        combined = {p:chips[p]+paid[p] for p in paid}
        _equal(sum(combined.values())+rake,0)
    else:
        _equal([unit["transfers"],unit["loser"]],[None,None])
    unit.update(chain=chain,hands=count,rake=rake,chips=dict(chips),combined=combined,
                engine_actions=decisions,hero=f"{seed}/P1")
    _commit(folder/"result.json",unit,sealed)
    return unit


def _execute(folder,cfg,readonly,progress=None,should_stop=None):
    readonly = readonly or (folder/"summary.json").exists()
    _commit(folder/"settings.json",cfg,readonly)
    rounds = cfg["rounds"]
    totals = dict.fromkeys(("hands","settled","stalled","limit","hero_chips","hero_squid",
                            "combined","rake","engine_actions","settled_hands"),0)
    modes = {}
    chain = batch._digest(cfg)
    for index in range(rounds):
        row = _round(folder/f"round-{index:06d}",cfg,index,readonly,should_stop)
        chain = batch._digest([chain,row])
        counts = modes.setdefault(row["mode"],dict(rounds=0,settled=0,limit=0,stalled=0))
        counts["rounds"] += 1
        status = row["status"]
        counts[status] += 1
        totals[status] += 1
        totals["hands"] += row["hands"]
        totals["engine_actions"] += row["engine_actions"]
        if status=="settled":
            hero = row["hero"]
            totals["settled_hands"] += row["hands"]
            totals["hero_chips"] += row["chips"][hero]
            totals["hero_squid"] += row["transfers"][hero]
            totals["combined"] += row["combined"][hero]
            totals["rake"] += row["rake"]
        if progress:
            progress(index+1,rounds)
    _equal(len(list(folder.glob("round-*"))),rounds)
    excluded = rounds-totals["settled"]
    summary = dict(**totals,rounds=rounds,modes=modes,incomplete=excluded,excluded=excluded,
                   chain=chain,complete=True,stream=cfg["stream"],bb=cfg["bb"])
    _commit(folder/"summary.json",summary,readonly)
    return summary


def run(seed,rounds,*,checkpoint,bb=6,mode="mixed",limit=64,engine=True,samples=24,
        progress=None,should_stop=None,stream="train",rules=None):
    """Resume only the same training setup. No state is imported from live tables."""
    batch.integer("seed",seed,0)
    batch.integer("rounds",rounds)
    batch.integer("limit",limit,1,10000)
    if samples is not None:
        batch.integer("samples",samples,1,30000)
    if (stream not in ("train","holdout") or mode not in (*dynamic167.MODES,"mixed")
            or type(bb)!=int or bb not in (4,6) or type(engine)!=bool):
        raise ValueError("Invalid dynamic setup")
    current = training121._rules()
    if rules is not None and current!=rules:
        raise ValueError(f"训练引擎指纹已变化（启动时 {str(rules)[:12]}，当前 {current[:12]}），"
                         "已保留原断点并停止混用。请在源码稳定后重新启动训练。")
    cfg = dict(schema=252,seed=seed,rounds=rounds,bb=bb,mode=mode,limit=limit,engine=engine,
               samples=samples,stream=stream,rules=current)
    with archive123.exclusive(checkpoint):
        return _execute(Path(checkpoint),cfg,False,progress,should_stop)


def verify(checkpoint):
    """Read-only reconstruction, with no calls to the solver."""
    folder = Path(checkpoint)
    cfg = batch.read(folder/"settings.json")
    _equal(cfg["schema"],252)
    return _execute(folder,cfg,True)
