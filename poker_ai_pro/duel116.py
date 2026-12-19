"""Paired nine-seat comparison. A deal (or entire squid round) is one unit."""
from hashlib import blake2b
from math import sqrt
from statistics import mean,variance
from . import batch115


def _projection(seed):
    """Project V110 public preflop and response priors, not the full panel solver.

    No private profiles or histories. Uses the first legal preflop target and
    the postflop response prior, without a squid-specific adjustment.
    """
    from . import prebase73,postprior70
    def choose(v):
        decision=sum(e.seat==v.seat for e in v.history)
        key=repr(("prior110",seed,v.hand,v.seat,decision)).encode()
        u=int.from_bytes(blake2b(key,digest_size=8).digest(),"big")/2**64
        active=len(v.active)
        if not v.board:
            caps={s:v.stacks[s-1]+v.committed[s-1] for s in v.active}
            paid=v.call-v.due
            cost=prebase73.matched_stack(v.seat,v.active,caps,paid)
            pot=v.pot-sum(max(0,x-v.ceiling) for x in v.committed)
            jam=bool(v.facing and (v.stacks[v.facing[2]-1]==0 or v.call==v.ceiling))
            plan=prebase73.plan(v.hand,position=v.position,bb=v.bb,high=v.call,committed=paid,
                stack=v.stack,pot=pot,active=active,raises=v.raises,callers=v.callers,
                minimum=v.minimum,maximum=v.ceiling,last=v.last,facing=v.facing,
                all_in=jam,matchable=cost)
            fold=plan["mass"]["fold"]
            aggression=plan["mass"]["raise"]
            target=next(iter(plan["targets"]),None)
        else:
            (fold,_,aggression),target=postprior70.prior(v.board,v.hand,position=v.position,
                due=v.due,call=v.call,minimum=v.minimum,active=active,callers=v.callers,
                raises=v.raises,facing=v.facing,total=v.pot,stack=v.stack,last=v.last,
                bb=v.bb,defer_river_guard=True)
        if v.due and u<fold:
            return "FOLD",0
        if v.minimum is not None and target is not None and u>=1-aggression:
            if target>=v.ceiling:
                return "ALL_IN",v.ceiling
            return ("RAISE" if v.call else "BET",target)
        return ("CALL" if v.due else "CHECK",v.call)
    return choose


def _pairs(job):
    config,specs,start,stop=job
    rows=[]
    for i in range(start,stop):
        lineup=[_projection(config["seed"]+i) if x=="v110" else x for x in specs]
        first=batch115.play(config,i,lineup)
        lineup[0],lineup[8]=lineup[8],lineup[0]
        second=batch115.play(config,i,lineup)
        hands=first.hands+second.hands if config["squid"] else 2
        complete=not config["squid"] or first.complete and second.complete
        rows.append((hands,complete,first.net[1]+second.net[9],first.net[9]+second.net[1]))
    return rows


def compare(seed,hands,*,squid=False,left="balanced",right="tag",others=None,workers=2,
            bb=6,stacks=None,max_hands=128,progress=None):
    """Swap seats 1 and 9, rotate button, keep the same deal and seven opponents.

    Both arms start with the same random seed and ownership. After strategies
    diverge, each round ends independently. Censored pairs are excluded in
    full; their frequency is reported. Intervals concern complete pairs only.
    """
    if others is None:
        others=["balanced"]
    if not isinstance(others,(list,tuple)) or not 1<=len(others)<=7:
        raise ValueError("陪练策略需要 1 至 7 项")
    specs=[left,*[others[i%len(others)] for i in range(7)],right]
    size=2 if squid else 16
    config=batch115.configuration(seed,hands,squid,
        ["balanced" if s=="v110" else s for s in specs],bb,stacks,max_hands,size)
    jobs=((config,specs,i,min(i+size,hands)) for i in range(0,hands,size))
    n=total_hands=0
    x=[]
    y=[]
    deltas=[]
    excluded=[]
    for group in batch115.ordered(_pairs,jobs,workers):
        for count,complete,a,b in group:
            total_hands+=count
            if complete:
                x.append(a/(2*bb))
                y.append(b/(2*bb))
                deltas.append((a-b)/(2*bb))
            else:
                excluded.append(seed+n)
            n+=1
        if progress:
            progress(n,hands)
    m=len(deltas)
    gap=mean(deltas) if m else None
    var=variance(deltas) if m>=2 else None
    se=sqrt(var/m) if m>=2 else None
    interval=[gap-1.96*se,gap+1.96*se] if m>=2 else None
    return dict(seed=seed,units=hands,complete=m,incomplete=n-m,excluded_seeds=excluded,
                hands=total_hands,bb=bb,squid=squid,max_hands=max_hands,
                mean_bb=gap,variance=var,se=se,ci95=interval,
                left_bb=mean(x) if m else None,right_bb=mean(y) if m else None,
                deltas_bb=deltas,left=left,right=right,others=specs[1:-1],
                options=config["options"],rules=config["rules"],
                unit="鱿鱼轮" if squid else "手",
                warning="仅完整配对。95% 正态近似区间，小样本或截断时请谨慎解释。",
                baseline="V110 翻前及翻后响应先验的简化投影，不含面板求解与画像"
                         if "v110" in specs else "113 模拟策略")
