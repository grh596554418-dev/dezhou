"""Second calculation for selected paths, independent of masks and pot helpers."""
from math import fsum
from ..g54.poker_math.cards import reference_rank


def require(ok):
    if not ok:
        raise ArithmeticError("独立验算与原结算不一致，需核对模拟路径")


def rebuild(initial,wagers,events,later):
    """Repeat street debits from targets. Keep every folded contribution."""
    live=set(initial["active"])
    total=wagers.copy()
    returned=0
    for j,street in enumerate([events,*[actions for _,actions in later]]):
        posted=initial["committed"].copy() if j==0 else dict.fromkeys(wagers,0)
        for s,k,to in street:
            require(s in live)
            if k=="FOLD":
                live.remove(s)
            else:
                require(to>=posted[s])
                total[s]+=to-posted[s]
                posted[s]=to
        first,second=sorted(posted,key=posted.get,reverse=True)[:2]
        change=posted[first]-posted[second]
        require(not change or first in live)
        returned+=change
        total[first]-=change
    return total,live,returned


def settle(wagers,live,ante,bb,order,ranks):
    """Merge equal eligibility, charge one capped floor fee, then pay odd chips."""
    levels=sorted(set(wagers.values())|{0})
    groups={frozenset(live):ante} if ante else {}
    for bottom,top in zip(levels,levels[1:]):
        eligible=frozenset(s for s in live if wagers[s]>=top)
        require(bool(eligible))
        gross=sum(min(v,top)-min(v,bottom) for v in wagers.values())
        groups[eligible]=groups.get(eligible,0)+gross
    gross=sum(wagers.values())+ante
    left=rake=min(gross*3//100,3*bb)
    paid=dict.fromkeys(wagers,0)
    layers=[]
    for eligible,amount in groups.items():
        fee=min(amount,left)
        left-=fee
        best=max(ranks[s] for s in eligible)
        winners=[s for s in order if s in eligible and ranks[s]==best]
        share,odd=divmod(amount-fee,len(winners))
        for j,s in enumerate(winners):
            paid[s]+=share+int(j<odd)
        layers.append((amount,fee,eligible,frozenset(winners)))
    require(sum(paid.values())+rake==gross and not left)
    return paid,layers


def _bonus(hero,holders,winners,bb):
    if holders is None:
        return 0.
    from ..dynamic_ev165 import Dynamic
    if isinstance(holders, Dynamic):
        r = holders.round
        if hero in holders.holders or r.away-r.holders or set(winners)=={hero}:
            return 6.*bb
        awarded = int(len(winners)==1 and not holders.holders.intersection(winners))
        return 6.*bb*(1-len(r.players)/(len(r.players-r.holders)-awarded))
    after=set(holders)
    if len(winners)==1:
        after.update(winners)
    return 6.*bb if hero in after else 6.*bb-54.*bb/(9-len(after))


def confirm(*,hero,initial,wagers,actions,later,board,holes,order,ante,bb,holders,
            active,final,refund,pots,fees,winners,value,benefit):
    paid,live,back=rebuild(initial,wagers,actions,later)
    require((paid,live,back)==(final,active,refund))
    ranks={s:reference_rank((*board,*holes[s])) for s in live}
    awards,layers=settle(paid,live,ante,bb,order,ranks)
    require([(g,f,e) for g,f,e,_ in layers]==
            [(p.gross,f,frozenset(p.eligible)) for p,f in zip(pots,fees,strict=True)])
    require(layers[0][3]==frozenset(winners))
    require(value==awards[hero]-paid[hero]+wagers[hero])
    require(abs(_bonus(hero,holders,layers[0][3],bb)-benefit)<1e-8)


def river(exact,initial,wagers,hero,other,state,combos,cdf,order,ante,bb,holders):
    """Independent weighted enumeration of all opponent hands under the same prior."""
    board=tuple(state.visible_cards)
    mine=reference_rank((*board,*state.hero_cards))
    buckets={1:[],0:[],-1:[]}
    last=0
    for hand,now in zip(combos,cdf,strict=True):
        rival=reference_rank((*board,*hand))
        buckets[(mine>rival)-(mine<rival)].append(now-last)
        last=now
    require(len(combos)==990 and last>0)
    probabilities={k:fsum(m)/last for k,m in buckets.items()}
    for k,name in ((1,"win"),(0,"tie"),(-1,"loss")):
        require(abs(probabilities[k]-exact["outcomes"][name])<1e-10)
    pay=[]
    for row in exact["actions"]:
        final,live,back=rebuild(initial,wagers,row["example"],[])
        require(back==row["trace"]["refund_chips"])
        chips=extra=0.
        for k,p in probabilities.items():
            awards,layers=settle(final,live,ante,bb,order,{hero:k,other:0})
            chips+=p*(awards[hero]-final[hero]+wagers[hero])
            extra+=p*_bonus(hero,holders,layers[0][3],bb)
        pay.append((chips,extra))
    for (chips,extra),row in zip(pay,exact["actions"]):
        require(abs(chips-pay[0][0]-row["chip_ev"])<1e-7)
        require(abs(extra-pay[0][1]-row["squid_ev"])<1e-7)
    return dict(scope="river",combos=len(combos),verified=True)


def attach(data,ev,lines):
    report=data.get("independent155")
    if not report:
        return
    ev["independent155"]=report
    if report["scope"]=="river":
        lines.append("独立验算 · 逐一比较 990 种底牌的五张组合，复算跟注和弃牌结算，与原范围加权结果一致。")
    else:
        lines.append(f"独立验算 · 抽查 {report['paths']} 条路径，其中 {report['side']} 条有边池。"
                     "牌力、跨街投入、退款和本方结算一致。仅核对选中路径，不验证对手假设。")
