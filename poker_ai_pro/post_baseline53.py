"""Offline postflop scenario analysis. Only the validated decision prefix is read."""
from bisect import bisect_right
from collections import Counter
from functools import lru_cache
from itertools import accumulate
from math import sqrt
from random import Random
from .foundation import bind_input,derive_limits,LegalActionEngine,layer_pots,simulation_rules,take_rake,observed_round
from .pf_pay52 import continuations
from .g54.poker_math.settlement import payout
from .g54.poker_math.hand_masks import mask_rank
from .g54.poker_math.cards import DECK,RANKS
from .g54.state import TableState
from .g54_offline_tree import betting_round,validate_route,as_route
from .pf_ranges import COMBOS
from .seat_rules import rotate_after
from .post_range53 import ranges
from .post_texture53 import describe
from .post_hu53 import compare


def prefix(record):
    snap=record['input_snapshot']
    replay=snap['replay']
    state=TableState(**{k:tuple(v) if isinstance(v,list) else v for k,v in snap['state'].items()})
    if state.street not in ('flop','turn','river'):
        raise ValueError('Only flop, turn and river snapshots are supported')
    validate_route(replay)
    if len(as_route(replay['panel_route'],state.street,replay['frame']))!=len(replay['panel_route']):
        raise ValueError('Route evidence is not a decision prefix')
    b=bind_input(state,replay)
    p=derive_limits(b,continuation=True)
    p.update(raises=sum(x['kind'] in ('raise','bet') and x['street']==state.street for x in replay['panel_route']),
             callers=0,facing=None)
    menu=LegalActionEngine().generate(b,derive_limits(b))
    choices={}
    owing=p['high']-p['committed'][b.hero_seat]
    for a in menu:
        kind,lo,hi,step=(a[k] for k in ('action_type','min_amount','max_amount','step'))
        targets={lo,hi}
        if hi>lo:
            for f in (1/3,.5,.75,1.,1.5):
                target=p['high']+f*(state.pot+owing)
                targets.add(max(lo,min(hi,lo+round((target-lo)/step)*step)))
        for target in sorted(targets):
            LegalActionEngine().validate(a,target)
            choices[kind=='FOLD',target]=(kind,target)
    return b,p,list(choices.values())


@lru_cache(65536)
def features(board,hand):
    rank=mask_rank(board+hand)
    hole={RANKS.index(c[0])+2 for c in hand}
    top=max(RANKS.index(c[0])+2 for c in board)
    score=(.12,.39,.72,.82,.88,.92,.97,.992,1.)[rank[0]]
    if rank[0]==0:
        score+=.05*sum(x>top for x in hole)
    elif rank[0]==1:
        score=(.63 if rank[1]>=top else .41) if rank[1] in hole else .24
    if len(board)==5 and rank==mask_rank(board):
        score=.18
    if len(board)<5:
        cards=board+hand
        flush=any(sum(c[1]==s for c in cards)==4 for s in {c[1] for c in hand})
        ranks={RANKS.index(c[0])+2 for c in cards}
        if 14 in ranks:
            ranks.add(1)
        outs={next(iter(w-ranks)) for i in range(1,11) for w in [set(range(i,i+5))]
              if len(w-ranks)==1 and (w&hole or (1 in w and 14 in hole))}
        if rank[0]<4:
            score+= (.18*flush+.075*min(2,len(outs)))*(1 if len(board)==3 else .70)
    return min(score,1.)


def response(board,hand,price,pot,players,last,roll,can_raise):
    """Only the acting player's cards, public prefix and one policy random number."""
    score=features(board,hand)
    if price:
        need=price/(pot+price)
        attack=(.45 if score>.83 else .09 if score>.65 else .015)/max(1,players-1)
        if can_raise and roll<attack:
            return 'RAISE'
        defend=max(.01,min(1.,.52+2.35*(score-need-.14)-.045*(players-2)+.03*last))
        return 'CALL' if roll<defend else 'FOLD'
    freq=(.77 if score>.71 else .42 if score>.42 else .18)+.10*last-.045*(players-2)
    return 'BET' if can_raise and roll<max(.025,freq) else 'CHECK'


def run(record, samples=1200,seed=53,*,refined=True,squid_weights=None):
    if type(samples)!=int or not 2<=samples<=50000:
        raise ValueError('Invalid draw count')
    b,initial,choices=prefix(record)
    hero,st=b.hero_seat,b.state
    weights,report=ranges(b)
    from .post54 import prepare,continuation
    calibrated,cal_report=prepare(b,initial,weights,choices) if refined else ({},dict(status='v53'))
    board,hand=st.visible_cards,st.hero_cards
    order=rotate_after(b.provenance['legal_rule_profile']['clockwise_dealt_seats'],st.dealer)
    bb=b.ledger.big_blind
    opp=[s for s in order if s in initial['active'] and s!=hero]
    avail=[c for c in DECK if c not in board+hand]
    pairs=[(i,h) for i,h in enumerate(COMBOS) if not set(h).intersection(board+hand)]
    distributions={s:list(accumulate(float(weights[s][i]) for i,_ in pairs)) for s in opp}
    if any(t[-1]<=0 for t in distributions.values()):
        raise ValueError('No compatible opponent range')
    wagers=b.ledger.balances('blind','wager')
    for e in b.ledger.entries:
        if e.kind=='refund':
            wagers[e.seat]-=e.amount
    antes=b.ledger.balances('ante')
    ante=sum(antes.values())
    if ante+sum(wagers.values())!=st.pot:
        raise ValueError('Pot mismatch')
    classic=b.provenance['game']=='classic-squid'
    fish=observed_round(st.squid_owners,st.squid_remaining,order,bb) if classic else None
    if fish:
        current,values=continuations(fish,squid_weights)
    rng=Random(seed)
    effective={s:min(initial['remaining'][hero],initial['remaining'][s]) for s in opp}
    rules=simulation_rules()

    @lru_cache(4096)
    def settled(live,amounts):
        pots=layer_pots(antes,dict(zip(order,amounts)),live,merge=True)
        if sum(p.gross for p in pots)!=ante+sum(amounts):
            raise ValueError('Settlement mismatch')
        _,fees=take_rake(pots,board,rules,[],big_blind=bb)
        return pots,fees

    agg={a:Counter() for a in choices}
    equity=0.
    next_cards={}
    reference=next(x for x in choices if x[0] in ('FOLD','CHECK'))
    for _ in range(samples):
        for attempt in range(5000):
            holes={s:pairs[bisect_right(t,rng.random()*t[-1],0,len(t)-1)][1] for s,t in distributions.items()}
            used=set().union(*holes.values())
            if len(used)==2*len(opp):
                break
        else:
            raise ValueError('Joint range collision limit')
        holes[hero]=hand
        final=board+tuple(rng.sample([c for c in avail if c not in used],5-len(board)))
        ranks={s:mask_rank(final+h) for s,h in holes.items()}
        best=max(ranks.values())
        share=float(ranks[hero]==best)/sum(x==best for x in ranks.values())
        equity+=share
        if len(board)<5:
            node=next_cards.setdefault(final[len(board)],[0,0.])
            node[0]+=1
            node[1]+=share
        chance=rng.getrandbits(64)

        def cash(live,w):
            pots,fees=settled(tuple(sorted(live)),tuple(w[s] for s in order))
            won=payout(pots,fees,ranks,st.dealer,hero,clockwise_order=order)
            bonus=0.
            if fish:
                main=pots[0].eligible
                best=max(ranks[s] for s in main)
                award=fish.award_for_pot({s for s in main if ranks[s]==best})
                bonus=values[award or 0][hero]
            return won-(w[hero]-wagers[hero]),bonus,won

        fish_results={}
        for move in choices:
            t=agg[move]
            p=initial
            amounts=wagers
            live=p['active']
            for count in range(len(board),6):
                shown=final[:count]
                rolls=Random(chance+count)
                if count>len(board):
                    rem={s:initial['remaining'][s]-amounts[s]+wagers[s] for s in order}
                    pending={s for s in live if rem[s]>0}
                    if hero not in live or len(pending)<2:
                        break
                    p=dict(active=live,pending=pending,order=order,remaining=rem,acted={},high=0,
                           last_full=bb,committed=dict.fromkeys(order,0),raises=0,callers=0,facing=None)
                last=next(s for s in reversed(order) if s in live)
                def choose(s,due,call,minimum,players,callers,raises,facing,total,stacks):
                    pot=total+ante
                    roll=rolls.random()
                    cost=min(due,stacks[s])
                    if (count==len(board) and cost in calibrated and s!=hero and raises==1
                            and move[0] in ('BET','ALL_IN')):
                        score=features(shown,holes[s])
                        attack=(.45 if score>.83 else .09 if score>.65 else .015) if minimum is not None else 0.
                        act=continuation(calibrated,holes[s],cost,roll,attack)
                        t['calibrated']+=1
                    else:
                        act=response(shown,holes[s],cost,pot,players,s==last,roll,minimum is not None)
                    if act=='FOLD':
                        return act,0
                    if act in ('CHECK','CALL'):
                        return act,call
                    fraction=.75 if features(shown,holes[s])>.71 else .5
                    return act,min(call-due+stacks[s],max(minimum,call+round((pot+due)*fraction)))
                if count==len(board):
                    first=move
                else:
                    actor=next(s for s in order if s in pending)
                    first=choose(actor,0,0,min(bb,rem[actor]),len(live),0,0,None,sum(amounts.values()),rem)
                live,amounts,events,_,_=betting_round(p,amounts,first,choose,max_raises=2)
                if count==len(board):
                    checkdown=cash(live,amounts)
                    t['raised']+=any(k in ('BET','RAISE') for _,k,_ in events[1:])
                    t['uncontested']+=live=={hero}
                else:
                    t['future_bet']+=int(any(k in ('BET','RAISE') for _,k,_ in events))
            chip,bonus,won=cash(live,amounts)
            fish_results[move]=bonus
            diff=chip-checkdown[0]
            t['checkdown']+=checkdown[0]
            t['gain']+=max(0,diff)
            t['loss']+=max(0,-diff)
            t['gross']+=won
            t['base_gross']+=checkdown[2]
            t['chips']+=chip
            t['current']=chip
        for move,t in agg.items():
            extra=fish_results[move]-fish_results[reference]
            t['bonus']+=extra
            t['square']+=(t['current']+extra)**2

    rows=[]
    for (kind,target),t in agg.items():
        value=(t['chips']+t['bonus'])/samples
        se=sqrt(max(0.,t['square']/samples-value**2)/(samples-1))
        rows.append(dict(action=kind,target=target,chip_ev=t['chips']/samples,
                         calibrated_draws=t['calibrated'],
                         squid_delta=t['bonus']/samples if fish else None,
                         combined_ev=None if classic and not fish else value,se=se,
                         checkdown_ev=t['checkdown']/samples,
                         future_upside=t['gain']/samples,future_downside=t['loss']/samples,
                         gross_realization=t['gross']/t['base_gross'] if t['base_gross'] else None,
                         facing_aggression=t['raised']/samples,won_uncontested=t['uncontested']/samples,
                         future_betting_streets=t['future_bet']/samples))
    due=min(initial['remaining'][hero],initial['high']-initial['committed'][hero])
    return dict(status='approximate',street=st.street,samples=samples,seed=seed,
                call_cost=due,raw_call_price=due/(st.pot+due),response_model=cal_report,
                high_se_actions=[(x['action'],x['target']) for x in rows if x['se']>.25*bb],
                squid_unknown=classic and not fish,
                heads_up_reference=compare(b,initial,weights,choices),
                texture=describe(board,hand),ranges=report,showdown_share=equity/samples,
                effective=effective,spr={s:x/st.pot for s,x in effective.items()},
                conditional_share={c:dict(draws=n,share=x/n) for c,(n,x) in next_cards.items()},
                squid_reference=reference if fish else None,actions=rows,
                **(dict(squid_forecast=current,squid_basis='difference to reference included once')
                   if fish else {}),
                assumptions=['restricted continuation, two increases per street','flop seen, floor, main first',
                             'weighted future awards' if fish and squid_weights is not None else
                             'equal future squid risk only with complete status','no historical profile overlay'],
                limits='Conditional draws and EV are estimates. SE excludes range and response model bias.')


def analyze(record,**kwargs):
    try:
        return run(record,**kwargs)
    except (ValueError,KeyError,IndexError,TypeError,AttributeError) as exc:
        return dict(status='unknown',reason=str(exc),actions=[])


if __name__=='__main__':
    import argparse,json
    from pathlib import Path
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('record',type=Path)
    p.add_argument('--samples',type=int,default=1200)
    p.add_argument('--seed',type=int,default=53)
    p.add_argument('--squid-weights',type=float,nargs=9)
    a=p.parse_args()
    print(json.dumps(analyze(json.loads(a.record.read_bytes()),samples=a.samples,seed=a.seed,
                             squid_weights=a.squid_weights),
                     ensure_ascii=False,allow_nan=False,indent=2))
