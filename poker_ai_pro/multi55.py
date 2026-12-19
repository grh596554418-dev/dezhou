"""Offline multiway range and response analysis for bound decision snapshots."""
from collections import Counter,defaultdict
from functools import lru_cache
from math import sqrt
from random import Random
from .foundation import derive_limits,observed_round
from .g54.poker_math.settlement import layer_pots,simulation_rules,take_rake,pot_winners,split_payout
from .g54_offline_tree import betting_round,SquidContinuations
from .pf_refine52 import setup
from .pf_ranges import COMBOS
from .post_baseline53 import prefix
from .post_range53 import ranges
from .post54 import prepare,continuation
from .g54.poker_math.cards import DECK
from .seat_rules import rotate_after,positions_by_seat
from .joint55 import deal,equity
from .response55 import choose


def _state(record):
    if record['input_snapshot']['state']['street']=='preflop':
        b,players,moves,hist,depth,dist,_,_=setup(record)
        p=derive_limits(b,continuation=True)
        weights={s:d[0] for s,d in zip(players,dist)}
        report={'seats':{s:dict(preflop=hist[s],effective_bb=depth[s]) for s in players}}
        hu,projection={},dict(status='preflop')
    else:
        b,p,moves=prefix(record)
        weights,report=ranges(b)
        hu,projection=prepare(b,p,weights,moves)
    # Replay current-street prices from ledger increments including blind money.
    ante=b.ledger.balances('ante')
    amounts=dict.fromkeys(ante,0)
    posted=Counter()
    high=raises=callers=0
    facing=None
    for e in b.ledger.entries:
        if e.kind=='ante':
            continue
        delta=-e.amount if e.kind=='refund' else e.amount
        if e.street==b.state.street:
            posted[e.seat]+=delta
            target=posted[e.seat]
            if e.kind=='blind':
                high=max(high,target)
            elif e.kind=='wager':
                if target>high:
                    facing=(target-high,sum(amounts.values()),e.seat)
                    raises+=1
                    callers=0
                    high=target
                else:
                    callers+=1
        amounts[e.seat]+=delta
    if high!=p['high'] or sum(ante.values())+sum(amounts.values())!=b.state.pot:
        raise ValueError('Price or pot not reconciled')
    p.update(raises=raises,callers=callers,facing=facing)
    return b,p,moves,weights,report,hu,projection,ante,amounts


def stats(acc,n):
    mean=acc['total']/n
    return mean,sqrt(max(0.,acc['squares']/n-mean**2)/(n-1))


class _PairedMoments:
    """Welford moments for EV_i minus EV_j within each shared trajectory."""
    def __init__(self, size):
        self.n=0
        self.rows=[[i,j,0.,0.] for i in range(size) for j in range(i+1,size)]

    def add(self, values):
        self.n+=1
        for row in self.rows:
            i,j,mean,_=row
            diff=values[i]-values[j]
            step=diff-mean
            row[2]+=step/self.n
            row[3]+=step*(diff-row[2])

    def summary(self):
        divisor=self.n*(self.n-1)
        return [dict(i=i,j=j,delta=mean,se=sqrt(max(0.,m2)/divisor))
                for i,j,mean,m2 in self.rows]


def run(record,*,samples=1000,seed=55,max_raises=3,focus=None,squid_weights=None,paired=False):
    if type(samples)!=int or not 2<=samples<=500000 or type(max_raises)!=int or not 0<=max_raises<=5:
        raise ValueError('Invalid offline budget')
    b,p,moves,weights,report,hu,projection,antes,wagers=_state(record)
    st,h=b.state,b.hero_seat
    board=tuple(st.visible_cards)
    street=len(board)
    ante=sum(antes.values())
    order=rotate_after(b.provenance['legal_rule_profile']['clockwise_dealt_seats'],st.dealer)
    pos=positions_by_seat(st.dealer,order,ring=order,heads_up_button='SB')
    bb=b.ledger.big_blind
    classic=b.provenance['game']=='classic-squid'
    fish=observed_round(st.squid_owners,st.squid_remaining,order,bb) if classic else None
    # Chip-only results are still useful, but never stand in for paired net EV.
    paired=paired and (not classic or fish is not None)
    holes,boards,ranks,sampling=deal(board,weights,samples,seed,fixed={h:tuple(st.hero_cards)})
    shares=equity(ranks)
    reference=next(a for a in moves if a[0] in ('FOLD','CHECK'))
    model=SquidContinuations(fish,squid_weights,h,reference) if fish else None
    if focus is not None:
        selection=tuple(focus)
        if selection not in moves:
            raise ValueError('Requested action outside the modeled menu')
        moves=[a for a in moves if a==selection or (fish and a==reference)]
    agg={a:Counter() for a in moves}
    if paired:
        moments=_PairedMoments(len(agg))
    response={a:defaultdict(Counter) for a in moves}
    examples={}
    pay={a:Counter() for a in moves}
    rng=Random(seed+554433)
    amounts0=p['remaining']
    effective={s:min(amounts0[s],amounts0[h]) for s in weights if s!=h}

    @lru_cache(8192)
    def layers(live,amounts,flop):
        pots=layer_pots(antes,dict(zip(order,amounts)),live,merge=True)
        fee,fees=take_rake(pots,('2s','3s','4s') if flop else (),simulation_rules(),[],big_blind=bb)
        return pots,fee,fees

    streets=(street,*[j for j in (3,4,5) if j>street])
    for i in range(samples):
        hands={s:COMBOS[int(ids[i])] for s,ids in holes.items()}
        rank={s:int(v[i]) for s,v in ranks.items()}
        future=tuple(DECK[int(c)] for c in boards[i])
        rolls=rng.getrandbits(60)
        # Every candidate starts at draw zero on each street. Share only
        # the identical prefix of that stream within this one trajectory.
        streams={}
        bon={}
        for move in moves:
            t=agg[move]
            live=p['active']
            amounts=wagers
            trace=[]
            refunds=0
            saw_flop=street>=3
            for k in streets:
                if k==street:
                    state=p
                else:
                    if len(live)<2:
                        break
                    saw_flop=True
                    stacks={s:amounts0[s]+wagers[s]-amounts[s] for s in order}
                    if any(v<0 for v in stacks.values()):
                        raise ArithmeticError('Negative stack')
                    pending={s for s in live if stacks[s]>0}
                    if len(pending)<2:
                        break
                    state=dict(active=live,pending=pending,order=order,remaining=stacks,acted={},
                               high=0,last_full=bb,committed=dict.fromkeys(order,0),raises=0,callers=0,facing=None)
                if k not in streams:
                    streams[k]=([],Random(rolls+k).random)
                draws,next_roll=streams[k]
                cursor=0
                shown=future[:k]
                def decide(s,due,call,minimum,players,callers,raises,facing,total,stacks,*,context):
                    pending,funded,commits,invested,high=context
                    last=not ((pending&funded)-{s})
                    limit=invested[s]+stacks[s]
                    price_pot=ante+sum(x if x<limit else limit for x in invested.values())
                    nonlocal cursor
                    if cursor==len(draws):
                        draws.append(next_roll())
                    roll=draws[cursor]
                    cursor+=1
                    action=choose(shown,hands[s],pos[s],due,call,minimum,players,callers,raises,
                                  facing,price_pot,stacks[s],last,roll,bb)
                    if k==street and s!=h and raises==1 and min(due,stacks[s]) in hu and move[0] in ('ALL_IN','BET'):
                        if action[0] not in ('RAISE','ALL_IN'):
                            if cursor==len(draws):
                                draws.append(next_roll())
                            kind=continuation(hu,hands[s],min(due,stacks[s]),draws[cursor],0)
                            cursor+=1
                            action=(kind,call if kind=='CALL' else 0)
                        t['hu']+=1
                    return action
                live,amounts,events,capped,refund=betting_round(state,amounts,move if k==street else None,
                                                decide,max_raises=max_raises,contextual=True)
                refunds+=refund
                t['truncated']+=capped
                if len(state['active'])>2 and len(live)==2:
                    t['to_hu']+=1
                if k==street:
                    # Track direct calls to the initial price before the first increase.
                    high=max(p['high'],move[1])
                    called=0
                    raised=False
                    for s,kind,x in events[1:]:
                        response[move][s][kind]+=1
                        if x>high:
                            raised=True
                        elif not raised and kind in ('CALL','ALL_IN'):
                            called+=1
                    t['multi']+=called>=2
                    t['reraise']+=raised and (p['raises']>0 or move[1]>p['high'])
                    t['aggression']+=raised
                    t['calls']+=called
                if i==0:
                    trace.append((k,events))
            a=tuple(amounts[s] for s in order)
            pots,fee,fees=layers(tuple(sorted(live)),a,saw_flop)
            paid=Counter()
            winners=[]
            for pot,tax in zip(pots,fees,strict=True):
                best=pot_winners(pot,rank)
                winners.append(best)
                paid.update(dict(split_payout(pot.gross,tax,best,st.dealer,clockwise_order=order)))
            if sum(paid.values())+fee!=ante+sum(a) or any(amounts[s]-wagers[s]>amounts0[s] for s in order):
                raise ArithmeticError('Settlement or stack invariant violated')
            for s in weights:
                pay[move][s]+=paid[s]-amounts[s]+wagers[s]
            chip=paid[h]-amounts[h]+wagers[h]
            t['chip']+=chip
            t['fee']+=fee
            t['refund']+=refunds
            t['side']+=len(pots)>1
            t['current']=chip
            bon[move]=model.observe(move,winners[0]) if model else 0.
            if i==0:
                examples[move]=dict(path=trace,refund=refunds,pots=[dict(gross=x.gross,fee=f,eligible=x.eligible,winners=w)
                    for x,f,w in zip(pots,fees,winners)])
        if paired:
            values=[]
        for move,t in agg.items():
            extra=bon[move]-bon[reference] if fish else 0.
            value=t['current']+extra
            if paired:
                values.append(value)
            t['total']+=value
            t['squares']+=value*value
            t['fish']+=extra
        if paired:
            moments.add(values)
    rows=[]
    for move,t in agg.items():
        mean,se=stats(t,samples)
        seat_ev={s:x/samples for s,x in pay[move].items()}
        if abs(sum(seat_ev.values())+t['fee']/samples-st.pot)>1e-6:
            raise ArithmeticError('Incremental ledger mismatch')
        rows.append(dict(action=move[0],target=move[1],chip_ev=t['chip']/samples,seat_chip_ev=seat_ev,
            squid_delta=t['fish']/samples if fish else None,combined_ev=None if classic and not fish else mean,
            standard_error=se,high_sampling_error=se>.25*bb or samples<400,side_pot_rate=t['side']/samples,
            average_rake=t['fee']/samples,average_refund=t['refund']/samples,
            expected_direct_calls=t['calls']/samples,multiple_call_rate=t['multi']/samples,
            subsequent_increase_rate=t['aggression']/samples,reraise_rate=t['reraise']/samples,
            reduced_to_two_rate=t['to_hu']/samples,root_responses=dict(response[move]),
            suppressed_raise_options=t['truncated'],hu_projection_draws=t['hu'],example=examples[move]))
        if model:
            rows[-1]['squid']=model.summary(move,samples)
    return dict(status='approximate',street=st.street,dealt=len(order),active=len(weights),samples=samples,
        seed=seed,big_blind=bb,positions=pos,prior_callers=p['callers'],prior_increases=p['raises'],ranges=report,
        equity=shares,sampling=sampling,actions=rows,effective=effective,projection=projection,
        inherited_from_multiway=len(order)>2 and len(weights)==2,
        **(dict(squid=model.info) if model else {}),
        **(dict(paired=moments.summary()) if paired else {}),
        assumptions=['Independent per-seat priors conditioned on physical card removal. Folded holes marginalized without range inference.',
                     'Sample once per trajectory, including transitions to heads-up. Restricted sequential response heuristics.',
                     'Flop seen, floor, main first. '+model.info['assumption'] if model else
                     'Flop seen, floor, main first. Missing squid inputs.' if classic else
                     'Flop seen, floor, main first. Equal future squid risk when fully observed.'],
        limits='Scenario estimates, not equilibrium. MC error excludes model bias. Examples are synthetic continuations.')


def refine(record,focus,*,budget=50000,seed=55,max_raises=3,squid_weights=None):
    """Use an independent pilot to fix the size of the final simulation."""
    if type(budget)!=int or not 1000<=budget<=500000:
        raise ValueError('Refinement requires a final budget from 1000 to 500000')
    def selected(out):
        return next(a for a in out['actions'] if (a['action'],a['target'])==tuple(focus))
    pilot=run(record,focus=focus,samples=1000,seed=seed,max_raises=max_raises,squid_weights=squid_weights)
    error=selected(pilot)['standard_error']
    n=min(budget,max(1000,round(1000*(error/1.05)**2)))
    out=run(record,focus=focus,samples=n,seed=seed+1000003,max_raises=max_raises,squid_weights=squid_weights)
    out['refinement']=dict(focus=focus,pilot_se=error,pilot_samples=1000,budget=budget,
        achieved=not selected(out)['high_sampling_error'],final_se=selected(out)['standard_error'])
    return out


def analyze(record,*,samples=None,budget=300000,**kwargs):
    try:
        if samples is None and 'focus' not in kwargs:
            from .precision56 import adaptive
            return adaptive(record,budget=budget,**kwargs)
        return run(record,samples=1000 if samples is None else samples,**kwargs)
    except (ValueError,TypeError,KeyError,AttributeError,IndexError) as exc:
        return dict(status='unknown',reason=str(exc),actions=[])


if __name__=='__main__':
    import argparse,json
    from pathlib import Path
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('snapshot',type=Path)
    p.add_argument('--samples',type=int,help='Use fixed draws instead of adaptive precision')
    p.add_argument('--seed',type=int,default=55)
    p.add_argument('--refine',nargs=2,metavar=('KIND','TARGET'))
    p.add_argument('--budget',type=int,help='Maximum main draws per action (default 300000, or 50000 for --refine)')
    p.add_argument('--squid-weights',nargs=9,type=float,help='Relative future award weights by seat 1 to 9')
    args=p.parse_args()
    record=json.loads(args.snapshot.read_bytes())
    limits={} if args.budget is None else {'budget':args.budget}
    output=(refine(record,(args.refine[0],int(args.refine[1])),seed=args.seed,squid_weights=args.squid_weights,**limits)
            if args.refine else analyze(record,samples=args.samples,seed=args.seed,squid_weights=args.squid_weights,**limits))
    print(json.dumps(output,
                     indent=2,ensure_ascii=False,allow_nan=False))
