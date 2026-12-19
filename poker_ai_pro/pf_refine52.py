"""Offline v52 restricted preflop analysis. No real-time or DB integration."""
from itertools import product
from functools import lru_cache
import numpy as np
from .pf_ranges import COMBOS,hand_class
from .pf_solver import solve_two,solve_many
from .preflop_baseline import sizes,audited_snapshot,derive_limits,positions_by_seat
from .pf_pay52 import Cash
from .pf_tree52 import play
from .pf_cal52 import scores
from .pf_draw52 import sample


def setup(record):
    b,menu=audited_snapshot(record)
    st,r,h=b.state,b.provenance,b.hero_seat
    ring=r['legal_rule_profile']['clockwise_dealt_seats']
    pos=positions_by_seat(st.dealer,ring,ring=ring,heads_up_button='SB')
    info=derive_limits(b,continuation=True)
    paid,stack=info['committed'],info['remaining']
    players=[h]+[s for s in ring if s!=h and s in info['active']]
    bb=r['blinds'][1]
    moves=sizes(menu,info['high'],paid[h],st.pot,bb)
    hist={s:[] for s in ring}
    current=b.ledger.balances('blind')
    for row in r.get('panel_route',()):
        s=row['seat']
        peak=max(current.values())
        current[s]+=row.get('amount') or 0
        label=row['kind']
        if label in ('call','raise','bet'):
            if current[s]>peak:
                label='raise' if peak==bb else 'reraise'
                if not stack[s] and current[s]==paid[s]:
                    label='allin'
            else:
                label='limp' if peak==bb else 'call'
        hist[s].append((label,current[s]/bb))
    cap={s:paid[s]+stack[s] for s in players}
    depth={s:min(cap[s],max(cap[t] for t in players if t!=s))/bb for s in players}
    idx=COMBOS.index(next(c for c in COMBOS if set(c)==set(st.hero_cards)))
    distributions=[_cached(depth[s],pos[s],tuple(hist[s])) for s in players]
    voters=[j for j,s in enumerate(players[1:]) if stack[s]>0]
    return b,players,moves,hist,depth,distributions,idx,voters


@lru_cache(256)
def _cached(depth,position,hist):
    return scores(depth,position,hist)


def expand(stats,k):
    # Trit 2 means either style. Expand disjoint subcubes along every axis.
    t=stats.reshape([3]*k+[-1])
    for j in range(k):
        t=np.take(t,[0,1],axis=j)+np.take(t,[2],axis=j)
    return t.reshape(2**k,-1)


def batch(b,cash,move,values,ranks,voters):
    n,m=values.shape
    k=len(voters)
    result=np.zeros((3**k,m+6))
    row=np.arange(n)
    bits=1<<np.arange(k)
    fixed=np.zeros(n,dtype=int)
    loose=fixed.copy()
    while row.size:
        styles=np.zeros((len(row),m-1),dtype=int)
        styles[:,voters]=(loose[:,None]&bits)!=0
        path=play(b,move,values[row],styles)
        chips,bonus,adj=cash.settle(path,ranks[row])
        utility=chips.copy()
        if bonus is not None:
            utility+=bonus
        utility[:,0]+=adj
        mask=(path['sensitive'][:,voters].astype(int)@bits)&~fixed
        assigned=fixed|mask
        code=np.where(assigned[:,None]&bits,(loose[:,None]&bits)!=0,2)@(3**np.arange(k)[::-1])
        extra=[np.ones(len(row)),utility[:,0]**2,chips[:,0],adj,
               (path['raises']>0).astype(float),path['raises'].astype(float)]
        for j,x in enumerate([*utility.T,*extra]):
            result[:,j]+=np.bincount(code,weights=x,minlength=len(result))
        # Partition the complement by its first differing sensitive bit.
        a,j=np.nonzero(mask[:,None]&bits)
        row=row[a]
        fixed=fixed[a]|(mask[a]&((bits[j]<<1)-1))
        loose=loose[a]|bits[j]
    full=expand(result,k)
    if not np.all(full[:,m]==n):
        raise ArithmeticError('Response partition not exhaustive')
    return full


def compute(record,*,seed=52,budget=524288,iterations=500,squid_weights=None):
    if type(budget)!=int or not 2<=budget<=4194304 or type(iterations)!=int or not 1<=iterations<=5000:
        raise ValueError('Invalid offline budget')
    b,players,moves,hist,depth,dist,idx,voters=setup(record)
    m=len(players)
    cash=Cash(b,players,squid_weights=squid_weights)
    rng=np.random.default_rng(seed)
    profiles=list(product((0,1),repeat=len(voters)))
    totals=np.zeros((len(moves),len(profiles),m+6))
    todo=list(range(len(moves)))
    done=0
    # Common draws reduce pairwise comparison noise. Retain accumulated batches.
    while todo:
        n=min(budget-done, max(4096,min(16384,done)))
        pairs,ranks=sample(rng,tuple(b.state.hero_cards),[x[0] for x in dist[1:]],n)
        values=np.empty((n,m))
        values[:,0]=dist[0][1][idx]
        for j in range(1,m):
            values[:,j]=dist[j][1][pairs[:,j-1]]
        done+=n
        more=[]
        for i in todo:
            totals[i]+=batch(b,cash,moves[i],values,ranks,voters)
            t=totals[i]
            se=np.sqrt(np.maximum(0,t[:,m+1]-t[:,0]**2/done)/(done*(done-1)))
            if done<budget and se.max()>1.45:
                more.append(i)
        todo=more
    means=totals/totals[:,:,m,None]
    game={(i,*p):tuple(map(float,means[i,j,[0,*[v+1 for v in voters]]]))
          for i in range(len(moves)) for j,p in enumerate(profiles)}
    if not voters:
        best=int(np.argmax(means[:,0,0]))
        sol=dict(method='fixed_showdown',policies=[[float(i==best) for i in range(len(moves))]],
                 values=[float(means[best,0,0])],gap=0.)
    elif len(voters)==1:
        sol=solve_two(means[:,:,0].tolist())
        sol['objective']='hero maximin only, not opponent utility'
    else:
        sol=solve_many(game,iterations=iterations)
        if sol['gap']>.6 and iterations<5000:
            sol=solve_many(game,iterations=min(5000,4*iterations))
    actions=[]
    def bounds(x):
        return [float(x.min()),float(x.max())]
    for i,(kind,target) in enumerate(moves):
        t=means[i]
        n=int(totals[i,0,m])
        err=float(np.sqrt(np.maximum(0,t[:,m+1]-t[:,0]**2)/(n-1)).max())
        actions.append(dict(action=kind,target=target,samples=n,policy=sol['policies'][0][i],
            model_interval=bounds(t[:,0]),chip_interval=bounds(t[:,m+2]),
            squid_interval=bounds(t[:,0]-t[:,m+2]-t[:,m+3]) if cash.fish else None,
            realization_adjustment=bounds(t[:,m+3]),raised_again=bounds(t[:,m+4]),
            mean_additional_raises=bounds(t[:,m+5]),max_mc_se=err,high_sampling_error=n<400 or err>1.5))
    return dict(status='approximate',hero_class=hand_class(b.state.hero_cards),history=hist,
        effective_bb=depth,solution=sol,actions=actions,seed=seed,budget=budget,
        voters=[players[v+1] for v in voters],profiles=len(profiles),
        squid_unknown=cash.requested and not cash.fish,
        **(dict(squid_forecast=cash.current,squid_basis='absolute terminal transfer included once')
           if cash.fish else {}),
        warnings=[label for cond,label in [(any(a['high_sampling_error'] for a in actions),'sampling'),
                  (sol['gap']>.6,'deviation'),(cash.requested and not cash.fish,'squid unavailable'),
                  (any(d<20 or d>400 for d in depth.values()),'depth outside 20-400')] if cond],
        assumptions=['restricted response policies','heuristic postflop realization',
                     'flop seen floor main first','weighted future awards' if cash.fish and squid_weights is not None
                     else 'equal future risk if squid confirmed'],
        limitations='Sample errors do not include calibration, abstraction or policy selection bias.')


def analyze(record,**kwargs):
    try:
        return compute(record,**kwargs)
    except (ValueError,TypeError,KeyError,AttributeError,IndexError) as exc:
        return dict(status='unknown',reason=str(exc),actions=[])


if __name__=='__main__':
    import argparse,json
    from pathlib import Path
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot',type=Path)
    parser.add_argument('--budget',type=int,default=524288)
    parser.add_argument('--seed',type=int,default=52)
    parser.add_argument('--squid-weights',type=float,nargs=9)
    args=parser.parse_args()
    print(json.dumps(analyze(json.loads(args.snapshot.read_bytes()),seed=args.seed,budget=args.budget,
                             squid_weights=args.squid_weights),
                     ensure_ascii=False,allow_nan=False,indent=2))
