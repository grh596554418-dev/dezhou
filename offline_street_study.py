"""Offline synthetic 3..9 seat restricted policy studies; no live entry point."""
import itertools as it,json,random,hashlib,sys,math
from pathlib import Path
from statistics import mean,stdev
from poker_ai_pro.g54_offline_tree import betting_round
from poker_ai_pro.g54.poker_math.settlement import layer_pots
from poker_ai_pro.g54.poker_math.cards import DECK,validate_cards
from poker_ai_pro.g54.poker_math.hand_masks import mask_rank

# Seat 1 SB, seat 2 BB, last seat BTN. Hypothetical known cards for evaluation ONLY.
holes=['AhQh','KdKc','JsTs','9d9s','Ad5d','8h8c','AsJc','6h6c','3h3c']
flop=['Qs','Jd','4s']
def runouts(n,pre=False):
    used=validate_cards(sum(([h[:2],h[2:]] for h in holes[:n]),[])+([] if pre else flop))
    deck=[c for c in DECK if c not in used]
    rng=random.Random(443+n+100*pre)
    return [rng.sample(deck,5) if pre else flop+rng.sample(deck,2) for _ in range(64)]

def play(n,board,opening,policy=(1,1),pre=False,full=False,folds=(),passive=False):
    if not 3<=n<=9 or (not pre and (opening not in (0,12,24) or board[:3]!=flop)) or len(board)!=5:raise ValueError("scenario")
    validate_cards(board+sum(([h[:2],h[2:]] for h in holes[:n]),[]))
    seats=list(range(1,n+1));active=set(seats)
    # Postflop baseline all players have called 6 preflop.
    w={s:({1:3,2:6}.get(s,0) if pre else 6) for s in seats}
    start=w.copy()
    funds={s:(36 if s==2 else 180) for s in seats} # after ante
    history=[];refunds=0
    for street,count in [('preflop',0),('flop',3),('turn',4),('river',5)]:
        if not pre and not count:continue
        if len(active)<2:break
        visible=board[:count]
        order=seats[2:]+seats[:2] if not count else seats
        remaining={s:funds[s]-w[s] for s in seats}
        pending={s for s in active if remaining[s]}
        if len(pending)<2:break
        commits=w.copy() if not count else dict.fromkeys(seats,0)
        first=next(s for s in order if s in pending)
        high=max(commits.values())
        state=dict(order=order,active=active,pending=pending,remaining=remaining,committed=commits,
                   acted={},high=high,last_full=6,raises=0,callers=0,facing=None)
        if not count:
            assert first==3 and opening in (6,18,60,180)
            action=('CALL' if opening==6 else 'RAISE',opening)
        else:
            target=0 if pre or (passive and count>3) else opening if count==3 else (12 if count==4 else 18)
            if count>3 and visible[-1][0]=='A':target=0
            target=min(target,remaining[first])
            action=('BET',target) if target else ('CHECK',0)
        def choose(s,due,call,minimum,alive,callers,raises,facing,pot,stacks):
            if due and s in folds:return 'FOLD',0
            if not due:return 'CHECK',0
            if not count:
                if s==1 and opening==180:return 'FOLD',0
                return 'CALL',call
            if count==3 and s==2 and raises==1 and policy[0] and minimum:
                return 'RAISE',minimum
            if count==3 and s==3 and raises==2 and policy[1] and minimum:
                return 'RAISE',minimum
            if s>=4 and not full:return 'FOLD',0
            return 'CALL',call
        active,w,actions,capped,refund=betting_round(state,w,action,choose,max_raises=3)
        refunds+=refund
        assert sum(a[1] in ("BET","RAISE") for a in actions)<=3 and all(0<=v<=funds[s] for s,v in w.items())
        history.append(dict(street=street,board=visible,actions=actions,depth_limited=capped,refund=refund,paid=w.copy()))
    pots=layer_pots(dict.fromkeys(seats,3),w,active)
    gross=sum(w.values())+3*n
    assert sum(p.gross for p in pots)==gross
    fee=min(.03*gross,18)
    ranks={s:mask_rank(board+[holes[s-1][:2],holes[s-1][2:]]) for s in active}
    payout=dict.fromkeys(seats,0.)
    layers=[]
    for p in pots:
        assert p.eligible and set(p.eligible)<=active
        best=max(ranks[s] for s in p.eligible)
        winners=[s for s in p.eligible if ranks[s]==best]
        rake=p.gross*fee/gross
        for s in winners:payout[s]+=(p.gross-rake)/len(winners)
        layers.append(dict(gross=p.gross,eligible=p.eligible,winners=winners,rake=rake))
    assert abs(sum(payout.values())+fee-gross)<1e-8
    return dict(actions=history,layers=layers,refund=refunds,rake=fee,gross=gross,
       dead=sum(w[s]+3 for s in seats if s not in active),
       net=[payout[s]-w[s]+start[s] for s in seats])

def evaluate(n,x,policy=(1,1),pre=False):
    runs=[play(n,b,x,policy,pre) for b in runouts(n,pre)]
    rows=list(zip(*(r['net'] for r in runs)))
    return dict(ev=list(map(mean,rows)),se=[stdev(row)/8 for row in rows],trace=runs[0])

def optimize():
    import numpy as np
    # Simultaneous choice of complete restricted policies before seeing turn/river.
    profiles=list(it.product([0,12,24],range(2),range(2)))
    remaining=[c for c in DECK if c not in flop+sum(([h[:2],h[2:]] for h in holes[:3]),[])]
    boards=[flop+list(d) for d in it.permutations(remaining,2)]
    assert len(boards)==1806
    payoff=np.array([np.mean([play(3,board,x,(a,b))['net'] for board in boards],axis=0) for x,a,b in profiles]).reshape(3,2,2,3)
    regret=np.stack([payoff[...,s].max(axis=s,keepdims=True)-payoff[...,s] for s in range(3)],-1)
    best=int(regret.max(axis=-1).argmin())
    return dict(profile=profiles[best],gain=regret.reshape(-1,3)[best].tolist(),profiles=profiles,
                values=payoff.reshape(-1,3).tolist(),method='minimum maximum gain from unilateral pure policy switch over all 1806 ordered runouts')
def main():
    out=Path('poker_ai_pro_reports/offline_43_44');out.mkdir(exist_ok=True)
    data=dict(scope='fixed hypothetical hands, chip only, continuous 3% cap 18 proportional; no squid',
        source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),python=sys.version,hands=holes,
        samples=64,post={},pre={},optimization=optimize())
    for n in range(3,10):
        cases={x:evaluate(n,x) for x in [0,12,24]}
        data['post'][n]=cases
        trace=cases[12]['trace']
        assert len(trace['layers'])>=2 and trace['dead']==9*(n-3)
        assert [a[0] for a in trace['actions'][0]['actions']]==list(range(1,n+1))+[1,2]
        print(n,[round(v['ev'][0],3) for v in cases.values()],trace['dead'],[p['gross'] for p in trace['layers']])
    data['pre']={x:evaluate(3,x,pre=True) for x in (6,18,180)}
    print('pre',[round(v['ev'][2],3) for v in data['pre'].values()])
    print(data['optimization']['profile'],data['optimization']['gain'])
    (out/'results.json').write_text(json.dumps(data,indent=2),'utf8')
if __name__=='__main__':main()

