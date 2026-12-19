"""Independent v51 checks. Run with assertions enabled."""
import json, math, random, sys
from pathlib import Path
from collections import Counter
from itertools import combinations, product
from poker_ai_pro.pf_solver import solve_two,solve_many
from poker_ai_pro.pf_ranges import strength,hand_class,COMBOS,weight
from poker_ai_pro.preflop_baseline import analyze
from poker_ai_pro.g54.poker_math.cards import DECK,reference_rank
from tests.pf_spots import spots

def matrix():
    rng=random.Random(751)
    errors=[]
    for i in range(200):
        a,b,c,d=[rng.randint(1,200) for _ in range(4)]
        r=solve_two([[a,-b],[-c,d]])
        errors.append(abs(r['values'][0]-(a*d-b*c)/(a+b+c+d)))
    assert max(errors)<1e-6
    checks={}
    for n in range(3,10):
        table={p:tuple(rng.randint(-20,20) for _ in p) for p in product(range(2),repeat=n)}
        result=solve_many(table,iterations=300)
        def deviation(i,j):
            return sum(row['probability']*(table[p[:i]+(j,)+p[i+1:]][i]-table[p][i])
                       for row in result['joint'] for p in [tuple(row['actions'])])
        gap=max(0,max(deviation(i,j) for i in range(n) for j in (0,1)))
        assert abs(gap-result['gap'])<1e-6
        checks[n]=gap
    return dict(analytic_2x2=len(errors),max_error=max(errors),independent_gap=checks)

def interpolation():
    reps={hand_class(c):c for c in COMBOS}
    err=max(abs(strength(c,d)-(strength(c,20)+(strength(c,400)-strength(c,20))*math.log(d/20,20)))
            for d in range(20,401) for c in reps.values())
    assert err<.01 and len(reps)==169 and len(COMBOS)==1326
    return err

def jam():
    # Different random stream, ranking and settlement. 240 gross, fee 7.
    n=8000
    case=dict(spots())['heads_up_jam']
    data=analyze(case,samples=n)
    call=next(r for r in data['actions'] if r['action']=='CALL')
    rng=random.Random(9861)
    deck=[x for x in DECK if x not in ('As','Kh')]
    hands=list(combinations(deck,2))
    weights=[weight(c,19.5,'SB',[('allin',19.5)]) for c in hands]
    amounts=[]
    for hand in rng.choices(hands,weights,k=n):
        board=rng.sample([c for c in deck if c not in hand],5)
        own=reference_rank((*board,'As','Kh'))
        opp=reference_rank((*board,*hand))
        amounts.append((233 if own>opp else 117 if own==opp else 0)-111)
    mean=sum(amounts)/n
    se=math.sqrt(sum((x-mean)**2 for x in amounts)/n/(n-1)+call['max_mc_se']**2)
    delta=abs(call['chip_interval'][0]-mean)
    assert delta<=4*se
    return dict(draws_each=n,independent=mean,model=call['chip_interval'][0],delta=delta,combined_se=se)

def historic(root):
    out={}
    for label in 'ab':
        path,=root.glob('*v47_final_'+label+'/panel.p2g54.jsonl')
        counts=Counter()
        issues=[]
        for r in map(json.loads,path.read_bytes().splitlines()):
            if r['ledger_status']!='READY' or r['input_snapshot']['state']['street']!='preflop':continue
            a=analyze(r,samples=4,iterations=3)
            counts[a['status']]+=1
            if a['status']=='unknown':
                issues.append([r['input_snapshot']['replay']['frame'],a['reason']])
            else:
                for t in a['actions']:
                    assert any(m['action_type']==t['action'] and m['min_amount']<=t['target']<=m['max_amount'] for m in r['legal_actions'])
                assert abs(sum(t['policy'] for t in a['actions'])-1)<1e-7
        out[label]=dict(counts=counts,issues=issues)
    return out

if __name__=='__main__':
    assert __debug__
    result=dict(matrix=matrix(),max_interpolation_error=interpolation(),jam=jam(),historic=historic(Path(sys.argv[1])))
    result['fixtures']={}
    for name,record in spots():
        a=analyze(record)
        assert a['status']=='approximate' and abs(sum(t['policy'] for t in a['actions'])-1)<1e-7
        result['fixtures'][name]=dict(method=a['solution']['method'],gap=a['solution']['gap'],
            max_se=max(t['max_mc_se'] for t in a['actions']),warnings=a['warnings'],
            actions=len(a['actions']),high_se=sum(t['high_sampling_error'] for t in a['actions']),
            iterations=a['solution'].get('iterations'))
    print(json.dumps({k:v for k,v in result.items() if k!='fixtures'},ensure_ascii=False))
    Path(sys.argv[2]).write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
