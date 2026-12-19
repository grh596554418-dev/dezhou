"""Independent offline challenge. No footage, training database or catalogue insertion."""
from pathlib import Path
import json,random,sys
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from tests.spots55 import _build
from poker_ai_pro.retrieval58 import _validated,_hash,retrieve
from poker_ai_pro.lookup59 import ASSET

def challenge():
    rng=random.Random(1468983)
    for game in ('standard','classic-squid'):
        for j in range(8):
            n=9 if game!='standard' else j+2
            street=('preflop','flop','turn','river')[j%4]
            name=f'fresh62_{game}_{j}'
            depth=126+6*j
            order=[1,2] if n==2 else [*range(4,n+1),1,2,3]
            target=13+j
            lines={'preflop':[(s,target) for s in order] if j%4 else [(order[0],target)]}
            for previous in ('flop','turn'):
                if street in ('preflop',previous): break
                lines[previous]=[(s,0) for s in [*range(2,n+1),1]]
            if j%4 and j>=4:
                lines[street]=[(2,17+j)]
            hero=order[1] if not j%4 else (3 if j>=4 else 2)
            r=_build(name,n,hero,street,lines,dict.fromkeys(order,depth))
            s=r['input_snapshot']['state']
            cards=rng.sample([rank+suit for rank in '23456789TJQKA' for suit in 'shdc'],7)
            s.update(hero_cards=cards[:2],visible_cards=cards[2:2+len(s['visible_cards'])])
            if game!='standard':
                owners=['present']*j+['absent']*(9-j)
                rng.shuffle(owners)
                s.update(squid_owners=owners,squid_remaining=8-j)
                r['input_snapshot']['replay']['game']=game
            yield name,r,None
    for name,cards,board,ev in [('win',['Ah','Kh'],['Qh','Jh','Th','2s','3c'],603),
                               ('split',['2s','3c'],['Ah','Kh','Qh','Jh','Th'],12)]:
        r=_build('oracle62'+name,2,1,'river',dict(preflop=[(1,18),(2,18)],flop=[(2,0),(1,0)],
                    turn=[(2,0),(1,0)],river=[(2,579)]))
        r['input_snapshot']['state'].update(hero_cards=cards,visible_cards=board)
        yield name,r,ev

def run(job):
    name,r,ev=job
    k=_validated(r)[3]
    assert _hash(k) not in json.loads(ASSET.read_bytes())
    before=_hash(r)
    result=retrieve(r,samples=1024,seed=87239,generalize=True)
    assert _hash(r)==before and result['level']=='L3' and result['match'] is None and result['recommendation'] is None
    g=result['generalization']
    assert g['formal'] is False
    if g['status']=='stable':
        assert abs(sum(a['probability'] for a in g['policy'])-1)<1e-7
        for a in g['policy']:
            assert 0<=a['probability']<=1
            assert any(a['action']==act and lo<=a['target']<=hi and (a['target']-lo)%step==0
                       for act,lo,hi,step in k['legal'])
    else:
        assert not g.get('policy')
    if ev is not None:
        assert {a['action']:a['combined_ev'] for a in result['math']['actions']}=={'ALL_IN':ev,'FOLD':0}
        assert g['status']=='stable' and any(a['action']=='ALL_IN' and a['probability']==1 for a in g['policy'])
    loss=None
    if g['status']=='stable':
        weights={(a['action'],a['target']):a['probability'] for a in g['policy']}
        if k['game']=='standard':
            from poker_ai_pro.multi55 import run as estimate
            new=estimate(r,samples=2048,seed=618115)['actions']
            score={(a['action'],a['target']):a['combined_ev'] for a in new}
            loss=max(score.values())-sum(score[m]*p for m,p in weights.items())
        else:
            from poker_ai_pro.cert59 import certify
            if k['street']=='preflop':
                from poker_ai_pro.matrix59 import solve
            else:
                from poker_ai_pro.stress59 import solve
            model=solve(r,samples=2048,seed=618115)
            rows=dict(zip(map(tuple,model['moves']),model['matrix']))
            value=min(sum(rows[m][j]*p for m,p in weights.items()) for j in range(model['profiles']))
            loss=max(0.,certify(model['matrix'])['upper']-value)
    return dict(name=name,third_draw_loss=loss,game=k['game'],key=_hash(k),street=k['street'],active=len(k['active']),oracle=ev,
                result=g)

if __name__=='__main__':
    assert __debug__
    jobs=list(challenge())
    assert len({_hash(_validated(r)[3]) for _,r,_ in jobs})==18
    if '--check' in sys.argv:sys.exit()
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(run,jobs))
    print(Counter((x['game'],x['result']['status']) for x in rows))
    Path('poker_ai_pro_reports/accept62.json').write_text(json.dumps(rows,allow_nan=False,indent=2),encoding='utf8')
