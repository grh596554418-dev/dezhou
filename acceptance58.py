"""Independent checks against source artifacts and replay logs; no solver training."""
import json,sys,sqlite3
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from poker_ai_pro.retrieval58 import retrieve
from tests.spots55 import _build,spots
from copy import deepcopy
def check(row):
    out=retrieve(row,samples=8,seed=55)
    assert out['recommendation'] is None
    return (out['level'],out['math_level'],out['reason'],out['match_reason'],out['fingerprint'])
def replay(root):
    result={}
    with ProcessPoolExecutor(max_workers=5) as pool:
        for label in 'ab':
            src,=root.glob('*v47_final_'+label+'/panel.p2g54.jsonl')
            rows=[r for r in map(json.loads,src.read_bytes().splitlines()) if r['ledger_status']=='READY']
            a=list(pool.map(check,rows))
            result[label]=dict(frames=len(rows),distinct_valid_keys=len({t[-1] for t in a if t[-1]}),
                levels=Counter(x[0] for x in a),math=sum(t[1]=='L3' for t in a),
                reasons=Counter(x[2] for x in a),lookup=Counter(x[3] for x in a),
                blocked=[r['input_snapshot']['replay']['frame'] for r,t in zip(rows,a) if not t[1]])
            assert not any(x[0] in ('L1','L2') for x in a)
    return result
def example(ctx,hand):
    amount=(ctx['pot']-6)//2
    r=_build('independent',2,2,'river',dict(preflop=[(1,amount),(2,amount)],
        flop=[(2,0),(1,0)],turn=[(2,0),(1,0)]),{1:603+amount,2:603+amount})
    r['input_snapshot']['state'].update(hero_cards=[hand[:2],hand[2:]],visible_cards=ctx['board'])
    return r
def audit(lib):
    with sqlite3.connect((lib/'catalog.sqlite').resolve().as_uri()+'?mode=ro',uri=True) as db:
        src=[(json.loads(k),json.loads(v)) for k,v in db.execute("select context,policy from nodes where stage='river'")]
    m=json.loads((lib/'migration.json').read_bytes())
    key=lambda x:json.dumps(x,sort_keys=True)
    index={key(k):v for k,v in src}
    todo={key(k):(k,v,'L1') for k,v in src}
    for x in m['cases']:
        todo[key(x['q'])]=(x['q'],index[key(x['source'])],'L2')
    totals=Counter()
    for k,v,level in todo.values():
        ctx=dict(k,rake_model='continuous_all_including_split')
        r=example(ctx,v['oop'][0])
        t=retrieve(r,contract=ctx,samples=3)
        assert t['level']==level,(ctx,t['reason'],t['match_reason'],t.get('detail'))
        assert t['recommendation'] is None
        assert abs(next(iter(t['match']['policy'].values())) - v['bet'][0])<1e-10
        if level=='L1' and not totals[level]:
            bundle={'snapshot':r,'contract':ctx}
            for label,obj in bundle.items():
                Path('poker_ai_pro_reports/'+label+'58.json').write_text(json.dumps(obj,indent=2),encoding='utf8')
        second=deepcopy(r)
        second['input_snapshot']['replay'].update(frame=19000,timestamp='2026-11-12T00:00:00+00:00',source_sha256='b'*64)
        u=retrieve(second,contract=ctx,samples=3)
        assert (u['fingerprint'],u['match'])==(t['fingerprint'],t['match'])
        totals[level]+=1
    assert totals=={'L1':126,'L2':564}
    for label,r in spots():
        assert retrieve(r,samples=8)['level']=='L3',label
    return totals
if __name__=='__main__':
    root=Path(sys.argv[1])
    data=dict(replays=replay(root/'poker_ai_pro_reports'))
    print(data,flush=True)
    data['synthetic']=audit(root/'lab9/results')
    from poker_ai_pro.retrieval58 import subgame
    from poker_ai_pro.push58 import cases as push
    from poker_ai_pro.cases54 import cases as post
    from poker_ai_pro.subgame58 import RULES
    checks=Counter()
    for q,_ in push():
        r=subgame('push52',q)
        assert r['level']=='L1' and len(r['match']['policy'])==169
        assert subgame('push52',dict(q,game='squid'))['level']=='L4'
        checks['preflop']+=1
    for q in post():
        r=subgame('post54',dict(q,**RULES))
        assert r['level']==('L1' if q['split']=='dev' else 'L4')
        assert subgame('post54',dict(q,**RULES,unknown=True))['level']=='L4'
        checks[q['split']]+=1
    data['explicit']=checks
    print(data['synthetic'],checks)
    Path('poker_ai_pro_reports/accept58.json').write_text(json.dumps(data,indent=2))
