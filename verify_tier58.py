from tier58_final import *
from pathlib import Path
from poker_ai_pro.g54.poker_math.cards import best_rank
import random,statistics
if not __debug__:raise RuntimeError('assertions required')
def read(p):return json.loads(p.read_bytes())
nodes=index()
k=dict(nodes)['49/open']
x=read(dest/'summary.json')['examples']['main_36']['point']
y=dict(x,game='standard',ante=3,stacks=[123]*9,confirmed_rules=k['rules'],tree=k['tree'],range_model=k['range_model'],utility=k['utility'],private_cards=['Ah','Ks'],private_source='at_decision',order=k['order'],forced_verified=True)
def level(t):return classify(t,nodes)['level']
assert level(y)=='L1' and level(dict(y,stacks=[126]*9))=='L2'
assert level(dict(y,stacks=[250]*9))=='L3'
for field,bad in [('private_cards',['Ac','Ac']),('future',True),('ante',4)]:
    assert level(dict(y,**{field:bad}))=='L4'
for field,bad in [('private_source','showdown'),('game','classic_squid'),('forced_verified',False)]:
    assert level(dict(y,**{field:bad})) not in ['L1','L2']
assert level(dict(y,profile={'arbitrary':200}))==level(y)
# 100 vs 103 and 200 on a 36-chip preflop pot, under the same model.
def fixture(z):
    return dict(y,prefix=[['preflop','UTG','raise',z]],pot_assuming_ante=36+z,stacks=[600]*9)
model=dict(k,prefix=[['UTG',100]],pot=136,stack_before_ante=600)
assert distance(fixture(103),model) and not distance(fixture(200),model)
# A separate deterministic set of legal size perturbations, never used for fitting.
rng=random.Random(918065)
errors=[]
for j in range(2000):
    z=rng.randint(12,140)
    other=z+rng.choice([a for a in range(-9,10) if a and z+a>=12])
    if distance(fixture(other),dict(model,prefix=[['UTG',z]],pot=36+z)):
        errors.append(abs(z/(36+2*z)-other/(36+2*other)))
assert errors
cov=read(out/'coverage.json')
assert sha(src)==cov['history'] and sha(DB)==cov['index']
overlay=read(out/'overlay.json')
for key,entries in overlay['manual'].items():
    for e in entries:
        assert sha(Path(e['path']))==e['sha'] and max(map(int,e['amounts']))<e['cut']
        assert sum(e['amounts'].values())+27==e['gross']
changes=Counter()
with gzip.open(out/'history.jsonl.gz') as f:
    for pre,post in zip(f,f):
        a,b=map(json.loads,[pre,post])
        assert (a['hand'],a['seq'])==(b['hand'],b['seq'])
        if a['hand'] not in (3,4):assert a['result']==b['result']
        changes[a['result']['level']+'->'+b['result']['level']]+=1
assert changes==cov['changes'] and sum(changes.values())==3886
logs={}
for code in 'ab':
    path=next(R.glob('*full_v47_final_'+code+'/panel.p2g54.jsonl'))
    assert sha(path)==cov['logs'][code]
    for r in map(json.loads,path.read_bytes().splitlines()):
        if r['ledger_status']!='READY':continue
        try:pt=snapshot(r)
        except (ValueError,KeyError,TypeError,RuntimeError):continue
        logs[code,pt['frame']]=r
checked=0;equities=0;missing=0
for row in map(json.loads,gzip.open(out/'recordings.jsonl.gz')):
    if row['frame'] is None:
        assert row['result']['level']=='L4'
        missing+=1;continue
    r=logs[row['session'],row['frame']]
    pt=snapshot(r);s=r['input_snapshot']['state'];m=row['result']['math']
    assert classify(dict(pt,future=True),nodes)['level']=='L4'
    if 'gross_call_price' in m:
        i=pt['ordinal']-1
        due=min(max(s['contributions'])-s['contributions'][i],s['stacks'][i])
        assert due>0 and abs(m['gross_call_price']-due/(s['pot']+due))<1e-10
        checked+=1
    if 'equity' in m:
        b=s['visible_cards'];h=s['hero_cards']
        v=best_rank(b+h)
        q=[best_rank(b+list(pair)) for pair in combinations(set(DECK)-set(b+h),2)]
        eq=sum((v>w)+.5*(v==w) for w in q)/len(q)
        assert len(q)==990 and abs(eq-m['equity'])<1e-10
        assert abs(eq*(s['pot']-min(18,s['pot']*.03))-m['ev'])<1e-9
        equities+=1
result=dict(synthetic_trials=2000,accepted=len(errors),mean_call_price_error_pp=100*statistics.mean(errors),max_call_price_error_pp=100*max(errors),real_strategy_error=None,prices=checked,river_examples=equities,no_snapshot=missing,changes=changes)
print(result)
(out/'verification.json').write_text(dump(result),encoding='utf8')
