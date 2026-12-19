import sys,json,gzip,tempfile,contextlib,io,hashlib
from pathlib import Path
from collections import Counter,defaultdict
sys.dont_write_bytecode=True
from common9 import project,out
import scan58_final as s
assert __debug__
base=s.out
def read(p):return json.loads(p.read_bytes())
old=read(base/'coverage.json')
groups=read(s.dest/'summary.json')['hands']
files=[s.src,s.DB,s.orig,base/'coverage.json',base/'recordings.jsonl.gz',base/'history.jsonl.gz',s.R/'v47_final_a_v47_final_b_window_audit.json',Path(__file__)]+[Path(sys.modules[m].__file__) for m in ('scan58_final','tier58_final','replay57','offline_node_audit')]
def hashes():return {str(p):s.sha(p) for p in files}
before=hashes()
trace=[]
original=s.classify
def observe(x,nodes):
    r=original(x,nodes)
    trace.append(x)
    return r
s.classify=observe
def rows(d,k):
    with gzip.open(d/(k+'.jsonl.gz'),'rt',encoding='utf8') as f:return list(map(json.loads,f))
with tempfile.TemporaryDirectory() as tmp:
    s.out=Path(tmp)
    with contextlib.redirect_stdout(io.StringIO()):s.main()
    new=read(s.out/'coverage.json')
    assert old==new
    history,video=[rows(s.out,k) for k in ('history','recordings')]
    assert history==rows(base,'history') and video==rows(base,'recordings')
assert len(video)==129 and len(history)==7772
assert before==hashes()
it=iter(trace)
stats=defaultdict(Counter)
detail=[]
seen=set()
for row in history+video:
    x=next(it) if row.get('frame',True)!=None else None
    if 'stage' in row:
        assert x['hand']==row['hand'] and x['seq']==row['seq'] and not x.get('private_cards')
        assert all(e[0]<x['seq'] for e in x['events'])
        assert groups[str(x['hand'])]['group']==row['group']
        if row['stage']=='before':continue
        seen.add(x['hand'])
    elif x:assert x['frame']==row['frame']
    g=row.get('group',row.get('session'))
    c=stats[g];c['points']+=1
    c[row['result']['level']]+=1
    if not x:c['no_bound_input']+=1;continue
    c['bound']+=1
    assert len(x['board'] or [])<={'preflop':0,'flop':3,'turn':4,'river':5}[x['street']]
    if x['street']!='river':continue
    c['river']+=1
    if x['active']==2:c['river_two']+=1
    if x['active'] in (None,2):c['river_two_or_unknown']+=1
    p=x['prefix']
    pre=[a for a in p if a[0]=='preflop']
    quiet=all(sum(a[0]==street for a in p)==2 and all(a[2]=='check' for a in p if a[0]==street) for street in ('flop','turn'))
    gates=dict(two_live=x['active']==2,standard=x['game']=='standard',two_dealt=x['dealt']==2,
        opened=([a[2] for a in pre]==['raise','call'] and pre[0][3] in [27,57,117]),
        checked=quiet,first=not any(a[0]=='river' for a in p),board=len(x['board'] or [])==5,
        private=x.get('private_source')=='at_decision' and len(x.get('private_cards') or [])==2,
        legal_check=any(a['action_type']=='CHECK' for a in x.get('legal',[])))
    if all(gates.values()):c['strict_upper']+=1
    if gates['standard'] and gates['two_live']:c['standard_two_live']+=1
    if gates['two_live'] and gates['private'] and gates['legal_check']:c['public_check_only']+=1
    detail.append(dict(group=g,hand=x['hand'],seq=x['seq'],frame=x.get('frame'),start=row.get('start'),game=x['game'],dealt=x['dealt'],active=x['active'],prefix=p,gates=gates,real_ev=None))
assert next(it,None) is None
for c in stats.values():c.setdefault('strict_upper',0)
result=dict(old=old,stats=stats,hashes=before,history_with_points=len(seen),unrepresented=sorted(set(map(int,groups))-seen),river=detail,real_ev=None)
dest=out
dest.mkdir(exist_ok=True)
(dest/'audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),'utf8')
print(len(seen),dict(stats))
for d in detail:
    if d['group'] in ('a','b') and d['active']==2:print(d['frame'],d['game'],d['gates'])

