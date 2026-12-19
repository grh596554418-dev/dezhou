"""Research root policies only. Strict replay veto; no live or history writes."""
import sqlite3,json,hashlib,sys,os
from pathlib import Path
from collections import Counter
BASE=Path(__file__).resolve().parent
R=BASE/'poker_ai_pro_reports'
D=R/'phase56'
DB=D/'research.sqlite'
def dump(v):return json.dumps(v,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def sha(b):return hashlib.sha256(b).hexdigest()
def key(v):return sha(dump(v).encode())
def build():
    D.mkdir(exist_ok=True)
    import tempfile
    with tempfile.NamedTemporaryFile(dir=D,suffix='.sqlite',delete=False) as f:tmp=Path(f.name)
    c=sqlite3.connect(tmp)
    c.executescript("""create table asset(path text primary key,sha256 text not null);
    create table study(id text primary key,street text,n integer,game text,status text,signature text,conditions text,policy text,metrics text,risk text,sources text);
    create index sig on study(signature,status);create index bucket on study(street,game,n);""")
    refs={}
    def load(p,expected=None):
        f=R/p
        data=f.read_bytes();h=sha(data)
        if expected and h!=expected:raise ValueError('hash '+p)
        if p in refs and refs[p]!=h:raise ValueError('changed '+p)
        refs[p]=h
        return json.loads(data) if p.endswith('.json') else None
    def add(id,n,tree,pol,metrics,files,*,street='flop',dealt=None,stack=183,actor=1,prefix='all_limp6',board='abstract_visible_flop',ranges='wide_alpha',squid=None,risks=(),pot=None):
        rules=dict(sb=3,bb=6,ante=3,rake_pct=3,cap=18,unit='chips',collection='continuous_matched_including_folds')
        game='classic-squid' if squid else 'chip_only'
        k=dict(namespace='offline_abstract_root',street=street,active=n,dealt=dealt or n,actor=actor,order='SB_BB_clockwise',prefix=prefix,board=board,
               rules=rules,stack_before_ante=stack,pot=pot if pot is not None else 3*(dealt or n)+6*n,tree=tree,range_model=ranges,game=game,utility=squid or 'chips')
        why=list(risks)
        if squid:why.append('assumed_settlement')
        links={p:refs[p] for p in files}
        k['model_inputs_sha256']=key(links)
        c.execute('insert into study values(?,?,?,?,?,?,?,?,?,?,?)',(id,street,n,game,'audit' if why else 'research',key(k),dump(k),dump(pol),dump(metrics),dump(why+['restricted_not_certified']),dump(links)))
    a='phase49_411/'
    p=a+'49.json';x=load(p);q='phase_47_48/preflop.json';prior=load(q,x['prior'])
    for row in prior['nodes']:
        name=row['name'];v=x['results'][name]
        prefix=row['prefix']
        add('49/'+name,9-sum(z==0 for _,z in prefix),'joint49/'+name,{k:v[k] for k in ['actions','hero','response','weights','villain']}|dict(classes=x['classes']),dict(gain=v['test']['gain']),[p,q],street='preflop',dealt=9,board=[],actor=v['actor'],prefix=prefix,stack=row['stack'],ranges='class169/'+name,pot=row['pot'])
    for f in ['410','411','411_exact']:
        p=a+f+'.json';x=load(p)
        for label,v in (x['cases'].items() if f=='410' else [(z,x[z]) for z in ('chips','squid')]):
            n=int(label) if f=='410' else 3
            cross=f!='410'
            add(f+'/'+label,n,f,v['policy'],dict(gain=v['exact' if f=='411_exact' else 'test']['gain']),[p],stack='nonbinding',dealt=9 if cross else n,board=x['flop'],actor=2 if cross else 1,prefix='limp6_SBbet12' if cross else 'all_limp6',ranges='binary410',squid=dict(missing=[1,3],left=1,award='solo_else_equal',payment=36) if label=='squid' else None,pot=57 if cross else None)
    p='phase5/52.json';x=load(p)
    add('52',5,'short48',x['policy'],dict(gain=x['test']['audit']['gain']),[p],street='preflop',board=[],actor=4,prefix='3open60',stack=[51]+['nonbinding']*4,pot=84)
    for n in range(3,10):
        for f in ['54_','interactive_']:
            p=f'phase5/{f}{n}.json';x=load(p)
            add(f+str(n),n,f,x['policy'],dict(gain=x['test']['audit']['gain']),[p],risks=['superseded'] if f=='interactive_' and n==7 else [])
        if n==7:
            p='phase5/seven.json';x=load(p)
            add('seven',7,'interactive_large',x['policy'],{s:v['new']['gain'] for s,v in x['comparisons'].items()},[p])
        for f in ['wide','raise']:
            p=f'phase5_{f}/{n}.json';q=f'phase5_{f}/'+('source.json' if f=='wide' else 'validation.json')
            x=load(p);plans=load(q)['plans']
            m=[z['fine']['gain'] for z in x['seeds'][1:]] if f=='wide' else [z['gains'] for z in x['runs']]
            risk=['check_fold_leak'] if f=='wide' and n<9 else []
            batch=[z['delta_legacy'][0] for z in x['runs']] if f=='raise' else []
            if batch and min(batch)<0:risk.append('negative' if max(batch)<0 else 'unstable')
            add(f+'/'+str(n),n,f,[plans[i] for i in x['policy']],dict(pressure=m,legacy_delta=batch),[p,q],risks=risk)
        p=f'phase6_position/{n}.json';q=f'phase6_position/lock{n}.json'
        x=load(p);l=load(q,x['lock'])
        delta=x['seats'][0]['joint']
        def flags(d):
            return (['negative'] if d[0]<0 else [])+(['uncertain'] if abs(d[0])<=1.96*d[1] else [])
        add('position/'+str(n),n,'position6',l['policy'],dict(first_delta_se=delta,by_seat=x['seats']),[p,q],risks=flags(delta))
        if n in (5,8):
            u=f'phase6_position/extra{n}.json';w=f'phase6_position/extra_lock{n}.json'
            y=load(u);z=load(w,y['lock']);delta=y['final']['delta']
            add('extra/'+str(n),n,'extra58',[z['candidates'][z['selected']]]+l['policy'][1:],dict(first_delta_se=delta),[p,q,u,w],risks=flags(delta)+([] if z['accept'] else ['rejected']))
        if n in (5,8,9):
            p=f'phase55/{n}.json';q=f'phase55/lock{n}.json';u='phase55/summary.json'
            x=load(p);l=load(q,x['lock']);s=load(u)
            add('55/'+str(n)+'/base',n,'55_base',l['chip'],dict(chip_batches=[next(iter(v['rows'].values()))['baseline']['chips'] for v in x['runs']],deviation='not_estimated'),[p,q],dealt=9)
            for label,(missing,trigger,weights) in l['scenarios'].items():
                m=s[f'{n}_{label}']
                batches=[v['rows'][label]['paired']['total'][0] for v in x['runs']]
                why=flags((m['total'],m['se']))
                if min(batches)<0 or min(m['sensitivity'].values())<0:why+=['unstable']
                add(f'55/{n}/{label}',n,'55',l['policies'][label][0],dict(m,batches=batches),[p,q,u],dealt=9,squid=dict(missing=missing,left=len(missing)-1,trigger=trigger,weights=weights,payment=36),risks=why)
    c.executemany('insert into asset values(?,?)',refs.items());c.commit()
    assert c.execute('pragma integrity_check').fetchone()[0]=='ok'
    print(c.execute('select status,count(*) from study group by status').fetchall(),len(refs))
    c.close();os.replace(tmp,DB)
def db():
    c=sqlite3.connect(DB.as_uri()+'?mode=ro',uri=True);c.row_factory=sqlite3.Row;return c
def inspect(id):
    with db() as c:
        row=c.execute('select * from study where id=?',(id,)).fetchone()
        if not row:raise KeyError(id)
        return {k:json.loads(row[k]) for k in ['conditions','metrics','risk','sources','policy']}|dict(id=id,status=row['status'],recommendation=None)
def exact(q):
    miss=dict(status='NO_MATCH',recommendation=None)
    if not isinstance(q,dict):return miss
    try:dump(q)
    except (TypeError,ValueError):return miss
    with db() as c:ids=c.execute("select id from study where signature=? and status='research'",(key(q),)).fetchall()
    if len(ids)!=1:return miss
    r=inspect(ids[0][0])
    if dump(q)!=dump(r['conditions']):return miss
    for f,h in r['sources'].items():
        if not (R/f).is_file() or sha((R/f).read_bytes())!=h:return dict(miss,status='STALE_SOURCE')
    return dict(r,status='EXACT_RESEARCH_ROOT')
def similar(q):
    if not isinstance(q,dict) or q.get('namespace')!='offline_abstract_root' or type(q.get('active'))!=int or not all(t in q for t in ('game','street','rules')):return []
    with db() as c:
        rows=c.execute("select id,n,conditions from study where status='research' and game=? and street=?",(q['game'],q['street']))
        return sorted([dict(id=r['id'],seat_difference=abs(r['n']-q['active']),ev_error=None,reason='no comparable held-out EV labels') for r in rows if dump(json.loads(r['conditions'])['rules'])==dump(q['rules']) and dump(q)!=r['conditions']],key=lambda r:(r['seat_difference'],r['id']))
def replay(record):
    from offline_node_audit import key_for
    k=key_for(record)
    return dict(status='REPLAY_NOT_ABSTRACT_ROOT',street=k['street'],players=len(k['active']),recommendation=None)
if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='build':build()
    elif cmd=='list':
        with db() as c:print(dump([dict(r) for r in c.execute('select id,status,street,n,risk from study order by id')]))
    elif cmd=='conditions':print(dump(inspect(sys.argv[2])['conditions']))
    elif cmd=='audit':print(dump(inspect(sys.argv[2])))
    else:print(dump(dict(exact=exact,similar=similar,replay=replay)[cmd](json.loads(Path(sys.argv[2]).read_text('utf-8-sig')))))

