"""Matched ablation of current-street response layers on synthetic decisions."""
from contextlib import closing
from pathlib import Path
from unittest.mock import patch
import hashlib,json,sys
from joint68 import weights, require
from accept67 import HandProfileSnapshot,CUTOFF,GAME,example,_hash
from poker_ai_pro.history import postmix67
from poker_ai_pro.history.postscan67 import scan
from poker_ai_pro.base73 import run


def compare(record,path,v,known):
    fingerprint=_hash(record)
    base=postmix67.mixes
    def calc():
        q=run(record,history_db=path,profile_snapshot=v,refine=False,samples=400,seed=21)
        require(q['baseline']['level']=='B' and not q['baseline']['formal'],'uncertified')
        return q
    def mask(keep_peer):
        def limited(*args,**kwargs):
            g,p,d=base(*args,**kwargs)
            return (g if keep_peer else (0.,)*4),(0.,)*4,d
        with patch.object(postmix67,'mixes',limited):
            return calc()
    full=calc()
    uses=[a for a in full['history_responses'].values() if a['simulated_uses']]
    w=[weights(a) for a in uses]
    if not known:
        require(not any(p for _,_,p in w),'unexpected personal layer')
    group=mask(True) if known else full
    prior=mask(False)
    require(fingerprint==_hash(record) and prior['ranges']==group['ranges']==full['ranges'],'state changed')
    def values(q):
        return {(a['action'],a['target']):(a['total_ev'],a['policy_weight']) for a in q['actions']}
    x,y,z=map(values,(prior,group,full))
    require(x.keys()==y.keys()==z.keys(),'menu mismatch')
    require(y==z or any(p for _,_,p in w),'personal unexplained')
    require(x==y or any(g for _,g,_ in w),'peer unexplained')
    rows=[dict(move=k,ev=[x[k][0],y[k][0],z[k][0]],policy=[x[k][1],y[k][1],z[k][1]]) for k in x]
    return dict(input_sha256=fingerprint,group_branches=sum(bool(g) for _,g,_ in w),
        personal=[a for a in uses if a['chosen_personal']],
        group_ev_changed=sum(x[k][0]!=y[k][0] for k in x),
        personal_ev_changed=sum(y[k][0]!=z[k][0] for k in x),
        group_policy_changed=any(abs(x[k][1]-y[k][1])>1e-7 for k in x),
        personal_policy_changed=any(abs(y[k][1]-z[k][1])>1e-7 for k in x),
        actions=rows)


def audit(path):
    digest=lambda:hashlib.sha256(path.read_bytes()).hexdigest()
    before=digest()
    v=HandProfileSnapshot().pin(path,'profile73',CUTOFF)
    runs={}
    with closing(v.db):
        rows=list(scan(path,GAME,CUTOFF,'',connection=v.db))
        ids=set()
        for r in rows:
            if r['street']!='flop': continue
            _,p,_=postmix67.mixes(rows,street='flop',kind=r['raise_number'],active=r['active'],
                position=r['position'],prior=r['prior_call'],size=r['size'],depth=r['depth'],player=r['player_id'])
            if p[0]:ids.add(r['player_id'])
        for i,pid in enumerate(sorted(ids)):
            r=example(4,'flop')
            r['input_snapshot']['replay']['reviewed_player_ids']={'3':pid}
            runs['known'+str(i)]=compare(r,path,v,True)
        for street in ('flop','turn','river'):
            for n in (2,4):
                runs[street+str(n)]=compare(example(n,street),path,v,False)
    require(digest()==before,'db changed')
    return dict(scope='Synthetic decisions, real pinned history. Fixed 400 draws, seed 21. Current-street response only. Same ranges, peers excluding matched person held fixed. No profitability or formal match claim.',
        order=['no_response_layers','peers','peers_and_personal'],as_of=CUTOFF,db_sha256=before,runs=runs)


if __name__=='__main__':
    report=audit(Path(sys.argv[1])/'poker_ai_pro_history.sqlite')
    for name,q in report['runs'].items():
        print(name,q['group_ev_changed'],q['personal_ev_changed'],q['group_policy_changed'],q['personal_policy_changed'])
    (Path(__file__).resolve().parent/'poker_ai_pro_reports/profile73.json').write_text(
        json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
