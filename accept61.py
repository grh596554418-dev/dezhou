from pathlib import Path
import sys,json,hashlib
from copy import deepcopy
from collections import Counter
from replay60 import paths
from poker_ai_pro.retrieval58 import retrieve,_hash
from poker_ai_pro.lookup59 import ASSET,EXPECTED

REPORTS=Path(__file__).resolve().parent/'poker_ai_pro_reports'

def records(root):
    raw=(REPORTS/'counters60.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='777158d2cb6d3760d4005a583dc087ba5b8c219f2270b47f266cb44188a66ddd'
    for batch in json.loads(raw):
        label=batch['label']
        video,meta,logs=paths(root,label)
        assert sorted(logs)==sorted(x['frame'] for x in batch['items'])
        for x in batch['items']:
            i=x['frame']
            r=deepcopy(logs[i])
            s=r['input_snapshot']['state']
            rep=r['input_snapshot']['replay']
            assert x['actual']==x['expected'] and x['confidence']>=.78
            assert x['same_hand'] and s['hand_id']==meta[i]['hand'] and rep['squid_rules_status']=='UNVERIFIED'
            if x['seat1'] is not None:
                j=int(x['evidence'].rsplit(':',1)[1])
                assert j<i and meta[j]['hand']==meta[i]['hand']
                assert 0<meta[i]['capture_ns']-meta[j]['capture_ns']<=12_000_000_000
            s['squid_remaining']=x['actual']
            s['squid_owners'][0]=x['seat1']
            rep['observed_squid']=dict(remaining=x['actual'],ownership=s['squid_owners'])
            yield label,i,s['hand_id'],r

def validate(root,preview=False):
    assert __debug__ and hashlib.sha256(ASSET.read_bytes()).hexdigest()==EXPECTED
    nodes=json.loads(ASSET.read_bytes())
    if not preview:
        from poker_ai_pro.review61 import CONTRACT
    out=[]
    for label,i,h,r in records(root):
        before=_hash(r)
        old=retrieve(r,contract={'model':'squid59'},samples=8,seed=55)
        k=old['fingerprint']
        row=nodes.get(k) if old['level']=='L3' else None
        eligible=bool(row and row['eligible'])
        item=dict(batch=label,frame=i,hand=h,key=k,old=old['level'],previous_reason=old['match_reason'],
                  expected=eligible,origin=row and row['origin'],street=r['input_snapshot']['state']['street'])
        if not preview:
            new=retrieve(r,contract=deepcopy(CONTRACT),samples=8,seed=55)
            assert _hash(r)==before and new['recommendation'] is None and new['fingerprint']==k
            assert new['level']==('L1' if eligible else old['level']),(label,i,new['match_reason'],new.get('detail'))
            audit=new.get('rule_review',{})
            assert not audit.get('platform_verified')
            item.update(review_reason=audit.get('reason'),reviewed=audit.get('accepted',False))
            if eligible:
                assert audit['accepted'] is True and audit['platform_verified'] is False
                m=new['match']
                assert m['formal'] is False and m['node_id']==k
                assert abs(sum(a['probability'] for a in m['policy'])-1)<1e-7
                assert all(a['probability']>=-1e-9 for a in m['policy'])
                item.update(error=m['weighted_error'],holdout_loss=m['holdout_loss'],gap=m['gap'])
            else:
                assert not new['match'] and new['math']==old['math']
                if old['level']=='L3':
                    assert new['match_reason']==('unstable_sample' if row else 'outside_catalog')
            item.update(level=new['level'],reason=new['match_reason'])
        out.append(item)
    hits=[x for x in out if x['expected']]
    summary=dict(frames=len(out),hits=len(hits),states=len({x['key'] for x in hits}),
                 hands=len({(x['batch'],x['hand']) for x in hits}),
                 sources=Counter(x['batch'] for x in hits),origins=Counter(x['origin'] for x in hits),
                 streets=Counter(x['street'] for x in hits),levels=Counter(x.get('level') for x in out),
                 reasons=Counter(x.get('reason') for x in out))
    if '--solve' in sys.argv:
        import numpy as np
        from scipy.optimize import linprog
        errors=[]
        for key in sorted({x['key'] for x in hits}):
            row=nodes[key]
            a=np.asarray(row['matrix'])
            n,m=a.shape
            res=linprog([0]*m+[1],A_ub=np.column_stack([a,-np.ones(n)]),
                b_ub=np.zeros(n),A_eq=[[1]*m+[0]],b_eq=[1],
                bounds=[(0,1)]*m+[(None,None)],method='highs-ds')
            assert res.success
            errors.append(abs(res.fun-min(np.array(row['cert']['primal'])@a)))
        summary.update(resolved=len(errors),max_value_delta=max(errors))
        assert max(errors)<1e-6
    print(summary)
    assert len(out)==408 and len(hits)==72
    if not preview:
        (REPORTS/'accept61.json').write_text(json.dumps(dict(contract=CONTRACT,summary=summary,frames=out),
            ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
if __name__=='__main__':
    validate(Path(sys.argv[1]),'--preview' in sys.argv)
