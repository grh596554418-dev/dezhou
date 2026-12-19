"""Check both frozen logs without overwriting unknown evidence."""
from pathlib import Path
from collections import Counter
import json,sys
from copy import deepcopy
from build59 import source,cases,short_jobs
from poker_ai_pro.retrieval58 import retrieve
from poker_ai_pro.lookup59 import ASSET,EXPECTED
from hashlib import sha256
from poker_ai_pro.cert59 import verify
contract={'model':'squid59'}

def check(root):
    raw=ASSET.read_bytes()
    assert sha256(raw).hexdigest()==EXPECTED
    data=json.loads(raw)
    stats=Counter()
    levels=Counter()
    by_active=Counter()
    by_street=Counter()
    moves=Counter()
    gaps=[]
    for key,origin,r in [*cases(root),*short_jobs()]:
        v=data[key]
        assert v['origin']==origin
        assert verify(v['matrix'],v['cert'])
        gaps.append(v['cert']['gap'])
        # Scenario only. No log or original record is updated.
        if origin=='counterfactual':
            r['input_snapshot']['replay']['squid_rules_status']='VERIFIED'
        out=retrieve(r,contract=contract,samples=4)
        status=out['level']
        assert status==('L1' if v['eligible'] else 'L3'),(origin,key,status,out['match_reason'],out.get('detail'))
        assert out['recommendation'] is None
        stats[origin+'_'+status]+=1
        by_active[str(v['active'])+'_'+status]+=1
        by_street[v['street']+'_'+status]+=1
        if v['eligible']:
            assert out['match']['formal'] is False
            policy=out['match']['policy']
            assert abs(sum(x['probability'] for x in policy)-1)<1e-8
            moves[max(policy,key=lambda x:x['probability'])['action']]+=1
            t=deepcopy(r)
            t['input_snapshot']['replay'].update(frame=555555,source_sha256='c'*64)
            assert retrieve(t,contract=contract,samples=4)['match']==out['match']
            t['input_snapshot']['state']['squid_remaining']=9
            assert retrieve(t,contract=contract,samples=4)['level']!='L1'
    assert len(data)==len(gaps)==157
    for label,r in source(root):
        before=deepcopy(r)
        out=retrieve(r,contract=contract,samples=8,seed=55)
        assert before==r and out['level']=='L4' and out['match'] is None
        levels[label+'_'+out['match_reason']]+=1
        if out['math_level']=='L3':
            levels['chip_only']+=1
            assert all(a['combined_ev'] is None for a in out['math']['actions'])
        if 'counterfactual' in out:
            cf=out['counterfactual']
            assert cf['inferred'] and cf['case_found']
            assert r['input_snapshot']['state']['squid_remaining'] is None
            if cf['eligible']:levels['hypothetical_frames_only']+=1
    assert levels['chip_only']==407
    return dict(coverage=stats,logs=levels,by_active=by_active,by_street=by_street,largest_mass=moves,
                max_gap=max(gaps),catalog_sha256=EXPECTED)
if __name__=='__main__':
    results=check(Path(sys.argv[1]))
    print(results)
    Path('poker_ai_pro_reports/accept59.json').write_text(json.dumps(results,indent=2,allow_nan=False),encoding='utf8')
