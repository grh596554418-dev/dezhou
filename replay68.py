"""Replay only formerly rendered postflop decisions, with audited v61 squid evidence."""
from pathlib import Path
import json,sys,hashlib
from contextlib import closing
from collections import Counter
from math import isclose
from build61 import iter_corrected
from sessions65 import check
from poker_ai_pro.review61 import CONTRACT
from accept67 import ROOT,calculate,numbers,HandProfileSnapshot
from poker_ai_pro.retrieval58 import retrieve,_hash

def verify(root):
    if not __debug__: raise RuntimeError("requires assertions")
    db=root/'poker_ai_pro_history.sqlite'
    digest=lambda:hashlib.sha256(db.read_bytes()).hexdigest()
    before=digest()
    original=json.loads((ROOT/'sessions65.json').read_bytes())
    for label in 'ab':
        assert check(root,label)['files']==original[label]['files']
    keys={(k,x['frame']):x['street'] for k,d in original.items() for x in d['decisions'] if x['street']!='preflop'}
    rows=[]
    for k,i,r in iter_corrected(root):
        if (k,i) not in keys:continue
        rep=r['input_snapshot']['replay']
        h=_hash(r)
        q=retrieve(r,generalize=True,samples=400)
        probe=retrieve(r,contract={'model':'squid59'},samples=2)
        explicit=retrieve(r,contract=CONTRACT,samples=2)
        assert explicit.get('formal') is not True and explicit['recommendation'] is None
        assert _hash(r)==h
        v=HandProfileSnapshot().pin(db,rep['hand_id'],rep['timestamp'])
        with closing(v.db):a=calculate(r,db,v)
        b=calculate(r,db,None)
        row=dict(session=k,frame=i,hand=rep['hand_id'],street=keys[k,i],timestamp=rep['timestamp'],input_sha=h,
                 contract_level=explicit['level'],contract_reason=explicit['match_reason'],
                 policy=(explicit['match'] or {}).get('policy'),restricted=probe['level'],restricted_reason=probe['match_reason'],level=q['level'],reason=q['reason'],match=q.get('match_reason'),status=a.get('status'))
        assert not any(pid is not None for seat,pid in rep['reviewed_player_ids'].items() if int(seat)!=rep['hero_seat'])
        if a.get('actions') and b.get('actions'):
            assert a['ranges']==b['ranges'] and a['street']==row['street']
            uses=[u for u in a['history_responses'].values() if u['simulated_uses']]
            assert not any(u['chosen_personal'] for u in uses)
            for u in uses:
                assert isclose(u['prior_weight']+u['net_group_weight']+u['personal_weight'],1)
            group=sum(bool(u['chosen_group']) for u in uses)
            first,last=numbers(b),numbers(a)
            assert [x[:2] for x in first]==[x[:2] for x in last]
            assert group or first==last
            best=lambda xs:{tuple(x[:2]) for x in xs if x[2]==max(v[2] for v in xs)}
            valid=all(x[2] is not None for x in first+last)
            chip=lambda q:[x['chip_ev'] for x in q['actions']]
            assert group or chip(a)==chip(b)
            row.update(group=group,chip_changed=chip(a)!=chip(b),total_available=valid,
                       changed=first!=last if valid else None,top_changed=best(first)!=best(last) if valid else None,
                       prior=first,profile=last)
        else:row.update(detail=a.get('reason'),control=b.get('status'))
        rows.append(row)
        print(k,i,row['level'],row['status'],row.get('group'),row.get('changed'),flush=True)
    assert Counter((x['session'],x['frame']) for x in rows)==Counter(keys.keys())
    assert digest()==before
    result=dict(history_sha=before,scope='Archived decisions, v61 corrections, timestamp cutoff. No profitability inference.',rows=rows)
    (ROOT/'replay68.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
if __name__=='__main__':verify(Path(sys.argv[1]))
