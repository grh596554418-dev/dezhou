"""Join archived v47 decision logs; no advice generation or player names."""
import json,hashlib,sys
from pathlib import Path
from collections import Counter
from build61 import SOURCES

def check(path,label):
    p,=(path/'poker_ai_pro_reports').glob('*v47_final_'+label)
    rows={}
    hashes={}
    for file in ['panel.p2g54.jsonl','training_advice.jsonl']:
        raw=(p/file).read_bytes()
        hashes[file]=hashlib.sha256(raw).hexdigest()
        rows[file]=[json.loads(line) for line in raw.splitlines()]
    assert hashes['panel.p2g54.jsonl']==SOURCES[label][1]
    decisions=[q['input_snapshot'] for q in rows['panel.p2g54.jsonl'] if q['ledger_status']=='READY']
    logs={q['replay']['frame']:q for q in decisions}
    assert len(logs)==len(decisions)
    count=Counter()
    listed=rows['training_advice.jsonl']
    assert len({x['decision_frame'] for x in listed})==len(listed)
    for q in decisions:
        rep=q['replay']
        known=[s for s,v in rep['reviewed_player_ids'].items() if int(s)!=rep['hero_seat'] and v is not None]
        count['ready_with_opponent_id']+=bool(known)
    cases=[]
    for x in listed:
        i=x['decision_frame']
        snap=logs[i]
        r=snap['replay']
        assert x['hand']==r['hand_id'] and x['source_sha256']==r['source_sha256']
        street=snap['state']['street']
        def used(key):
            return any(t[key] and t['simulated_uses']>0 for t in x['history_responses'].values())
        group,personal=used('chosen_group'),used('chosen_personal')
        ranges=list(x['ranges'].values())
        individual=any(v['calibrated_models'] or v['adopted_reveal_hand_ids'] for v in ranges)
        route=any(v['route'] for v in ranges)
        count[street]+=1
        count[street+'_group']+=group
        count['personal_responses']+=personal
        count['personal_range']+=individual
        count['route_in_range']+=route
        count['unconfirmed']+=sum(v['profile_status']=='IDENTITY_UNCONFIRMED' for v in ranges)
        count['opponent_observations']+=len(ranges)
        cases.append(dict(frame=i,street=street,group=group,personal=personal,individual_range=individual,route=route))
    return dict(files=hashes,ready=len(logs),rendered=len(listed),hands=len({x['hand'] for x in listed}),counts=count,decisions=cases)
if __name__=='__main__':
    assert __debug__
    data={label:check(Path(sys.argv[1]),label) for label in 'ab'}
    for label,results in data.items():print(label,results['counts'])
    Path('poker_ai_pro_reports/sessions65.json').write_text(json.dumps(data,indent=2))
