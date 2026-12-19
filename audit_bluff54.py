"""Compare assigned bet mass vs v53 convention using common descriptive bins."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
from poker_ai_pro.post54 import analyze_game
from poker_ai_pro.cases54 import cases


def predict(s):
    pred=analyze_game(s)
    return pred['diagnostics'],pred['call_policy']


def audit(split):
    refs=json.loads(Path(f'poker_ai_pro_reports/ref54_{split}.json').read_bytes())['records']
    selected=[s for s in cases() if s['split']==split]
    tally=Counter()
    ref_mass=Counter()
    new_mass=Counter()
    with ProcessPoolExecutor(max_workers=5) as pool:
        for s,ref,(info,calls) in zip(selected,refs,pool.map(predict,selected),strict=True):
            assert ref['id']==s['id']
            for i,d in enumerate(info):
                w=ref['hero_prior'][i]/len(refs)
                exclude=[j for j,v in enumerate(s['villain']) if set(v)&set(s['hero'][i])]
                assert abs(d['blocked_mass']-len(exclude)/len(calls))<1.e-8
                for j,b in enumerate(d['bets']):
                    assert abs(b['blocked_call_mass']-sum(calls[v][j] for v in exclude)/len(calls))<1.e-8
                    tag=b['category']
                    assert not (s['street']=='river' and tag=='semi_bluff')
                    tally[tag]+=1
                    new_mass[tag]+=w*b['policy_mass']
                    ref_mass[tag]+=w*ref['hero_policy'][i][j+1]
    return dict(labels=tally,model_mass=new_mass,reference_mass_same_bins=ref_mass,
                checks=sum(tally.values()))

if __name__=='__main__':
    data={s:audit(s) for s in ('dev','holdout')}
    Path('poker_ai_pro_reports/bluff54.json').write_text(json.dumps(data,indent=2),encoding='utf8')
    print(data['holdout'])
