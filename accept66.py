"""Check the unmodified previous version against the current response scan."""
import sys,json
from pathlib import Path
from collections import Counter
from contextlib import closing
if len(sys.argv)>2:sys.path.insert(0,str(Path(sys.argv[2]).resolve()))
from coverage65 import AS_OF,GAME,sha,store,scan,response_models
from audit65 import HandProfileSnapshot,spot,calculate

def run(p):
    dbhash=sha(p)
    view=HandProfileSnapshot().pin(p,'temporary',AS_OF)
    with closing(view.db) as db:
        responses=list(scan(p,GAME,AS_OF,'',connection=db))
        rows=[x for x in responses if response_models.training_allowed(x)]
        freq=Counter(r['player_id'] for r in rows)
        if len(sys.argv)>2:
            assert 'restore65' in str(sys.modules['coverage65'].__file__)
            return dict(db=dbhash,all_rows=store.digest(responses),rows=store.digest(rows),count=len(rows))
        old=json.loads(Path('poker_ai_pro_reports/accept66.json').read_bytes())['baseline']
        assert old['db']==dbhash
        assert store.digest([r for r in responses if 'recovery66' not in r])==old['all_rows']
        assert store.digest([r for r in rows if 'recovery66' not in r])==old['rows']
        probe=[]
        for player,n in freq.most_common(8):
            state=spot(player)
            q=calculate(state,p,view)
            probe.append(dict(historical_opportunities=n,personal_response_simulated_uses=q['personal_uses'],
                              profile_status=q['profile']))
        assert any(x['personal_response_simulated_uses'] for x in probe)
        assert not calculate(spot(),p,view)['personal_uses']
        assert dbhash==sha(p)
        return dict(baseline=old,existing_rows_unchanged=True,db_unchanged=True,active_pool=len(rows),
             probes=probe,scope='8 highest frequency identities, fixed synthetic 9-way prefix, 400 draws each; simulated uses are not historical opportunities.')
if __name__=='__main__':
    assert __debug__
    f=Path('poker_ai_pro_reports/accept66.json')
    data=run(Path(sys.argv[1])/'poker_ai_pro_history.sqlite')
    if len(sys.argv)>2:
        assert not f.exists()
        data=dict(baseline=data)
    f.write_text(json.dumps(data,indent=2))
    print(data.get('active_pool'),[x['personal_response_simulated_uses'] for x in data.get('probes',[])])
