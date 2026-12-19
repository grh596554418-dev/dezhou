"""Same river, same money, changing only the street of an earlier bet/call."""
from tests.post_spots53 import post
from poker_ai_pro.post_baseline53 import run,prefix
from poker_ai_pro.post_range53 import ranges
from poker_ai_pro.pf_ranges import COMBOS
from poker_ai_pro.g54.poker_math.cards import reference_rank
from pathlib import Path
import sys,json

def audit():
    out={}
    snapshots=[post('river',2,facing=True,lead=s) for s in ('flop','turn')]
    assert snapshots[0]['input_snapshot']['state']==snapshots[1]['input_snapshot']['state']
    for street,r in zip(('flop','turn'),snapshots):
        b,_,_=prefix(r)
        s=b.state
        own=s.visible_cards+s.hero_cards
        rank=reference_rank(own)
        weights=ranges(b)[0][2]
        numerator=total=0.
        for w,h in zip(weights,COMBOS):
            if set(h).intersection(own):
                continue
            other=reference_rank(s.visible_cards+h)
            numerator+=float(w)*(int(rank>other)+.5*(rank==other))
            total+=float(w)
        exact=numerator/total
        a=run(r,samples=6000)
        assert abs(a['showdown_share']-exact)<.03
        out[street]=dict(pot=s.pot,call=a['call_cost'],equity_given_model=exact,
                         sampled=a['showdown_share'],model_actions=a['actions'])
    assert abs(out['flop']['equity_given_model']-out['turn']['equity_given_model'])>1e-5
    return out

if __name__=='__main__':
    r=audit()
    print([(k,v['pot'],v['call'],v['equity_given_model'],v['sampled']) for k,v in r.items()])
    Path(sys.argv[1]).write_text(json.dumps(r,indent=2),encoding='utf8')
