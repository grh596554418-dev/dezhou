"""Offline phase-one acceptance. Reads source reports, never writes a hand or a profile."""
import argparse, json, hashlib, math, random
from pathlib import Path
from itertools import combinations
from collections import Counter
from poker_ai_pro.g54.poker_math.cards import DECK, reference_rank, best_rank
from poker_ai_pro.g54.poker_math.settlement import layer_pots, take_rake, simulation_rules, split_payout
from poker_ai_pro.g54.poker_math.squid_round import SquidRound, SEATS, round_value
from poker_ai_pro.g54.p1_rules import derive_limits
from poker_ai_pro.g54.p1_engine import bind_input, LegalActionEngine, Rejected
from poker_ai_pro.g54.state import TableState
from poker_ai_pro.g54_offline_tree import evaluate

def stress():
    rng=random.Random(36501)
    for j in range(5000):
        n=rng.randrange(2,10)
        bb=rng.choice([4,6])
        wager={i:rng.randrange(1,151) for i in range(1,n+1)}
        top=sorted(wager.values())[-2]
        wager={i:min(v,top) for i,v in wager.items()}
        live={s for s in wager if wager[s]==top or rng.randrange(2)}
        winners={s:rng.randrange(4) for s in live}
        pots=layer_pots(dict.fromkeys(wager,bb//2),wager,live,merge=True)
        ref=Counter({tuple(sorted(live)):n*bb//2})
        for u in range(1,top+1):
            ref[tuple(sorted(i for i in live if wager[i]>=u))]+=sum(v>=u for v in wager.values())
        assert len(pots)==len(ref) and all(ref[p.eligible]==p.gross for p in pots)
        total=sum(wager.values())+n*bb//2
        fee,fees=take_rake(pots,('2s','3s','4s'),simulation_rules(),[],big_blind=bb)
        assert fee==min(3*bb,3*total//100)==sum(fees)
        paid=0
        for p,f in zip(pots,fees,strict=True):
            best=max(winners[i] for i in p.eligible)
            tied=[i for i in p.eligible if winners[i]==best]
            actual=dict(split_payout(p.gross,f,tied,1,clockwise_order=list(range(n,1,-1))+[1]))
            ring=[s for s in [*range(n,1,-1),1] if s in tied]
            expected=Counter(ring[k%len(ring)] for k in range(p.gross-f))
            assert all(actual[i]==expected[i] for i in tied)
            paid+=sum(actual.values())
        assert paid+fee==total
    count=0
    for mask in range(512):
        h=frozenset(i for i in SEATS if mask>>(i-1)&1)
        if len(h)>=8:continue
        for bb in (4,6):
            for i in SEATS:
                r=SquidRound(h,bb)
                after=r.after_hand(r.award_for_pot({i}))
                assert after.holders==h|{i}
                assert r.award_for_pot({i,1+i%9}) is None
                assert after.complete==(len(h|{i})==8)
                missing=9-len(h|{i})
                vals=[round_value(h,{i},{i:1},s,big_blind=bb) for s in SEATS]
                assert all(abs(v-(6*bb if s in h|{i} else 6*bb-54*bb/missing))<1e-9 for s,v in enumerate(vals,1))
                assert abs(sum(vals))<1e-9
                count+=1
    return dict(random_pots=j+1,squid_cases=count)

def replay(root):
    stats={}
    logs=json.loads((root/'v47_final_a_v47_final_b_window_audit.json').read_bytes())
    for letter in 'AB':
        path,=root.glob('*v47_final_'+letter.lower()+'/panel.p2g54.jsonl')
        counts=Counter()
        checked=set()
        errors=[]
        prior=[w for w in logs[letter]['per_window'] if w['rendered'] or w['widget_only_display']]
        first={w['ledger_ready_frames'][0] for w in prior}
        for row in map(json.loads,path.read_bytes().splitlines()):
            if row['ledger_status']!='READY':continue
            counts['ready']+=1
            snap=row['input_snapshot']
            replay=snap['replay']
            frame=replay['frame']
            state=TableState(**{k:tuple(v) if isinstance(v,list) else v for k,v in snap['state'].items()})
            try:
                bound=bind_input(state,replay)
                legal=LegalActionEngine().generate(bound,derive_limits(bound))
                assert json.loads(json.dumps(legal))==row['legal_actions'],'legal menu changed'
                for item in legal:
                    for target in (item['min_amount']-1,item['max_amount']+1):
                        try:LegalActionEngine().validate(item,target)
                        except (Rejected,ValueError):counts['invalid_targets_rejected']+=1
                        else:raise AssertionError('invalid target accepted')
                result=evaluate(row,samples=400 if frame in first else 16)
                if frame in first:counts['full_sample_frames']+=1
                assert result['actions'] and all(math.isfinite(x['chip_ev']) for x in result['actions'])
                checked.add(frame)
                counts['valid']+=1
            except (ValueError,Rejected,AssertionError) as e:
                if row['legal_actions'] or frame!=4931 or letter!='B':errors.append([frame,str(e)])
                else:counts['blocked_as_expected']+=1
        counts['prior_windows']=len(prior)
        counts['retained_inputs']=sum(bool(checked.intersection(w['ledger_ready_frames'])) for w in prior)
        stats[letter]=dict(counts=counts,errors=errors,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return stats

def exhaustive():
    counts=Counter()
    for hand in combinations(DECK,5):
        value=best_rank(hand)
        assert value==reference_rank(hand)
        counts[value[0]]+=1
    assert [counts[i] for i in range(9)]==[1302540,1098240,123552,54912,10200,5108,3744,624,40]
    return dict(counts)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use Python without -O')
    p=argparse.ArgumentParser()
    p.add_argument('reports',type=Path)
    p.add_argument('--exhaustive',action='store_true')
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    a=stress()
    a['replay']=replay(args.reports)
    if args.exhaustive:a['five_cards']=exhaustive()
    print(json.dumps(a,ensure_ascii=False))
    assert all(not x['errors'] for x in a['replay'].values())
    assert sum(x['counts']['retained_inputs'] for x in a['replay'].values())==111
    if args.output:args.output.write_text(json.dumps(a,indent=2),encoding="utf8")
