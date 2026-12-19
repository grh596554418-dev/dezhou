from replay60 import *
from poker_ai_pro.lookup59 import ASSET,EXPECTED
from poker_ai_pro.retrieval58 import _hash,_validated
from poker_ai_pro.g54.poker_math.squid_round import observed_round

def validate(root):
    assert hashlib.sha256(ASSET.read_bytes()).hexdigest()==EXPECTED
    nodes=json.loads(ASSET.read_bytes())
    output={}
    for batch in json.loads(Path('poker_ai_pro_reports/counters60.json').read_bytes()):
        label=batch['label']
        _,meta,logs=paths(root,label)
        stats=Counter()
        for x in batch['items']:
            i=x['frame']
            assert x['actual']==x['expected'] and x['confidence']>=.78
            r=deepcopy(logs[i])
            s=r['input_snapshot']['state']
            rep=r['input_snapshot']['replay']
            assert meta[i]['hand']==s['hand_id'] and x['same_hand']
            if x['seat1'] is not None:
                origin=int(x['evidence'].rsplit(':',1)[1])
                assert origin<i and meta[origin]['hand']==meta[i]['hand']
                assert 0<meta[i]['capture_ns']-meta[origin]['capture_ns']<=12_000_000_000
            s['squid_remaining']=x['actual']
            s['squid_owners'][0]=x['seat1']
            rep['observed_squid']=dict(remaining=x['actual'],ownership=s['squid_owners'])
            result=retrieve(r,contract={'model':'squid59'},samples=8,seed=55)
            stats[result['level']]+=1
            stats[result['match_reason']]+=1
            assert result['level'] not in ('L1','L2')
            if result['level']=='L3':
                assert all(a['combined_ev'] is not None for a in result['math']['actions'])
                row=nodes.get(result['fingerprint'])
                if row:stats['identical_key']+=1
                if row and row['eligible']:stats['identical_eligible_key']+=1
            elif result['math_level']=='L3': stats['chip_only']+=1
            else:stats['invalid_prefix']+=1
        output[label]=stats
    print(output)
    Path('poker_ai_pro_reports/recheck60.json').write_text(json.dumps(output,indent=2))
if __name__=='__main__':validate(Path(sys.argv[1]))
