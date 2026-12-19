"""Audit archived v68 disagreements using the original v61 contract and seeds only."""
from pathlib import Path
import sys,json,math
from build61 import iter_corrected, REPORTS
from poker_ai_pro.lookup59 import _read,ASSET,EXPECTED
from poker_ai_pro.review61 import CONTRACT
from poker_ai_pro.retrieval58 import retrieve,_hash
from poker_ai_pro.multi55 import run
from poker_ai_pro.stress59 import _matrix,SCALES

def compare(row, replay, result):
    if not __debug__:raise ValueError('Use Python without -O')
    moves=row['moves']
    assert len(moves)==len(row['matrix'])==len(result['actions'])
    sim={(a,n):v for a,n,v in replay['prior']}
    model={}
    for move,values,details in zip(moves,row['matrix'],result['actions']):
        assert move==[details['action'],details['target']]
        assert len(values)==3 and all(math.isfinite(v) for v in values)
        chips=details['chip_ev']
        delta=details['squid_delta']
        assert math.isclose(values[1],chips+delta,abs_tol=1e-7)
        model[tuple(move)]=dict(move=move,stress=values,worst=min(values),chips=chips,
            squid=delta,neutral=values[1],prior68=sim.get(tuple(move)),se=details['standard_error'],
            direct_calls=details['expected_direct_calls'])
    assert len(model)==len(moves)
    fold=model['FOLD',0]
    assert fold['stress']==[0,0,0] and all(x['worst']<=0 for x in model.values())
    # If all nonfold actions lose in a common column then no mixture can beat 0.
    witness=[w for i,w in enumerate(SCALES) if all(x['stress'][i]<=0 for x in model.values())]
    common=[k for k in model if k in sim]
    assert common and witness
    prior_top=max(sim,key=sim.get)
    return dict(frame=replay['frame'],session=replay['session'],street=replay['street'],
                common=len(common),only68=sorted(sim.keys()-model.keys()),only61=sorted(model.keys()-sim.keys()),
                prior_top=prior_top,neutral_common_top=max(common,key=lambda k:model[k]['neutral']),
                neutral_top=max(model,key=lambda k:model[k]['neutral']),witness=witness,
                samples=row['samples'],seed=row['seed'],left=row['left'],rows=list(model.values()))

def audit(root):
    if not __debug__:raise ValueError('Use Python without -O')
    old=json.loads((REPORTS/'replay68.json').read_bytes())
    refs={(r['session'],r['frame']):r for r in old['rows'] if r['policy']}
    catalog=_read(ASSET.read_bytes(),EXPECTED)
    out=[]
    for l,i,r in iter_corrected(root):
        ref=refs.get((l,i))
        if not ref:continue
        assert _hash(r)==ref['input_sha']
        match=retrieve(r,contract=CONTRACT,samples=2)['match']
        assert match['formal'] is False and match['policy']==ref['policy']
        row=catalog[match['node_id']]
        res=run(r,samples=row['samples'],seed=row['seed'])
        check=_matrix(r,row['samples'],row['seed'],res)
        assert check['moves']==row['moves'] and len(check['matrix'])==len(row['matrix'])
        for a,b in zip(check['matrix'],row['matrix']):
            assert len(a)==len(b)==3 and all(math.isclose(x,y,abs_tol=1e-7) for x,y in zip(a,b))
        summary=compare(row,ref,res)
        out.append(summary)
        print(i,summary['neutral_top'],summary['witness'],[(a['move'],round(a['chips'],2),round(a['squid'],2),round(a['neutral'],2)) for a in summary['rows'] if a['move'][0]=='CHECK' or tuple(a['move'])==summary['prior_top']],flush=True)
    assert len(refs)==len(out)==6
    return dict(scope='Historical v68 replay. Independent of current panel. No full-game equilibrium claim.',scales=SCALES,results=out)

if __name__=='__main__':
    output=audit(Path(sys.argv[1]))
    if len(sys.argv)>2:
        Path(sys.argv[2]).write_text(json.dumps(output,indent=2,allow_nan=False),encoding='utf8')
