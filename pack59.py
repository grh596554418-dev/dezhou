"""Build a restricted policy library with a separate draw for stability checks."""
from pathlib import Path
import json,hashlib,sys
from collections import Counter
import numpy as np
from poker_ai_pro.cert59 import certify,verify

def summarize(x):
    first,second=x['rows']
    assert first['moves']==second['moves'] and second['seed']!=first['seed']
    a,b=[np.array(r['matrix']) for r in x['rows']]
    assert a.shape==b.shape==(len(first['moves']),first['profiles'])
    cert=certify(first['matrix'])
    alt=certify(second['matrix'])
    for m,c in [(a,cert),(b,alt)]:
        verify(m.tolist(),c)
        # Explicit per-row and per-column pure deviations, independent of the LP.
        lo=min(sum(z*prob for z,prob in zip(col,c['primal'])) for col in m.T)
        hi=max(sum(z*prob for z,prob in zip(row,c['dual'])) for row in m)
        assert abs(lo-c['lower'])<1e-6 and abs(hi-c['upper'])<1e-6 and hi-lo<1e-6
    loss=max(0.,alt['upper']-float(np.min(np.array(cert['primal'])@b)))
    sigma=max(float(np.dot(cert['primal'],r['errors'])) for r in x['rows'])
    passed=loss<=1.5 and sigma<=1.5
    return dict(first,cert=cert,origin=x['origin'],street=x['street'],active=x['active'],left=x['left'],
        holdout_loss=loss,weighted_error=sigma,eligible=passed,validation_seed=second['seed'],
        scope='Restricted sampled maximin; not a multiplayer equilibrium or a full table policy.',
        error_scope='Max marginal SE sum over response profiles' if x['street']=='preflop' else 'Equal future weights only; no per-scenario SE guarantee',
        evidence='Assumed remaining count and assumed rules' if x['origin']=='counterfactual' else 'Synthetic',
        columns='v52 tight/loose per responding seat' if x['street']=='preflop' else 'hero future award weights 0.25/1/4, others equal, v57 responses')
if __name__=='__main__':
    from build59 import cases,short_jobs
    rules={k:r['input_snapshot']['replay']['legal_rule_profile']['fold_without_wager']
           for k,origin,r in [*cases(Path('D:/项目/德州/poker_ai_pro_reports')),*short_jobs()]}
    out={}
    for line in (line for path in sys.argv[1:] for line in Path(path).read_bytes().splitlines()):
        x=json.loads(line)
        assert x['key'] not in out
        out[x['key']]=dict(summarize(x),fold_without_wager=rules[x['key']])
    print(len(out),Counter((v['street'],v['eligible']) for v in out.values()))
    print('origins',Counter((v['origin'],v['eligible']) for v in out.values()))
    if out:
        print('max gap',max(v['cert']['gap'] for v in out.values()))
        print('weighted SE and loss',np.percentile([[v['weighted_error'],v['holdout_loss']] for v in out.values()],[50,95,100],axis=0))
    f=Path('poker_ai_pro_reports/squid59.json')
    f.write_text(json.dumps(out,allow_nan=False,sort_keys=True,separators=(',',':')),encoding='utf8')
    print(hashlib.sha256(f.read_bytes()).hexdigest())
