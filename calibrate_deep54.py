"""Run python -B calibrate_deep54.py from project root with NumPy and SciPy."""
from pathlib import Path
from hashlib import sha256
from statistics import mean
import json
from poker_ai_pro.cases54 import cases
from poker_ai_pro.deep54 import solve,lookup,_priors

ROOT=Path(__file__).resolve().parent
MODEL=ROOT/'poker_ai_pro'/'deep_cal54.json'
REPORT=ROOT/'poker_ai_pro_reports'/'deep_score54.json'
KEYS=('upside_pot','downside_pot','realization')


def measure(s):
    result=solve(s)
    pot=s['pot_bb']
    return dict(id=s['id'],split=s['split'],street=s['street'],spr=s['effective_bb']/pot,
                gap_bb=result['gap_bb'],upside_pot=result['future_upside_bb']/pot,
                downside_pot=result['future_downside_bb']/pot,realization=result['realization'])


def main():
    train=[measure(s) for s in cases() if s['split']=='dev']
    assert len(train)==108
    cells=[]
    for street,spr in sorted(set((x['street'],x['spr']) for x in train)):
        group=[x for x in train if (x['street'],x['spr'])==(street,spr)]
        cell=dict(street=street,spr=spr,count=len(group))
        for k in KEYS:
            v=[x[k] for x in group if x[k] is not None]
            cell[k]=mean(v) if v else None
            cell[k+'_count']=len(v)
        cells.append(cell)
    model=dict(training_count=len(train),cells=cells,
        method='Equal-weight dev spot means by street and SPR. Each spot averages equilibrium path mass including compatible hands and public chance. Upside/downside are positive/negative parts of future incremental payoff vs checkdown, normalized by original pot; first-street folds contribute zero. Realization is ratio of expected gross return net of later costs to checkdown return on paths continuing beyond first street; missing if denominator zero. No rake or squid.',
        rebuild='python -B calibrate_deep54.py')
    MODEL.write_text(json.dumps(model,allow_nan=False,indent=2),encoding='utf8')
    digest=sha256(MODEL.read_bytes()).hexdigest()
    _priors.cache_clear()
    test=[]
    for s in cases():
        if s['split']!='holdout':
            continue
        pred=lookup(s['street'],s['effective_bb']/s['pot_bb'])
        row=measure(s)
        row['prediction']={k:pred[k] for k in KEYS}
        test.append(row)
    assert len(test)==36 and sha256(MODEL.read_bytes()).hexdigest()==digest
    def metrics(group):
        result=dict(n=len(group),max_gap_bb=max(x['gap_bb'] for x in group))
        for k in KEYS:
            errs=[abs(x[k]-x['prediction'][k]) for x in group if x[k] is not None and x['prediction'][k] is not None]
            result[k+'_mae']=mean(errs) if errs else None
            result[k+'_count']=len(errs)
        return result
    report=dict(model_sha256=digest,holdout=metrics(test),
                by_street={s:metrics([x for x in test if x['street']==s]) for s in ('flop','turn','river')},
                max_gap_bb=max(x['gap_bb'] for x in train+test),rows=train+test)
    REPORT.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
    print(report['holdout'],report['max_gap_bb'])


if __name__=='__main__':
    main()
