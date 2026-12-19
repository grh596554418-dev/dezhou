"""Base 1.0. Finite robust game over sampled legal lines, never a full-game equilibrium."""
from math import prod, isfinite
from hashlib import sha256
import json

from .live_panel_version import LIVE_PANEL_VERSION

VERSION="1.0"
ODDS=(1.,.8,1.25)
ACQUISITION=(1.,.5,2.)

def transfer(missing,weight,bb):
    """P(hero last) when all other non-holders have unit acquisition rate."""
    if missing==0:return 6.*bb
    return 6.*bb*(1-9*prod(j/(j+weight) for j in range(1,missing)))

class Scenarios:
    def __init__(self,choices,hero,bb,holders,squid, *, dynamic=None):
        self.hero,self.holders=hero,holders
        self.awards=ACQUISITION if squid and hero not in holders else (1.,)
        if dynamic is not None:
            self.by_award={k:[dynamic.value(hero,k,w) for w in self.awards]
                           for k in ("hero","other","none")}
        else:
            m=9-len(holders)
            self.by_award={}
            for k,n in (("hero",0),("other",m-1),("none",m)):
                self.by_award[k]=[transfer(n,w,bb) if squid and hero not in holders else
                                  (6.*bb if squid else 0.) for w in self.awards]
        self.sums={c:[[0.,0.]+[0.]*len(self.awards) for _ in ODDS] for c in choices}
        # Neutral, unweighted main-pot outcomes. Zero denotes a split.
        self.main_outcomes = {c:[0]*10 for c in choices} if squid else None
    def observe(self,choice,chips,winners,likelihood):
        unique=next(iter(winners)) if len(winners)==1 else None
        if self.main_outcomes is not None:
            self.main_outcomes[choice][unique or 0] += 1
        award="none" if unique is None or unique in self.holders else "hero" if unique==self.hero else "other"
        transfers=self.by_award[award]
        for row,ratio in zip(self.sums[choice],likelihood):
            row[0]+=ratio
            row[1]+=ratio*ratio
            for j,t in enumerate(transfers,2):
                row[j]+=ratio*(chips+t)

    def finish(self,plans,reference):
        def means(c):
            return [v/r[0] for r in self.sums[c] for v in r[2:]]
        ref=means(reference) if reference else [0.]*(len(self.awards)*len(ODDS))
        matrix=[[v-b for v,b in zip(means(c),ref)] for c in plans]
        ess=min(r[0]**2/r[1] for c in plans for r in self.sums[c])
        return matrix,ess,[[o,w] for o in ODDS for w in self.awards]

def adjust(likelihood,fold,folded):
    # Self-normalized trajectory importance sampling. Only current-street
    # opponents facing a price change their odds of continuing vs folding.
    for i in (1,2):
        factor=ODDS[i]
        likelihood[i]*=(1. if folded else factor)/(fold+(1.-fold)*factor)

def digest(x):
    return sha256(json.dumps(x,sort_keys=True,default=str,allow_nan=False,separators=(',',':')).encode()).hexdigest()

def policy(rows,model,plans,reference,plan,record,history,seed, *, pairing=None, deep_prices=None):
    """Solve and independently check the finite game before exposing policy."""
    from .solve73 import solve
    audit=dict(version=VERSION,panel_version=LIVE_PANEL_VERSION,
               input_sha256=digest(record['input_snapshot']),seed=seed,formal=False,
               history_available=bool(history),plan=plan,actions=[[r['action'],r['target']] for r in rows])
    if not rows or any(x.get('total_ev') is None for x in rows):
        return dict(audit,level='blocked',reason='incomplete_settlement')
    snapshot = record["input_snapshot"]
    if type(snapshot) is dict and not snapshot:
        # Standalone matrix research has no hand or settlement to certify.
        audit["research_only"] = True
    else:
        from .verify95 import evidence
        audit["settlement_schema"] = 95
        audit["settlement95"] = evidence(snapshot, model.main_outcomes, plans, reference)
    matrix,ess,columns=model.finish(plans,reference)
    audit.update(payoff=matrix,min_effective_samples=ess,columns=columns,
                 assumptions='Opponent continue odds on current street; relative future squid acquisition rate.')
    for r,m in zip(rows,matrix,strict=True):
        if not all(map(isfinite,m)) or abs(m[0]-r['total_ev'])>1e-6:
            raise ArithmeticError('Baseline neutral column does not reconcile')
    def certified(matrix):
        result=solve(matrix)
        p,q=result['policy'],result['dual']
        for i,a in enumerate(rows):
            if a['action']=='CHECK':
                for j,b in enumerate(rows):
                    if b['action']=='FOLD' and matrix[i]==matrix[j]:
                        p[i]+=p[j]
                        p[j]=0.
        for dist,n in ((p,len(rows)),(q,len(matrix[0]))):
            if len(dist)!=n or abs(sum(dist)-1)>1e-7 or any(not isfinite(x) or x< -1e-9 for x in dist):
                raise ArithmeticError('Invalid strategy')
        low=min(sum(a*b for a,b in zip(col,p)) for col in zip(*matrix))
        high=max(sum(a*b for a,b in zip(row,q)) for row in matrix)
        if not -1e-7<=high-low<=1e-6: raise ArithmeticError('Uncertified matrix gap')
        return result,high-low

    try:
        result,gap=certified(matrix)
        if pairing is not None:
            from .confidence76 import pressure, leader, eligible_prices
            values,risk=pressure(matrix,plans,reference,pairing)
            eligible=eligible_prices(plans,deep_prices)
            before=leader(rows,matrix,result)
            # Keep the all-action stress separate. Applying it indiscriminately
            # would penalise ordinary calls versus the zero-variance fold.
            full_matrix=[row+[x] for row,x in zip(matrix,values,strict=True)]
            full,full_gap=certified(full_matrix)
            diagnostic=leader(rows,full_matrix,full)
            risk.update(original_solution=result,original_lead=before,original_gap=gap,
                        full_stress=values,full_solution=full,full_gap=full_gap,
                        full_lead=diagnostic,full_changed=diagnostic!=before,
                        eligibility="Matched increase >= 40 BB and >= twice the pot",
                        deep_prices=deep_prices,eligible=eligible,applied=any(eligible),
                        deduction=[x if use else 0. for x,use in zip(risk["full_deduction"],eligible,strict=True)],
                        column=len(columns) if any(eligible) else None)
            audit.update(sampling_risk=risk)
            if any(eligible):
                from . import jam173
                if not audit.get("research_only"):
                    comparison=jam173.compare(plans,matrix,columns,pairing,eligible,risk)
                    if comparison:
                        risk["jam173"]=comparison
                        if comparison["replaced"]:
                            previous=jam173.stress(matrix,risk["deduction"])
                            risk["reference173"],_=certified(previous)
                            risk["deduction"]=comparison["charge"].copy()
                matrix=jam173.stress(matrix,risk["deduction"])
                columns=columns+[["deep_price_stress",risk["critical"]]]
                audit.update(payoff=matrix,columns=columns)
                result,gap=certified(matrix)
            after=leader(rows,matrix,result)
            risk.update(lead=after,changed=after!=before)
    except (ValueError,ArithmeticError) as error:
        return dict(audit,level='C',method='conditional_ev',reason=str(error))
    for r,w,m in zip(rows,result["policy"],matrix,strict=True):
        r.update(policy_weight=w,stress_min=min(m))
    return dict(audit,level='B',solution=result,method='restricted_maximin',gap=gap)

def run(record,**options):
    """Single no-database entry. Training supplies its pinned history explicitly."""
    from .g54_offline_tree import evaluate
    options.setdefault('refine',True)
    result=evaluate(record,baseline73=True,continuation=True,**options)
    if result.get('enumeration'):
        result['baseline']=dict(version=VERSION,panel_version=LIVE_PANEL_VERSION,
           level='B' if result['actions'][0]['total_ev'] is not None else 'blocked',
           method='conditional_enumeration',formal=False,input_sha256=digest(record['input_snapshot']))
        if result["baseline"]["level"] == "B":
            from .verify95 import evidence
            result["baseline"]["settlement_schema"] = 95
            result["baseline"]["settlement95"] = evidence(record["input_snapshot"])
        if "squid86" in result["enumeration"]:
            result["baseline"]["squid86"] = result["enumeration"].pop("squid86")
        if "squid79" in result["enumeration"]:
            result["baseline"]["squid79"] = result["enumeration"].pop("squid79")
    from .g54.model_scope210 import simulation
    result["model_scope210"] = simulation(result)
    return result

if __name__=="__main__":
    import argparse
    from pathlib import Path
    parser=argparse.ArgumentParser(description="Offline baseline 1.0, single panel snapshot without history")
    parser.add_argument("snapshot",type=Path)
    args=parser.parse_args()
    record=json.loads(args.snapshot.read_text(encoding="utf-8-sig"))
    result=run(record)
    print(json.dumps({k:result.get(k) for k in ("baseline","street","samples","actions","paired71","enumeration")},
                     ensure_ascii=False,allow_nan=False,indent=2))
