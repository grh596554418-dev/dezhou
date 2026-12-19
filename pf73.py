"""Exhaustive product of representative preflop input dimensions."""
from pathlib import Path
import json
from math import isclose
from collections import Counter
from hashlib import sha256
from poker_ai_pro.prebase73 import MODEL,POSITIONS,plan
from poker_ai_pro.pf_ranges import COMBOS,CLASSES,hand_class

def report():
    reps={hand_class(cards):cards for cards in COMBOS}
    if set(reps)!=set(CLASSES) or len(reps)!=169:raise ValueError('Incomplete hand classes')
    depths=(6,20,60,100,200,400)
    blinds=(4,6)
    grid=[(0,0,1),(0,2,1),(1,0,4),(1,2,4),(2,0,12),(3,0,30),(4,0,75)]
    digest=sha256()
    routes=Counter()
    short_calls=no_raise=0
    for bb in blinds:
        for depth in depths:
            for pos in POSITIONS:
                for raises,callers,level in grid:
                    high=bb*level
                    paid=bb if pos=='BB' else bb//2 if pos=='SB' else 0
                    cap=depth*bb
                    minimum=min(cap,high*2) if cap>high else None
                    for label,hand in sorted(reps.items()):
                        data=plan(hand,position=pos,bb=bb,high=high,committed=paid,stack=cap-paid,
                            pot=9*bb//2+3*bb//2+(high if raises else 0)+callers*high,
                            active=9,raises=raises,callers=callers,minimum=minimum,maximum=cap)
                        routes[data['route']]+=1
                        mass=data['mass']
                        if (not isclose(sum(mass.values()),1.,abs_tol=1e-12)
                            or not all(0<=x<=1 for x in mass.values())
                            or data['class']!=label or data['call_to']!=min(cap,high)
                            or (paid==high and mass['fold'])
                            or (minimum is None and (data['targets'] or mass['raise']))
                            or (minimum is not None and (not data['targets'] or
                                any(not minimum<=t<=cap for t in data['targets'])))):
                            raise AssertionError(data)
                        no_raise+=minimum is None
                        short_calls+=cap<high
                        digest.update(json.dumps([bb,depth,pos,raises,callers,label,data],
                                      sort_keys=True,separators=(',',':'),allow_nan=False).encode()+b'\n')
    return dict(model=MODEL,scope="Synthetic dimension grid, not replay coverage or a solved equilibrium. "
                "Current raise level is a test input. Previous betting paths are not reconstructed.",
                classes=len(reps),combos=len(COMBOS),positions=POSITIONS,depth_bb=depths,big_blinds=blinds,
                contexts=grid,rows=sum(routes.values()),routes=routes,short_calls=short_calls,
                no_raise=no_raise,sha256=digest.hexdigest())

if __name__=="__main__":
    data=report()
    (Path(__file__).resolve().parent/'poker_ai_pro_reports'/'pf73.json').write_text(
        json.dumps(data,indent=2),encoding='utf8')
    print(data['rows'],data['sha256'])
