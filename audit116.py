from poker_ai_pro.duel116 import compare
import json,statistics
from pathlib import Path
if __name__=='__main__':
    out=[]
    for squid,n in [(False,360),(True,18)]:
        opt=dict(seed=116000,hands=n,squid=squid,left="v110",right="balanced",others=["station","tag","nit","lag","squid"])
        a=compare(**opt,workers=2)
        b=compare(**dict(opt,left="balanced",right="v110"),workers=1)
        assert a['complete']==n and a["deltas_bb"]==[-x for x in b["deltas_bb"]]
        assert a['variance']==statistics.variance(a['deltas_bb'])
        print(squid,a['hands'],a['mean_bb'],a['ci95'])
        out.append(a)
    Path("poker_ai_pro_reports/audit116.json").write_text(json.dumps(out,indent=1))