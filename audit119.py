from poker_ai_pro.holdout119 import evaluate
from tempfile import TemporaryDirectory
from pathlib import Path
import json
if __name__=='__main__':
    out=[]
    with TemporaryDirectory() as tmp:
        for t in json.loads(Path("poker_ai_pro_reports/audit118.json").read_bytes()):
            try:evaluate(t,t['seed'],1,ledger=tmp)
            except ValueError:pass
            else:raise AssertionError("overlap")
            r=evaluate(t,1190000+int(t["squid"])*5000,t["hands"],workers=2,ledger=tmp)
            assert not r["accepted"] or (r["ci95"][0]>0 and all(g["mean_bb"]>=0 for g in r["groups"]))
            print(r["squid"],r["mean_bb"],r["ci95"],r["accepted"],r["reasons"])
            out.append(r)
    Path("poker_ai_pro_reports/audit119.json").write_text(json.dumps(out,indent=1,allow_nan=False))