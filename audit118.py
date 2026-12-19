from poker_ai_pro.search118 import search
import json
from tempfile import TemporaryDirectory
from pathlib import Path
if __name__=='__main__':
    out=[]
    for squid,n in [(False,360),(True,90)]:
        with TemporaryDirectory() as tmp:
            x=search(1180000+int(squid)*5000,n,squid=squid,workers=2,ledger=tmp)
            assert x["training_complete"]
            assert x["trials"][0]["score"]==0
            assert x["trials"][x["selected"]]["score"]==max(t["score"] for t in x["trials"])
            print(squid,x["selected"],[round(t["score"],4) for t in x["trials"]])
            out.append(x)
    Path("poker_ai_pro_reports/audit118.json").write_text(json.dumps(out,indent=1,allow_nan=False))