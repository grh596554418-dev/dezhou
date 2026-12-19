from poker_ai_pro import batch115,leaks117
import json
from tempfile import TemporaryDirectory
from pathlib import Path
if __name__=='__main__':
    out=[]
    for squid,n in [(False,360),(True,18)]:
        with TemporaryDirectory() as tmp:
            report=batch115.run(117000,n,squid=squid,root=tmp,workers=2)
            analysis=leaks117.analyze(report,crosscheck=3)
            print(analysis["hands"],analysis["decisions"],[r["status"] for r in analysis["checks"]])
            assert analysis["decisions"]>0 and analysis["bad_examples"] and len(analysis["checks"])==3
            assert any(v.get("verification")=="verified" for v in analysis["checks"])
            out.append(analysis)
    Path("poker_ai_pro_reports/audit117.json").write_text(json.dumps(out,indent=1,allow_nan=False))