from pathlib import Path
from tempfile import TemporaryDirectory
import time,json
from poker_ai_pro.batch115 import run,resume_run,replay
if __name__=='__main__':
    reports=[]
    for squid,n in [(False,1800),(True,45)]:
        with TemporaryDirectory() as tmp:
            def stop(i,n):
                if i>=32: raise InterruptedError
            directory=Path(tmp)
            start=time.monotonic()
            report=run(115000,n,root=directory/'direct',workers=2,squid=squid)
            duration=time.monotonic()-start
            try:
                run(115000,n,root=directory/'retry',squid=squid,workers=1,progress=stop)
            except InterruptedError: pass
            else:raise AssertionError
            recovered=resume_run(next((directory/'retry').iterdir()),workers=2)
            assert report.pop('directory')!=recovered.pop('directory') and report==recovered
            assert not report['incomplete']
            assert sum(report['net'])+report['rake']==0
            report['seconds']=duration
            print(squid,report['hands'],duration)
            reports.append(report)
    Path("poker_ai_pro_reports/audit115.json").write_text(json.dumps(reports,indent=1))