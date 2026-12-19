"""Measured offline decode-to-widget intervals, supplying the reviewed action history."""
from accept75 import (Path,json,tk,panel,inputs,history_sha,show,TemporaryDirectory,patch,
                      argparse,LIVE_PANEL_VERSION)
from vision80 import run,clock
import sys,math
from statistics import median


def check(root):
    db=root/'poker_ai_pro_history.sqlite'
    sha=history_sha(db)
    args=argparse.Namespace(demo=True,ldplayer=True,ldplayer_training=True,
                            blinds='3/6',game='classic-squid')
    ui=tk.Tk()
    ui.withdraw()
    with patch.object(panel,'source_frames',return_value=(x for x in ())):
        view=panel.Panel(ui,args,None,None)
    try:
        assert ui.title().endswith(f'版本 {LIVE_PANEL_VERSION}')
        view.g54.history=db
        with TemporaryDirectory() as tmp:
            log=Path(tmp)/'advice.jsonl'
            starts=[]
            def measure(record,item,t0):
                starts.append(t0)
                outcome=show(view,record,db,log)
                item.update(widget_ms=outcome['widget_ms'],compute_ms=outcome['compute_ms'],
                            status_ui=outcome['decision']['status'],samples=outcome['n'])
                print(item['key'],item['widget_ms'],item['status_ui'],flush=True)
            report=run(root,measure)
            for item,t0,entry in zip(report['rows'],starts,map(json.loads,log.read_bytes().splitlines()),strict=True):
                assert entry['decision']['status']==item['status_ui']
                assert entry['decision_frame']==int(item['key'][1:])
                timing=entry['latency80']
                assert timing['first_request_to_widget_ms']>=0 and timing['first_capture_to_widget_ms'] is None
                elapsed=(timing['widget_ns']-t0)/1e6
                assert 0<elapsed and elapsed>=timing['first_request_to_widget_ms']
                item.update(decode_to_widget_ms=elapsed,timing=timing)
    finally:
        view.close()
    assert history_sha(db)==sha
    report.update(version=LIVE_PANEL_VERSION,history=sha,method='Sequential video decode, visual fields checked, validated historical ledger, pinned database, background worker and withdrawn Tk update. Original capture and event detection not measured. Renew same decision every 700 ms while waiting. No display persistence guarantee.')
    for scope in ('all','ready'):
        rows=[r for r in report['rows'] if scope=='all' or r['status_ui']=='ready']
        summary={}
        for k in ['compute_ms','widget_ms','decode_to_widget_ms']:
            vals=sorted(r[k] for r in rows)
            summary[k]=dict(n=len(rows),median=round(median(vals),1),p95=round(vals[math.ceil(.95*len(vals))-1],1),
                            maximum=round(max(vals),1),under_2s=sum(v<2000 for v in vals),under_8s=sum(v<8000 for v in vals))
        report['summary'][scope]=summary
    assert len(rows)==18
    return report


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    report=check(Path(sys.argv[1]))
    print(report['summary'])
    Path(sys.argv[2]).write_text(json.dumps(report,indent=1,ensure_ascii=False,allow_nan=False),encoding='utf8')
