"""Independently check hidden widget contents, expiry and summary-to-log linkage."""
from accept75 import panel,inputs,show,Path,json,tk,argparse,TemporaryDirectory,LIVE_PANEL_VERSION
import sys
from unittest.mock import patch


def verify(root):
    real=panel.Panel.clear_training
    seen=[]
    def clear(ui):
        def actual():
            return ui.tabs['profiles77'].get('1.0','end-1c')
        if (getattr(ui,'training_advice',None) and ui.training_advice.rendered
                and ui.training_advice.decision['status']=='ready'):
            detail=ui.training_advice.profile_text
            q=ui.training_advice.rendered[0]
            assert actual()==detail and '诈唬率未知' in detail
            display=q['profile77']
            if display['contexts']:
                assert display['example_key'] in q['history_responses']
            assert display['summary'] in ui.training_text.cget('text')
            seen.append((q['street'],display['contexts']))
            real(ui)
            assert actual()!=detail
        else:
            real(ui)
    records,_=inputs(root)
    args=argparse.Namespace(demo=True,ldplayer=True,ldplayer_training=True,
                            blinds='3/6',game='classic-squid')
    ui=tk.Tk()
    ui.withdraw()
    db=root/'poker_ai_pro_history.sqlite'
    with patch.object(panel,'source_frames',return_value=(x for x in ())):
        view=panel.Panel(ui,args,None,None)
    try:
        view.g54.history=db
        assert ui.title().endswith(f'版本 {LIVE_PANEL_VERSION}')
        with patch.object(panel.Panel,'clear_training',clear),TemporaryDirectory() as tmp:
            log=Path(tmp)/'log.jsonl'
            for key in ('a312_21','b1429_21','b3619_21'):
                show(view,records[key],db,log)
            for entry in map(json.loads,log.read_bytes().splitlines()):
                if entry['profile77']['contexts']:
                    assert entry['profile77']['example_key'] in entry['history_responses']
    finally:
        view.close()
    assert len(seen)==3
    print(seen)
    return seen


if __name__=='__main__':
    if not __debug__: raise RuntimeError('Assertions required')
    report=verify(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=1),encoding='utf8')
