"""Geometry audit of the transparent Tk simulator with no capture, video writer or business database writes."""
from accept75 import (Path,tk,TemporaryDirectory,panel,patch,inputs,argparse,json,LIVE_PANEL_VERSION)
from quality75 import run_pinned
from poker_ai_pro.offline_review.unified69 import estimate
from poker_ai_pro.offline_review.training_capture import display
import sys


def check(root):
    records,_=inputs(root)
    q=run_pinned(records['b126_21'],root/'poker_ai_pro_history.sqlite',seed=21)
    d=estimate(q,display,require_verified=True)
    assert d['status']=='ready'
    args=argparse.Namespace(demo=True,ldplayer=True,ldplayer_training=True,blinds='3/6',game='classic-squid')
    ui=tk.Tk()
    ui.withdraw()
    ui.attributes('-alpha',0)
    with patch.object(panel,'source_frames',return_value=(x for x in ())):
        view=panel.Panel(ui,args,None,None)
    try:
        assert ui.title().endswith(f'版本 {LIVE_PANEL_VERSION}') and len(view.tabs)==5
        view.training_text.configure(text=d['text'])
        view.archive_status.configure(text='模拟记录 · 02:45:21 · 已采集 10920 帧 · 录制目录 D:/项目/德州/live_recordings/20261214_121444_f1ab')
        view.opponent_text.configure(text='对手 · 5号位 加到 1246（新增 937）')
        view.recording_path.set('D:/项目/德州/live_recordings/20261214_121444_f1ab/video.mp4')
        ui.deiconify()
        probes={}
        for size in ('1180x920','920x700','1280x800'):
            ui.geometry(size)
            for _ in range(3):ui.update()
            measures={}
            for name,widget in [('advice',view.training_text),('play',view.play_button),
                                ('path',view.path_box),('opponent',view.opponent_text),('retry',view.retry_button),('readouts',view.readouts.frame),('details',view.stage),
                                ('status',view.archive_status),('footer',view.footer),('preview',view.preview),
                                *[(f'seat{i}',btn) for i,btn in enumerate(view.readouts.buttons,1)]]:
                x,y=widget.winfo_rootx()-ui.winfo_rootx(),widget.winfo_rooty()-ui.winfo_rooty()
                w,h=widget.winfo_width(),widget.winfo_height()
                bounds=x>=0 and y>=0 and x+w<=ui.winfo_width() and y+h<=ui.winfo_height()
                measures[name]=dict(mapped=bool(widget.winfo_ismapped()),box=[x,y,w,h],
                                   inside=bounds,needed=[widget.winfo_reqwidth(),widget.winfo_reqheight()])
            probes[size]=measures
            print(size,{k:x['box'] for k,x in measures.items() if k in ('advice','details','status','seat9')},
                [k for k,x in measures.items() if not x['inside'] or not x['mapped']])
        return dict(geometry=probes,lines=len(d['text'].splitlines()),visible=False)
    finally:
        view.close()


if __name__=='__main__':
    if not __debug__: raise RuntimeError('Assertions required')
    out=check(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(out,indent=1),encoding='utf8')
