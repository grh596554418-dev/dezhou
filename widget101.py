"""Timed withdrawn Tk acceptance with recorded actions and fresh same-frame evidence."""
from accept101 import *
from accept75 import show, panel, patch, tk, argparse

def measure(root):
    jobs,_,_=groups(root)
    videos={k:paths(root,k) for k in ('a','b')}
    args=argparse.Namespace(demo=True,ldplayer=True,ldplayer_training=True,blinds='3/6',game='classic-squid')
    ui=tk.Tk()
    ui.withdraw()
    with patch.object(panel,'source_frames',return_value=(x for x in ())):
        view=panel.Panel(ui,args,None,None)
    events=[]
    try:
        with TemporaryDirectory() as tmp:
            log=Path(tmp)/"proof.jsonl"
            for m,rec,db in jobs:
                key=m["session"]+str(m["last_frame"])
                if key not in ('a1283','b4286','b4922','b4934','b4944','b4194'):continue
                v,meta,_=videos[m['session']]
                f=m['last_frame']
                obs,=read((str(v),f,[meta[f]['capture_ns']]))
                st,seats,p,proof=attach(rec,obs)
                x=deepcopy(rec)
                x['input_snapshot']['replay']=p
                view.g54.history=db
                row=show(view,x,db,log)
                entry=json.loads(log.read_bytes().splitlines()[-1])
                assert entry['decision']==row['decision'] and entry['frame']==f
                if key=='b4194':
                    assert not proof and entry['decision']['status']=='missing_total'
                else:
                    assert proof and entry['decision']['status']=='ready'
                    assert '补证' in entry['text'] and entry['squid_proof101']['digest']==proof['digest']
                events.append(dict(key=key,ms=row['widget_ms'],status=entry['decision']['status'],
                    badge=proof['value'] if proof else None))
        assert len(events)==6
    finally:
        view.close()
    return events
if __name__=='__main__':
    if not __debug__:raise RuntimeError
    out=measure(Path(sys.argv[1]))
    print(out)
    Path(sys.argv[2]).write_text(json.dumps(out,indent=1),encoding='utf8')
