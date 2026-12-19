"""Accelerated simulator checks. No real-time or capture stability claim."""
from collections import Counter
from time import perf_counter
from contextlib import closing
from pathlib import Path
import sys,json,gc,tracemalloc
from poker_ai_pro.offline_review.training_capture import TrainingAdvice
from poker_ai_pro.offline_review.latency80 import LIMIT,buffer
from quality75 import inputs,run_pinned,history_sha


def run(root):
    records,_=inputs(root)
    path=root/'poker_ai_pro_history.sqlite'
    dbsha=history_sha(path)
    keys=('a312_21','a13_21','b1429_21','b3619_21')
    def identity(r):
        p=r['input_snapshot']['replay']
        return p['source_sha256'],p['frame']
    library={identity(records[k]):run_pinned(records[k],path,seed=21) for k in keys}
    start=perf_counter()
    def replay(record,**kwargs):
        return library[identity(record)]
    now=0
    outcomes=Counter()
    points=[]
    history=buffer(False)
    tracemalloc.start()
    with closing(TrainingAdvice(clock=lambda:now,evaluate_tree=replay)) as view:
        for i in range(2880):
            key=keys[i%len(keys)]
            r=records[key]
            now=10*i
            for s in range(10):
                now=10*i+s
                if s==9:
                    view.update(None)
                    assert not view.rendered and not view.decision['actions']
                else:
                    view.update(r)
                    if view.pending:
                        view.job.result(timeout=10)
                        view.update(r)
                    if s==8:
                        assert view.decision['status']=='expired' and not view.decision['actions'] and not view.rendered
                    else:
                        assert identity(r)==(view.rendered[1]['source_sha256'],view.rendered[1]['frame'])
                        if key=='a13_21':
                            assert view.decision['status']=='missing_total' and not view.decision['actions']
                        else:
                            assert view.decision['status']=='ready' and view.decision['actions']
                outcomes[view.decision['status']]+=1
                history.append(dict(clock=now,status=view.decision['status']))
                assert len(history)<=LIMIT
            if i+1 in (60,720,1440,2880):
                gc.collect()
                current,peak=tracemalloc.get_traced_memory()
                points.append(dict(simulated_seconds=now+1,entries=len(history),traced_python_bytes=current,peak_bytes=peak))
                print(points[-1],flush=True)
    tracemalloc.stop()
    assert history_sha(path)==dbsha
    return dict(scope='One virtual second per event. Repeat four prerecorded calculations through the controller, worker, policy checks and bounded timing deque. No real-time Tk, recording, solver throughput, native memory or eight-hour endurance measurement.',
                real_seconds=perf_counter()-start,virtual_seconds=now+1,checkpoints=points,outcomes=outcomes)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    result=run(Path(sys.argv[1]))
    print(result['outcomes'],result['real_seconds'])
    Path(sys.argv[2]).write_text(json.dumps(result,indent=1),encoding='utf8')
