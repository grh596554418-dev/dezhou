"""Compare candidate-free adapter to the original prefix builder and panel estimator."""
import json,sys
from pathlib import Path
from poker_ai_pro import base73,leaks117,round114,table111,hand112,bots113
from poker_ai_pro.offline_review.unified69 import estimate
from poker_ai_pro.offline_review.training_capture import display
styles="nit tag lag loose_passive station bluffer trapper short_stack squid".split()

def reference():
    out=[]
    for s,i,idx in [(2000878,12,9),(2000477,4,17)]:
        button=1+(-(s-2000000))%9
        step=next(z for z in round114.iter_round(s,styles,button=button) if z.hand==i)
        d=table111.deal(s,i,button=button)
        e=step.result.events[idx]
        snap=leaks117.snapshot(d,step.result,idx,step.before)
        q=base73.run(snap,seed=21)
        ui=estimate(q,display,require_verified=True,snapshot=snap['input_snapshot'])
        assert ui['status']=='ready'
        a=ui['actions'][0]
        target=0 if a['action']=='FOLD' else a['target']
        expected=(a['action'],target)
        print(s,d.holes[e.seat-1],expected,q['samples'],ui['confidence']['label'],flush=True)
        out.append(dict(seed=s,hand=i,index=idx,seat=e.seat,cards=d.holes[e.seat-1],action=expected,
                        samples=q['samples'],confidence=ui['confidence']['label']))
    return out

if __name__=='__main__':
    out=reference()
    if len(sys.argv)==1:sys.exit()
    from poker_ai_pro import engine121
    for item in out:
        s,i,idx=item['seed'],item['hand'],item['index']
        button=1+(-(s-2000000))%9
        step=next(z for z in round114.iter_round(s,styles,button=button) if z.hand==i)
        d=table111.deal(s,i,button=button)
        bot=bots113.build_policy(styles,seed=s,hand=i,holders=step.before)
        log=[]
        actor=engine121.policy(recipe='baseline',holders=step.before,samples=None,seed=21,log=log)
        def choose(v):
            if len(v.history)!=idx: return bot(v)
            assert v.history==step.result.events[:idx] and v.seat==item['seat']
            a=actor(v)
            assert a==item['action'], (a,item)
            return a
        result=hand112.play(d,choose)
        assert len(log)==1 and sum(result.net.values())==-result.rake
        item['match']=True
    Path(sys.argv[1]).write_text(json.dumps(out,indent=1,ensure_ascii=False),encoding='utf8')
