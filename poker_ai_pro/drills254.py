"""Isolated solver exercises. The completed generator hand is never a solver payoff."""
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from . import archive123, archive250, batch115 as batch, engine121, hand112, trace251, training121


def _rules():
    from . import scenarios254
    # These two exercise-only files must not invalidate unrelated self-play runs.
    return batch._digest([training121._rules(),*(
        sha256(Path(path).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
        for path in (__file__,scenarios254.__file__))])


def _config(kind,scenario,seed,count,bb,squid,samples):
    from .scenarios254 import SCENARIOS
    batch.integer("seed",seed,0)
    batch.integer("count",count)
    if samples is not None:
        batch.integer("samples",samples,1,30000)
    if kind not in ("random","focused") or scenario not in ("mixed",*SCENARIOS):
        raise ValueError("未知训练类型或专项")
    if kind=="random" and scenario!="mixed":
        raise ValueError("自然随机训练不能指定专项")
    if type(bb)!=int or bb not in (4,6) or type(squid)!=bool:
        raise ValueError("请使用普通或经典鱿鱼的 2/4、3/6 牌局")
    return dict(schema=254,kind=kind,scenario=scenario,seed=seed,count=count,bb=bb,
                squid=squid,samples=samples,rules=_rules(),include_in_profit=False)


def _case(cfg,index):
    from . import scenarios254 as scenes
    which="random" if cfg["kind"]=="random" else cfg["scenario"]
    row=scenes.generate(cfg["seed"],index,bb=cfg["bb"],squid=cfg["squid"],scenario=which)
    if not scenes.verify(row):
        raise ValueError("场景重放校验未通过")
    return row


def decide(row,*,samples=None):
    """Only the public prefix, current player's cards and current holders reach the solver."""
    from . import scenarios254
    v=scenarios254.view(row)
    log=[]
    stream=int(batch._digest(["drill254",row["seed"],row["index"]])[:15],16)
    choose=engine121.policy(holders=row["holders"],samples=samples,seed=stream,log=log,
                            styles251={s:"unknown" for s in range(1,10) if s!=v.seat})
    move=hand112._decision(v,choose(v))
    note,=log
    if (note["status"]!="ready" or note["verification"]!="verified" or
            (note["action"],note["target"])!=move or not note["actions"]):
        raise ValueError("目标决策缺少可核验的候选")
    return json.loads(batch._json(note))


def _solve(cfg,index,row):
    decision=decide(row,samples=cfg["samples"])
    return dict(config=cfg,index=index,case=row,decision=decision,include_in_profit=False)


def _check(saved,cfg,index,row):
    if (saved["config"]!=cfg or saved["index"]!=index or saved["include_in_profit"] is not False
            or batch._digest(saved["case"])!=batch._digest(row)
            or saved["decision"]["verification"]!="verified" or saved["decision"]["status"]!="ready"):
        raise ValueError("训练场景或决策断点不匹配")


def _tally(groups,labels,decision):
    for name,label in labels.items():
        values=groups.setdefault(name,{})
        entry=values.setdefault(str(label),dict(total=0,verified=0,failed=0,actions=Counter()))
        entry["total"]+=1
        if decision:
            entry["verified"]+=1
            entry["actions"][decision["action"]]+=1
        else:
            entry["failed"]+=1


def run(*,root=None,kind="random",scenario="mixed",seed=254,count=1,bb=6,squid=True,
        samples=None,progress=None,should_stop=None):
    cfg=_config(kind,scenario,seed,count,bb,squid,samples)
    root=archive123._root(root)
    folder=root/"drills254"/kind/batch._digest(cfg)[:20]
    groups={}
    failures=[]
    done=0
    with archive250.session(root,folder,cfg,engine="drills254") as session:
        folder.mkdir(parents=True,exist_ok=True)
        settings=folder/"config.json"
        if not settings.exists():
            batch.publish(settings,cfg)
        if batch.read(settings)!=cfg:
            raise ValueError("训练配置不一致")
        status="completed"
        for i in range(count):
            if (root/"center135"/"STOP").exists() or (should_stop and should_stop()):
                status="stopped"
                break
            path=folder/f"case-{i:06d}.json"
            row=_case(cfg,i)
            try:
                with trace251.attempt(path,batch._digest([cfg,i])):
                    if not path.exists():
                        batch.publish(path,_solve(cfg,i,row))
                    saved=batch.read(path)
                    _check(saved,cfg,i,row)
                decision=saved["decision"]
                done+=1
            except (engine121.EngineError,TimeoutError) as error:
                failures.append(dict(index=i,error=str(error)))
                decision=None
                status="failed"
            _tally(groups,row["labels"],decision)
            if progress:
                progress(i+1,count)
        result=dict(status=status,kind=kind,directory=str(folder),requested=count,
                    complete=done,failures=failures,groups=groups,include_in_profit=False)
        if status=="completed":
            report=folder/"summary.json"
            summary={k:v for k,v in result.items() if k!="directory"}
            if not report.exists():
                batch.publish(report,summary)
            if batch.read(report)!=summary:
                raise ValueError("训练分类统计不一致")
        session.finish(status,result)
    return result


def replay(path):
    """Read only. Regenerate the hand and re-solve to check all candidate EVs."""
    path=Path(path).expanduser()
    folder=path if path.is_dir() else path.parent
    cfg=batch.read(folder/"config.json")
    if cfg!=_config(*(cfg[k] for k in ("kind","scenario","seed","count","bb","squid","samples"))):
        raise ValueError("重放要求与原训练一致的引擎和场景生成器")
    files=sorted(folder.glob("case-*.json")) if path.is_dir() else [path]
    if not files:
        raise ValueError("没有已完成的决策")
    for file in files:
        saved=batch.read(file)
        index=saved["index"]
        batch.integer("index",index,0,cfg["count"]-1)
        if file.name!=f"case-{index:06d}.json":
            raise ValueError("决策编号不一致")
        row=_case(cfg,index)
        _check(saved,cfg,index,row)
        if batch._digest(saved)!=batch._digest(_solve(cfg,index,row)):
            raise ValueError("重放决策与存档不一致")
    return dict(verified=len(files),requested=cfg["count"],include_in_profit=False)


def arguments(sub):
    p=sub.add_parser("drill",help="随机与专项决策训练，单独统计")
    p.add_argument("--root",type=Path)
    p.add_argument("--kind",choices=("random","focused"),default="random")
    p.add_argument("--scenario",default="mixed")
    p.add_argument("--normal",action="store_true",help="普通牌局，默认经典鱿鱼")
    p.add_argument("--bb",choices=(4,6),type=int,default=6)
    p.add_argument("--count",type=int,default=1)
    p.add_argument("--seed",type=int,default=254)
    p.add_argument("--samples",type=int,help="低采样仅适合测试，默认正式自适应")
    sub.add_parser("drill-replay",help="重放单个场景文件或训练目录").add_argument("path",type=Path)


def execute(a):
    if a.command=="drill-replay":
        result=replay(a.path)
        print(f"重放核对通过 {result['verified']} 个决策，原计划 {result['requested']} 个。")
        return result
    result=run(root=a.root,kind=a.kind,scenario=a.scenario,seed=a.seed,count=a.count,
               bb=a.bb,squid=not a.normal,samples=a.samples,
               progress=lambda i,n:print(f"已处理 {i}/{n}",flush=True))
    print("决策训练独立存档，不计收益",result["directory"])
    print("通过核验",result["complete"],"失败",len(result["failures"]))
    for key,values in result["groups"].items():
        print(key,"  ".join(f"{v} {e['verified']}/{e['total']}" for v,e in values.items()))
    if result["failures"]:
        raise RuntimeError("有决策未通过，详情在 attempts251，原参数重启可重试")
    return result


def prompt(number):
    from .scenarios254 import SCENARIOS
    if number=="17":
        path=input("输入场景文件或训练目录，回车取消 > ").strip().strip('"')
        return ["drill-replay",path] if path else []
    mode=input("1 自然随机  2 指定专项  [1] > ").strip() or "1"
    if mode not in ("1","2"):
        raise ValueError("请选择 1 或 2")
    argv=["drill"]
    if mode=="2":
        print("专项名称",*SCENARIOS)
        argv+=["--kind","focused","--scenario",input("专项名称，回车循环全部 > ").strip() or "mixed"]
    game=input("1 经典鱿鱼  2 普通  [1] > ").strip() or "1"
    if game not in ("1","2"):
        raise ValueError("请选择 1 或 2")
    if game=="2":
        argv.append("--normal")
    return argv+["--bb",input("大盲 4 或 6 [6] > ").strip() or "6",
                 "--count",input("决策数 [1] > ").strip() or "1",
                 "--seed",input("起始种子 [254] > ").strip() or "254"]
