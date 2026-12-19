"""Offline paired EV review. Only a verified actor prefix enters the solver."""
from dataclasses import fields
from hashlib import sha256
from itertools import combinations
from math import fsum, isclose, isfinite, sqrt
from pathlib import Path
from statistics import NormalDist
from time import perf_counter_ns

from . import archive123, archive250, base73, batch115 as batch, drills254, engine121, hand112, trace251


def _rules():
    from . import deep255
    return batch._digest([drills254._rules(),*(
        sha256(Path(path).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
        for path in (__file__,deep255.__file__))])


def _training(game,number):
    """Rebuild a V251 decision only after independently replaying its entire hand."""
    if trace251.verify(game)["status"]!="verified":
        raise ValueError("训练手牌或决策证据无法核验")
    log=next(game[k] for k in ("log","decisions","engine") if k in game)
    batch.integer("第几个正式决策",number,1,len(log))
    note=log[number-1]
    hand=game["evidence251"]
    rules=hand["rules"]
    steps=hand["actions"]
    index=note["seq"]-1
    history=[]
    for step in steps[:index]:
        facts={**step["before"],**step}
        history.append(hand112.Event(**{f.name:facts[f.name] for f in fields(hand112.Event)}))
    step=steps[index]
    facts={**rules,**step["before"],**step,"history":tuple(history)}
    for key in ("hand","board","active","facing","stacks","committed"):
        if facts[key] is not None:
            facts[key]=tuple(facts[key])
    v=hand112.View(**{f.name:facts[f.name] for f in fields(hand112.View)})
    if rules["mode"]=="dynamic":
        from .round162 import Round
        dynamic=(Round.from_dict(rules["round"]),{int(k):p for k,p in rules["players"].items()})
        return v,None,dynamic,note
    return v,rules["holders"],None,note


def _input(source,number):
    from . import scenarios254
    if "case" in source:
        if number!=1:
            raise ValueError("专项或随机场景只含一个目标决策")
        row=source["case"]
        v=scenarios254.view(row)
        note=source["decision"]
        holders,dynamic=row["holders"],None
        from .offline_review.unified69 import ranked
        lead=ranked(dict(actions=note["actions"],baseline=dict(method=note["method"])))[1][0]
        if (note["action"],note["target"])!=(lead["action"],0 if lead["action"]=="FOLD" else lead["target"]):
            raise ValueError("原决策与候选记录不一致")
    else:
        game=source.get("data",source.get("game",source))
        v,holders,dynamic,note=_training(game,number)
    raw=engine121.snapshot(v,holders,dynamic=dynamic)["input_snapshot"]
    if (note["status"]!="ready" or note["verification"]!="verified" or
            note["input_sha256"]!=base73.digest(raw) or note["input_sha256"]!=base73.digest(note["input_snapshot"])
            or note["seq"]!=len(v.history)+1 or note["seat"]!=v.seat or note["street"]!=v.street):
        raise ValueError("原决策与重建的行动前状态不一致")
    move=note["move"] if "move" in note else (note["action"],note["target"])
    return v,holders,dynamic,hand112._decision(v,move),note["input_sha256"]


def _close(a,b):
    return isfinite(a) and isfinite(b) and isclose(a,b,rel_tol=1e-7,abs_tol=1e-7)


def _compare(look,keys,draws,z):
    n=len(draws)
    rows=look["actions"]
    if (keys!=[(r["action"],r["target"]) for r in rows] or len(set(keys))!=len(keys)
            or not _close(look["critical"],z) or look["samples"]!=n):
        raise ValueError("增样前后的候选集合不一致")
    values=[]
    for i,r in enumerate(rows):
        chips,fish,responses=zip(*(d["outcomes"][i] for d in draws))
        values.append([a+b for a,b in zip(chips,fish)])
        if (r["samples"]!=n or r["effective_samples"]!=n or not _close(fsum(chips)/n,r["chip_ev"])
                or not _close(fsum(fish)/n,r["squid_ev"]) or not _close(fsum(values[-1])/n,r["total_ev"])
                or any(not _close(r[k],responses.count(k)/n) for k in ("fold","call","raise","no_response"))
                or not _close(sum(r[k] for k in ("fold","call","raise","no_response")),1)):
            raise ValueError("候选样本数、EV 或行动概率异常")
    pending=set(combinations(range(len(keys)),2))
    signs={}
    actual={}
    for pair in look["pairs"]:
        i,j=pair["i"],pair["j"]
        if (i,j) not in pending:
            raise ValueError("配对编号重复或无效")
        pending.remove((i,j))
        d,se=pair["delta"],pair["se"]
        lo,hi=pair["low"],pair["high"]
        differences=[a-b for a,b in zip(values[i],values[j])]
        mean=fsum(differences)/n
        expected=sqrt(fsum((x-mean)**2 for x in differences)/(n*(n-1)))
        if (se<0 or not _close(se,expected) or not _close(d,mean) or
                not _close(lo,d-z*se) or not _close(hi,d+z*se)):
            raise ValueError("配对差值或误差区间不一致")
        sign=(1 if lo>0 else -1 if hi<0 else 0) if n>=30 and expected>0 and pair["separated"] else 0
        signs[i,j]=sign
        signs[j,i]=-sign
        if i==0:
            actual[j]=dict(delta=-d,se=se,interval=[-hi,-lo])
    if pending:
        raise ValueError("缺少配对证据")
    return signs,actual


def summarize(raw):
    """Require separation in the same direction at both planned sample counts."""
    keys=[(r["action"],r["target"]) for r in raw["actions"]]
    n=raw["initial_samples"]
    if len(keys)<2 or tuple(raw["move"])!=keys[0] or raw["samples"]!=2*n:
        raise ValueError("实际动作或增样计划不一致")
    draws=raw["draws"]
    if len(draws)!=2*n or any(d["weight"]!=1 or d["id"]!=i or len(d["outcomes"])!=len(keys)
                              for i,d in enumerate(draws,1)):
        raise ValueError("抽样序列缺失或权重不一致")
    z=NormalDist().inv_cdf(1-.05/(2*len(keys)*(len(keys)-1)))
    first,a=_compare(raw["initial"],keys,draws[:n],z)
    final,b=_compare(raw,keys,draws,z)
    versus=[]
    for i in range(1,len(keys)):
        direction=first[i,0] if first[i,0]==final[i,0] else 0
        versus.append(dict(action=keys[i][0],target=keys[i][1],initial=a[i],final=b[i],
                           conclusion={0:"unresolved",1:"higher",-1:"lower"}[direction]))
    winner=next((i for i in range(len(keys)) if all(
        first[i,j]==final[i,j]==1 for j in range(len(keys)) if i!=j)),None)
    return dict(reference=list(keys[0]),versus_actual=versus,
                winner=list(keys[winner]) if winner is not None and raw["stable"] and raw["leader"]==winner else None,
                interval_method="normal_bonferroni_all_pairs_two_looks",confidence=.95,
                include_in_profit=False,auto_deploy=False)


def _compute(source,cfg,should_stop=None):
    from . import deep255
    v,holders,dynamic,move,identity=_input(source,cfg["decision"])
    raw=deep255.solve(v,holders,move,seed=cfg["seed"],samples=cfg["samples"],
                      dynamic=dynamic,should_stop=should_stop)
    if raw["input_sha256"]!=identity or tuple(raw["move"])!=move:
        raise ValueError("复盘对象与原始决策不匹配")
    for action in raw["actions"]:
        hand112._decision(v,(action["action"],action["target"]))
    return dict(config=cfg,summary=summarize(raw),analysis=raw)


def _cfg(source,decision,seed,samples):
    batch.integer("decision",decision)
    batch.integer("seed",seed,0)
    batch.integer("samples",samples,2,30000)
    return dict(schema=255,rules=_rules(),source=batch._digest(source),decision=decision,
                seed=seed,samples=samples,include_in_profit=False)


def run(path=None,*,root=None,seed=255,samples=400,decision=1,scenario="mixed",index=0,
        bb=6,squid=True,baseline_samples=None,should_stop=None):
    from . import scenarios254
    if path is None:
        row=scenarios254.generate(seed,index,bb=bb,squid=squid,scenario=scenario)
        source=dict(case=row,decision=drills254.decide(row,samples=baseline_samples))
    else:
        source=batch.read(Path(path).expanduser())
    cfg=_cfg(source,decision,seed,samples)
    root=archive123._root(root)
    folder=root/"reviews255"/batch._digest(cfg)[:20]
    with archive250.session(root,folder,cfg,engine="deep255") as session:
        folder.mkdir(parents=True,exist_ok=True)
        original=folder/"source.json"
        if not original.exists():
            batch.publish(original,source)
        if batch._digest(batch.read(original))!=cfg["source"]:
            raise ValueError("存档来源不一致")
        report=folder/"review.json"
        if not report.exists():
            started=perf_counter_ns()
            def stop():
                return (root/"center135"/"STOP").exists() or (should_stop and should_stop())
            try:
                if stop():
                    raise TimeoutError("复盘已暂停")
                result=_compute(source,cfg,stop)
            except TimeoutError:
                session.finish("stopped")
                raise
            batch.publish(report,result)
            elapsed=(perf_counter_ns()-started)/1e9
        else:
            elapsed=0.
        result=batch.read(report)
        if result["config"]!=cfg or result["summary"]!=summarize(result["analysis"]):
            raise ValueError("复盘报告校验失败")
        session.finish("completed",dict(report_path=str(report),elapsed=elapsed))
    return dict(result,report_path=str(report))


def replay(path):
    path=Path(path).expanduser()
    path=path/"review.json" if path.is_dir() else path
    saved=batch.read(path)
    source=batch.read(path.parent/"source.json")
    cfg=saved["config"]
    expected=_cfg(source,cfg["decision"],cfg["seed"],cfg["samples"])
    if cfg["rules"]!=expected["rules"]:
        raise ValueError(f"源码指纹变化，未重算。原指纹 {cfg['rules'][:12]}，当前 {expected['rules'][:12]}")
    if cfg["source"]!=expected["source"]:
        raise ValueError("复盘输入变化，原始训练记录或目标场景与报告不匹配，未重算")
    if cfg!=expected:
        raise ValueError("复盘配置变化，未重算")
    if batch._digest(_compute(source,cfg))!=batch._digest(saved):
        raise ValueError("源码和输入一致，实际重算结果与存档不一致")
    return dict(saved,report_path=str(path))


def arguments(sub):
    p=sub.add_parser("deep-review",help="多尺度配对 EV 复盘，默认先算 400 次，再增至 800 次")
    p.add_argument("path",nargs="?",type=Path,help="训练逐手文件或随机与专项场景文件")
    p.add_argument("--root",type=Path)
    p.add_argument("--seed",type=int,default=255)
    p.add_argument("--samples",type=int,default=400)
    p.add_argument("--decision",type=int,default=1,help="本手第几个正式引擎决策，从 1 开始")
    p.add_argument("--scenario",default="mixed")
    p.add_argument("--index",type=int,default=0)
    p.add_argument("--normal",action="store_true")
    p.add_argument("--bb",type=int,choices=(4,6),default=6)
    p.add_argument("--baseline-samples",type=int,help="仅用于生成场景时的原决策测试")
    sub.add_parser("deep-replay",help="重新计算所有配对样本并核对报告").add_argument("path",type=Path)


def execute(a):
    if a.command=="deep-replay":
        result=replay(a.path)
        print("增样重算一致")
    else:
        result=run(**{k:v for k,v in vars(a).items() if k not in ("command","normal")},squid=not a.normal)
    raw=result["analysis"]
    summary=result["summary"]
    print("多尺度 EV 复盘，仅供离线分析，不计收益",result["report_path"])
    print("原选择",*summary["reference"],"采样",raw["initial_samples"],"→",raw["samples"])
    print("差值按候选减原选择，单位为筹码。95% 近似区间已校正全部配对和两次查看，仅反映抽样误差。")
    print("后续行动采用均衡机器人。鱿鱼 EV 是固定阵容、未来等概率获鱼假设下的估计。")
    print("回应概率按全部抽样计算，记录加注后首个面对价格的回应。")
    print("动作  目标  筹码EV  鱿鱼EV  总EV  弃牌/跟注/加注/无回应概率")
    for row in raw["actions"]:
        print(row["action"],row["target"],*(f"{row[k]:.3f}" for k in ("chip_ev","squid_ev","total_ev")),
              "/".join(f"{row[k]:.1%}" for k in ("fold","call","raise","no_response")))
    for row in summary["versus_actual"]:
        label=dict(higher="两次均较高",lower="两次均较低",unresolved="无法稳定区分")[row["conclusion"]]
        print(row["action"],row["target"],*(f"{row[k]['delta']:+.3f} [{row[k]['interval'][0]:.3f}, "
              f"{row[k]['interval'][1]:.3f}]" for k in ("initial","final")),label)
    if summary["winner"]:
        print("稳定领先",*summary["winner"])
    else:
        print("没有稳定领先动作，不排名。")
    return result


def prompt(number):
    if number=="19":
        path=input("报告路径，回车取消 > ").strip().strip('"')
        return ["deep-replay",path] if path else []
    path=input("逐手或场景文件，回车新建场景 > ").strip().strip('"')
    argv=["deep-review"]
    if path:
        argv.extend([path,"--decision",input("本手第几个正式决策 [1] > ").strip() or "1"])
    else:
        from .scenarios254 import SCENARIOS
        print("可选场景 mixed random",*SCENARIOS)
        argv.extend(["--scenario",input("场景 [mixed] > ").strip() or "mixed",
                     "--index",input("场景索引 [0] > ").strip() or "0",
                     "--bb",input("大盲 [6] > ").strip() or "6"])
        if input("1 经典鱿鱼  2 普通 [1] > ").strip()=="2":
            argv.append("--normal")
    return argv+["--samples",input("初始抽样次数，终点加倍 [400] > ").strip() or "400",
                 "--seed",input("种子 [255] > ").strip() or "255"]
