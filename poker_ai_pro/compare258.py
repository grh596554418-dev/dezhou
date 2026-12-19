"""Preregistered three-way offline comparisons. Never write a production strategy."""
from hashlib import sha256
from math import ceil, fsum, isfinite, sqrt
from pathlib import Path
from statistics import NormalDist, stdev

from . import archive123, archive250, batch115 as batch, training121


SPLITS={"train":"训练","validation":"验证","test":"独立测试"}
MODES={"normal":"普通局","squid":"经典鱿鱼"}
POLICIES=("baseline","narrow","wide","lower","upper","always_fold")
RULES=dict(min_pairs_per_style=90,alpha=.05,decision_limit_ms=8000,large_loss_bb=20,
           max_extra_loss_rate=0.,reject_worst_loss_increase_bb=20,
           method="paired_normal_bonferroni",require_adaptive=True)


def _freeze(candidate,mode,pairs,bb,samples,max_hands):
    from . import pair258
    batch.integer("每集配对数",pairs)
    batch.integer("每轮手数上限",max_hands,1,10000)
    if samples is not None:
        batch.integer("采样数",samples,1,30000)
    if RULES["large_loss_bb"]!=pair258.LOSS_BB:
        raise ValueError("大亏门槛与配对模拟不一致")
    if (candidate not in POLICIES or candidate not in pair258.POLICIES or mode not in (*MODES,"mixed")
            or type(bb)!=int or bb not in (4,6)):
        raise ValueError("候选、模式或盲注无效")
    styles={k:list(pair258.STYLES[k]) for k in SPLITS}
    if any(len(x)!=3 for x in styles.values()) or len(set(sum(styles.values(),[])))!=9:
        raise ValueError("训练、验证、测试对手风格必须互斥")
    rules=batch._digest([training121._rules(),*(sha256(Path(p).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
                                               for p in (__file__,pair258.__file__))])
    return dict(schema=258,rules=rules,baseline="baseline",candidate=candidate,pairs=pairs,
                mode=mode,bb=bb,samples=samples,max_hands=max_hands,styles=styles,
                gates=RULES.copy(),auto_deploy=False)


def _seal(path,data):
    if not path.exists():
        batch.publish(path,data)
    if batch._digest(batch.read(path))!=batch._digest(data):
        raise ValueError(f"已冻结的 {path.name} 不允许变更或重复调参")


def _allocate(root,folder,cfg):
    count=cfg["pairs"]
    ledger=root/"holdout119"
    plans={}
    for split in SPLITS:
        path=folder/(split+"-seeds.json")
        role="train" if split=="train" else "holdout"
        identity=None if role=="train" else batch._digest([folder.name,cfg,split])
        if not path.exists():
            if (folder/"plan.json").exists():
                raise ValueError("冻结的种子记录缺失")
            seed=archive123.claim(count,root=root,role=role,identity=identity)
            batch.publish(path,dict(role=role,start=seed,stop=seed+count,identity=identity))
        entry=batch.read(path)
        first=entry["start"]
        if (entry!=dict(role=role,start=first,stop=first+count,identity=identity) or
                any(first<prior["stop"] and prior["start"]<first+count for prior in plans.values())):
            raise ValueError("种子分配不符或与已有组重叠")
        plans[split]=entry
    reservations=[batch.read(p) for p in ledger.glob("reservation-*.json")]
    for entry in plans.values():
        overlap=[x for x in reservations if x["start"]<entry["stop"] and entry["start"]<x["stop"]]
        if overlap!=[entry]:
            raise ValueError("留出登记缺失、重复或存在重叠")
    _seal(folder/"plan.json",dict(frozen=batch._digest(cfg),splits=plans))
    return plans


def _arm(rows,key,bb):
    arms=[row[key] for row in rows]
    ms=sorted(t for arm in arms for t in arm["decision_ms"])
    values=[v for arm in arms for v in arm["decision_ev"] if v is not None]
    if any(not isfinite(t) or t<0 for t in ms) or any(not isfinite(v) for v in values):
        raise ValueError("决策耗时或 EV 非法")
    hands=sum(a["hands"] for a in arms)
    losses=sum(a["large_losses"] for a in arms)
    positions={}
    for arm in arms:
        for name,tally in arm["positions"].items():
            bucket=positions.setdefault(name,dict(hands=0,chips_bb=0.,large_losses=0))
            bucket["hands"]+=tally["hands"]
            bucket["chips_bb"]+=tally["chips"]/bb
            bucket["large_losses"]+=tally["large_losses"]
    return dict(hands=hands,positions=positions,net_bb=sum(a["net"] for a in arms)/bb,chips_bb=sum(a["chips"] for a in arms)/bb,
                transfer_bb=sum(a["transfer"] for a in arms)/bb,table_rake_bb=sum(a["rake"] for a in arms)/bb,
                large_losses=losses,large_loss_rate=losses/hands if hands else None,
                max_loss_bb=max((a["max_loss_bb"] for a in arms),default=None),
                decisions=len(ms),mean_ev_bb=fsum(values)/len(values)/bb if values else None,
                p95_ms=ms[ceil(.95*len(ms))-1] if ms else None,max_ms=max(ms,default=None),
                over_8s=sum(t>RULES["decision_limit_ms"] for t in ms))


def _stats(rows,bb,z):
    valid=[r for r in rows if r["complete"]]
    n=len(valid)
    differences=[r["delta_bb"] for r in valid]
    if any(not isfinite(x) for x in differences):
        raise ValueError("收益差非法")
    mean=fsum(differences)/n if n else None
    se=stdev(differences)/sqrt(n) if n>1 else None
    margin=z*se if se is not None else None
    return dict(planned=len(rows),complete=n,incomplete=len(rows)-n,mean_bb=mean,se=se,
                interval=[mean-margin,mean+margin] if margin is not None else None,
                old=_arm(valid,"old",bb),new=_arm(valid,"new",bb))


def assess(rows,cfg,split,seed):
    """One independent observation per deal or entire settled squid round."""
    modes=list(MODES) if cfg["mode"]=="mixed" else [cfg["mode"]]
    styles=cfg["styles"][split]
    bb=cfg["bb"]
    if len(rows)!=cfg["pairs"]:
        raise ValueError("配对单元数量不一致")
    reasons=[]
    for i,row in enumerate(rows):
        if (row["seed"]!=seed+i or row["mode"]!=modes[i%len(modes)] or row["split"]!=split
                or row["old"]["policy"]!=cfg["baseline"] or row["new"]["policy"]!=cfg["candidate"]
                or row["style"]!=styles[i%3] or type(row["complete"])!=bool):
            raise ValueError("配对种子、牌局或对手分组与预登记不一致")
        for key in ("old","new"):
            arm=row[key]
            if arm["legal"] is not True:
                reasons.append("存在非法行动")
            if len(arm["decision_ms"])!=len(arm["decision_ev"]):
                reasons.append("决策计时记录缺失")
            if any(t>RULES["decision_limit_ms"] for t in arm["decision_ms"]):
                reasons.append("存在单次决策超过8秒")
            if row["complete"] and arm["net"]!=arm["chips"]+arm["transfer"]:
                raise ValueError("净收益与筹码、鱿鱼结算不一致")
        if row["complete"] and abs((row["new"]["net"]-row["old"]["net"])/bb-row["delta_bb"])>1e-7:
            raise ValueError("配对收益差与原始收益不一致")
    # Two-sided intervals cover both validation and test, every game and all three style strata.
    z=NormalDist().inv_cdf(1-RULES["alpha"]/(2*2*len(modes)*(1+len(styles))))
    out={}
    for mode in modes:
        subset=[r for r in rows if r["mode"]==mode]
        stats=_stats(subset,bb,z)
        stats["styles"]={style:_stats([r for r in subset if r["style"]==style],bb,z) for style in styles}
        for name in ("position","depth_bb"):
            stats[name]={str(k):_stats([r for r in subset if r[name]==k],bb,z)
                         for k in sorted({r[name] for r in subset},key=str)}
        out[mode]=stats
        if stats["incomplete"]:
            reasons.append("存在未完成配对")
        if any(a["complete"]<RULES["min_pairs_per_style"] for a in stats["styles"].values()):
            reasons.append("每种模式每类对手未满90个完整配对")
        if split!="train":
            if not stats["interval"] or stats["interval"][0]<=0 or not stats["se"]:
                reasons.append("校正后收益差未稳定高于零")
            if any(x["interval"] and x["interval"][1]<0 for x in stats["styles"].values()):
                reasons.append("对手分组显著退化")
        if stats["mean_bb"] is not None and stats["mean_bb"]<0:
            reasons.append("平均净收益下降")
        old,new=stats["old"],stats["new"]
        if not old["decisions"] or not new["decisions"]:
            reasons.append("缺少决策计时")
        if old["hands"] and new["hands"]:
            if new["large_loss_rate"]-old["large_loss_rate"]>RULES["max_extra_loss_rate"]:
                reasons.append("单手亏损至少20BB的比例增加")
            if new["max_loss_bb"]-old["max_loss_bb"]>=RULES["reject_worst_loss_increase_bb"]:
                reasons.append("最差单手亏损额较基线扩大至少20BB")
    if cfg["samples"] is not None:
        reasons.append("固定采样仅用于流程核对")
    if cfg["candidate"]=="baseline":
        reasons.append("相同策略对照")
    if cfg["candidate"]=="always_fold":
        reasons.append("劣化对照禁止通过")
    return dict(split=split,modes=out,critical=z,reasons=list(dict.fromkeys(reasons)),passed=not reasons,
                rows_sha256=batch._digest(rows))


def _number(value):
    return "无" if value is None else f"{value:.4f}"


def render(report):
    cfg=report["config"]
    lines=["# 新旧策略独立对照",f"基线 {cfg['baseline']}，冻结候选 {cfg['candidate']}，每集 {cfg['pairs']} 个配对。",
           "普通局按手，鱿鱼按完整结算轮。收益差为候选减基线，单位 BB。未完成配对不计收益且阻止通过。",
           "验证与独立测试的 95% 正态近似区间按两集、模式和对手组校正。每种模式每类对手须满 90 对。",
           "位置和深度按配对开始时分层，仅供描述。单手筹码净亏至少 20 BB 记为大亏，不含鱿鱼转移。",
           "大亏比例上升或最差单手亏损较基线扩大至少 20 BB 均阻止通过。",
           "耗时记录离线引擎决策，单次超过 8 秒即不通过。"]
    for split,name in SPLITS.items():
        info=report["results"][split]
        allocation=report["plan"][split]
        lines.append(f"## {name} · 种子 {allocation['start']} 至 {allocation['stop']-1}")
        for mode,stats in info["modes"].items():
            ci=stats["interval"]
            lines.append(f"### {MODES[mode]} · 完成 {stats['complete']}/{stats['planned']} 对，"
                         f"平均差 {_number(stats['mean_bb'])} BB，区间 "
                         +("不足估计" if not ci else f"[{ci[0]:.4f}, {ci[1]:.4f}]"))
            for key,label in (("old","基线"),("new","候选")):
                arm=stats[key]
                lines.append(f"{label}累计净收益 {arm['net_bb']:.3f} BB，筹码 {arm['chips_bb']:.3f} BB，"
                             f"鱿鱼 {arm['transfer_bb']:.3f} BB，全桌抽水 {arm['table_rake_bb']:.3f} BB，"
                             f"大亏 {arm['large_losses']}/{arm['hands']} 手，最大亏损 {_number(arm['max_loss_bb'])} BB，"
                             f"耗时 P95 {_number(arm['p95_ms'])} ms，超过 8 秒 {arm['over_8s']} 次。")
            for field,title in (("styles","风格"),("position","起始位置"),("depth_bb","起始深度 BB")):
                lines.append(title+"分组均差（完整对数）  "+"，".join(
                    f"{name} {_number(x['mean_bb'])}（{x['complete']}）" for name,x in stats[field].items()))
        lines.append("本集未通过，"+"、".join(info["reasons"])+"。" if info["reasons"] else "本集通过。")
    lines.append(("通过离线门槛，需人工复核。" if report["accepted"] else "未通过，不判定候选更优。")
                 +"本次仅保存对照证据，不自动部署。")
    return "\n\n".join(lines)+"\n"


def run(*,root=None,candidate="narrow",mode="mixed",pairs=1,bb=6,samples=None,max_hands=128,
        study=None,progress=None,should_stop=None):
    from . import pair258
    cfg=_freeze(candidate,mode,pairs,bb,samples,max_hands)
    if study is not None and (not isinstance(study,str) or not study.strip()):
        raise ValueError("对照任务名称不能为空")
    root=archive123._root(root)
    folder=root/"comparisons258"/batch._digest(["study",study] if study else ["config",cfg])[:24]
    with archive123.exclusive(folder),archive250.session(root,folder,cfg,engine="compare258",
                                                       settings=dict(study=study)) as session:
        _seal(folder/"frozen.json",dict(config=cfg,study=study))
        plans=_allocate(root,folder,cfg)
        results={}
        for split,label in SPLITS.items():
            # Seal all preceding evidence before admitting a single draw from the next split.
            _seal(folder/(split+"-admission.json"),dict(plan=batch._digest(plans),config=batch._digest(cfg),
                                                       previous=batch._digest(results)))
            first=plans[split]["start"]
            def stopped():
                return (root/"center135"/"STOP").exists() or bool(should_stop and should_stop())
            def notify(i,total):
                if progress:
                    progress(f"{label}已核对 {i}/{total} 对")
            try:
                if stopped():
                    raise TimeoutError("对照已暂停，使用原参数续跑")
                rows=pair258.simulate(first,pairs,split=split,candidate=candidate,bb=bb,samples=samples,
                                checkpoint=folder/split,mode=mode,max_hands=max_hands,
                                should_stop=stopped,progress=notify)
            except TimeoutError:
                session.finish("stopped")
                raise
            results[split]=assess(rows,cfg,split,first)
            _seal(folder/(split+"-result.json"),results[split])
            session.sync(folder/split)
        data=dict(config=cfg,plan=plans,results=results,accepted=all(x["passed"] for x in results.values()),
                  auto_deploy=False,simulation_only=True,study=study)
        _seal(folder/"report.json",data)
        path=folder/"report.md"
        text=render(data)
        if not path.exists():
            with path.open("x",encoding="utf-8-sig") as file:
                file.write(text)
        if path.read_text(encoding="utf-8-sig")!=text:
            raise ValueError("报告与冻结结果不符")
        session.finish("completed",dict(report_path=str(path)))
    return dict(data,report_path=str(path))


def arguments(sub):
    parser=sub.add_parser("compare",help="冻结候选策略，配对训练、验证并独立测试")
    parser.add_argument("--root",type=Path)
    parser.add_argument("--candidate",choices=POLICIES,default="narrow")
    parser.add_argument("--mode",choices=(*MODES,"mixed"),default="mixed")
    parser.add_argument("--pairs",type=int,default=1,help="每集总配对数，默认 1 仅供流程核验")
    parser.add_argument("--bb",type=int,choices=(4,6),default=6)
    parser.add_argument("--samples",type=int,help="固定采样仅供流程核对")
    parser.add_argument("--max-hands",type=int,default=128)
    parser.add_argument("--study",help="指定任务名，同名任务只能用冻结设置复核")


def execute(a):
    result=run(**{k:v for k,v in vars(a).items() if k!="command"},progress=lambda x:print(x,flush=True))
    print(render(result))
    print("对照报告",result["report_path"])
    return result


def prompt(number):
    print("候选",*POLICIES,"，baseline 为相同策略对照，always_fold 为劣化对照。")
    return ["compare","--candidate",input("候选 [narrow] > ").strip() or "narrow",
            "--mode",input("模式 normal、squid、mixed [mixed] > ").strip() or "mixed",
            "--pairs",input("每集总配对数，单模式至少270，混合至少540 [1] > ").strip() or "1",
            "--bb",input("大盲 [6] > ").strip() or "6"]
