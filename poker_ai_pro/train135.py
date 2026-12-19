"""Time-boxed offline training center. All state lives under the training root."""
import argparse
from datetime import datetime, timezone
from importlib import import_module
from math import isfinite
import multiprocessing as mp
from pathlib import Path
from time import monotonic
from uuid import uuid4

from . import archive123, batch115 as batch, console121, quality125, random124
from . import report135, schedule122, training121, resource257


def history():
    """Use the installed project only, never the caller's working directory."""
    db = Path(__file__).resolve().parent.parent/"poker_ai_pro_history.sqlite"
    return db if db.is_file() and not db.is_symlink() else None


def _once(path,compute):
    if path.exists():
        return batch.read(path)
    data = compute()
    batch.publish(path,data)
    return data


def _review(job):
    name,report,draws,limit,seed = job
    module = import_module("."+name,__package__)
    return name,module.analyze(report,draws=draws,limit=limit,seed=seed)


def _probe(job):
    file,seed,options,deadline,stop = job
    def stopped():
        return monotonic()>=deadline or stop.exists() or resource257.checkpoint()
    try:
        _once(file,lambda:random124.play(seed,**options,should_stop=stopped))
    except TimeoutError:
        return False
    return True


def probe_count(formal,squid):
    return (2 if squid else 9) if formal else 1


def tracks(mode):
    return ("dynamic","normal","squid") if mode=="mixed" else (mode,)


class _Pause(Exception):
    pass


class _Center:
    def __init__(self,root,config,seconds,workers,db,progress,*,cpu_percent=100,min_free_mb=512,max_memory_mb=None):
        self.root,self.config,self.workers,self.db = root,config,workers,db
        self.folder = root/"center135"/batch._digest(config)[:16]
        self.ledger = root/"holdout119"
        self.stop = root/"center135"/"STOP"
        self.progress = progress
        self.seconds = seconds
        self.start = monotonic()
        self.deadline = self.start+seconds
        self.budget=resource257.Budget(root,self.deadline,workers,cpu_percent=cpu_percent,
                             min_free_mb=min_free_mb,max_memory_mb=max_memory_mb)
        self.tracks = {}
        self.status = "运行中"
        self.stage = "准备"
        self.cycles = 0

    def resource_status(self):
        target=getattr(self,"target257",None)
        done=getattr(self,"completed257",0) if target else self.cycles
        return self.budget.status(done,target)

    def note(self,text):
        self.stage = text
        self.budget.poll()
        text+=" · "+self.resource_status()["text"]
        with (self.folder/"progress.log").open("a",encoding="utf8") as f:
            print(datetime.now().isoformat(timespec="seconds"),text,file=f)
        if self.progress:
            self.progress(text)

    def expired(self):
        return self.budget.check()

    def guard(self):
        if self.budget.check(force=True):
            raise _Pause

    def dispatch(self,jobs,worker,done):
        if not jobs:
            return
        self.guard()
        workers=self.budget.capacity
        def capacity():
            return 0 if self.expired() else self.budget.capacity
        def finished(i,value):
            if workers>1:
                ran,value,reason,peak,decisions=value
                self.budget.decisions+=decisions
                self.budget.reason=self.budget.reason or reason
                self.budget.peak_mb=max(self.budget.peak_mb or 0,peak or 0)
                if not ran:
                    return
            done(i,value)
        queue=jobs if workers==1 else [(worker,x,self.root,self.deadline,self.budget.settings) for x in jobs]
        result = schedule122.run(queue,worker if workers==1 else resource257.worker,
                                 seconds=max(.00001,self.deadline-monotonic()),capacity=capacity,
                                 workers=workers,stop_file=self.stop,collect=False,progress=finished)
        if result["reason"]=="interrupted":
            raise KeyboardInterrupt
        if result["completed"]!=len(jobs) or self.expired():
            raise _Pause

    def allocate(self,path,n,identity=None):
        def reserve():
            return archive123.claim(n,root=self.root,role="holdout" if identity else "train",
                                    identity=identity)
        return _once(path,reserve)

    def inspect(self,mode,folder,row):
        from . import profiles132,profiles253,replay133
        squid = mode=="squid"
        label = report135.MODES[mode]
        cfg = self.config
        bb = cfg["bb"]
        formal = cfg["samples"] is None
        count = probe_count(formal,squid)
        first = self.allocate(folder/"start.json",count)
        files = [folder/f"probe-{i}.json" for i in range(count)]
        jobs = []
        for i,file in enumerate(files):
            if not file.exists():
                opts = dict(bb=bb,squid=squid,samples=cfg["samples"],max_hands=cfg["max_hands"],
                            checkpoint=folder/f"hands-{i}",ledger=self.ledger,
                            stream=(self.cycles*2+int(squid))*9+i)
                jobs.append((file,first+i,opts,self.deadline,self.stop))
        self.note(f"{label}正在筛查真实引擎决策，起始种子 {first}")
        self.dispatch(jobs,_probe,lambda i,ok:self.note(
            f"{label}种子 {jobs[i][1]}"+(" 已结算" if ok else " 已保存手牌断点")))
        if not all(path.exists() for path in files):
            raise _Pause
        report = dict(units=[batch.read(p)["units"][0] for p in files],bb=bb,squid=squid)
        audit = _once(folder/"quality125.json",lambda:quality125.analyze(report))
        plan = report135.prioritize(report,audit)
        positions = sorted({u["games"][0]["position"] for u in report["units"]})
        row["screen"] = dict(plan,positions=positions,units=count,hands=sum(len(u["games"]) for u in report["units"]),
                             incomplete=sum(not u["complete"] for u in report["units"]))
        reviews = row["reviews"] = {}
        def summarize(name,v):
            reviews[name] = report135.evidence(name,v,report)
        def save(_,result):
            name,v = result
            batch.publish(folder/f"{name}.json",v)
            summarize(name,v)
            status = f"已复核 {len(v['cases'])} 例" if v["cases"] else "没有有效案例"
            self.note(f"{label} · {report135.TOPICS[name][1]} {status}")
        jobs = []
        for i,name in enumerate(plan["order"]):
            path = folder/f"{name}.json"
            if path.is_file():
                summarize(name,batch.read(path))
            else:
                priority = i<2 and plan["scores"][name]>0
                draws = (64 if formal else 8)*(2 if priority else 1)
                jobs.append((name,report,draws,4 if formal and priority else 1,126+i))
        self.dispatch(jobs,_review,save)
        row["focus"] = report135.focus(plan,reviews)
        self.guard()
        self.note(f"{label}正在核对可用历史样本")
        pool = _once(folder/"profiles132.json",
                     lambda:profiles132.pool(self.db,squid=squid,bb=bb,cutoff=self.cutoff))
        row["profile"] = dict(status=pool["status"],summary=pool.get("summary",{}))
        audit253 = _once(folder/"profiles253.json",
                         lambda:profiles253.audit(self.db,squid=squid,bb=bb,cutoff=self.cutoff))
        row["profile253"] = {k:audit253[k] for k in ("status","summary","metrics")}
        self.guard()
        replay = _once(folder/"replay133.json",lambda:replay133.audit(self.db,squid=squid,bb=bb,cutoff=self.cutoff))
        row["replay"] = dict(status=replay["status"],metrics=replay.get("metrics"),
                             enough=bool(replay.get("enough_evidence")))
        return profiles132.attach253(pool,audit253)

    def joint(self,mode,folder,row,pool):
        from . import joint134
        cfg = self.config
        n = cfg["pairs"]
        label = report135.MODES[mode]
        def progress(i,total):
            self.note(f"{label} · {stage} {i}/{total}")
        for stage in ("同牌搜索","独立留出"):
            self.guard()
            self.note(f"{label} · {stage}，每组 {n} 对")
            if stage=="同牌搜索":
                seed = self.allocate(folder/"train-seed.json",3*n)
                training = _once(folder/"search.json",lambda:joint134.search(
                    seed,n,squid=mode=="squid",bb=cfg["bb"],samples=cfg["samples"],pool=pool,
                    focus=row["focus"],max_hands=cfg["max_hands"],ledger=self.ledger,
                    checkpoint=folder/"train",progress=progress,should_stop=self.expired))
                row["search"] = dict(seed=seed,candidate=training["candidate"],
                                     hands=training["actual_hands"],incomplete=training["incomplete"])
            else:
                seed = self.allocate(folder/"test-seed.json",3*n,training["digest"])
                check = _once(folder/"evaluate.json",lambda:joint134.evaluate(
                    training,seed,n,ledger=self.ledger,checkpoint=folder/"test",
                    progress=progress,should_stop=self.expired))
                result = {k:check[k] for k in ("accepted","reasons","mean_bb","ci95","incomplete")}
                result["group_lower_bounds"] = check.get("group_lower_bounds")
                result["complete_pairs"] = sum(g["complete"] for g in check["groups"])
                if row["focus"] is None:
                    result.update(accepted=False,reasons=[*result["reasons"],"no_review"])
                if row["screen"]["incomplete"]:
                    result.update(accepted=False,reasons=[*result["reasons"],"screen_incomplete"])
                row["evaluate"] = dict(result,seed=seed,hands=check["actual_hands"])

    def dynamic(self,folder):
        from . import dynamic252
        cfg = self.config
        n = cfg["dynamic_rounds"]
        folder.mkdir(exist_ok=True)
        row = self.tracks["dynamic"] = {}
        identity = None
        for stream,label,count in (("train","训练",n),("holdout","独立留出",(n+3)//4)):
            self.guard()
            first = self.allocate(folder/f"{stream}-seed.json",count,identity)
            if stream=="holdout" and first<row["train"]["seed"]+n:
                raise ValueError("动态训练与留出种子重叠")
            reservation = dict(role=stream,start=first,stop=first+count,identity=identity)
            if not any(batch.read(path)==reservation for path in self.ledger.glob("reservation-*.json")):
                raise ValueError("动态训练种子或留出对应的训练记录未通过核对")
            self.note(f"动态经典鱿鱼 · {label}，种子 {first} 至 {first+count-1}")
            def progress(done,total):
                self.note(f"动态经典鱿鱼 · {label} {done}/{total} 轮")
            result = dynamic252.run(first,count,checkpoint=folder/stream,bb=cfg["bb"],
                        mode=cfg["scenario"],limit=cfg["max_hands"],engine=True,
                        samples=cfg["samples"],progress=progress,should_stop=self.expired,
                        stream=stream,rules=cfg["rules"])
            row[stream] = dict(result,seed=first,stop_seed=first+count)
            if stream=="train":
                identity = batch._digest([cfg,row[stream]])
            else:
                row[stream]["training_digest"] = identity

    def cycle(self,folder):
        self.cutoff = _once(folder/"cutoff.json",lambda:datetime.now(timezone.utc).isoformat())
        selected = tracks(self.config["mode"])
        if "dynamic" in selected:
            self.dynamic(folder/"dynamic")
        modes = [game for game in selected if game!="dynamic"]
        pools = {}
        for game in modes:
            self.guard()
            track = folder/game
            track.mkdir(exist_ok=True)
            row = self.tracks[game] = {}
            pools[game] = self.inspect(game,track,row)
        for game in modes:
            self.joint(game,folder/game,self.tracks[game],pools[game])

    def report(self,complete):
        cycle = self.folder/f"cycle-{max(0,self.cycles+self.failed257-int(complete)):06d}"
        modes = tracks(self.config["mode"])
        for mode in modes:
            track = cycle/mode
            row = self.tracks.setdefault(mode,{})
            if mode=="dynamic":
                counts = [0]+[sum(1 for _ in (track/stream).glob("round-*/hand-*.json"))
                              for stream in ("train","holdout")]
            else:
                counts = [sum(1 for _ in track.glob(pattern)) for pattern in
                          ("hands-*/hand-*.json","train/*-*-*.json","test/*-*-*.json")]
            row["checkpoints"] = sum(counts)
            row["hand_counts"] = counts
        total = sum(row["checkpoints"] for row in self.tracks.values())
        result = dict(self.config,cycles=self.cycles,failed_cycles=self.failed257,tracks=self.tracks,status=self.status,actual_hands=total,
                      stage=self.stage,seconds=self.seconds,elapsed=monotonic()-self.start,
                      complete=complete,directory=str(self.folder),workers=self.workers,
                      resources=self.resource_status())
        path = self.folder/f"summary-{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:8]}.md"
        result["summary"] = str(path)
        batch.publish(path.with_suffix(".json"),result)
        with path.open("x",encoding="utf-8-sig") as f:
            f.write(report135.summary(result))
        return result

    def execute(self,once):
        from . import archive250
        from . import endurance257
        settings = dict(seconds=self.seconds,workers=self.workers,once=once)
        settings.update(self.budget.settings)
        with archive123.exclusive(self.root/"center135"), archive250.session(
                self.root,self.folder,self.config,engine="train135",settings=settings) as session:
            self.folder.mkdir(parents=True,exist_ok=True)
            if _once(self.folder/"config.json",lambda:self.config)!=self.config:
                raise ValueError("训练配置与断点不符")
            if self.config.get("endurance"):
                return endurance257.run(self,session,once)
            # A complete marker commits exactly one cycle, even if the process
            # exited before journalling or reporting it. Never skip a hole.
            self.failed257 = 0
            committed = sum(1 for p in ("complete","failed257") for _ in self.folder.glob(f"cycle-*/{p}.json"))
            for index in range(committed):
                marker = self.folder/f"cycle-{index:06d}"/"failed257.json"
                if marker.exists():
                    if batch.read(marker)["index"]!=index:
                        raise ValueError("失败周期编号不一致")
                    self.failed257 += 1
                    continue
                record = batch.read(self.folder/f"cycle-{index:06d}"/"complete.json")
                expected = set(tracks(self.config["mode"]))
                if not isinstance(record,dict) or set(record)!=expected:
                    raise ValueError("已完成周期与训练模式不符")
            self.cycles = committed-self.failed257
            self.budget.begin(self.cycles)
            consecutive = 0
            complete = False
            status = "completed"
            try:
                while True:
                    self.guard()
                    complete = False
                    slot = self.cycles+self.failed257
                    folder = self.folder/f"cycle-{slot:06d}"
                    folder.mkdir(exist_ok=True)
                    self.tracks = {}
                    try:
                        self.cycle(folder)
                    except Exception as exc:
                        if not endurance257.recoverable(exc):
                            raise
                        batch.publish(folder/"failed257.json",dict(index=slot,stage=self.stage,
                                      error=type(exc).__name__,message=str(exc)))
                        self.tracks = {}
                        self.failed257 += 1
                        consecutive += 1
                        session.sync(folder)
                        self.note(f"已隔离失败周期 {slot}，不计入成功。{exc}")
                        if consecutive>=5:
                            self.status = "连续五次异常，已暂停"
                            status = "failed"
                            break
                        continue
                    consecutive = 0
                    batch.publish(folder/"complete.json",self.tracks)
                    self.cycles += 1
                    complete = True
                    self.status = "已完成"
                    if once:
                        break
                    self.report(True)
                    session.sync(folder)
            except (_Pause,TimeoutError) as exc:
                if isinstance(exc,TimeoutError) and not self.expired():
                    raise
                self.status = self.budget.reason or ("收到停止文件" if self.stop.exists() else "已到时间预算")
                status = "stopped" if self.stop.exists() else "paused"
            except KeyboardInterrupt:
                self.status = "用户中断"
                status = "interrupted"
            final = self.report(complete)
            self.note(self.status)
            session.finish(status,final)
            return final


def run(*,root=None,seconds=None,workers=1,mode="mixed",bb=6,samples=None,pairs=None,
        max_hands=128,db="auto",once=False,progress=None,dynamic_rounds=9,scenario="mixed",
        hands=None,rounds=None,cpu_percent=100,min_free_mb=512,max_memory_mb=None):
    from . import endurance257
    target = endurance257.options(mode,hands,rounds,scenario)
    if seconds is None:
        seconds = 300 if hands is None and rounds is None else 1e12
    if type(seconds) not in (float,int) or not isfinite(seconds) or seconds<=0:
        raise ValueError("运行时长必须为正数")
    batch.integer("并发数",workers,1,2)
    if mode not in (*report135.MODES,"focused","random") or type(bb) is not int or bb not in (4,6):
        raise ValueError("模式或大盲无效")
    if samples is not None:
        batch.integer("采样数",samples,1,30000)
    if pairs is None:
        pairs = 90 if samples is None else 1
    batch.integer("每组配对数",pairs)
    batch.integer("每轮上限",max_hands)
    if "dynamic" in tracks(mode):
        from .dynamic167 import MODES
        batch.integer("动态训练轮数",dynamic_rounds,1,100000)
        batch.integer("动态每轮上限",max_hands,1,10000)
        if scenario not in ("mixed",*MODES):
            raise ValueError("动态训练情景无效")
    if mode=="dynamic" or target:
        db=None
    if db=="auto":
        db = history()
    if db is not None:
        db = Path(db).expanduser().resolve(strict=True)
        if not db.is_file():
            raise ValueError("请选择历史库文件")
    config = dict(schema=135,mode=mode,bb=bb,samples=samples,pairs=pairs,max_hands=max_hands,
                  rules=training121._rules(),source=batch._digest(str(db)) if db else None)
    if "dynamic" in tracks(mode):
        config.update(dynamic_rounds=dynamic_rounds,scenario=scenario)
    if target:
        config.update(endurance=target,scenario=scenario)
    center = _Center(archive123._root(root),config,seconds,workers,db,progress,
                     cpu_percent=cpu_percent,min_free_mb=min_free_mb,max_memory_mb=max_memory_mb)
    with center.budget.activate():
        return center.execute(once)


def arguments(p):
    from .dynamic167 import MODES
    time = p.add_mutually_exclusive_group()
    time.add_argument("--seconds",type=float,help="本次秒数，默认 300")
    time.add_argument("--hours",type=float,help="本次小时数")
    count = p.add_mutually_exclusive_group()
    count.add_argument("--hands",type=int,help="累计完成的有效手数，按手续训")
    count.add_argument("--rounds",type=int,help="累计完成的结算轮数，未完成轮不计")
    p.add_argument("--mode",choices=(*report135.MODES,"focused","random"),default="mixed")
    p.add_argument("--dynamic-rounds",type=int,default=9,help="每周期动态训练轮数，另加约四分之一独立留出")
    from .scenarios254 import SCENARIOS
    p.add_argument("--scenario",choices=("mixed",*MODES,*SCENARIOS),default="mixed",help="动态鱿鱼或专项情景")
    p.add_argument("--workers",type=int,choices=(1,2),default=1)
    p.add_argument("--cpu-percent",type=int,default=100,help="每个训练进程的单核平均 CPU 目标，1 到 100")
    p.add_argument("--min-free-mb",type=int,default=512,help="可用磁盘低于此值暂停，默认 512 MB")
    p.add_argument("--max-memory-mb",type=int,help="每个训练进程工作集达此值暂停，默认只监测")
    p.add_argument("--root",type=Path)
    p.add_argument("--bb",type=int,choices=(4,6),default=6)
    p.add_argument("--samples",type=console121._samples,help="默认 auto，固定采样仅供核对")
    p.add_argument("--pairs",type=int,help="每组配对数，自适应默认 90")
    p.add_argument("--max-hands",type=int,default=128)
    p.add_argument("--once",action="store_true",help="完成一个周期后提前返回")
    db = p.add_mutually_exclusive_group()
    db.add_argument("--db",default="auto",help="只读历史库，默认仅查找本项目目录")
    db.add_argument("--no-db",action="store_const",const=None,dest="db")


def execute(a):
    opts = vars(a).copy()
    opts.pop("command",None)
    hours = opts.pop("hours")
    if hours is not None:
        opts["seconds"] = hours*3600
    print("离线自动训练。Ctrl+C 中断，使用相同配置可续跑。",flush=True)
    result = run(**opts,progress=lambda msg:print(msg,flush=True))
    print(result["text257"] if "text257" in result else report135.summary(result))
    print("中文报告",result["summary"])
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="自动训练中心，仅离线评估，不更新正式参数")
    arguments(parser)
    return execute(parser.parse_args(argv))


if __name__=="__main__":
    mp.freeze_support()
    main()
