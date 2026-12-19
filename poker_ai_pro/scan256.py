"""Offline decision audit. No access to live tables, policy files or real profits."""
from collections import Counter
from hashlib import sha256
from pathlib import Path

from . import archive123, archive250, batch115 as batch, review255, trace251


GROUPS={"training":"正式训练基线","random":"自然随机场景","focused":"专项构造场景"}
INVALID=(ValueError,KeyError,TypeError,AttributeError,IndexError,OSError,RuntimeError,ArithmeticError,StopIteration)


class Scanner:
    def __init__(self,root,db):
        self.root=root
        self.seals=dict(db.execute("SELECT path,sha256 FROM artifacts"))
        self.records={}
        self.identities=set()
        self.sources={}
        self.counts=Counter()
        self.exceptions=[]

    def relative(self,path):
        return path.relative_to(self.root).as_posix()

    def read(self,path):
        if path.resolve()!=path or not path.is_relative_to(self.root):
            raise ValueError("训练档案路径不可信")
        data=batch.read(path)
        seal=self.seals.get(self.relative(path))
        if seal and seal!=batch._digest(data):
            raise ValueError("原训练档案索引与当前文件不一致")
        return data

    def exclude(self,path,reason):
        self.counts["excluded"]+=1
        self.exceptions.append(dict(path=self.relative(path),reason=str(reason)))

    def add(self,path,source,number,group,unit,note):
        v,holders,dynamic,move,identity=review255._input(source,number)
        key=(identity,move)
        digest=batch._digest(source)
        if identity in self.identities:
            if key in self.records:
                self.sources[digest,number]=key
            self.counts["duplicate"]+=1
            return key
        self.identities.add(identity)
        self.sources[digest,number]=key
        self.records[key]=dict(view=v,holders=holders,dynamic=dynamic,move=move,note=note,
             review=None,ref=f"{self.relative(path)}#{number}",unit=unit,
             group=group,source_sha256=digest,decision=number,path=path,review_path=None)
        self.counts[group]+=1
        return key

    def hand(self,path,category):
        data=self.read(path)
        game=data["game"] if category=="dynamic" else data["data"]
        if "evidence251" not in game:
            self.counts["legacy"]+=1
            self.exclude(path,"旧档缺少逐手重放证据")
            return
        hand=game["evidence251"]
        if category=="dynamic":
            cfg=self.read(path.parents[1]/"settings.json")
            if cfg["stream"]!="train" or hand["rules"]["mode"]!="dynamic":
                raise ValueError("非训练动态记录")
            index=int(path.parent.name.removeprefix("round-"))
            unit=2*(cfg["seed"]+index)
            if (hand["deal"]["seed"]!=unit*10000+int(path.stem.removeprefix("hand-"))
                    or not 0<=index<cfg["rounds"]):
                raise ValueError("动态训练手牌与训练轮次不符")
            unit=f"dynamic/{unit}"
        else:
            envelope=self.read(path.parent/"config.json")
            cfg=envelope["data"]
            if cfg["mode"]=="evaluate":
                self.counts["holdout"]+=1
                return
            if cfg["mode"] not in ("run","search") or envelope["identity"]!=batch._digest(cfg):
                raise ValueError("无法确认训练配置")
            if category=="probe":
                index=0
                number=int(path.stem.removeprefix("hand-"))
                recipe=cfg["recipe"]
            else:
                index,recipe,number=path.stem.split("-")
                index,number=int(index),int(number)
            if recipe!="baseline":
                self.counts["experimental"]+=1
                return
            seed=cfg["seed"]+index
            if (hand["deal"]!=dict(seed=seed,hand=number) or not cfg["seed"]<=seed<cfg["stop_seed"]
                    or cfg["bb"]!=hand["rules"]["bb"] or game["engine_seat251"]!=cfg["seat"]):
                raise ValueError("训练手牌与配置不符")
            unit=f"static/{seed}"
        if trace251.verify(game)["status"]!="verified":
            raise ValueError("逐手决策重放失败")
        log=next(game[k] for k in ("log","decisions","engine") if k in game)
        if any(note.get("recipe","baseline")!="baseline" or note.get("experiment") for note in log):
            self.counts["experimental"]+=1
            return
        for i,note in enumerate(log,1):
            self.add(path,data,i,"training",unit,note)
        self.counts["hands"]+=1

    def drill(self,path,data):
        row=data["case"]
        group="random" if row["scenario"]=="random" else "focused"
        if "config" in data:
            cfg=self.read(path.parent/"config.json")
            if (cfg!=data["config"] or cfg["kind"]!=group or cfg["seed"]!=row["seed"]
                    or data["index"]!=row["index"] or data["include_in_profit"] is not False):
                raise ValueError("训练场景与配置不符")
        unit="case/"+batch._digest(row["evidence251"]["deal"])
        return self.add(path,data,1,group,unit,data["decision"])

    def endurance257(self,folder):
        cfg=self.read(folder.parent/"config.json")
        i=int(folder.name.removeprefix("unit-"))
        seed=self.read(folder.parent/f"seeds-{i//64:09d}.json")+i%64
        result=folder/"result.json"
        if result.exists() and self.read(result)["status"]=="failed":
            self.counts["quarantined"]+=1
            return
        mode=cfg["mode"]
        if mode=="mixed":
            modes=("dynamic","squid") if cfg["endurance"]["rounds"] else ("normal","dynamic","squid")
            mode=modes[i%len(modes)]
        chain=batch._digest([cfg,i,seed,mode])
        for n,path in enumerate(sorted(folder.glob("hand-*.json"))):
            source=self.read(path)
            if source["identity"]!=chain or path.name!=f"hand-{n:05d}.json":
                raise ValueError("定量训练手牌与配置不符")
            if mode in ("focused","random"):
                if (source["config"]!=cfg or source["case"]["seed"]!=seed or source["index"]!=i
                        or source["case"]["index"]!=i or n):
                    raise ValueError("定量专项与原始场景不符")
                self.add(path,source,1,mode,f"case/{seed}",source["decision"])
                continue
            game=source["data"]
            deal=game["evidence251"]["deal"]
            expected=dict(seed=2*seed*10000+n) if mode=="dynamic" else dict(seed=seed,hand=n)
            if deal!=expected or trace251.verify(game)["status"]!="verified":
                raise ValueError("定量训练逐手重放失败")
            for number,note in enumerate(game.get("log",game.get("engine",())),1):
                self.add(path,source,number,"training",f"unit/{seed}",note)
            self.counts["hands"]+=1
            chain=batch._digest([chain,game])

    def discover(self):
        # Enumerate published hand checkpoints only. Never import aggregate reports,
        # nested attempts, test branches or post-hoc replay copies as new hands.
        for folder in sorted(self.root.glob("center135/*/unit-*")):
            try:
                self.endurance257(folder)
            except INVALID as exc:
                self.exclude(folder,exc)
        center="center135/*/cycle-*/"
        for pattern in (center+"*/test/[0-9]*-*-*.json",center+"dynamic/holdout/round-*/hand-*.json"):
            self.counts["holdout"]+=sum(1 for _ in self.root.glob(pattern))
        for category,pattern in (
            ("probe",center+"*/hands-*/hand-*.json"),("probe","random124/*/hand-*.json"),
            ("search",center+"*/train/[0-9]*-*-*.json"),
            ("dynamic",center+"dynamic/train/round-*/hand-*.json"),
            ("engine","engine121/checkpoints/*/[0-9]*-*-*.json"),
            ("drill","drills254/*/*/case-*.json")):
            for path in sorted(self.root.glob(pattern)):
                try:
                    if any(p.name.startswith("cycle-") and (p/"failed257.json").exists()
                           for p in path.parents if p!=self.root):
                        self.counts["quarantined"]+=1
                        continue
                    if category=="drill":
                        self.drill(path,self.read(path))
                    else:
                        self.hand(path,category)
                except INVALID as exc:
                    self.exclude(path,exc)

    def reviews(self):
        existing={}
        for path in sorted(self.root.glob("reviews255/*/review.json")):
            try:
                source_path=path.parent/"source.json"
                source=self.read(source_path)
                report=self.read(path)
                cfg=report["config"]
                key=self.sources.get((batch._digest(source),cfg["decision"]))
                standalone=set(source)=={"case","decision"}
                if not key and not standalone:
                    self.counts["unlinked_reviews"]+=1
                    continue
                # A saved simulation is usable only if its original engine reproduces it.
                actual=review255.replay(path)
                if batch._digest(report["analysis"])!=batch._digest(actual["analysis"]):
                    raise ValueError("复盘输入在检查期间变化")
                if not key:
                    key=self.drill(source_path,source)
                    if key not in self.records:
                        self.counts["duplicate_reviews"]+=1
                        continue
                current=report["analysis"]
                if key!=(current["input_sha256"],tuple(current["move"])):
                    raise ValueError("复盘与原行动不一致")
                if key in existing:
                    self.counts["duplicate_reviews"]+=1
                if key not in existing or current["samples"]>existing[key][0]:
                    existing[key]=(current["samples"],path,current)
            except INVALID as exc:
                self.exclude(path,exc)
        for key,(_,path,raw) in existing.items():
            self.records[key].update(review=raw,review_path=self.relative(path))
        self.counts["existing_reviews"]=len(existing)

    def deepen(self,limit,samples,seed):
        from . import leaks256
        chosen=set()
        def priority(row):
            # Upgrade underpowered smoke checks before treating a spot as covered.
            if row["review"] and row["review"]["initial_samples"]<min(leaks256.MIN_DRAWS,samples):
                return leaks256.priority(dict(row,review=None))
            return leaks256.priority(row)
        ranked=sorted(self.records.values(),key=lambda row:(-priority(row),row["ref"]))
        for row in ranked:
            if len(chosen)>=limit or (self.root/"center135"/"STOP").exists():
                break
            if row["unit"] in chosen or priority(row)<=0:
                continue
            chosen.add(row["unit"])
            try:
                path=row["path"]
                if batch._digest(self.read(path))!=row["source_sha256"]:
                    raise ValueError("检查期间训练档案变化")
                report=review255.run(path,root=self.root,decision=row["decision"],seed=seed,samples=samples)
                file=Path(report["report_path"])
                raw=report["analysis"]
                if (raw["input_sha256"]!=row["note"]["input_sha256"] or tuple(raw["move"])!=row["move"]
                        or self.read(file)["config"]["source"]!=row["source_sha256"]):
                    raise ValueError("新增复盘与原决策不符")
                row.update(review=raw,review_path=self.relative(file))
                self.counts["new_reviews"]+=1
            except INVALID as exc:
                self.counts["review_failed"]+=1
                self.exclude(row["path"],exc)

    def report(self,cfg):
        from . import leaks256
        grouped={}
        rows=list(self.records.values())
        for name in GROUPS:
            grouped[name]=leaks256.analyze([r for r in rows if r["group"]==name])
        sources=[dict(ref=r["ref"],unit=r["unit"],group=r["group"],source_sha256=r["source_sha256"],
                      input_sha256=r["note"]["input_sha256"],action=list(r["move"]),
                      review=r["review_path"]) for r in rows]
        return dict(schema=256,config=cfg,counts=dict(self.counts),groups=grouped,sources=sources,
                    excluded=self.exceptions,include_in_profit=False,auto_deploy=False)


def render(report):
    from . import leaks256
    counts=Counter(report["counts"])
    lines=["策略漏洞扫描 · 按独立训练来源分组，构造场景不外推为真实发生率",
           f"基线训练 {counts['training']} 个决策，随机 {counts['random']}，专项 {counts['focused']}。",
           f"已有复盘 {counts['existing_reviews']}，新增 {counts['new_reviews']}，失败 {counts['review_failed']}。",
           f"排除留出 {counts['holdout']} 份，实验臂 {counts['experimental']} 份，重复决策 {counts['duplicate']} 个，"
           f"无法关联的复盘 {counts['unlinked_reviews']} 份，异常或旧档 {counts['excluded']} 份。",
           "不按连输或结算收益判定。未通过校验的记录不提供策略证据。"]
    for key,label in GROUPS.items():
        lines.extend(["",label,leaks256.render(report["groups"][key])])
    return "\n".join(lines)


def run(*,root=None,reviews=2,samples=400,seed=256):
    from . import leaks256
    root=archive123._root(root)
    batch.integer("reviews",reviews,0)
    batch.integer("samples",samples,2,30000)
    batch.integer("seed",seed,0)
    rules=batch._digest([review255._rules(),*(sha256(Path(p).read_bytes()).hexdigest()
                         for p in (__file__,leaks256.__file__))])
    cfg=dict(schema=256,rules=rules,reviews=reviews,samples=samples,seed=seed)
    folder=root/"scans256"/batch._digest(cfg)[:20]
    with archive250.session(root,folder,cfg,engine="scan256") as session:
        scanner=Scanner(root,session.db)
        scanner.discover()
        scanner.reviews()
        scanner.deepen(reviews,samples,seed)
        data=scanner.report(cfg)
        data["text"]=render(data)
        folder.mkdir(parents=True,exist_ok=True)
        path=folder/(batch._digest(data)+".json")
        if not path.exists():
            batch.publish(path,data)
        if batch._digest(batch.read(path))!=batch._digest(data):
            raise ValueError("策略检查报告不一致")
        session.finish("completed",dict(report_path=str(path),actual_hands=scanner.counts["hands"]))
    return dict(data,report_path=str(path))


def arguments(sub):
    parser=sub.add_parser("leak-scan",help="批量检查训练策略，独立留出不参与")
    parser.add_argument("--root",type=Path)
    parser.add_argument("--reviews",type=int,default=2,help="新增多尺度复盘上限，0 表示只用现有复盘")
    parser.add_argument("--samples",type=int,default=400,help="新增复盘的初始采样数，终点加倍")
    parser.add_argument("--seed",type=int,default=256)


def execute(a):
    result=run(root=a.root,reviews=a.reviews,samples=a.samples,seed=a.seed)
    print(result["text"])
    print("逐项来源与完整报告",result["report_path"])
    return result


def prompt(number):
    return ["leak-scan","--reviews",input("最多新增几次深度复盘，0 仅查看已有证据 [2] > ").strip() or "2",
            "--samples",input("初始采样数，终点加倍 [400] > ").strip() or "400"]
