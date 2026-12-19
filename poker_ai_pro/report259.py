"""Read-only offline training reports. Never call a decision engine or open a live database."""
from collections import Counter, defaultdict
from heapq import heappush, heapreplace
import json
import os
from pathlib import Path
import re
from uuid import uuid4

from . import batch115 as batch, trace251


TITLES = ("训练总览","普通局收益","经典鱿鱼收益","翻前策略","翻后策略","全下策略","下注尺度",
          "对手类型","筹码深度","鱿鱼争夺","疑似策略漏洞排行","高价值复盘牌局清单",
          "数据可信度与样本覆盖","新旧版本对照")
SPLITS = {"train":"训练","validation":"验证","test":"独立测试","holdout":"独立留出"}
GAMES = {"cash":"普通局","classic":"静态经典鱿鱼","dynamic":"动态经典鱿鱼"}
MOVES = {"CALL":"跟注","FOLD":"弃牌","CHECK":"过牌","ALL_IN":"全下","BET":"下注","RAISE":"加注"}
STREETS = {"preflop":"翻前","flop":"翻牌","turn":"转牌","river":"河牌"}
GROUPS = {"training":"基线训练","random":"自然随机","focused":"专项构造"}
DEPTH = ("≤20","20–50","50–100","100–200","200–400",">400")
BAD = (ValueError,TypeError,KeyError,IndexError,OSError,ArithmeticError,AttributeError)


def _files(root,counts):
    if root.is_file():
        yield root
        return
    for folder,dirs,names in os.walk(root,followlinks=False):
        base = Path(folder)
        failed = "failed257.json" in names
        if base.name.startswith("unit-") and "result.json" in names:
            try:
                failed |= batch.read(base/"result.json").get("status")=="failed"
            except BAD:
                counts["invalid"] += 1
                failed = True
        if failed:
            counts["quarantined"] += 1
            dirs.clear()
            continue
        dirs[:] = sorted(d for d in dirs if d not in ("reports259","attempts251","holdout119")
                         and not d.startswith((".","pair-")) and not (base/d).is_symlink())
        # Aggregate files repeat published checkpoints. Read them only in old runs without hand files.
        for name in sorted(names):
            if not name.endswith(".json") or name.startswith(("report259-",".","reservation-")):
                continue
            if name.startswith("probe-") and ("hands-"+name[6:-5]) in dirs:
                continue
            if name in ("search.json","evaluate.json") and ("train" if name=="search.json" else "test") in dirs:
                continue
            if name in ("settings.json","config.json","manifest.json","complete.json","result.json","finished.json","planned.json",
                        "source.json","frozen.json","cutoff.json") or name.endswith(("-seed.json","-seeds.json","-admission.json")):
                continue
            if name.endswith("-result.json") and "report.json" in names:
                continue
            yield base/name


def _num(value):
    return "暂无" if value is None else f"{value:.2f}"


def _counts(x):
    return "、".join(f"{k} {v}" for k,v in sorted(x.items())) or "暂无"


def _section(data,lines):
    return dict(data=data,lines=lines or ["暂无可核验记录。"])


def _policy(path,game):
    if (m:=re.fullmatch(r"\d+-(.+)-\d+\.json",path.name)):
        return m[1]
    return game.get("recipe","baseline")


def _split(path):
    for part in reversed(path.parts):
        if part in ("test","holdout","evaluate"):
            return "独立留出"
        if part in ("train","validation"):
            return SPLITS[part]
    return "训练"


class _Report:
    def __init__(self):
        self.counts = Counter(verified_hands=0,decisions=0,drills=0,duplicates=0,invalid=0,quarantined=0)
        self.seen = set()
        self.units = {}
        self.tables = [defaultdict(Counter) for _ in range(7)]
        self.comparisons = []
        self.issues = []
        self.reviews = []
        self.queue = []
        self.bad = []
        self.legacy = []
        self.runs = {}
        self.scans = {}
        self.profiles = []

    def _decision(self,group,step,bb,ref,note):
        before = step["before"]
        kind,target = step["kind"],step["target"]
        street = STREETS[step["street"]]
        pos = before["position"]
        pre,post,jam,sizes,styles,depth,fish = self.tables
        key = f"{group} · {pos}" if street=="翻前" else f"{group} · {street}"
        (pre if street=="翻前" else post)[key][MOVES[kind]] += 1
        all_in = kind=="ALL_IN" or kind=="CALL" and target==before["ceiling"]
        if "ALL_IN" in before["menu"]:
            jam[group]["可全下"] += 1
        if all_in:
            jam[group]["主动全下" if target>before["high"] else "跟注耗尽后手"] += 1
        facing = before.get("facing")
        if facing and before["due"] and before["stacks"][facing[2]-1]==0:
            jam[group]["面对全下"] += 1
            jam[group]["面对全下后"+MOVES[kind]] += 1
        if target>before["high"]:
            ratio = (target-before["high"])/(before["pot"]+before["due"])
            band = "≤1/3池" if ratio<=1/3 else "至半池" if ratio<=.5 else "至满池" if ratio<=1 else "超池"
            sizes[f"{group} · {street}"][band] += 1
        for label in set(str(x) for x in note.get("opponents",{}).values()):
            styles[group][label] += 1
        depth[group][DEPTH[sum(before["effective"]>bb*t for t in (20,50,100,200,400))]] += 1
        if before["holders"] is not None:
            owner = "已持鱼" if step["seat"] in before["holders"] else "未持鱼"
            left = before["squid_remaining"]
            fish[f"{group} · {owner} · 余{left if left<3 else '3+'}"][MOVES[kind]] += 1
        self.counts["decisions"] += 1
        risk = (before["pot"]+before["due"]+max(0,target-before["paid"]))/bb
        item = (risk,ref,street,pos,MOVES[kind])
        if len(self.queue)<15:
            heappush(self.queue,item)
        elif item>self.queue[0]:
            heapreplace(self.queue,item)

    def hand(self,path,game,ref,role=None):
        hand = game["evidence251"]
        rules = hand["rules"]
        mode,bb = rules["mode"],rules["bb"]
        hero = game.get("engine_seat251")
        if hero is None:
            self.counts["non_engine"] += 1
            return
        split = role or _split(path)
        policy = _policy(path,game)
        group = f"{split} · {GAMES[mode]} · {bb//2}/{bb} · {policy}"
        seed = hand["deal"]["seed"]
        unit,n = divmod(seed,10000) if mode=="dynamic" else (seed,hand["deal"]["hand"])
        key = (group,unit,hero)
        stamp = (mode,bb,unit,hero,policy,n)
        if stamp in self.seen:
            self.counts["duplicates"] += 1
            return
        if trace251.verify(game)["status"]!="verified":
            raise ValueError("逐手行动核验失败")
        self.seen.add(stamp)
        outcome = hand["settlement"]
        net = outcome["chips"][str(hero)]
        payout = outcome["transfers"]
        token = rules["players"][str(hero)] if mode=="dynamic" else str(hero)
        x = self.units.setdefault(key,dict(mode=mode,bb=bb,hands=0,chips=0,rake=0,largest=-1,
                                            finals=0,transfer=None,end=None,losses=0))
        x["hands"] += 1
        x["largest"] = max(x["largest"],n)
        x["chips"] += net
        x["rake"] += outcome["rake"]
        x["losses"] += int(net<=-20*bb)
        if payout is not None:
            x["transfer"] = payout[token]
            x["end"] = n
            x["finals"] += 1
        self.counts["verified_hands"] += 1
        logs = game.get("log",game.get("decisions",game.get("engine",[])))
        first = [a for a in hand["actions"] if a["seat"]==hero and a["street"]=="preflop"]
        if first:
            p = self.tables[0][f"{group} · {first[0]['before']['position']}"]
            p["有决策手数"] += 1
            p["自愿入池手数"] += int(any(a["paid"]>0 for a in first))
            p["主动加注手数"] += int(any(a["target"]>a["before"]["high"] for a in first))
        for step,note in zip((a for a in hand["actions"] if a["seat"]==hero),logs,strict=True):
            self._decision(group,step,bb,f"{ref} 第{step['seq']}步",note)

    def accept(self,path,data,ref):
        if not isinstance(data,dict):
            return
        digest = data.get("schema")
        if digest==253 and "summary" in data and "metrics" in data:
            self.profiles.append(dict(ref=ref,status=data["status"],bb=data["bb"],squid=data["squid"],
                                      summary=data["summary"]))
        elif digest==256 and "groups" in data:
            # Reports are cumulative. Do not add repeated scans of the same archive.
            key = path.parent.parent if path.parent.parent.name=="scans256" else path.parent
            stamp = path.stat().st_mtime_ns
            if key not in self.scans or stamp>self.scans[key][0]:
                self.scans[key] = stamp,data,ref
        elif "analysis" in data and "summary" in data and "versus_actual" in data["summary"]:
            info = data["summary"]
            identity = data["analysis"]["input_sha256"]
            if identity not in self.seen:
                self.seen.add(identity)
                wins = [r for r in info["versus_actual"] if r["conclusion"]=="higher"]
                self.reviews.append(dict(ref=ref,actual=info["reference"],higher=len(wins),
                    gain=max((r["final"]["delta"] for r in wins),default=None)))
        elif "results" in data and data.get("config",{}).get("schema")==258:
            self.compare(data["results"],data["config"]["candidate"],data["accepted"],ref)
        elif "modes" in data and "rows_sha256" in data:
            self.compare({data["split"]:data},"未取得完整配置",None,ref)
        elif "case" in data and "decision" in data:
            from .review255 import _input
            v,_,_,move,identity = _input(data,1)
            if identity in self.seen:
                self.counts["duplicates"] += 1
                return
            self.seen.add(identity)
            row = data["case"]
            group = "自然随机" if row["scenario"]=="random" else "专项构造"
            group += " · "+("经典鱿鱼" if row["squid"] else "普通局")
            self._decision(group,dict(row["target"],kind=move[0],target=move[1]),v.bb,ref,data["decision"])
            self.counts["drills"] += 1
        elif "tracks" in data and "cycles" in data:
            stamp = path.stat().st_mtime_ns
            if path.parent not in self.runs or stamp>self.runs[path.parent][0]:
                info = {k:data.get(k) for k in ("status","mode","cycles","actual_hands","failed_cycles","elapsed","samples")}
                self.runs[path.parent] = stamp,info,ref
        else:
            game = data.get("game",data.get("data",data))
            if isinstance(game,dict) and "evidence251" in game:
                self.hand(path,game,ref)
            elif isinstance(data.get("hands"),list) and "transfers" in data:
                old = 0
                for j,g in enumerate(data["hands"]):
                    if "evidence251" in g:
                        self.hand(path,g,f"{ref} 第{j+1}手")
                    else:
                        old += 1
                if old:
                    self.legacy.append(dict(ref=ref,hands=old,mean_bb=None))
            elif isinstance(data.get("units"),list):
                old = 0
                for i,u in enumerate(data["units"]):
                    for j,g in enumerate(u.get("games",[])):
                        if "evidence251" in g:
                            self.hand(path,dict(g,recipe=u.get("recipe","baseline")),f"{ref} 单元{i} 第{j+1}手",
                                      "独立留出" if data.get("mode")=="evaluate" else "训练")
                        else:
                            old += 1
                if old:
                    self.legacy.append(dict(ref=ref,hands=old,mean_bb=data.get("mean_bb")))
            elif "hands" in data and ("net" in data or "mean_bb" in data):
                self.legacy.append(dict(ref=ref,hands=data["hands"],mean_bb=data.get("mean_bb")))

    def compare(self,results,candidate,accepted,ref):
        for split,info in results.items():
            stamp = (split,info["rows_sha256"])
            if stamp in self.seen:
                continue
            self.seen.add(stamp)
            for mode,stats in info["modes"].items():
                self.comparisons.append(dict(ref=ref,candidate=candidate,accepted=accepted,
                    split=SPLITS[split],mode="普通局" if mode=="normal" else "静态经典鱿鱼",
                    reasons=info["reasons"],**{k:stats[k] for k in ("complete","planned","mean_bb","interval","old","new")}))

    def profits(self):
        groups = [defaultdict(Counter),defaultdict(Counter)]
        for (group,_,_),x in self.units.items():
            line = groups[int(x["mode"]!="cash")][group]
            if x["finals"]!=1 or x["end"]!=x["largest"] or x["hands"]!=x["largest"]+1:
                line["pending"] += 1
                line["pending_hands"] += x["hands"]
                continue
            line["complete"] += 1
            line["hands"] += x["hands"]
            line["chips_bb"] += x["chips"]/x["bb"]
            line["transfer_bb"] += x["transfer"]/x["bb"]
            line["net_bb"] += (x["chips"]+x["transfer"])/x["bb"]
            line["table_rake_bb"] += x["rake"]/x["bb"]
            line["large_losses"] += x["losses"]
        for i,group in enumerate(groups):
            lines = []
            for name,r in sorted(group.items()):
                unit = "轮" if i else "手"
                text = f"{name}，完整 {r['complete']} {unit}，未完整 {r['pending']} {unit}。"
                if r["complete"]:
                    text += (f"已结算 {r['hands']} 手，筹码 {r['chips_bb']:+.2f} BB，"
                             f"鱿鱼转移 {r['transfer_bb']:+.2f} BB，净收益 {r['net_bb']:+.2f} BB，"
                             f"每{unit} {r['net_bb']/r['complete']:+.2f} BB。"
                             f"全桌抽水 {r['table_rake_bb']:.2f} BB，单手筹码亏损至少 20 BB 共 {r['large_losses']} 手。")
                lines.append(text)
            yield _section(group,lines)

    def finish(self):
        c = self.counts
        overview = [f"核验实战模拟 {c['verified_hands']} 手，专项与随机场景 {c['drills']} 个，共 {c['decisions']} 次引擎决策。",
                    "仅统计离线模拟。专项场景和新旧策略对照不并入常规训练收益。"]
        overview.append(f"汇总配对对照 {len(self.comparisons)} 组，独立多尺度复盘 {len(self.reviews)} 例，策略扫描 {len(self.scans)} 份。")
        runs = [dict(info,ref=ref) for _,info,ref in self.runs.values()]
        for r in runs:
            overview.append(f"{r['status']}，累计 {r['cycles']} 个周期，最近一次运行用时 {_num(r['elapsed'])} 秒。"
                            +("固定采样仅供流程核对。" if r["samples"] is not None else ""))
        sections = [_section(dict(runs=runs,**c),overview),*self.profits()]
        for table,hint in zip(self.tables,("按位置统计引擎动作。","按街统计引擎动作。",
               "全下跟注与主动全下分列。","尺度为超过当前最高投入的增量除以跟注后底池。",
               "按决策记录同桌对手风格，同一风格每次决策记一次，各类可重叠。",
               "决策前有效筹码，以大盲为单位，分档上界包含在内。","按行动前持鱼状态和剩余数量统计。")):
            lines = [hint] if table else []
            lines += [f"{k}，{_counts(v)}。" for k,v in sorted(table.items())]
            if table is self.tables[4]:
                for profile in self.profiles[-5:]:
                    summary = profile["summary"]
                    if profile["status"]=="not_provided":
                        lines.append("该次训练未接入历史库，不能据此判断真实对手。")
                    else:
                        lines.append(f"{profile['ref']}，真实画像训练 {summary['train']['hands']} 手，"
                                     f"留出 {summary['holdout']['hands']} 手，持鱼状态可证 {summary['known_fish_hands']} 手。")
            sections.append(_section(table,lines))
        for _,scan,ref in self.scans.values():
            self.counts["scanned_decisions"] += sum(p["decisions"] for p in scan["groups"].values())
            for group,part in scan["groups"].items():
                for issue in part["issues"]:
                    if issue["hits"]:
                        self.issues.append(dict(group=GROUPS[group],source=ref,
                              **{k:issue[k] for k in ("grade","title","score","hits","reviewed","opportunities","loss_bb","examples")}))
        self.issues.sort(key=lambda r:({"confirmed":0,"suspected":1,"insufficient":2}[r["grade"]],-r["score"]))
        lines = []
        for i,r in enumerate(self.issues[:25],1):
            grade = dict(confirmed="核实错误",suspected="疑似",insufficient="证据不足")[r["grade"]]
            lines.append(f"{i}. {r['group']} · {grade} · {r['title']}，机会 {r['opportunities']}，复核 {r['reviewed']}，"
                         f"命中 {r['hits']}，每次潜在损失 {_num(r['loss_bb'])} BB，优先分 {r['score']:.3f}。")
        if self.scans and not lines:
            lines.append("已有扫描未发现命中，证据有限，不能据此排除策略漏洞。")
        sections.append(_section(self.issues,lines))
        self.reviews.sort(key=lambda r:-(r["gain"] or 0))
        queue = [dict(risk_bb=r,ref=f,street=s,position=p,move=m) for r,f,s,p,m in sorted(self.queue,reverse=True)]
        lines = [f"{r['ref']}，两次复核均显著更高的备选 {r['higher']} 个，最大估计差 {_num(r['gain'])} 筹码。"
                 for r in self.reviews[:15]]
        if queue:
            lines.append("优先检查下列高投入决策。排序量为底池、待跟金额与实际新增投入之和，不代表损失。")
            lines += [f"{r['ref']}，{r['position']} {r['street']}{r['move']}，排序量 {r['risk_bb']:.2f} BB。" for r in queue]
        for issue in self.issues[:10]:
            for entry in issue["examples"][:1]:
                if "lower_bb" in entry:
                    lines.append(f"{issue['title']}，{entry['ref']}，复核收益差下界 {entry['lower_bb']:.2f} BB。")
        sections.append(_section(dict(reviews=self.reviews,queue=queue),lines))
        lines = [f"逐手核验 {c['verified_hands']} 手，排除重复 {c['duplicates']} 条、异常 {c['invalid']} 条、隔离目录 {c['quarantined']} 个。",
                 "收益按手牌账本核对，抽水已计入筹码。鱿鱼仅纳入从首手连续到支付的轮次。行动频率包含未结算轮已核验的决策。",
                 "旧汇总与逐手结果不相加。未重新运行 EV 求解，缺失记录不推算为零。"]
        lines.extend(f"旧汇总 {r['ref']}，手数 {r['hands']}，平均收益 {_num(r['mean_bb'])} BB。" for r in self.legacy[:10])
        lines.extend(f"未通过核验 {p}" for p in self.bad[:10])
        if self.scans:
            lines.append(f"策略扫描覆盖 {c['scanned_decisions']} 次决策，扫描样本不再计入逐手统计。")
        sections.append(_section(dict(counts=c,legacy=self.legacy,invalid=self.bad,profiles=self.profiles),lines))
        lines = []
        for x in self.comparisons:
            interval = x["interval"]
            bound = f"[{interval[0]:.3f}, {interval[1]:.3f}]" if interval else "样本不足"
            decision = "通过" if x["accepted"] else "未通过" if x["accepted"] is False else "尚未完成"
            lines.append(f"{x['candidate']} · {x['split']} · {x['mode']}，完成 {x['complete']}/{x['planned']} 对，"
                         f"候选减基线平均差 {_num(x['mean_bb'])} BB，区间 {bound}，整体判定{decision}。"
                         +"、".join(x["reasons"]))
        sections.append(_section(self.comparisons,lines))
        return [dict(title=name,**section) for name,section in zip(TITLES,sections,strict=True)]


def build(directory):
    root = Path(directory).expanduser().resolve(strict=True)
    report = _Report()
    for path in _files(root,report.counts):
        ref = path.name if root.is_file() else path.relative_to(root).as_posix()
        try:
            report.accept(path,batch.read(path),ref)
        except BAD:
            report.counts["invalid"] += 1
            if len(report.bad)<50:
                report.bad.append(ref)
    return dict(schema=259,source=str(root),sections=report.finish())


def render(report):
    lines = ["# Poker AI Pro 离线训练报告",""]
    for i,s in enumerate(report["sections"],1):
        lines.extend([f"## {i}. {s['title']}",""])
        lines.extend(f"- {line}" for line in s["lines"])
        lines.append("")
    return "\n".join(lines)


def run(directory,*,output=None):
    report = build(directory)
    root = Path(report["source"])
    folder = Path(output).expanduser().resolve() if output is not None else root.parent/"reports259"
    folder.mkdir(parents=True,exist_ok=True)
    stem = folder/f"report259-{uuid4().hex[:12]}"
    md,detail = stem.with_suffix(".md"),stem.with_suffix(".json")
    with detail.open("x",encoding="utf8") as f:
        json.dump(report,f,ensure_ascii=False,allow_nan=False,indent=2)
    with md.open("x",encoding="utf-8-sig") as f:
        f.write(render(report))
    return dict(report,markdown=str(md),json=str(detail))
