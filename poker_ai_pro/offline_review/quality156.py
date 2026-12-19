"""Read-only recording summary. No OCR, re-solving or database queries."""
from collections import Counter
import json
from pathlib import Path
from queue import Queue,Empty
from threading import Thread

from .. import batch115

GAMES = {"standard":"普通局","classic-squid":"经典鱿鱼"}
REASONS = dict(unconfirmed="未确认",money_conflict="金额冲突",missing_money="缺少金额",
               ledger_blocked="账本未闭合",expired="过期",frozen="画面停更",capture_gap="采集缺口",
               rules="桌规冲突",eligibility="鱿鱼资格冲突",risk="决策高风险",
               blocked="建议受阻",pending="待复核",mismatch="归档差异")


def lines(path,errors):
    if not path.is_file():
        return
    with path.open("rb") as f:
        for raw in f:
            try:
                row = json.loads(raw)
                if not isinstance(row,dict):
                    raise ValueError
            except (UnicodeError,ValueError):
                errors[path.name] += 1
                continue
            yield row


def obj(value):
    return value if isinstance(value,dict) else {}


def scan(folder):
    directory = Path(folder)
    if not directory.is_dir():
        raise ValueError("录像目录不可用")
    stats,errors,codes = Counter(),Counter(),Counter()
    for r in lines(directory/"errors136.jsonl",errors):
        if r.get("schema")==136 and isinstance(r.get("reasons"),list):
            stats["issues"] += 1
            codes.update(k for k in r["reasons"] if isinstance(k,str) and k in REASONS)
    for r in lines(directory/"training_advice.jsonl",errors):
        decision = obj(r.get("decision"))
        stats["decisions"] += 1
        if decision.get("status")=="ready":
            stats["ready"] += 1
        causes = obj(obj(r.get("ev95")).get("causes149"))
        if causes.get("high_risk"):
            stats["risk"] += 1
    for r in lines(directory/"profile148.jsonl",errors):
        usage = obj(r.get("usage"))
        if r.get("schema")==148 and type(usage.get("included")) is int and usage["included"]>0:
            stats["history_used"] += 1
            if type(usage.get("changes")) is int and usage["changes"]>0:
                stats["history_switched"] += 1
    audit = directory/"audit141"
    for path in audit.glob("review-*.json"):
        try:
            event = batch115.read(path)["event"]
            stats["verified" if event["status"]=="verified" else "pending"] += 1
        except (ValueError,KeyError,OSError,TypeError):
            errors["audit141"] += 1
    data = {}
    for path,key in ((directory/"timing88.json","timing"),(audit/"reconciliation145.json","reconciliation")):
        if path.is_file():
            try:
                raw = batch115.read(path) if key=="reconciliation" else json.loads(path.read_bytes())
                if key=="reconciliation":
                    data[key] = {k:raw[k] for k in ("confirmed","conflicts","unmatched","final_only")
                                 if type(raw.get(k)) is int}
                else:
                    data[key] = dict(totals=obj(obj(raw.get("advice")).get("totals")),
                                     frames=obj(obj(obj(raw.get("frames")).get("totals"))).get("frames"),
                                     p95=obj(obj(raw.get("advice")).get("latency_ms")).get("p95"))
            except (OSError,UnicodeError,ValueError,AttributeError,KeyError,TypeError):
                errors[path.name] += 1
    return dict(stats=dict(stats),errors=dict(errors),reasons=dict(codes),
                available=[name for name in ("errors136.jsonl","training_advice.jsonl","profile148.jsonl","audit141")
                           if (directory/name).exists()],**data)


def describe(data):
    stats = Counter(data["stats"])
    out = []
    timing = data.get("timing")
    if timing:
        totals = timing["totals"]
        out.append(f"采集 {timing['frames']} 帧，建议窗口 {totals.get('requested','未知')} 个，"
                   f"显示更新 {totals.get('displayed','未知')} 个。")
        if isinstance(timing["p95"],(int,float)):
            out.append(f"可计时的建议中，95% 在 {timing['p95']:.0f} 毫秒内更新控件。")
    else:
        out.append("暂无已封存的采集时延汇总。")
    if "errors136.jsonl" in data["available"]:
        out.append(f"读屏线索 {stats['issues']} 条，连续同类帧已去重。")
        out.extend(f"  {REASONS[k]} {v}" for k,v in data["reasons"].items())
    else:
        out.append("未见错误索引，无法据此推断准确率。")
    if "training_advice.jsonl" in data["available"]:
        out.append(f"建议日志 {stats['decisions']} 条，已就绪 {stats['ready']} 条，"
                   f"标记高风险 {stats['risk']} 条。")
    if "profile148.jsonl" in data["available"]:
        out.append(f"历史响应参与模拟 {stats['history_used']} 次记录，其中 {stats['history_switched']} 次"
                   "有节点改变模拟弃牌。后续还需校验，不能据此推断收益。")
    if "audit141" in data["available"]:
        out.append(f"逐手审核记录中核准 {stats['verified']} 条，待复核 {stats['pending']} 条。")
    if data.get("reconciliation"):
        r = data["reconciliation"]
        out.append(f"归档核对一致 {r.get('confirmed','未知')}，冲突 {r.get('conflicts','未知')}，"
                   f"未匹配 {r.get('unmatched','未知')}。")
    if data["errors"]:
        out.append(f"有 {sum(data['errors'].values())} 条记录暂不可读，结果不完整。")
    return "\n".join(out)


def setup(panel):
    args = getattr(panel,"args",None)
    game = GAMES.get(getattr(args,"game",None),"待确认")
    blinds = getattr(args,"blinds","待确认")
    tracker = getattr(panel,"tracker",None)
    audit = obj(getattr(tracker,"rules139",None))
    status = {"conflict":"桌规冲突，暂停建议","matched":"开局盲注与前注匹配"}.get(
        audit.get("status"),"开局证据不足，未核准盲注")
    if audit.get("classic_signal"):
        status += "，画面有完整鱿鱼计数和标志"
    rows = [f"当前面板配置为 {game}，盲注 {blinds}。",status,
            "画面未显示鱼标不能证明是普通局。切换时先停止并关闭面板，再从项目目录运行相应命令。"]
    for name,label in GAMES.items():
        for stakes in ("2/4","3/6"):
            rows.extend([f"{label} {stakes}",f"python -m poker_ai_pro.offline_review --ldplayer "
                        f"--ldplayer-training --game {name} --blinds {stakes}"])
    return "\n".join(rows)


def directory(panel):
    value = panel.recording_path.get()
    return Path(value).parent if value else None


def background(window,compute,render):
    queue = Queue()
    def worker():
        try:
            result = compute()
        except Exception as exc:
            queue.put((False,type(exc).__name__))
        else:
            queue.put((True,result))
    def poll():
        try:
            ok,value = queue.get_nowait()
        except Empty:
            window.after(60,poll)
        else:
            render(ok,value)
    Thread(target=worker,daemon=True,name="recording-summary").start()
    window.after(60,poll)


def show(panel,owner):
    import tkinter as tk
    from tkinter import ttk,filedialog
    from tkinter.scrolledtext import ScrolledText
    dialog = tk.Toplevel(owner)
    dialog.title("质量概览和桌规")
    dialog.transient(owner)
    bar = ttk.Frame(dialog)
    bar.pack(fill="x")
    body = ScrolledText(dialog,width=76,height=20,wrap="word",padx=8,pady=8)
    body.pack(fill="both",expand=True)
    def put(text):
        body.config(state="normal")
        body.delete("1.0","end")
        body.insert("1.0",text)
        body.config(state="disabled")
    def refresh(folder):
        prefix = setup(panel)
        if not folder:
            put("尚未录制，可选择已有录像目录。\n\n"+prefix)
            return
        active = object()
        dialog.current156 = active
        put("正在读取录像统计…")
        def render(ok,value):
            if dialog.current156 is active:
                put(str(folder)+"\n"+(describe(value) if ok else "无法读取记录 · "+value)+"\n\n"+prefix)
        background(dialog,lambda:scan(folder),render)
    def pick():
        selected = filedialog.askdirectory(parent=dialog,mustexist=True)
        if selected:
            refresh(Path(selected))
    ttk.Button(bar,text="当前录像",command=lambda:refresh(directory(panel))).pack(side="left")
    ttk.Button(bar,text="选择录像目录",command=pick).pack(side="left")
    refresh(directory(panel))


def install(panel,dialog):
    import tkinter as tk
    from tkinter import ttk
    if isinstance(dialog,tk.Misc):
        bar = ttk.Frame(dialog)
        bar.pack(fill="x")
        from . import review157,selfcheck158
        ttk.Button(bar,text="问题定位和鱿鱼轮",command=lambda:review157.show(panel,dialog)).pack(side="left")
        ttk.Button(bar,text="质量概览和桌规",command=lambda:show(panel,dialog)).pack(side="left")

        ttk.Button(bar,text="综合自检",command=lambda:selfcheck158.show(panel,dialog)).pack(side="left")
