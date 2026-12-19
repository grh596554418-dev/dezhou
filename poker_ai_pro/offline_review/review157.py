"""Filter recording diagnostics by topic and zero-based video frame."""
from collections import Counter
from pathlib import Path
from . import quality156 as q,round157

TOPICS = ("全部","读屏","桌规","建议","归档","鱿鱼","6人发牌","8人发牌")


def index(folder):
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError("请选择录像目录")
    errors = Counter()
    records = []
    def add(frame,topic,text,count=0,serial=0):
        if type(frame) is int and frame>=0:
            records.append(dict(frame=frame,topic=topic,text=text,dealt=count,serial=serial))
    for row in q.lines(folder/"errors136.jsonl",errors):
        if row.get("schema")!=136 or not isinstance(row.get("reasons"),list):
            continue
        for reason in row["reasons"]:
            if isinstance(reason,str) and reason in q.REASONS:
                topic = "桌规" if reason=="rules" else "鱿鱼" if reason=="eligibility" else "读屏"
                add(row.get("recorded_frame"),topic,q.REASONS[reason])
    for row in q.lines(folder/"training_advice.jsonl",errors):
        decision = q.obj(row.get("decision"))
        audit = q.obj(row.get("ev95"))
        causes = q.obj(audit.get("causes149"))
        if decision.get("status")!="ready":
            add(row.get("frame"),"建议","建议未就绪")
        if causes.get("high_risk"):
            add(row.get("frame"),"建议","高风险候选，需进一步核对")
        if decision.get("sampling_overlap"):
            add(row.get("frame"),"建议","采样区间重叠")
    path = folder/"audit141"/"reconciliation145.json"
    if path.is_file():
        try:
            rows = q.batch115.read(path)["rows"]
            for row in rows:
                label = {"conflict":"实时与终审冲突","unmatched":"未匹配","blocked":"终审阻断",
                         "final_only":"仅终审核准"}.get(row["status"])
                if label:
                    add(row.get("start"),"归档",label)
        except (ValueError,OSError,KeyError,TypeError):
            errors[path.name] += 1
    for frame,text,count,serial in round157.timeline(folder,errors):
        add(frame,"鱿鱼",text,count,serial)
    records.sort(key=lambda r:r["frame"])
    return dict(rows=records,unreadable=sum(errors.values()))


def select(data,topic="全部",first=0,last=None):
    if (topic not in TOPICS or type(first) is not int or first<0 or
            last is not None and (type(last) is not int or last<first)):
        raise ValueError("请检查类别及起止帧")
    return [r for r in data["rows"] if first<=r["frame"] and (last is None or r["frame"]<=last)
            and (topic in ("全部",r["topic"]) or topic in ("6人发牌","8人发牌") and
                 r["dealt"]==int(topic[0]))]


def render(data,topic="全部",first=0,last=None,offset=0):
    rows = select(data,topic,first,last)
    out = [f"匹配 {len(rows)} 条线索，未读记录 {data['unreadable']} 条。",
           "帧号从 0 开始。时间按原录像固定 2 帧/秒定位，非实际采集时长。",
           "同手可有多条观测。发牌人数不等于鱿鱼参与资格。变化只供复盘，不推定支付。"]
    fish = [r for r in rows if r["topic"]=="鱿鱼" and r["serial"]]
    if fish:
        n = len({r["serial"] for r in fish})
        six,eight = [len({r["serial"] for r in fish if r["dealt"]==amount}) for amount in (6,8)]
        out.append(f"本段鱿鱼观测覆盖 {n} 个手号，已核6人发牌 {six} 手，8人发牌 {eight} 手。"
                   "疑似重置和换人前后需拆开复核。")
    if not rows:
        out.append("此范围无可用记录；旧录像可能没有对应索引。")
    for r in rows[offset:offset+100]:
        minutes,sec = divmod(r["frame"]/2,60)
        out.append(f"帧 {r['frame']}  ·  {int(minutes):02d}:{sec:04.1f}  ·  {r['topic']}  {r['text']}")
    return "\n\n".join(out),len(rows)


def show(panel,owner):
    import tkinter as tk
    from tkinter import ttk,filedialog
    from tkinter.scrolledtext import ScrolledText
    window = tk.Toplevel(owner)
    window.title("录像问题定位与鱿鱼轮复盘")
    window.transient(owner)
    bar = ttk.Frame(window)
    bar.pack(fill="x")
    topic = ttk.Combobox(bar,values=TOPICS,width=10,state="readonly")
    topic.current(0)
    topic.pack(side="left")
    boxes = []
    for label in ("起帧","止帧"):
        ttk.Label(bar,text=label).pack(side="left")
        box = ttk.Entry(bar,width=7)
        box.pack(side="left")
        boxes.append(box)
    status = ttk.Label(window)
    status.pack(fill="x")
    body = ScrolledText(window,width=78,height=20,wrap="word")
    body.pack(fill="both",expand=True)
    data = None
    offset = 0
    def put(text):
        body.config(state="normal")
        body.delete("1.0","end")
        body.insert("1.0",text)
        body.config(state="disabled")
    def apply(delta=0):
        nonlocal offset
        if data is None:
            return
        try:
            first,last = [int(b.get()) if b.get().strip() else None for b in boxes]
            offset = max(0,offset+delta) if delta else 0
            result,n = render(data,topic.get(),first or 0,last,offset)
            if offset>=n and offset:
                offset = 0
                return apply()
            put(result)
        except ValueError:
            put("请输入合法的起止帧号。")
    def load(folder):
        nonlocal data
        data = None
        if not folder:
            put("请选择已保存录像所在的目录。")
            return
        token = object()
        window.loading157 = token
        status.configure(text=str(folder))
        put("正在读取索引…")
        def ready(ok,value):
            nonlocal data
            if token is not window.loading157:
                return
            if ok:
                data = value
                apply()
            else:
                put("索引不可读 · "+value)
        q.background(window,lambda:index(folder),ready)
    def choose():
        path = filedialog.askdirectory(parent=window,mustexist=True)
        if path:
            load(Path(path))
    for name,fn in (("筛选",apply),("前页",lambda:apply(-100)),("后页",lambda:apply(100)),("选目录",choose)):
        ttk.Button(bar,text=name,width=6,command=fn).pack(side="left")
    topic.bind("<<ComboboxSelected>>",lambda _:apply())
    load(q.directory(panel))
