"""Offline smoke tests. No emulator, panel controls or history writes."""
import argparse
from importlib import import_module
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from ..live_panel_version import LIVE_PANEL_VERSION

ASSETS = ("h5_831_templates","h5_name_templates","h5_stack_templates",
          "replay_action_text","replay_cues","replay_receipts")


def require(condition):
    if not condition:
        raise ValueError


def assets():
    from .. import __path__ as roots
    for name in ASSETS:
        path = next(Path(root)/(name+".npz") for root in roots if (Path(root)/(name+".npz")).is_file())
        with ZipFile(path) as archive:
            require(archive.testzip() is None and any(n.endswith(".npy") for n in archive.namelist()))
    return "6 个模板包通过压缩校验"


def dependencies():
    for name in ("cv2","numpy","PIL.Image","tkinter.ttk"):
        import_module(name)
    return "图像、数组和窗口组件可导入"


def opening(game,unit):
    from ..observation import Field,Observation
    from ..state import StateTracker
    fields = {"surface":Field("table",1),"table_id":Field("123456",.9),"dealer":Field(1,.91),
              "pot.collected":Field(9*unit,.9),"pot.total":Field(12*unit,.9)}
    for i in range(1,6):
        fields[f"board.{i}"] = Field(False,.9)
    for i in range(1,10):
        fields[f"seat.{i}.occupied"] = Field(True,.91)
        fields[f"seat.{i}.stack"] = Field(500,.91)
        fields[f"seat.{i}.bet"] = Field(unit if i==9 else 2*unit if i==8 else 0,.91)
        if game=="classic-squid":
            fields[f"squid.seat.{i}"] = Field("absent",.86,reason="clear_exposed_squid_area")
    if game=="classic-squid":
        fields["squid.remaining"] = Field(8,.86,reason="squid_icon_contrast_digit")

    def frame(n):
        return Observation(f"frame-{n}","video",n*500_000_000,"h5",dict(fields))

    wrong = StateTracker(require_table_id=False,ante=5-unit,game=game)
    require(wrong.apply(frame(1)).status=="table_rules_conflict")
    tracker = StateTracker(require_table_id=False,ante=unit,game=game)
    tracker.apply(frame(1))
    state = tracker.apply(frame(2))
    require(state.status=="ok" and state.hand_start_kind=="opening")
    fields["seat.2.stack"] = Field(1234,.95)
    require(tracker.apply(frame(3)).status=="amount_unconfirmed")
    return "开局正常，错档和后手突变均拦截"


def settlement():
    from ..g54.poker_math.squid_round import SquidRound
    for bb in (4,6):
        state = SquidRound(frozenset(range(1,8)),bb)
        require(state.award_for_pot({8,9}) is None and state.award_for_pot({1}) is None)
        paid = state.after_hand(8).transfers
        require(paid[9]==-48*bb and sum(paid.values())==0)
    return "分池及重复持鱼无新增，两档结算守恒"


def engine():
    from .. import training121
    with TemporaryDirectory() as folder:
        result = training121.run(1,1,samples=8,ledger=folder)
    game = result["units"][0]["games"][0]
    require(game["log"] and all(d["verification"]=="verified" and d["status"]=="ready" for d in game["log"]))
    require(sum(game["net_by_seat"])+game["rake"]==0)
    return f"固定 8 采样，模拟一手通过 {len(game['log'])} 次决策校验，筹码守恒"


def recording(folder):
    from . import archive82,quality156,review157
    video = Path(folder)/"video.mp4"
    state = json.loads(archive82.state_path(video).read_bytes())
    require(video.stat().st_size>0)
    archive82.verify_files(video,state)
    total = sum(1 for _ in archive82.read_evidence(video,state))
    data = review157.index(Path(folder))
    require(not data["unreadable"] and not quality156.scan(folder)["errors"])
    require(all(0<=row["frame"]<total for row in data["rows"]))
    return f"封存哈希、时序和索引范围通过，{total} 帧，{len(data['rows'])} 条复盘线索"


def check(*,folder=None,expect_version=None,simulate=True):
    checks = []
    def test(label,fn,skip=None):
        try:
            status,detail = ("skipped",skip) if skip else ("pass",fn())
        except Exception as exc:
            status,detail = "fail",type(exc).__name__
        checks.append(dict(name=label,status=status,detail=detail))

    def version():
        require(expect_version is None or expect_version==LIVE_PANEL_VERSION)
        return f"V{LIVE_PANEL_VERSION}"
    test("面板版本" if expect_version is None else f"预期 V{expect_version}",version)
    test("组件",dependencies)
    test("识别模板",assets)
    for game,label in (("standard","普通局"),("classic-squid","经典鱿鱼")):
        for unit in (2,3):
            test(f"{label} {unit}/{2*unit}",lambda g=game,u=unit:opening(g,u))
    test("鱿鱼结算",settlement)
    test("决策引擎",engine,None if simulate else "采集中，停止后重试")
    test("录像证据",lambda:recording(folder),"未指定已封存录像" if folder is None else None)
    return dict(schema=158,version=LIVE_PANEL_VERSION,checks=checks,
                ok=not any(row["status"]=="fail" for row in checks),
                scope="仅检查列出的离线项目。跳过项未验证，未测实机识别率、视频解码和策略收益。")


def describe(report):
    labels = {"pass":"通过","fail":"失败","skipped":"跳过"}
    rows = [f"{labels[r['status']]}  {r['name']}  ·  {r['detail']}" for r in report["checks"]]
    return "\n".join(rows+["",report["scope"]])


def show(panel,owner):
    import tkinter as tk
    from tkinter import ttk,filedialog
    from tkinter.scrolledtext import ScrolledText
    from . import quality156
    window = tk.Toplevel(owner)
    window.title("综合自检与录像验收")
    window.transient(owner)
    bar = ttk.Frame(window)
    bar.pack(fill="x")
    body = ScrolledText(window,width=72,height=18,wrap="word",padx=8,pady=8)
    body.pack(fill="both",expand=True)
    def put(text):
        body.configure(state="normal")
        body.delete("1.0","end")
        body.insert("1.0",text)
        body.configure(state="disabled")
    def start(folder=None):
        idle = not getattr(panel,"playing",False) and getattr(panel,"recording",None) is None
        put("离线检查中…")
        button.configure(state="disabled")
        def done(ok,value):
            put(describe(value) if ok else "无法完成检查 · "+value)
            button.configure(state="normal")
        quality156.background(window,lambda:check(folder=folder,simulate=idle),done)
    def choose():
        folder = filedialog.askdirectory(parent=window,mustexist=True)
        if folder:
            start(folder)
    button = ttk.Button(bar,text="选择已封存的录像目录并验收",command=choose)
    button.pack(side="left")
    start()


def main(argv=None):
    parser = argparse.ArgumentParser(description="面板离线综合自检和录像验收")
    parser.add_argument("--recording",type=Path,help="已封存的录像目录")
    parser.add_argument("--expect-version",type=int)
    parser.add_argument("--json",action="store_true")
    args = parser.parse_args(argv)
    report = check(folder=args.recording,expect_version=args.expect_version)
    print(json.dumps(report,ensure_ascii=False) if args.json else describe(report))
    return 0 if report["ok"] else 1


if __name__=="__main__":
    raise SystemExit(main())
