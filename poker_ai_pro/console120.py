"""九人桌离线对弈控制台。所有结果仅用于模拟复盘，不会写入正式策略。"""
import argparse
from datetime import datetime
import json
import multiprocessing as mp
from pathlib import Path
import sys
from threading import Event, Thread
from time import monotonic
from tempfile import mkdtemp
from uuid import uuid4

from . import batch115 as batch, console121


LABELS=dict(batch="批量对弈",resume="断点续跑",duel="同牌轮座对抗",leaks="复盘筛查",
            search="候选搜索",evaluate="独立留出验证",report="查看报告",smoke="小型全流程自测")
REASONS=dict(incomplete_pairs="有截断对局",insufficient_pairs="完整配对不足",
             negative_group="存在负收益差组",no_positive_lower_bound="区间下限未大于零",
             incomplete_training="训练有截断",unchanged_baseline="候选与基准相同")


NAMES=dict(nit="极紧",tag="紧凶",lag="松凶",loose_passive="松弱",station="跟注站",
           bluffer="偏诈唬",trapper="设陷阱",short_stack="短码",squid="追鱿鱼",balanced="均衡",
           holder_conservative="持鱼保守",chaser_aggressive="未获鱼激进",unorthodox="非常规",profile="画像型（无资料用保守群体）")


def _names(styles):
    def label(style):
        name=style["style"] if isinstance(style,dict) else style
        return NAMES.get(name,name)
    return "、".join(map(label,styles))


def _lineup(seed):
    from .bots113 import TRAINING_STYLES as STYLES
    names=list(STYLES)
    choice=input("阵容  1 全桌均衡  2 十四种风格轮换  3 自定义九席  [1] > ").strip() or "1"
    if choice=="1":
        return ["balanced"]*9
    if choice=="2":
        print("九人桌每批固定九种风格，起始种子加一可轮换下一种。每手或每轮轮庄。")
        return [names[(seed+i)%len(names)] for i in range(9)]
    if choice!="3":
        raise ValueError("请选择阵容 1、2 或 3")
    print("   ".join(f"{i} {NAMES[s]}（{s}）" for i,s in enumerate(names,1)))
    text=input("按 1 至 9 号位输入九个编号或名称，用空格或逗号分隔。回车全桌均衡 > ").strip()
    if not text:
        return ["balanced"]*9
    aliases={str(i):s for i,s in enumerate(names,1)}
    aliases.update({label:s for s,label in NAMES.items()})
    selected=[aliases.get(x,x) for x in text.replace("，"," ").replace(","," ").split()]
    if len(selected)!=9 or any(s not in STYLES for s in selected):
        raise ValueError("请从上方列表选择九席，可重复。")
    return selected


def _timed(title,groups,hands,seed,stop,squid,task):
    print(f"种子 {seed} 至 {stop-1}。共 {groups} 组，每组 {hands} 对{'鱿鱼轮' if squid else '手牌'}。")
    print("每组耗时受对局长度、进程启动和机器负载影响，结束后显示实测平均值。",flush=True)
    start=monotonic()
    done=Event()
    def progress():
        while not done.wait(10):
            print(f"{title}进行中，已用 {monotonic()-start:.0f} 秒。",flush=True)
    thread=Thread(target=progress,daemon=True)
    thread.start()
    try:
        result=task()
    except ValueError as error:
        if "overlap" in str(error):
            raise ValueError("种子区间冲突。留出对局不能和训练或其他留出区间重叠。"
                             "请换用尚未使用的起始种子，或按原候选和原范围完整重放。") from error
        raise
    finally:
        done.set()
        thread.join()
    elapsed=monotonic()-start
    print(f"{title}完成，总耗时 {elapsed:.2f} 秒，平均每组 {elapsed/groups:.2f} 秒。")
    return result


def _interval(bounds):
    return "样本不足" if bounds is None else f"[{_value(bounds[0])}, {_value(bounds[1])}]"


def _groups(rows):
    for i,row in enumerate(rows,1):
        others=_names(dict.fromkeys(row["others"]))
        print(f"第 {i} 组  {others}，完整 {row['complete']}/{row['units']} 对，"
              f"均差 {_value(row['mean_bb'])} BB，95% 近似区间 {_interval(row['ci95'])}")


def _value(x):
    return "暂无" if x is None else f"{x:.4f}"


def _summary(kind,r):
    if kind=="batch":
        mode="鱿鱼" if r["config"]["squid"] else "普通"
        print(f"{mode}局共 {r['hands']} 手，截断 {r['incomplete']} 轮，抽水 {r['rake']} 筹码")
        print("1 至 9 号位阵容",_names(r["config"]["styles"]))
        print("1 至 9 号位净筹码",*r["net"])
        if r["incomplete"]:
            print("截断轮仅含已结算单手收益，未发放鱿鱼奖励。")
    elif kind=="leaks":
        print(f"复盘 {r['decisions']} 个决策，筛查线索不等于已证实漏洞。")
        for row in r["groups"][:3]:
            print(row["axis"],row["value"],"独立单元",row["units"],
                  "均差",_value(row["mean_bb"]),"标准误",_value(row["se_bb"]),"BB")
        for row in r["bad_examples"][:3]:
            print("种子",row["seed"],"手序",row["hand"],"座位",row["seat"],
                  row["kind"],row["target"],"备选",row["alternative"],"差",_value(row["delta_bb"]),"BB")
        for check in r["checks"]:
            print("复核",check["status"],"差值",_value(check.get("delta_bb")),"BB")
    elif kind=="search":
        print("候选编号",r["selected"],"训练配对数每组",r["hands"])
        print(json.dumps(r["candidate"],ensure_ascii=False))
        _groups(r["trials"][r["selected"]]["groups"])
        print("仅完成搜索，仍需独立留出验证。训练内结果不能当作实战收益。")
    elif kind in ("duel","evaluate"):
        if kind=="duel":
            print(f"完整配对 {r['complete']}/{r['units']}，总手数 {r['hands']}，截断对 {r['incomplete']}")
            print("左方",r["left"],"右方",r["right"])
            print("方差",_value(r["variance"]),"标准误",_value(r["se"]))
            print("陪练阵容",_names(r["others"]))
            print(r["baseline"])
            print(r["warning"])
        else:
            _groups(r["groups"])
            print("留出验证", "通过" if r["accepted"] else "未通过",
                  "、".join(REASONS.get(k,k) for k in r["reasons"]))
        interval=r["ci95"]
        unit="轮" if r["squid"] else "手"
        print(f"均差 {_value(r['mean_bb'])} BB/{unit}，95% 近似区间",
              _interval(interval))
        print("离线模拟结果不能当作实战收益。")
    elif kind=="smoke":
        print("流程自测通过。小样本仅用于验证流程，不代表策略收益。")
        print("覆盖",*r["stages"])
    else:
        raise ValueError("未知报告类型")


def _progress(n,total):
    if n==total or n<=2 or n%max(1,total//10)<32:
        print(f"已完成 {n}/{total} 组",flush=True)


def _save(root,kind,data):
    folder=root/"reports"
    folder.mkdir(parents=True,exist_ok=True)
    name=datetime.now().strftime("%Y%m%d-%H%M%S")+"-"+kind+"-"+uuid4().hex[:10]+".json"
    path=folder/name
    batch.publish(path,dict(kind=kind,result=data))
    return path


def _load(path,want=None):
    path=Path(path)
    if path.is_dir():
        path=path/"report.json"
    item=batch.read(path)
    if "config" in item and "units" in item:
        kind,result="batch",item
    else:
        kind,result=item["kind"],item["result"]
    if want and kind!=want:
        raise ValueError("请选择"+LABELS[want]+"报告")
    return kind,result


def smoke(root):
    from . import duel116,leaks117,search118,holdout119
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    box=Path(mkdtemp(prefix="selftest-",dir=root))
    print("1/4  检查普通局、鱿鱼轮与断点续跑",flush=True)
    ordinary=batch.run(120,9,root=box,workers=1,batch_size=3)
    if batch.resume_run(ordinary["directory"],workers=1)!=ordinary:
        raise ArithmeticError("续跑结果不一致")
    squid=batch.run(120,1,root=box,squid=True,workers=1)
    if squid["incomplete"] or sum(squid["net"])+squid["rake"]:
        raise ArithmeticError("鱿鱼轮结算异常")
    print("2/4  检查同牌换座",flush=True)
    duel=duel116.compare(120,3,left="v110",workers=1)
    if duel["complete"]!=3:
        raise ArithmeticError("换座验证异常")
    print("3/4  复盘普通局",flush=True)
    leaks=leaks117.analyze(ordinary,top=2,crosscheck=1)
    print("4/4  执行小样本搜索及独立留出",flush=True)
    training=search118.search(1200,2,workers=1,ledger=box/"holdout119")
    check=holdout119.evaluate(training,11206,2,workers=1,ledger=box/"holdout119")
    if check["accepted"] or "insufficient_pairs" not in check["reasons"]:
        raise ArithmeticError("小样本留出保护失效")
    return dict(stages=[LABELS[k] for k in LABELS if k not in ("smoke","report")],
                ordinary=ordinary,squid=squid,duel=duel,leaks=leaks,training=training,holdout=check)


def execute(a):
    from . import archive250
    if a.command=="history-report":
        from . import dashboard259
        return dashboard259.history_report(a.path,a.output)
    if a.command=="legacy":
        return _menu()
    if a.command=="dashboard":
        from . import dashboard259
        return dashboard259.menu(a.root)
    if a.command=="train":
        from . import dashboard259
        dashboard259.remember_db(a.root,a.db)
    if a.command=="compare":
        from . import compare258
        return compare258.execute(a)
    if a.command=="leak-scan":
        from . import scan256
        return scan256.execute(a)
    if a.command in ("deep-review","deep-replay"):
        from . import review255
        return review255.execute(a)
    if a.command in ("drill","drill-replay"):
        from . import drills254
        return drills254.execute(a)
    if a.command=="archive":
        return archive250.show(a.root,a.limit)
    if a.command in ("pause","stop","continue"):
        return archive250.control(a.root,a.command)
    if a.command in ("train","report",*console121.LABELS):
        return _execute(a)
    root = Path(a.root).expanduser() if a.root else batch.home()
    folder = root/"reports"
    config = {k:v for k,v in vars(a).items() if k not in ("root","workers")}
    if a.command=="batch":
        config = batch.configuration(a.seed,a.hands,a.squid,a.styles.split(",") if a.styles else None,
                                     a.bb,None,a.max_hands,a.batch_size)
        folder = batch._folder(config,root/"runs")
    elif a.command=="resume":
        folder = Path(a.input).expanduser().resolve()
        config = batch.read(folder/"manifest.json")
        root = folder.parent.parent if folder.parent.name=="runs" else folder.parent
    engine = "batch115" if a.command in ("batch","resume") else a.command
    with archive250.session(root,folder,config,engine=engine,settings=vars(a)) as entry:
        result = _execute(a)
        entry.finish("completed",result)
        return result


def _execute(a):
    if a.command=="train":
        from . import train135
        return train135.execute(a)
    if a.command in console121.LABELS:
        return console121.execute(a)
    from . import duel116,leaks117,search118,holdout119
    root=Path(a.root).expanduser() if a.root else batch.home()
    kind=a.command
    print("轻量模拟 ·",LABELS[kind],"· 结果仅供离线复盘，不会自动上线。",flush=True)
    if kind=="batch":
        result=batch.run(a.seed,a.hands,squid=a.squid,workers=a.workers,bb=a.bb,
                         root=root/"runs",progress=_progress,batch_size=a.batch_size,
                         max_hands=a.max_hands,styles=a.styles.split(",") if a.styles else None)
    elif kind=="resume":
        result=batch.resume_run(a.input,workers=a.workers,progress=_progress)
        kind="batch"
    elif kind=="duel":
        def spec(s):
            return json.loads(s) if s.lstrip().startswith("{") else s
        result=duel116.compare(a.seed,a.hands,squid=a.squid,left=spec(a.left),right=spec(a.right),
                 others=a.others.split(",") if a.others else None,workers=a.workers,bb=a.bb,
                 max_hands=a.max_hands,progress=_progress)
    elif kind=="leaks":
        _,report=_load(a.input,"batch")
        result=leaks117.analyze(report,top=a.top,crosscheck=a.crosscheck,seat=a.seat)
    elif kind=="search":
        pools=len(search118.TRAIN)
        result=_timed(LABELS[kind],pools*len(search118.candidates()),a.hands,a.seed,
                      a.seed+pools*a.hands,a.squid,
                      lambda:search118.search(a.seed,a.hands,squid=a.squid,workers=a.workers,
                             bb=a.bb,max_hands=a.max_hands,ledger=root/"holdout119"))
    elif kind=="evaluate":
        _,training=_load(a.input,"search")
        seed=a.seed if a.seed is not None else training["stop_seed"]+10000
        pools=len(holdout119.HOLDOUT)
        result=_timed(LABELS[kind],pools,a.hands,seed,seed+pools*a.hands,training["squid"],
                      lambda:holdout119.evaluate(training,seed,a.hands,workers=a.workers,
                             ledger=root/"holdout119"))
    elif kind=="smoke":
        result=smoke(root)
    else:
        title,result=_load(a.input)
        _summary(title,result)
        return result
    path=Path(result["directory"])/"report.json" if kind=="batch" else _save(root,kind,result)
    _summary(kind,result)
    print("报告已保存",path)
    return result


def parser():
    main=argparse.ArgumentParser(description="九人桌离线模拟。自动训练只读核查项目历史库。无参数打开菜单。")
    sub=main.add_subparsers(dest="command",required=True)
    for k,title in LABELS.items():
        p=sub.add_parser(k,help=title,description=title)
        p.add_argument("--root",help="独立训练目录")
        if k in ("resume","leaks","report","evaluate"):
            p.add_argument("input",help="批次目录或相应的报告路径" if k!="resume" else "批次目录")
        if k in ("batch","duel","search","evaluate","resume"):
            p.add_argument("--workers",type=int,default=2,help="并行进程数，默认 2")
        if k in ("batch","duel","search","evaluate"):
            p.add_argument("--seed",type=int,default=None if k=="evaluate" else 120,help="起始种子")
            p.add_argument("--hands",type=int,default=90,help="普通手数或鱿鱼轮数，搜索和留出为每组配对数")
        if k in ("batch","duel","search"):
            p.add_argument("--squid",action="store_true",help="经典鱿鱼模式")
            p.add_argument("--bb",type=int,choices=(4,6),default=6,help="大盲筹码")
            p.add_argument("--max-hands",type=int,default=128,help="每个鱿鱼轮最大手数")
        if k=="batch":
            p.add_argument("--batch-size",type=int,default=32,help="断点保存间隔")
            p.add_argument("--styles",help="9 个策略名，英文逗号分隔")
        elif k=="duel":
            p.add_argument("--left",default="v110",help="左方策略名或 JSON 参数")
            p.add_argument("--right",default="balanced",help="右方策略名或 JSON 参数")
            p.add_argument("--others",help="1 至 7 个陪练策略名，英文逗号分隔")
        elif k=="leaks":
            p.add_argument("--top",type=int,default=10,help="复盘线索数")
            p.add_argument("--seat",type=int,choices=range(1,10),help="指定座位")
            p.add_argument("--crosscheck",type=int,default=2,help="交叉复核数")
    console121.commands(sub)
    from . import drills254
    drills254.arguments(sub)
    from . import review255
    review255.arguments(sub)
    from . import scan256
    scan256.arguments(sub)
    from . import compare258
    compare258.arguments(sub)
    sub.add_parser("legacy",help="原版训练工具菜单")
    sub.add_parser("dashboard",help="新版离线训练中心").add_argument("--root",type=Path)
    p=sub.add_parser("history-report",help="从已保存的训练目录或单个训练文件生成报告")
    p.add_argument("path",type=Path)
    p.add_argument("--output",type=Path,help="报告输出目录")
    p=sub.add_parser("archive",help="训练档案及旧记录索引")
    p.add_argument("--root",type=Path)
    p.add_argument("--limit",type=int,default=20)
    for name,title in (("pause","请求暂停自动训练"),("stop","请求停止自动训练"),
                       ("continue","解除本控制台的暂停或停止，之后用原参数重新启动")):
        sub.add_parser(name,help=title).add_argument("--root",type=Path)
    from . import train135
    train135.arguments(sub.add_parser("train"))
    return main


def _pick(kind):
    root=batch.home()
    if kind=="resume":
        paths=[p.parent for p in (root/"runs").glob("run-*/manifest.json")]
    else:
        paths=list((root/"runs").glob("run-*/report.json")) if kind!="evaluate" else []
        if kind!="leaks":
            pattern="*-search-*.json" if kind=="evaluate" else "*.json"
            paths.extend((root/"reports").glob(pattern))
    paths=sorted(paths,key=lambda p:p.stat().st_mtime,reverse=True)[:12]
    for i,path in enumerate(paths,1):
        if path.is_dir() or path.name=="report.json":
            directory=path if path.is_dir() else path.parent
            try:
                c=batch.read(directory/"manifest.json")
                text=f"{'鱿鱼' if c['squid'] else '普通'} {c['hands']} 组，种子 {c['seed']}，"
                text+="已完成" if (directory/"report.json").is_file() else "未完成"
            except (OSError,KeyError,ValueError):
                text="无法读取此批次"
        else:
            text=path.name
        print(i,text)
    selected=input("选择编号或输入完整路径，回车取消 > ").strip().strip('"')
    if selected.isdigit() and 1<=int(selected)<=len(paths):
        return str(paths[int(selected)-1])
    return selected


def _menu():
    from .bots113 import TRAINING_STYLES as STYLES
    keys=[*LABELS,*console121.LABELS]
    while True:
        print("\n离线自我对弈  ·  训练目录",batch.home())
        print("轻量模拟 · 机器人和简化策略，适合批量筛查")
        for start in (0,4):
            print("    ".join(f"{i} {LABELS[k]}" for i,k in enumerate(keys[start:start+4],start+1)))
        print("正式引擎 · base73 逐次求解，耗时较长")
        print("    ".join(f"{i} {label}" for i,label in enumerate(console121.LABELS.values(),9)))
        print("13 自动训练中心 · 动态鱿鱼、普通局和经典鱿鱼，自动保存并续跑")
        print("14 动态经典鱿鱼 · 混合训练及独立留出")
        print("15 训练档案 · 查看训练历史与旧记录")
        print("16 随机与专项决策训练 · 单独归档，不计收益")
        print("17 重放决策训练 · 重新求解核对")
        print("18 多尺度 EV 复盘 · 核对实际选择与增样后的差异")
        print("19 重算核对多尺度 EV 报告")
        print("20 自动扫描策略漏洞 · 训练与专项分开，独立留出不参与")
        print("21 新旧策略配对对照 · 冻结候选并独立测试，不自动部署")
        number=input("输入编号，0 退出 > ").strip()
        if number=="0":
            return 0
        if number in ("16","17","18","19","20","21"):
            try:
                from . import drills254,review255,scan256,compare258
                handler={"16":drills254,"17":drills254,"18":review255,"19":review255,
                         "20":scan256,"21":compare258}
                argv=handler[number].prompt(number)
                if argv:
                    execute(parser().parse_args(argv))
            except (KeyboardInterrupt,SystemExit):
                print("训练已中断，完整断点保留。")
            except (OSError,RuntimeError,ValueError,ArithmeticError,KeyError,TypeError) as exc:
                print("决策训练未完成",exc)
            continue
        if number=="15":
            try:
                execute(parser().parse_args(["archive"]))
            except (OSError,RuntimeError,ValueError) as exc:
                print("无法读取训练档案",exc)
            continue
        if number=="14":
            try:
                from .dynamic167 import prompt
                prompt()
            except KeyboardInterrupt:
                print("动态训练已停止，已完成轮次保留日志。")
            except (OSError,ValueError,RuntimeError,ArithmeticError) as exc:
                print("动态训练未完成",exc)
            continue
        if number=="13":
            try:
                text=input("训练时长（小时） [0.25]，仅动态训练可输入 0.25 dynamic > ").strip() or "0.25"
                duration,*mode=text.split()
                if mode and mode not in (["dynamic"],["normal"],["squid"],["mixed"]):
                    raise ValueError("模式可选 dynamic、normal、squid 或 mixed")
                execute(parser().parse_args(["train","--hours",str(float(duration)),"--mode",*(mode or ["mixed"])]))
            except (OSError,ValueError,RuntimeError,ArithmeticError) as exc:
                print(exc)
            continue
        if not number.isdigit() or not 1<=int(number)<=len(keys):
            print("请重新选择菜单编号。")
            continue
        k=keys[int(number)-1]
        argv=[k]
        try:
            if k in console121.LABELS:
                argv=console121.prompt(k)
                if argv:
                    execute(parser().parse_args(argv))
                continue
            if k in ("resume","leaks","evaluate","report"):
                path=_pick(k)
                if not path:
                    continue
                argv.append(path)
            if k in ("batch","duel","search","evaluate"):
                if k!="evaluate":
                    mode=input("模式  1 普通  2 经典鱿鱼  [1] > ").strip() or "1"
                    if mode not in ("1","2"):
                        raise ValueError("模式编号无效")
                    if mode=="2":
                        argv.append("--squid")
                    argv+=["--bb",input("大盲 4 或 6  [6] > ").strip() or "6"]
                    seed=int(input("起始种子 [120] > ").strip() or "120")
                    argv+=["--seed",str(seed)]
                    if k=="batch":
                        lineup=_lineup(seed)
                        print("1 至 9 号位阵容",_names(lineup))
                        argv+=["--styles",",".join(lineup)]
                else:
                    _,training=_load(path,"search")
                    suggested=training["stop_seed"]+10000
                    print(f"训练种子 {training['seed']} 至 {training['stop_seed']-1}，建议留出起点 {suggested}。")
                    print("若与历史训练或验证区间冲突，请改用未使用的种子。")
                    argv+=["--seed",input(f"留出起始种子 [{suggested}] > ").strip() or str(suggested)]
                argv+=["--hands",input("手数或轮数，搜索及留出按每组计 [90] > ").strip() or "90"]
                argv+=["--workers",input("进程数 [2] > ").strip() or "2"]
            if k=="duel":
                print("可选策略  v110",*STYLES)
                argv+=["--left",input("左方 [v110] > ").strip() or "v110",
                       "--right",input("右方 [balanced] > ").strip() or "balanced"]
            execute(parser().parse_args(argv))
        except SystemExit:
            continue
        except KeyboardInterrupt:
            print("已中断。使用原配置可重用正式引擎的完整断点，轻量批量任务请选 2。")
        except FileExistsError:
            print("相同配置已存在。请选择断点续跑，或更换起始种子。")
        except (ValueError,OSError,ArithmeticError,KeyError,TypeError,RuntimeError) as exc:
            print("本次任务未完成",exc)


def main(argv=None):
    args=sys.argv[1:] if argv is None else argv
    try:
        if not args:
            # Existing API callers pass an explicit empty argument list for
            # the original numbered menu. A bare command line opens the dashboard.
            if argv is not None:
                return _menu()
            from . import dashboard259
            return dashboard259.menu()
        if args[0]=="dynamic":
            from .dynamic167 import main as dynamic
            dynamic(args[1:])
            return 0
        parsed=parser().parse_args(args)
        if parsed.command=="train":
            from . import dashboard259
            dashboard259.apply_settings(parsed,args)
        execute(parsed)
        return 0
    except FileExistsError:
        print("相同配置已存在，请使用 resume 指定批次目录或更换种子。",file=sys.stderr)
    except (KeyboardInterrupt,EOFError):
        print("已中断，完整批次断点仍保留。",file=sys.stderr)
        return 130
    except (ValueError,OSError,ArithmeticError,KeyError,TypeError,RuntimeError) as exc:
        print("任务未完成",exc,file=sys.stderr)
    return 1


if __name__=="__main__":
    mp.freeze_support()
    raise SystemExit(main())
