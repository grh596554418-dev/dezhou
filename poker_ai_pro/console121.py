"""Chinese CLI and menu for real base73 offline decisions. Never deploys policies."""
import argparse
from datetime import datetime
from pathlib import Path
from threading import Event,Thread
from time import monotonic
from uuid import uuid4

from . import batch115 as batch

LABELS={"engine":"正式对局","engine-search":"同牌候选搜索",
        "engine-evaluate":"独立留出验证","engine-report":"正式报告详情"}
MODES={"run":"正式对局","search":"同牌候选搜索","evaluate":"独立留出验证"}
RECIPES={"baseline":"原有候选","narrow":"增补 1/3 池","wide":"增补 1.25 倍池"}
STREETS=dict(preflop="翻前",flop="翻牌",turn="转牌",river="河牌")
MOVES=dict(CALL="跟注",FOLD="弃牌",CHECK="过牌",ALL_IN="全押",RAISE="加注",BET="下注")
REASONS=dict(incomplete_pairs="存在截断配对",insufficient_pairs="留出完整配对不足",
             negative_group="有对手组均差为负",no_positive_lower_bound="区间下限未大于零",
             incomplete_training="训练有截断",unchanged_baseline="候选与基准相同",
             insufficient_training="搜索样本不足",fixed_precision="固定采样仅供流程核对")


def _samples(text):
    if text.lower() in ("auto","adaptive","自适应"):
        return None
    try:
        return batch.integer("采样数",int(text),1,30000)
    except ValueError:
        raise argparse.ArgumentTypeError("请输入 auto 或 1 至 30000 的整数") from None


def commands(sub):
    for name,title in LABELS.items():
        parser=sub.add_parser(name,help="正式引擎 · "+title,description=title+"，base73 离线求解")
        parser.add_argument("--root",help="本机训练目录，正式结果置于其中的 engine121")
        if name in ("engine-report","engine-evaluate"):
            parser.add_argument("input",help="正式报告文件路径")
        if name=="engine-report":
            parser.add_argument("--unit",type=int,help="只查看指定记录，编号从 1 开始")
            parser.add_argument("--limit",type=int,default=5,help="显示决策条数，0 展开全部")
            continue
        parser.add_argument("--seed",type=int,default=None if name=="engine-evaluate" else 121,
                            help="起始种子，留出自动避开本次训练区间")
        parser.add_argument("--hands",type=int,help="普通手数或鱿鱼轮数，搜索和留出按每组计")
        if name!="engine-evaluate":
            parser.add_argument("--squid",action="store_true",help="经典鱿鱼")
            parser.add_argument("--max-hands",type=int,default=128,help="每轮最多手数")
            parser.add_argument("--bb",type=int,choices=(4,6),default=6,help="大盲筹码")
            parser.add_argument("--samples",type=_samples,default=None,
                                help="auto 自适应（默认），正整数固定采样仅供核对")
        if name=="engine":
            parser.add_argument("--recipe",choices=RECIPES,default="baseline",help="根节点尺寸方案")
            parser.add_argument("--seat",type=int,choices=range(1,10),default=1,help="正式引擎座位")


def _read(path,training=False):
    data=batch.read(path)
    if not isinstance(data,dict) or data.get("schema")!=121 or data.get("mode") not in MODES:
        raise ValueError("请选择正式引擎报告，轻量模拟报告请使用菜单 7")
    if training and data["mode"]!="search":
        raise ValueError("请选择菜单 10 生成的同牌候选搜索报告")
    return data


def _select(training):
    folder=batch.home()/"engine121"/"reports"
    paths=sorted(folder.glob("*-search-*.json" if training else "*.json"),reverse=True)[:15]
    for i,p in enumerate(paths,1):
        label=p.stem
        for mode,title in MODES.items():
            label=label.replace("-"+mode+"-"," "+title+" ")
        print(i,label)
    if not paths:
        print("暂无本机正式报告。可输入已保存的完整路径。")
    value=input("输入报告编号或完整路径，回车返回 > ").strip().strip('"')
    if value.isdigit() and 1<=int(value)<=len(paths):
        return str(paths[int(value)-1])
    return value


def prompt(name):
    argv=[name]
    if name in ("engine-report","engine-evaluate"):
        path=_select(name=="engine-evaluate")
        if not path:
            return []
        argv.append(path)
        report=_read(path,name=="engine-evaluate")
        if name=="engine-report":
            unit=input(f"指定记录编号 1 至 {len(report['units'])}，回车从头查看 > ").strip()
            if unit:
                argv.extend(["--unit",unit])
            return argv+["--limit",input("展开几条决策，0 全部 [5] > ").strip() or "5"]
        suggested=report["stop_seed"]+10000
        print(f"继承搜索的模式和采样精度。训练种子 {report['seed']} 至 {report['stop_seed']-1}。")
        argv.extend(["--seed",input(f"独立留出起始种子 [{suggested}] > ").strip() or str(suggested)])
        squid=report["squid"]
    else:
        mode=input("模式  1 普通  2 经典鱿鱼  [1] > ").strip() or "1"
        if mode not in ("1","2"):
            raise ValueError("模式编号无效")
        squid=mode=="2"
        if squid:
            argv.append("--squid")
        argv+=["--bb",input("大盲 4 或 6 [6] > ").strip() or "6",
               "--seed",input("起始种子 [121] > ").strip() or "121"]
        print("自适应逐次求解，可能需要较长时间。固定采样适合快速核对，不能晋级。")
        argv+=["--samples",input("回车自适应，或输入固定采样数，例如 400 > ").strip() or "auto"]
        if name=="engine":
            choice=input("尺寸方案  1 原有  2 增补 1/3 池  3 增补 1.25 倍池  [1] > ").strip() or "1"
            if choice not in ("1","2","3"):
                raise ValueError("尺寸方案编号无效")
            argv+=["--recipe",list(RECIPES)[int(choice)-1],
                   "--seat",input("正式引擎座位 1 至 9 [1] > ").strip() or "1"]
    count=9 if name=="engine" and not squid else 1
    if name!="engine":
        print("每组 1 次仅试流程。正式搜索和留出均需每组至少 90 对，鱿鱼每轮含多手。")
    label=("每组" if name!="engine" else "")+("轮数" if squid else "手数")
    return argv+["--hands",input(f"{label} [{count}] > ").strip() or str(count)]


def _num(value):
    return "暂无" if value is None else f"{value:.3f}"


def _pct(value):
    return "暂无" if value is None else f"{value:.1%}"


def _move(row):
    action=row["action"]
    label=MOVES.get(action,action)
    if action not in ("FOLD","CHECK"):
        label+=f"至 {row['target']}"
    return label


def _decision(log,game):
    street=log["street"]
    shown=game["board"][:dict(preflop=0,flop=3,turn=4,river=5)[street]]
    print(" ",STREETS[street],"手牌"," ".join(game["hero_cards"]),"公共牌"," ".join(shown) or "无")
    if log.get("status")=="blocked":
        print("  未给出建议",log.get("reason"))
        return
    print(f"  建议 {_move(log)}，行动前底池 {log['pot']}，需补 {log['due']}，"
          f"直接跟注价格 {_pct(log.get('pot_odds'))}")
    info=log.get("confidence") or {}
    print("  可信度",info.get("label","暂无评级"),"、".join(info.get("reasons") or []),
          "采样",log["samples"],"校验", "通过" if log["verification"]=="verified" else log["verification"])
    if log.get("sampling_overlap"):
        print("  候选间存在抽样误差重叠，领先顺序可能改变。")
    if log.get("scenario_sensitive"):
        print("  对手假设变化可能影响首选动作或金额。")
    if log.get("sizing121"):
        size=log["sizing121"].get("added")
        print("  本次新增合法目标",size if size is not None else "无")
    print("  动作及本街总额      筹码EV      鱿鱼EV      合计EV     策略权重")
    for row in log.get("actions",[]):
        print("   ",_move(row),*[_num(row.get(k)).rjust(11) for k in ("chip_ev","squid_ev","total_ev")],
              _pct(row.get("policy_weight")).rjust(10))


def _show_logs(report,unit,limit):
    units=report["units"]
    batch.integer("展示数",limit,0)
    if unit is not None:
        batch.integer("记录编号",unit,1,len(units))
    rows=enumerate(units,1) if unit is None else [(unit,units[unit-1])]
    shown=0
    print(f"共 {len(units)} 条对局记录。动作金额为本街目标总额，EV 单位为筹码。")
    print("策略权重反映模型在多种情景中的选择，建议未必取单一合计 EV 最大项。")
    for i,row in rows:
        for game in row["games"]:
            if not game["log"] and unit is None:
                continue
            if limit and shown>=limit:
                break
            print(f"记录 {i}  种子 {row['seed']}  座位 {row['seat']}  庄位 {game['button']}  "
                  f"手序 {game['hand']}  {RECIPES[row['recipe']]}")
            for log in game["log"]:
                if limit and shown>=limit:
                    break
                _decision(log,game)
                shown+=1
            print("  本手结算",game["chips"],"筹码，鱿鱼转账",
                  "轮未结束" if game["transfers"] is None else game["transfers"])
        if limit and shown>=limit:
            break
    if not shown:
        print("该范围内没有正式引擎决策。")
    elif limit and shown>=limit:
        print("可从菜单 12 指定记录编号或输入 0 展开全部决策。")


def _stats(row,unit):
    bounds=row.get("ci95")
    interval=f"[{_num(bounds[0])}, {_num(bounds[1])}]" if bounds else "独立样本不足"
    print(f"{_num(row.get('mean_bb'))} BB/{unit}，95% 近似区间 {interval}")


def describe(r,*,unit=None,limit=2):
    from .console120 import _names
    mode=r["mode"]
    game="经典鱿鱼" if r["squid"] else "普通局"
    scale="轮" if r["squid"] else "手"
    print(f"正式引擎 · {MODES[mode]} · {game} · 大盲 {r['bb']} · 种子 {r['seed']} 至 {r['stop_seed']-1}")
    print("自适应求解" if r["samples"] is None else f"固定采样 {r['samples']}，仅核对流程，不具备晋级资格")
    print(f"实际 {r['actual_hands']} 手，正式决策 {r['decisions']} 次，截断 {r['incomplete']} 次。")
    if mode=="run":
        print("陪练阵容",_names(r["units"][0]["others"]))
        print(RECIPES[r["recipe"]],"正式座位平均净收益",end=" ")
        _stats(r,scale)
    else:
        print("候选",RECIPES[r["candidate"]],"· 相对原有方案的同牌均差")
        if mode=="search":
            for trial in r["trials"]:
                print(" ",RECIPES[trial["recipe"]],"评分",_num(trial["score"]),end="  ")
                _stats(trial,scale)
            print("搜索结果仅用于选出候选，尚未独立验证。")
            groups=next(row["groups"] for row in r["trials"] if row["recipe"]==r["candidate"])
        else:
            _stats(r,scale)
            print("独立留出","通过" if r["accepted"] else "未通过",
                  "、".join(REASONS.get(k,k) for k in r["reasons"]))
            groups=r["groups"]
        for group in groups:
            print(" ",_names(dict.fromkeys(group["others"])),f"完整 {group['complete']}/{group['units']} 对",end="  ")
            _stats(group,scale)
    print("离线模拟结果不能推断实战收益，不会自动上线。")
    _show_logs(r,unit,limit)


def execute(a):
    from . import training121
    if a.command=="engine-report":
        report=_read(a.input)
        describe(report,unit=a.unit,limit=a.limit)
        return report
    root=Path(a.root).expanduser() if a.root else batch.home()
    folder=root/"engine121"
    title=LABELS[a.command]
    training=None
    if a.command=="engine-evaluate":
        training=_read(a.input,True)
        seed=training["stop_seed"]+10000 if a.seed is None else a.seed
        squid,samples=training["squid"],training["samples"]
        params={}
        job=training121.evaluate
        prefix=(training,)
    else:
        seed,squid,samples=a.seed,a.squid,a.samples
        prefix=()
        params=dict(squid=squid,bb=a.bb,samples=samples,max_hands=a.max_hands)
        if a.command=="engine":
            params.update(recipe=a.recipe,seat=a.seat)
            job=training121.run
        else:
            job=training121.search
    run=a.command=="engine"
    hands=a.hands if a.hands is not None else 9 if run and not squid else 1
    batch.integer("种子",seed,0)
    batch.integer("手数或轮数",hands)
    from . import archive250
    config = dict(command=a.command,seed=seed,hands=hands,params=params,
                  training=training["digest"] if training else None,rules=training121._rules())
    fingerprint=batch._digest(config)
    checkpoint=folder/"checkpoints"/fingerprint
    stop=seed+hands*(1 if run else 3)
    print(f"{title} · 1 个座位用 base73 逐次求解，8 个座位用模拟陪练。种子 {seed} 至 {stop-1}。")
    if not run:
        print("最多三组对手，同牌比较根节点下注尺寸。搜索和留出均需每组至少 90 对。")
        if hands<90:
            print("本次仅限小样本试算，无法晋级。")
    if samples is None:
        print("自适应采样，逐次决策耗时不固定。鱿鱼按整轮统计，一轮可能包含多手。")
    else:
        print(f"固定采样 {samples}，仅核对流程，无法晋级。")
    print("同参数重跑会读取已完成的单手断点。若求解校验失败将停止。",flush=True)
    start=monotonic()
    done=Event()
    def elapsed():
        return f"{monotonic()-start:.1f} 秒"
    def progress(n,total):
        if n==1 or n==total or n%max(1,total//100)==0:
            print(f"已完成或读取 {n}/{total} 条对局记录，用时 {elapsed()}",flush=True)
    def heartbeat():
        while not done.wait(10):
            print(f"{title}进行中，累计用时 {elapsed()}",flush=True)
    thread=Thread(target=heartbeat,daemon=True)
    thread.start()
    try:
        with archive250.session(root,checkpoint,config,engine="training121",settings=vars(a)) as entry:
            report=job(*prefix,seed,hands,**params,progress=progress,
                       checkpoint=checkpoint,ledger=root/"holdout119")
            reports=folder/"reports"
            reports.mkdir(parents=True,exist_ok=True)
            stamp=datetime.now().strftime("%Y%m%d-%H%M%S")
            path=reports/f"{stamp}-{report['mode']}-{seed}-{uuid4().hex[:8]}.json"
            batch.publish(path,report)
            entry.finish("completed",dict(report_path=str(path)))
    except ValueError as e:
        if "overlap" in str(e):
            raise ValueError("种子区间冲突。正式引擎与轻量模拟共用登记簿，"
                             "请使用与既往训练和留出均不重叠的新区间。") from e
        if "Checkpoint" in str(e) or "simulator changed" in str(e):
            raise ValueError("断点、搜索报告或规则已变化，无法直接复用。请用新种子重新运行。") from e
        raise
    except RuntimeError as e:
        raise RuntimeError(f"正式求解停止，未替换为模拟策略。{e}") from e
    finally:
        done.set()
        thread.join()
    print(f"任务用时 {elapsed()}。报告已保存",path)
    describe(report)
    return report
