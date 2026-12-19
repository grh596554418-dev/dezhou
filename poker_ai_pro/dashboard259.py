"""Training launcher and report integration, deliberately outside the solver fingerprint."""
import json
from pathlib import Path
from time import time_ns

from . import archive123, archive250, batch115 as batch


LABELS=("智能综合训练（推荐）","普通局训练","经典鱿鱼训练","动态经典鱿鱼训练","真实对手画像训练",
        "翻前专项训练","翻后专项训练","全下专项训练","鱿鱼争夺专项训练","策略漏洞专项复测",
        "新旧策略对照测试","继续上次训练","查看训练进度","查看历史训练报告","训练资源设置")
DEFAULTS=dict(workers=1,cpu_percent=100,min_free_mb=512,max_memory_mb=None)
STATUS=dict(completed="已完成",paused="已暂停",interrupted="已中断",stopped="已停止",running="运行中",failed="失败")


def history_report(path,output=None):
    from . import report259
    result=report259.run(Path(path).expanduser(),output=output)
    print("中文报告",result["markdown"])
    print("数据报告",result["json"])
    return result


def after_run(root,folder,engine,summary):
    source=folder
    if engine=="scan256":
        if not summary.get("report_path"):
            return
        source=Path(summary["report_path"])
    report=history_report(source,root/"reports259")
    return {k:str(report[k]) for k in ("markdown","json")}


def _settings(root):
    path=max((root/"dashboard259").glob("resources-*.json"),default=None)
    if path is None:
        return {}
    cfg=batch.read(path)
    if set(cfg)!=set(DEFAULTS):
        raise ValueError("资源设置字段不完整")
    return cfg


def apply_settings(parsed,args):
    flags={token.split("=",1)[0] for token in args}
    for name,value in _settings(archive123._root(parsed.root)).items():
        if "--"+name.replace("_","-") not in flags:
            setattr(parsed,name,value)


def resources(root):
    from .resource257 import Budget
    cfg=_settings(root) or DEFAULTS.copy()
    print("只控制训练任务。检测到面板后降至单进程，单核平均目标最高 30%。")
    for key,label in (("workers","并发进程数 1 或 2"),("cpu_percent","每进程单核平均目标 1～100%"),
                      ("min_free_mb","磁盘保留 MB"),("max_memory_mb","每进程工作集上限 MB，0 只监测")):
        text=input(f"{label} [{cfg[key] or 0}] > ").strip()
        if text:
            cfg[key]=None if key=="max_memory_mb" and text=="0" else int(text)
    batch.integer("并发",cfg["workers"],1,2)
    Budget(root,0,**cfg)
    folder=root/"dashboard259"
    folder.mkdir(exist_ok=True,parents=True)
    batch.publish(folder/f"resources-{time_ns()}.json",cfg)
    print("资源设置已保存，下次训练或续跑生效。命令行显式参数优先。")


def remember_db(root,db):
    if db is None or db=="auto":
        return
    path=Path(db).expanduser().resolve(strict=True)
    if path.is_file():
        folder=archive123._root(root)/"dashboard259"
        folder.mkdir(exist_ok=True,parents=True)
        link=folder/("db-"+batch._digest(str(path))+".json")
        if not link.exists():
            batch.publish(link,str(path))


def _last(root):
    if not (root/archive250.DATABASE).is_file():
        print("尚无训练记录。")
        return None
    # Catalog reconciles a killed process using its OS lock before reporting status.
    archive250.catalog(root,1)
    with archive250.database(root) as db:
        row=db.execute("SELECT * FROM sessions WHERE engine='train135' ORDER BY id DESC LIMIT 1").fetchone()
    if not row:
        print("尚无训练中心记录。")
        return None
    item=dict(row)
    for key in ("config","settings","outcome"):
        item[key]=json.loads(item[key] or "{}")
    folder=(root/item["folder"]).resolve()
    if not folder.is_relative_to(root/"center135") or not folder.is_dir():
        raise ValueError("上次训练目录不可用")
    item["directory"]=folder
    return item


def progress(root):
    item=_last(root)
    if not item:
        return
    cfg=item["config"]
    print("任务",item["id"],cfg["mode"],STATUS.get(item["status"],item["status"]),item["started"])
    print("训练目录",item["directory"])
    path=item["directory"]/"progress.log"
    if path.is_file():
        with path.open("rb") as stream:
            stream.seek(max(0,path.stat().st_size-16384))
            print("\n".join(stream.read().decode("utf8","replace").splitlines()[-5:]))
    outcome=item["outcome"]
    if outcome.get("status"):
        print("上次状态",outcome["status"],"记录手数",outcome.get("actual_hands","未知"))
    if outcome.get("report259"):
        print("查看报告",outcome["report259"]["markdown"])
    return item


def resume(root):
    from . import train135,training121
    row=_last(root)
    if not row:
        return
    if row["status"] in ("completed","running"):
        print("上次任务"+STATUS[row["status"]]+"，不重复启动。")
        return
    cfg,settings=row["config"],row["settings"]
    if (cfg["rules"]!=training121._rules() or batch.read(row["directory"]/"config.json")!=cfg
            or row["directory"].name!=batch._digest(cfg)[:16]):
        raise ValueError("引擎或任务配置已变化，保留原断点。可查看历史训练报告。")
    db=None
    if cfg.get("source"):
        link=root/"dashboard259"/("db-"+cfg["source"]+".json")
        db=Path(batch.read(link)) if link.exists() else train135.history()
        if not db or batch._digest(str(db.resolve(strict=True)))!=cfg["source"]:
            raise ValueError("无法定位原历史库，已保留断点")
    options={k:cfg[k] for k in ("mode","samples","bb","pairs","max_hands","scenario","dynamic_rounds") if k in cfg}
    options.update(cfg.get("endurance",{}))
    options.update({k:settings[k] for k in ("seconds","once",*DEFAULTS) if k in settings})
    options.update(_settings(root))
    if (root/"center135"/"STOP").exists():
        archive250.control(root,"continue")
    return train135.run(root=root,db=db,progress=lambda x:print(x,flush=True),**options)


def browse(root):
    paths=[]
    for pattern in ("reports259/**/*.md","center135/*/summary-*.md","comparisons258/*/report.md"):
        paths.extend(p for p in root.glob(pattern) if p.resolve().is_relative_to(root))
    paths=sorted(paths,key=lambda p:p.stat().st_mtime_ns,reverse=True)[:30]
    for i,path in enumerate(paths,1):
        print(i,path.relative_to(root))
    if not paths:
        print("没有现成报告，可输入历史训练目录生成。")
    raw=input("选择报告编号，或输入历史训练目录，回车返回 > ").strip().strip('"')
    if not raw:
        return
    if raw.isdigit() and 1<=int(raw)<=len(paths):
        path=paths[int(raw)-1]
    else:
        path=Path(history_report(raw,root/"reports259")["markdown"])
    print(path.read_text(encoding="utf-8-sig"))


def _training(choice,root):
    from . import scenarios254 as scenarios,train135
    modes={1:"mixed",2:"normal",3:"squid",4:"dynamic"}
    mode=modes.get(choice,"focused")
    argv=["train","--root",str(root)]
    if choice==5:
        path=train135.history()
        if not path:
            raise ValueError("没有可用的项目历史库。可用 train --mode squid --db 文件路径 指定只读历史库。")
        game=input("1 经典鱿鱼  2 普通局 [1] > ").strip() or "1"
        mode={"1":"squid","2":"normal"}[game]
        print("只使用通过筛查的匿名训练画像。样本不足时使用保守模型，报告列出实际样本。")
        argv+=["--db",str(path)]
    if choice in (6,7):
        names=scenarios.PRE if choice==6 else (*scenarios.POTS,*scenarios.TEXTURES,*scenarios.STRENGTH,*scenarios.RIVER)
        print("  ".join(f"{i} {name}" for i,name in enumerate(names,1)))
        number=int(input("选择专项编号 [1] > ").strip() or "1")
        batch.integer("专项编号",number,1,len(names))
        argv+=["--scenario",names[number-1]]
    if choice in (8,9):
        argv+=["--scenario","vs_all_in" if choice==8 else "contest"]
    argv+=["--mode",mode]
    if choice==5:
        raw=input("训练时长（小时）[0.25] > ").strip() or "0.25"
        argv+=["--hours",str(float(raw))]
    else:
        raw=input("输入小时数，或指定目标如 10手、3轮（鱿鱼局）[0.25] > ").strip() or "0.25"
        if raw[-1] in "手轮":
            argv+=["--hands" if raw[-1]=="手" else "--rounds",str(int(raw[:-1]))]
        else:
            argv+=["--hours",str(float(raw))]
    return argv


def menu(root=None):
    from . import compare258,console120,scan256
    root=archive123._root(root)
    while True:
        print("\nPoker AI Pro · 离线训练中心",root)
        for i,name in enumerate(LABELS,1):
            print(f"{i:>2}  {name}")
        print(" 0  退出      M  原版工具菜单")
        choice=input("选择编号 > ").strip().lower()
        if choice=="0":
            return 0
        try:
            if choice=="m":
                console120._menu()
                continue
            number=int(choice)
            batch.integer("菜单编号",number,1,15)
            if number>=12:
                {12:resume,13:progress,14:browse,15:resources}[number](root)
                continue
            if number<=9:
                argv=_training(number,root)
            else:
                argv=(scan256 if number==10 else compare258).prompt(str(number))+["--root",str(root)]
            parsed=console120.parser().parse_args(argv)
            if parsed.command=="train":
                apply_settings(parsed,argv)
            console120.execute(parsed)
        except (KeyboardInterrupt,SystemExit):
            print("已返回菜单。完整断点保留。")
        except (OSError,ValueError,RuntimeError,ArithmeticError,KeyError,TypeError) as exc:
            print("本次操作未完成",exc)
