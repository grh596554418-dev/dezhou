"""Windows-safe, deterministic simulation batches. No application database access."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing as mp
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def home():
    return Path.home() / "PokerAIPro-SelfPlay"


def _json(obj):
    return json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(",",":"))


def _digest(obj):
    return sha256(_json(obj).encode()).hexdigest()


def publish(path, data):
    """Only publish a complete file, never replace a destination, even on races."""
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent,prefix=".partial-",delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(_json(dict(data=data,sha256=_digest(data))).encode())
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        if os.name=="nt":
            os.rename(temp,path)  # Windows fails if an existing file is present.
        else:
            os.link(temp,path)
    finally:
        temp.unlink(missing_ok=True)


def read(path):
    path=Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("缺少有效训练文件 "+str(path))
    msg=json.loads(path.read_text(encoding="utf8"))
    if not isinstance(msg,dict) or "data" not in msg or msg.get("sha256")!=_digest(msg["data"]):
        raise ValueError("训练文件校验失败 "+str(path))
    return msg["data"]


def integer(name,value,minimum=1,maximum=None):
    if type(value)!=int or value<minimum or (maximum is not None and value>maximum):
        raise ValueError(f"{name} 数值不合法")
    return value


def configuration(seed,hands,squid,styles,bb,stacks,max_hands,batch_size):
    from . import bots113,table111,hand112,round114
    from .bots113 import make_bot
    integer("种子",seed,0)
    integer("手数或轮数",hands)
    integer("批次大小",batch_size)
    integer("鱿鱼轮上限",max_hands)
    if type(squid)!=bool or type(bb)!=int or bb not in (4,6):
        raise ValueError("请指定普通或鱿鱼模式及 4/6 大盲")
    if styles is None:
        styles=["balanced"]*9
    if isinstance(styles,dict) and set(styles)==set(range(1,10)) and all(type(s)==int for s in styles):
        styles=[styles[s] for s in range(1,10)]
    if not isinstance(styles,(tuple,list)) or len(styles)!=9:
        raise ValueError("需要 9 个座位的策略")
    for spec in styles:
        if isinstance(spec,str):
            make_bot(spec)
        elif isinstance(spec,dict) and isinstance(spec.get("style"),str):
            if not set(spec)<={"style","tightness","aggression","bluff","trap","size","shove_bb","pursuit"}:
                raise ValueError("不支持的策略参数")
            make_bot(**spec)
        else:
            raise ValueError("策略必须为预设名或参数字典")
    if stacks is not None:
        if not isinstance(stacks,dict) or set(stacks)!=set(range(1,10)) or any(type(s)!=int for s in stacks):
            raise ValueError("筹码应覆盖 1 至 9 号位")
        stacks=[integer("初始筹码",stacks[s],bb+bb//2) for s in range(1,10)]
    rules=_digest([Path(module.__file__).read_text(encoding="utf8")
                   for module in (table111,hand112,bots113,round114)])
    options=dict(bb=bb,stacks=stacks,max_hands=max_hands)
    return json.loads(_json(dict(schema=115,rules=rules,seed=seed,hands=hands,squid=squid,
                                 styles=styles,options=options,batch_size=batch_size)))


def _stacks(config):
    chips=config["options"]["stacks"]
    return dict(enumerate(chips,1)) if chips is not None else None


def _validate(config):
    opt=config["options"]
    checked=configuration(config["seed"],config["hands"],config["squid"],config["styles"],
                          opt["bb"],_stacks(config),opt["max_hands"],config["batch_size"])
    if _json(checked)!=_json(config):
        raise ValueError("不兼容的训练配置")


def _inputs(c,index):
    opt=c["options"]
    return c["seed"]+index,dict(button=1+(-index)%9,bb=opt["bb"],stacks=_stacks(c))


def play(c,index,styles):
    seed,options=_inputs(c,index)
    if c["squid"]:
        from .round114 import play_round
        return play_round(seed,styles,max_hands=c["options"]["max_hands"],**options)
    from .bots113 import play_hand
    return play_hand(seed,styles,**options)


def _batch(job):
    c,start,stop=job
    net=[0]*9
    rake=hands=incomplete=0
    for index in range(start,stop):
        result=play(c,index,c["styles"])
        hands+=result.hands if c["squid"] else 1
        if c["squid"] and not result.complete:
            incomplete+=1
        for i in range(9):
            net[i]+=result.net[i+1]
        rake+=result.rake
    if sum(net)+rake:
        raise ArithmeticError("筹码不守恒")
    return dict(start=start,stop=stop,net=net,rake=rake,hands=hands,incomplete=incomplete,
                config_sha256=_digest(c))


def ordered(function,jobs,workers):
    """Bound the queue, consume in index order and cancel pending work on interruption."""
    integer("进程数",workers,1,61)
    if workers==1:
        yield from map(function,jobs)
        return
    from collections import deque
    pending=deque()
    pool=ProcessPoolExecutor(workers,mp_context=mp.get_context("spawn"))
    try:
        for job in jobs:
            pending.append(pool.submit(function,job))
            if len(pending)>=2*workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()
    finally:
        pool.shutdown(wait=True,cancel_futures=True)


def _folder(c,root):
    return (Path(root) if root is not None else home()/"runs")/("run-"+_digest(c))


def run(seed,hands,*,squid=False,styles=None,workers=2,root=None,resume=False,
        batch_size=32,progress=None,bb=6,stacks=None,max_hands=128):
    """Progress callback receives (completed_units,total_units). Same config can resume."""
    integer("进程数",workers,1,61)
    c=configuration(seed,hands,squid,styles,bb,stacks,max_hands,batch_size)
    directory=_folder(c,root)
    manifest=directory/"manifest.json"
    if resume:
        if directory.is_symlink() or read(manifest)!=c:
            raise ValueError("续跑配置不一致")
    else:
        directory.mkdir(parents=True,exist_ok=False)
        publish(manifest,c)
    summary=dict(directory=str(directory.resolve()),config=c,units=0,hands=0,
                 net=[0]*9,rake=0,incomplete=0)
    def add(row):
        start=summary["units"]
        stop=min(start+batch_size,hands)
        if (row["config_sha256"]!=_digest(c) or row["start"]!=start or row["stop"]!=stop
                or len(row["net"])!=9 or sum(row["net"])+row["rake"]!=0
                or not 0<=row["incomplete"]<=stop-start or row["hands"]<stop-start):
            raise ValueError("断点记录与本次对局不符")
        summary["units"]=stop
        for k in ("rake","hands","incomplete"):
            summary[k]+=row[k]
        summary["net"]=[a+b for a,b in zip(summary["net"],row["net"])]
        if progress:
            progress(stop,hands)
    def part(i):
        return directory/f"chunk-{i:012d}.json"
    if resume:
        while summary["units"]<hands and part(summary["units"]).exists():
            add(read(part(summary["units"])))
    if summary["units"]<hands:
        jobs=((c,i,min(i+batch_size,hands)) for i in range(summary["units"],hands,batch_size))
        for row in ordered(_batch,jobs,workers):
            publish(part(row["start"]),row)
            add(row)
    result=directory/"report.json"
    if not result.exists():
        publish(result,summary)
    elif read(result)!=summary:
        raise ValueError("汇总与断点不一致")
    return summary


def resume_run(directory,*,workers=2,progress=None):
    directory=Path(directory)
    c=read(directory/"manifest.json")
    _validate(c)
    if directory!=_folder(c,directory.parent):
        raise ValueError("目录与训练配置不符")
    return run(c["seed"],c["hands"],squid=c["squid"],styles=c["styles"],workers=workers,
               root=directory.parent,resume=True,batch_size=c["batch_size"],progress=progress,
               bb=c["options"]["bb"],stacks=_stacks(c),max_hands=c["options"]["max_hands"])


def replay(report):
    """Reconstruct the recorded deals, including truncated rounds without a squid award."""
    from .table111 import deal
    from .round114 import iter_round
    c=report["config"]
    _validate(c)
    styles=c["styles"]
    for index in range(report["units"]):
        seed,opt=_inputs(c,index)
        if c["squid"]:
            for item in iter_round(seed,styles,max_hands=c["options"]["max_hands"],**opt):
                yield deal(seed,item.hand,button=item.button,bb=opt["bb"]),item.result,styles
        else:
            yield deal(seed,button=opt["button"],bb=opt["bb"]),play(c,index,styles),styles


def main(argv=None):
    parser=argparse.ArgumentParser(description="离线批量对弈。鱿鱼按轮计，普通局按手计。")
    parser.add_argument("--seed",type=int,default=115,help="起始种子")
    parser.add_argument("--hands",type=int,default=100,help="手数或轮数")
    parser.add_argument("--workers",type=int,default=2,help="进程数")
    parser.add_argument("--bb",type=int,choices=(4,6),default=6,help="大盲")
    parser.add_argument("--squid",action="store_true",help="经典鱿鱼")
    parser.add_argument("--resume",action="store_true",help="按相同配置续跑")
    args=parser.parse_args(argv)
    try:
        row=run(**vars(args),progress=lambda n,t:print(f"完成 {n}/{t}",flush=True))
    except (OSError,ValueError) as e:
        parser.error(str(e))
    print(f"共 {row['hands']} 手，未完成轮数 {row['incomplete']}，报告路径 {row['directory']}")
    return row


if __name__=="__main__":
    mp.freeze_support()
    main()
