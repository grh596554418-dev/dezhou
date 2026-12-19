"""Sequential bounded-memory training at verified hand and round boundaries."""
from pathlib import Path
from time import monotonic
from uuid import uuid4
import json

from . import (archive123, batch115 as batch, drills254, dynamic167, dynamic252, engine121,
               random124, scenarios254, trace251, training121)


class _Goal(Exception):
    pass


class _Failed(Exception):
    pass


def options(mode,hands,rounds,scenario):
    if hands is not None and rounds is not None:
        raise ValueError("手数与轮数只选一项")
    if hands is not None:
        batch.integer("手数",hands)
    if rounds is not None:
        batch.integer("轮数",rounds)
        if mode in ("focused","random","normal"):
            raise ValueError("按轮数运行请使用鱿鱼模式")
        if mode=="dynamic" and scenario=="stall":
            raise ValueError("停滞专项无法完成结算轮数，请使用手数或时间")
    if mode=="focused" and scenario not in ("mixed",*scenarios254.SCENARIOS):
        raise ValueError("未知专项场景")
    if mode in ("normal","squid","random") and scenario!="mixed":
        raise ValueError("指定场景请使用专项或动态模式")
    if hands is None and rounds is None and mode not in ("focused","random"):
        return None
    return dict(hands=hands,rounds=rounds)


def recoverable(exc):
    # A corrupt archive, unsafe path or conflicting holdout reservation must stop the job.
    return (getattr(exc,"failed_hand257",False) or isinstance(exc,(_Failed,engine121.EngineError,ArithmeticError))
            or str(exc) in ("Joint range sampling budget exceeded","Could not draw a legal joint range",
                            "Unverified decision in randomized hand")
            or str(exc).startswith("Training decision replay failed:"))


def _unit(center,folder,index,seed,counters):
    cfg = center.config
    mode = cfg["mode"]
    if mode=="mixed":
        modes = ("dynamic","squid") if cfg["endurance"]["rounds"] else ("normal","dynamic","squid")
        mode = modes[index%len(modes)]
    bb,samples = cfg["bb"],cfg["samples"]
    chain = batch._digest([cfg,index,seed,mode])
    count = 0
    def record(compute,check):
        nonlocal chain,count
        path = folder/f"hand-{count:05d}.json"
        cached = path.exists()
        if not cached:
            if center.target257 and center.completed257>=center.target257:
                raise _Goal
            center.guard()
        with trace251.attempt(path,chain):
            if cached:
                entry = batch.read(path)
                if entry["identity"]!=chain:
                    raise ValueError("训练手牌断点不匹配")
                data = ({k:x for k,x in entry.items() if k!="identity"}
                        if mode in ("focused","random") else entry["data"])
                check(data)
            else:
                try:
                    data = json.loads(batch._json(compute()))
                    check(data)
                except (ValueError,ArithmeticError,RuntimeError,KeyError,IndexError,TypeError) as exc:
                    raise _Failed(f"{type(exc).__name__} {exc}") from exc
                batch.publish(path,dict(identity=chain,**data) if mode in ("focused","random")
                              else dict(identity=chain,data=data))
        chain = batch._digest([chain,data])
        count += 1
        if not cached:
            counters["hands"] += 1
            if not cfg["endurance"]["rounds"]:
                center.completed257 = counters["hands"]
            center.note(f"{mode} 已核验第 {counters['hands']} 手，已结算 {counters['rounds']} 轮")
        return data

    def checked(data):
        verdict = trace251.verify(data)
        if verdict["status"]!="verified":
            raise ValueError(verdict["reason"])

    if mode in ("focused","random"):
        row = scenarios254.generate(seed,index,bb=bb,scenario="random" if mode=="random" else cfg["scenario"])
        def scenario_check(data):
            drills254._check(data,cfg,index,row)
        record(lambda:drills254._solve(cfg,index,row),scenario_check)
        status = "completed"
    elif mode=="dynamic":
        def play(number,slots,state,button,*,engine,samples):
            def verify(data):
                dynamic252._check_hand(data,number,slots,state,button,engine,samples)
            game = record(lambda:dynamic167.simulate(number,slots,state,button,
                                                     engine=engine,samples=samples)[1],verify)
            after = state.after_hand([slots[s] for s in game["main_winners"]])
            return after,game
        scenario = cfg["scenario"]
        if scenario=="mixed":
            scenario = dynamic167.MODES[index%len(dynamic167.MODES)]
        round_data = dynamic167.episode(2*seed,scenario,bb=bb,engine=True,limit=cfg["max_hands"],
                                        samples=samples,_play252=play,_retain=False)
        status = round_data["status"]
    else:
        table = random124.layout(seed,bb)
        c = dict(table,bb=bb,seed=seed,stream=seed,samples=samples,recipe="baseline")
        owners = () if mode=="squid" else None
        status = "limit"
        for i in range(cfg["max_hands"]):
            game = record(lambda:random124._game(c,i,owners),checked)
            if game["transfers"] is not None:
                status = "settled" if mode=="squid" else "completed"
                break
            owners = tuple(game["after"])
    return dict(status=status,mode=mode,hands=count,chain=chain)


def _summary(center,counters,complete):
    resources = center.resource_status()
    body = (f"# 离线连续训练 · {center.config['mode']}\n\n{center.status}。"
            f"累计核验 {counters['hands']} 手，结算 {counters['rounds']} 轮，"
            f"停滞或到达每轮上限 {counters['incomplete']} 轮，隔离异常 {counters['failed']} 次。\n"
            "单手按已核验断点统计，轮次仅计完整结算。不计入正式收益，不更新面板策略。\n"
            +resources["text"])
    path = center.folder/f"summary-{uuid4().hex}.md"
    result = dict(center.config,**counters,actual_hands=counters["hands"],cycles=center.cycles,
                  complete=complete,status=center.status,stage=center.stage,seconds=center.seconds,
                  elapsed=monotonic()-center.start,directory=str(center.folder),summary=str(path),
                  workers=1,resources=resources,text257=body,tracks={})
    batch.publish(path.with_suffix(".json"),result)
    with path.open("x",encoding="utf-8-sig") as f:
        f.write(body)
    return result


def run(center,session,once):
    from .train135 import _Pause
    cfg = center.config
    goals = cfg["endurance"]
    center.target257 = goals["hands"] or goals["rounds"]
    counters = dict(hands=0,rounds=0,failed=0,incomplete=0)
    root = center.folder
    units = sum(1 for _ in root.glob("unit-*/result.json"))
    def credit(row):
        if row["status"]=="failed":
            counters["failed"] += 1
        else:
            center.cycles += 1
            counters["rounds"] += int(row["status"]=="settled")
            counters["incomplete"] += int(row["status"] in ("limit","stalled"))
    for i in range(units):
        folder = root/f"unit-{i:09d}"
        row = batch.read(folder/"result.json")
        if row["index"]!=i or row["hands"]!=sum(1 for _ in folder.glob("hand-*.json")):
            raise ValueError("训练断点编号或已处理手数不一致")
        counters["hands"] += row["hands"]
        credit(row)
    pending = root/f"unit-{units:09d}"
    prior = sum(1 for _ in pending.glob("hand-*.json"))
    counters["hands"] += prior
    center.completed257 = counters["rounds" if goals["rounds"] else "hands"]
    center.budget.begin(center.completed257)
    errors = stalled = 0
    status = "completed"
    try:
        while True:
            if center.target257 and center.completed257>=center.target257 and not prior:
                break
            center.guard()
            folder = root/f"unit-{units:09d}"
            folder.mkdir(exist_ok=True)
            # Reserve contiguous blocks up front, never rescanning the ledger per hand.
            start = center.allocate(root/f"seeds-{units//64:09d}.json",64)
            seed = start+units%64
            try:
                row = _unit(center,folder,units,seed,counters)
                errors = 0
            except Exception as exc:
                if not recoverable(exc):
                    raise
                row = dict(status="failed",error=type(exc).__name__,message=str(exc),
                           hands=sum(1 for _ in folder.glob("hand-*.json")))
                errors += 1
            prior = 0
            row.update(index=units,seed=seed)
            batch.publish(folder/"result.json",row)
            credit(row)
            units += 1
            if goals["rounds"]:
                center.completed257 = counters["rounds"]
                stalled = stalled+1 if row["status"]!="settled" else 0
            session.sync(folder)
            if row["status"]=="failed":
                center.note(f"已隔离异常，种子 {seed}。{row['message']}")
            if errors>=5 or stalled>=20:
                center.status = "连续异常或长期无法结算，已暂停"
                status = "failed"
                break
            if once and row["status"]!="failed" and not center.target257:
                break
    except _Goal:
        pass
    except (_Pause,TimeoutError):
        center.status = center.budget.reason or ("收到停止文件" if center.stop.exists() else "已到时间预算")
        status = "stopped" if center.stop.exists() else "paused"
    except KeyboardInterrupt:
        center.status = "用户中断"
        status = "interrupted"
    if status=="completed":
        center.status = "已完成"
    final = _summary(center,counters,status=="completed")
    session.finish(status,final)
    return final
