"""Read-only verification of dynamic167 training and holdout logs.

Re-deal each hand and replay the recorded actions through the cash ledger.
Audit the engine action trace and its input binding, without re-solving EV.
"""
import argparse
from dataclasses import asdict
from pathlib import Path
from random import Random

from . import base73, batch115, dynamic167, engine121, hand112
from .round162 import Round, RULE_ID
from .seat_rules import CLOCKWISE_SEATS, rotate_after


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _equal(a, b, reason):
    _check(batch115._json(a)==batch115._json(b),reason)


def _replay(row, seed, slots, button, state, engine, stats):
    deal = dynamic167._deal(seed, slots, button, state.bb)
    _equal({k:row[k] for k in ("seed","button","seats","state","remaining","total","hero","forced")},
           dict(seed=seed,button=button,seats=slots,state=state.as_dict(),remaining=state.remaining,
                total=state.total,hero=deal.holes[0],forced=deal.forced),"手牌、座次、前注或持鱼状态不符")
    actions, notes = row["actions"], row["engine"]
    _check(type(actions) is list and type(notes) is list,"动作格式错误")
    _check((row["policies"]["1"]=="engine")==engine,"本方策略模式不符")
    count = 0

    def choose(v):
        nonlocal count
        i = len(v.history)
        e = actions[i]
        move = [e["kind"],e["target"]]
        if v.seat==1:
            stats["hero_actions"] += 1
            stats["all_in"] += int(e["kind"]=="ALL_IN")
            if engine:
                note = notes[count]
                count += 1
                raw = engine121.snapshot(v,dynamic=(state,slots))["input_snapshot"]
                _equal([note[k] for k in ("index","move","verified","street","seed","input_sha256")],
                       [i,move,"verified",v.street,seed+i,base73.digest(raw)],"引擎记录与实际动作或输入不一致")
                _check(any(o["action"]==move[0] and (move[0]=="FOLD" or o["target"]==move[1])
                           for o in note["options"]),"动作不在候选中")
        return move

    result = hand112._play(deal,choose,tuple(sorted(slots)),None)
    _check(len(notes)==count,"引擎动作记录数量不符")
    _equal([asdict(e) for e in result.events],actions,"逐街动作不符")
    _equal([result.board,result.main_winners,result.rake,result.net],
           [row[k] for k in ("board","main_winners","rake","net")],"公共牌、赢家或手牌收支不符")
    _check(sum(result.net.values())+result.rake==0,"单手资金不守恒")
    after = state.after_hand([slots[s] for s in result.main_winners])
    _equal(sorted(after.holders-state.holders),row["awards"],"发鱼记录与主池结果不符")
    stats["hands"] += 1
    stats["rake"] += result.rake
    stats["hero_chips"] += result.net[1]
    stats["engine_actions"] += count
    return after


def _episode(unit, cfg, seed, mode, stats):
    _equal([unit["seed"],unit["mode"]],[seed,mode],"训练与留出种子或模式不符")
    rng = Random(f"episode167/{seed}")
    n = {"short":rng.randint(6,8),"join":7,"tail":rng.randint(6,9)}.get(mode,9)
    slots = {i:f"{seed}/P{i}" for i in range(1,n+1)}
    away = [f"{seed}/left{i}" for i in range(rng.randint(1,3))] if mode=="high" else []
    held = away.copy()
    if mode in ("return","replace"):
        held.append(slots[2])
    if mode=="tail":
        held.extend(slots[i] for i in range(2,n+1-rng.randint(1,2)))
    state = Round([*slots.values(),*away],held,away,cfg["bb"])
    _equal(state.as_dict(),unit["first"],"起始鱿鱼状态不符")
    button = rng.choice(tuple(slots))
    played = 0
    for i in range(cfg["limit"]):
        if mode=="join" and i in (1,2):
            slots[7+i] = f"{seed}/P{7+i}"
        if mode=="replace" and i==1:
            slots[2] = f"{seed}/P10"
        if mode=="return" and i in (1,2):
            if i==1:
                del slots[2]
            else:
                slots[2] = f"{seed}/P2"
        if mode in ("away","stall") and i==1:
            eligible = [s for s,p in slots.items() if s!=1 and p not in state.holders]
            for s in rng.sample(eligible,1 if mode=="away" else 2):
                del slots[s]
        if i:
            state = state.lineup(slots.values())
            button = next(s for s in rotate_after(CLOCKWISE_SEATS,button) if s in slots)
        if state.complete or state.blocked and (cfg["engine"] or state.remaining==1):
            break
        _check(i<len(unit["hands"]),f"缺少第 {i+1} 手")
        state = _replay(unit["hands"][i],seed*10000+i,slots,button,state,cfg["engine"],stats)
        played += 1
        if state.complete:
            break
    _check(played==len(unit["hands"]),"轮次手数不符")
    status = "settled" if state.complete else "stalled" if state.blocked else "limit"
    _equal([unit[k] for k in ("last","status","loser","transfers")],
           [state.as_dict(),status,state.loser,state.transfers],"轮末状态或赔付不符")
    stats[status] += 1
    if state.complete:
        _check(sum(unit["transfers"].values())==0,"鱿鱼赔付不守恒")
        stats["hero_squid"] += unit["transfers"][f"{seed}/P1"]


def audit(directory):
    root = Path(directory)
    cfg = batch115.read(root/"settings.json")
    report = batch115.read(root/"report.json")
    _equal(cfg,report["settings"],"训练配置与报告不符")
    _check(cfg["rule"]==RULE_ID and cfg["mode"] in ("mixed",*dynamic167.MODES)
           and type(cfg["engine"]) is bool and cfg["bb"] in (4,6),"不支持的训练规则")
    for k,lo,hi in (("seed",0,None),("rounds",1,100000),("limit",1,10000),("samples",1,30000)):
        batch115.integer(k,cfg[k],lo,hi)
    out = {}
    for parity,group in enumerate(("train","holdout")):
        count = cfg["rounds"] if not parity else (cfg["rounds"]+3)//4
        folder = root/group
        _check(not folder.is_symlink() and len(list(folder.glob("*.json")))==count,
               f"{group} 日志数量或目录错误")
        stats = dict(rounds=count,hands=0,settled=0,stalled=0,limit=0,engine_actions=0,
                     hero_chips=0,hero_squid=0,rake=0,hero_actions=0,all_in=0)
        for i in range(count):
            mode = dynamic167.MODES[i%len(dynamic167.MODES)] if cfg["mode"]=="mixed" else cfg["mode"]
            seed = 2*(cfg["seed"]+i)+parity
            try:
                unit = batch115.read(folder/f"{i:06}.json")
                _episode(unit,cfg,seed,mode,stats)
            except (ValueError,KeyError,TypeError,IndexError,ArithmeticError,OSError) as exc:
                raise ValueError(f"{group} 第 {i+1} 轮校验失败，{exc}") from exc
        total = {k:v for k,v in stats.items() if k not in ("hero_actions","all_in")}
        _equal(total,report["streams"][group],f"{group} 汇总与流水不符")
        out[group] = stats
    return out


def main(argv=None):
    cli = argparse.ArgumentParser(description="逐手复核动态鱿鱼训练报告")
    cli.add_argument("directory",type=Path)
    args = cli.parse_args(argv)
    try:
        streams = audit(args.directory)
    except (ValueError,KeyError,TypeError,IndexError,ArithmeticError,OSError) as exc:
        cli.error(f"未通过核验，{exc}")
    for phase,label in (("train","训练"),("holdout","独立留出")):
        s = streams[phase]
        n = s["hero_actions"]
        pct = f"{s['all_in']/n:.1%}" if n else "无动作"
        print(f"{label}核验通过，{s['rounds']} 轮 {s['hands']} 手，结算 {s['settled']}，"
              f"停滞 {s['stalled']}，截断 {s['limit']}。本方动作 {n} 次，"
              f"引擎执行 {s['engine_actions']} 次，ALL_IN {s['all_in']} 次（{pct}）。")
        print(f"全桌抽水 {s['rake']}，本方牌局净筹码 {s['hero_chips']:+}，"
              f"本方已结算鱿鱼净筹码 {s['hero_squid']:+}。")
    print("只核对记录和结算，不重新求解。低采样仅用于功能测试，不能证明实战收益，不会自动修改策略。")


if __name__=="__main__":
    main()
