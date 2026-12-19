"""Dynamic squid self-play. Each segment has separate training and holdout streams.

Ordinary pots use the same street and settlement code as the nine-player game.
Each hand resets stacks to 100 BB. Synthetic late starts are marked explicitly.
No session database, no opponent private cards at the policy boundary, no deployment.
"""
import argparse
from dataclasses import asdict
from pathlib import Path
from random import Random
from time import perf_counter_ns
from types import SimpleNamespace
from uuid import uuid4

from . import batch115, bots113, hand112, trace251
from .g54.poker_math.cards import DECK
from .live_panel_version import LIVE_PANEL_VERSION
from .round162 import Round, RULE_ID
from .seat_rules import CLOCKWISE_SEATS, blind_seats, positions_by_seat, rotate_after

MODES = ("short", "join", "replace", "return", "away", "stall", "high", "tail", "full")


def _deal(seed, slots, button, bb):
    sb, big = blind_seats(button, slots)
    seats = [s for s in rotate_after(CLOCKWISE_SEATS, button) if s in slots]
    n = len(seats)
    table = positions_by_seat(button, slots)
    deck = list(DECK)
    Random(f"deal167:{seed}").shuffle(deck)
    holes = [None]*9
    for i, seat in enumerate(seats):
        holes[seat-1] = (deck[i], deck[i+n])
    rest = deck[2*n:]
    board = tuple(rest[1:4]+[rest[5],rest[7]])
    ante = bb//2
    forced = tuple(0 if s not in slots else ante + (ante if s==sb else bb if s==big else 0)
                   for s in range(1,10))
    return SimpleNamespace(holes=tuple(holes), board=board, positions=tuple(table.get(s) for s in range(1,10)),
                           forced=forced, sb_seat=sb, bb_seat=big, button=button, ante=ante, bb=bb)


def _engine(view, state, slots, seed, samples, *, resample=True,entry251=None):
    from . import base73, engine121, verify81
    from .offline_review.unified69 import estimate
    from .sampling170 import review
    record = engine121.snapshot(view, dynamic=(state,slots))
    raw = record["input_snapshot"]
    if entry251 is not None:
        entry251.update(input_snapshot=raw,input_sha256=base73.digest(raw))

    def verified(q):
        check = verify81.verify(q, require_baseline=True, snapshot=raw)
        if (check["status"] != "verified" or q["baseline"].get("level") != "B" or
                q["baseline"].get("input_sha256") != base73.digest(raw)):
            raise engine121.EngineError("未通过正式引擎审核 " + check["reason"])
        decision = estimate(q, lambda _: "", require_verified=True, snapshot=raw)
        if decision["status"] != "ready" or not decision.get("actions"):
            raise engine121.EngineError("面板未提供已核实动作")
        lead = decision["actions"][0]
        action = hand112._decision(view, (lead["action"],0 if lead["action"]=="FOLD" else lead["target"]))
        return decision, action

    options = (dict(seed=seed) if samples is None else
               dict(samples=samples, seed=seed, refine=False, sampling_risk=False))
    q, decision, action, review_log = review(view, record, options, verified, resample=resample)
    fields = ("action","target","total_ev","chip_ev","squid_ev","policy_weight","stress_min","mc95")
    return action, dict(index=len(view.history), street=view.street, seed=seed,
                        method=q["baseline"]["method"],confidence=decision.get("confidence"),
                        selection_basis=trace251.basis(q["baseline"]["method"]),
                        sampling_overlap=decision.get("sampling_overlap"),
                        scenario_sensitive=decision.get("scenario_sensitive"),
                        input_sha256=base73.digest(raw), verified=decision["verify81"]["status"], sampling170=review_log,
                        samples=q.get("samples"), move=action,
                        jam173=decision.get("ev95",{}).get("jam173"),
                        options=[{k:r[k] for k in fields if k in r} for r in q["actions"]])


def simulate(seed, slots, state, button, *, engine=False, samples=24):
    """Play a real hand, from forced bets to a main-pot award."""
    if not 6<=len(slots)<=9 or len(slots)!=len(state.seated) or set(slots.values())!=state.seated:
        raise ValueError("Invalid self-play lineup")
    if state.complete or 1 not in slots:
        raise ValueError("Invalid round or missing hero")
    if engine and state.blocked:
        raise ValueError("停滞轮不能用引擎综合估值")
    deal = _deal(seed, slots, button, state.bb)
    held = {s for s,p in slots.items() if p in state.holders}
    styles = tuple(bots113.STYLES)
    recipes = {s:Random("style167/"+p).choice(styles) for s,p in slots.items()}
    bots = {s:bots113.make_bot(style, seed=seed, holders=held, open_players=state.remaining+1)
            for s,style in recipes.items()}
    log = []
    def choose(v):
        if engine and v.seat == 1:
            started = perf_counter_ns()
            entry = dict(trace251.facts(v,recipes),seed=seed+len(v.history),hand_seed=seed,
                         status="blocked",requested_samples=samples)
            try:
                action,note = _engine(v,state,slots,entry["seed"],samples,entry251=entry)
                entry.update(note,status="ready",verification=note["verified"])
                log.append(entry)
                return action
            finally:
                trace251.elapsed(entry,started)
        return bots[v.seat](v)

    result = hand112._play(deal,choose,tuple(sorted(slots)),None,
                           evidence251=True,dynamic251=(seed,state,slots))
    current = state.after_hand([slots[s] for s in result.main_winners])
    row = dict(seed=seed, button=button, seats=slots.copy(), state=state.as_dict(),engine_seat251=1 if engine else None,
               remaining=state.remaining, total=state.total, engine=log,evidence251=result.evidence251,
               policies={**recipes,1:"engine" if engine else recipes[1]},
               main_winners=result.main_winners, rake=result.rake, board=result.board,
               hero=deal.holes[0], forced=deal.forced, net=result.net,
               actions=[asdict(e) for e in result.events], awards=sorted(current.holders-state.holders))
    return current, row


def episode(seed, mode, *, bb=6, limit=64, engine=False, samples=24, _play252=None, _retain=True):
    """Play until settlement, confirmed stall or the declared hand limit."""
    if (mode not in MODES or type(seed) is not int or bb not in (4,6) or
            type(limit) is not int or not 1<=limit<=10000 or type(engine) is not bool or
            samples is not None and (type(samples) is not int or not 1<=samples<=30000)):
        raise ValueError("Invalid simulation settings")
    rng = Random(f"episode167/{seed}")
    n = {"short":rng.randint(6,8),"join":7,"tail":rng.randint(6,9)}.get(mode,9)
    slots = {i:f"{seed}/P{i}" for i in range(1,n+1)}
    extra = [f"{seed}/left{i}" for i in range(rng.randint(1,3))] if mode=="high" else []
    holders = extra.copy()
    if mode in ("return","replace"):
        holders.append(slots[2])
    if mode=="tail":
        holders.extend(slots[i] for i in range(2,n+1-rng.randint(1,2)))
    state = Round([*slots.values(),*extra], holders, extra, bb)
    first = state.as_dict()
    button = rng.choice(tuple(slots))
    hands = []
    for i in range(limit):
        # Changes take effect only between hands. All departures in a batch
        # apply together, including the two nonholders in the stalled drill.
        if mode=="join" and i in (1,2):
            slots[7+i] = f"{seed}/P{7+i}"
        if mode=="replace" and i==1:
            slots[2] = f"{seed}/P10"
        if mode=="return":
            if i==1:
                del slots[2]
            elif i==2:
                slots[2] = f"{seed}/P2"
        if mode in ("away","stall") and i==1:
            unheld = [s for s,p in slots.items() if s!=1 and p not in state.holders]
            for s in rng.sample(unheld,1 if mode=="away" else 2):
                del slots[s]
        if i:
            state = state.lineup(slots.values())
            button = next(s for s in rotate_after(CLOCKWISE_SEATS,button) if s in slots)
        if state.complete or state.blocked and (engine or state.remaining==1):
            break
        state,row = (_play252 or simulate)(seed*10000+i,slots,state,button,engine=engine,samples=samples)
        if _retain:
            hands.append(row)
        if state.complete:
            break
    status = "settled" if state.complete else "stalled" if state.blocked else "limit"
    return dict(seed=seed,mode=mode,first=first,hands=hands,status=status,
                last=state.as_dict(),transfers=state.transfers,loser=state.loser)


def run(*, seed=167, rounds=9, mode="mixed", bb=6, limit=64, engine=False, samples=24,
        root=None, progress=None):
    """Write hash-checked round logs. Keep the two streams separate from legacy batches."""
    if (type(seed) is not int or seed<0 or type(rounds) is not int or not 1<=rounds<=100000 or
            mode not in (*MODES,"mixed")):
        raise ValueError("Invalid training parameters")
    base = Path(root) if root is not None else batch115.home()
    path = base/"dynamic167"/f"{seed}-{uuid4().hex[:10]}"
    path.mkdir(parents=True)
    cfg = dict(seed=seed, rounds=rounds, mode=mode, bb=bb, limit=limit, engine=engine, samples=samples,
               rule=RULE_ID, panel_version=LIVE_PANEL_VERSION)
    batch115.publish(path/"settings.json",cfg)
    summary = {}
    amount = rounds + (rounds+3)//4
    done = 0
    for parity,(group,count) in enumerate((("train",rounds),("holdout",amount-rounds))):
        target = path/group
        target.mkdir()
        stats = dict(rounds=count, hands=0, settled=0, stalled=0, limit=0,
                     engine_actions=0, hero_chips=0, hero_squid=0, rake=0)
        summary[group] = stats
        for i in range(count):
            # Separate even and odd episode IDs across all batches.
            ident = 2*(seed+i)+parity
            scenario = MODES[i%len(MODES)] if mode=="mixed" else mode
            file = target/f"{i:06}.json"
            with trace251.attempt(file,batch115._digest([cfg,ident,scenario])):
                unit = episode(ident,scenario,bb=bb,limit=limit,engine=engine,samples=samples)
                if any(trace251.verify(game)["status"]!="verified" for game in unit["hands"]):
                    raise ValueError("Dynamic training decision replay failed")
                batch115.publish(file,unit)
            stats[unit["status"]] += 1
            for row in unit["hands"]:
                stats["hands"] += 1
                stats["engine_actions"] += len(row["engine"])
                stats["hero_chips"] += row["net"][1]
                stats["rake"] += row["rake"]
            if unit["transfers"] is not None:
                stats["hero_squid"] += unit["transfers"][f"{ident}/P1"]
            done += 1
            if progress:
                progress(done,amount)
    report = dict(settings=cfg, streams=summary)
    batch115.publish(path/"report.json",report)
    return dict(report, directory=str(path))


def main(argv=None):
    p = argparse.ArgumentParser(description="动态经典鱿鱼离线模拟，含独立留出日志")
    p.add_argument("--seed", type=int, default=167)
    p.add_argument("--rounds", type=int, default=9)
    p.add_argument("--mode", choices=("mixed",*MODES), default="mixed")
    p.add_argument("--bb", type=int, choices=(4,6), default=6)
    p.add_argument("--limit", type=int, default=64)
    p.add_argument("--engine", action="store_true",help="本方执行正式引擎通过验证的动作")
    p.add_argument("--samples", type=int, default=24,
                   help="初采次数。低于 24 仅测试流程，24–399 遇主动全下首选或接近首选时另算 400 次。"
                        "若浅筹码下全下与其他正价值动作的排序反转且配对区间跨零，再算 1200 次，最终只用末次结果")
    p.add_argument("--root", type=Path)
    args = p.parse_args(argv)
    def update(i,n):
        if i==n or i==1 or i%max(1,n//20)==0:
            print(f"已完成 {i}/{n} 轮",flush=True)
    from . import archive250
    root = args.root or batch115.home()
    cfg = {k:v for k,v in vars(args).items() if k!="root"}
    with archive250.session(root,root/"dynamic167",cfg,engine="dynamic167",settings=vars(args)) as entry:
        report = run(**vars(args),progress=update)
        entry.finish("completed",report)
    for phase, label in (("train","训练"),("holdout","独立留出")):
        s = report["streams"][phase]
        print(f"{label} {s['rounds']} 轮，{s['hands']} 手，已结算 {s['settled']} 轮，"
              f"停滞 {s['stalled']} 轮，达到手数上限 {s['limit']} 轮，引擎执行 {s['engine_actions']} 次。")
    print("未结算轮不计鱿鱼收益。模拟不会更新正式策略或历史库。")
    print("报告目录",report["directory"])


def prompt():
    print("动态经典鱿鱼 · 混合训练含短桌、加入、替补、离返、停滞、高赔付、尾轮与满桌。")
    choice = input("本方策略  1 正式引擎（较慢）  2 快速机器人  [1] > ").strip() or "1"
    if choice not in ("1","2"):
        raise ValueError("请选择 1 或 2")
    rounds = int(input("训练轮数，另加约四分之一独立留出 [9] > ").strip() or "9")
    seed = int(input("起始种子 [167] > ").strip() or "167")
    bb = int(input("大盲 4 或 6 [6] > ").strip() or "6")
    if bb not in (4,6):
        raise ValueError("请选择 4 或 6")
    args = ["--rounds",str(rounds),"--seed",str(seed),"--bb",str(bb)]
    main(args+["--engine"] if choice=="1" else args)


if __name__ == "__main__":
    main()
