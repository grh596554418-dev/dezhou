"""Re-evaluate a frozen V169 archive, without reopening its underlying hands.

The fixed 24-draw result is the first certified look in sampling170.review.
Both runs see the same public decision and pilot. Each outcome is observed
only under the original action. In particular new jams have no call label.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from math import ceil
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from . import (base73, batch115, bench169, dynamic167, engine121, hand112,
               sampling170, verify81)
from .live_panel_version import LIVE_PANEL_VERSION
from .offline_review.unified69 import estimate
from .round162 import Round


LIMITS = ("分母为本方决策次数，同手多个决策及同轮样本相关。原全下只计主动推注，保留率以原推注为分母，"
          "新增率以其余决策为分母。Brier 和偏差只用原推注有真实后续行动且当前有模拟跟注概率的样本，"
          "无论当前是否保留，另列仅保留部分。偏差为预测减观察。新推注没有已观察的跟注标签。"
          "固定组与动态组共享第一次 24 次采样，动态组含复算。单项耗时含引擎与核验，不含重建，"
          "并发会影响测时。冻结前缀不随新动作改变，不能据此推断新策略整手收益或实战效果。")


def _view(raw):
    """Replay only public debits up to this decision, then bind the complete View hash."""
    state, replay = raw["state"], raw["replay"]
    packet = replay["dynamic164"]
    slots = {int(k): v for k, v in packet["seats"].items()}
    current = Round.from_dict(packet["round"])
    route = replay["panel_route"]
    # The scaffold supplies only blinds, seats and positions. Neither opponents'
    # cards nor unseen streets are required to reconstruct a public prefix.
    deal = dynamic167._deal(0, slots, state["dealer"], current.bb)
    deal.holes = (tuple(state["hero_cards"]),) + (None,)*8
    deal.board = tuple(state["visible_cards"])

    class Reached(Exception):
        pass

    def step(view):
        index = len(view.history)
        if index == len(route):
            raise Reached(view)
        row = route[index]
        if row["seat"] != view.seat or row["street"] != view.street:
            raise ValueError("冻结动作顺序不符")
        kind = row["kind"].upper()
        if kind == "FOLD":
            return kind, 0
        if kind in ("CALL", "CHECK"):
            return kind, view.call
        target = view.committed[view.seat-1] + row["amount"]
        return ("ALL_IN" if target == view.ceiling else kind), target

    try:
        hand112._play(deal, step, tuple(sorted(slots)), {int(k): v for k, v in replay["stacks"].items()})
    except Reached as reached:
        view = reached.args[0]
        if view.seat == 1:
            rebuilt = engine121.snapshot(view, dynamic=(current, slots))["input_snapshot"]
            if base73.digest(rebuilt) == base73.digest(raw):
                return view
    raise ValueError("无法从公开前缀重建原始本方视角")


def _check_looks(looks, review):
    expected = [24, 400] if review["triggered"] else [24]
    final = review.get("confirm174")
    if final is not None:
        if (not review["triggered"] or final["triggered"] is not True or final["samples"] != 1200
                or len(looks) != 3 or final["before"] != looks[1]["move"] or final["after"] != looks[2]["move"]):
            raise ValueError("额外复核未绑定到前后决策")
        expected.append(1200)
    if ([r["samples"] for r in looks] != expected or review["draws"] != sum(expected)
            or review["final"] != expected[-1] or review["before"] != looks[0]["move"]
            or review["after"] != looks[-1]["move"]):
        raise ValueError("实际复算次数或执行动作不符")


def _trial(raw, seed):
    view = _view(raw)
    digest = base73.digest(raw)
    looks = []

    def verify(q):
        base = q["baseline"]
        checked = verify81.verify(q, require_baseline=True, snapshot=raw)
        if (checked["status"] != "verified" or base.get("level") != "B" or
                base.get("input_sha256") != digest):
            raise ValueError("当前版本引擎核验失败")
        decision = estimate(q, lambda _: "", require_verified=True, snapshot=raw)
        if decision["status"] != "ready" or not decision.get("actions"):
            raise ValueError("缺少可执行建议")
        top = decision["actions"][0]
        move = hand112._decision(view, (top["action"], 0 if top["action"] == "FOLD" else top["target"]))
        jam = move[0] == "ALL_IN" and move[1] > view.high
        choices = [a["target"] for a in q["actions"] if a["action"] == "ALL_IN" and a["target"] > view.high]
        report = base.get("jam171") or {}
        paths = report.get("paths", 0)
        p = report.get("any_continue")
        if type(paths) is not int or not 0 <= paths <= q["samples"]:
            raise ValueError("跟注路径数异常")
        if p is not None and (not paths or type(p) not in (int, float) or not 0 <= p <= 1
                              or choices != [view.ceiling]):
            raise ValueError("主动推注概率或候选动作不符")
        looks.append(dict(move=list(move), jam=jam, samples=q["samples"], paths=paths,
                          any_continue=p, ms=(perf_counter()-start)*1000))
        return decision, move

    record = dict(input_snapshot=deepcopy(raw))
    options = dict(samples=24, seed=seed, refine=False, sampling_risk=False)
    start = perf_counter()
    _, _, _, review = sampling170.review(view, record, options, verify)
    elapsed = (perf_counter()-start)*1000
    _check_looks(looks, review)
    return view, looks[0], dict(looks[-1], ms=elapsed), review


def evaluate(case):
    raw = bench169._input(case)
    view, fixed, dynamic, review = _trial(raw, case["seed"])
    label = case["label"]
    move = hand112._decision(view, label["move"])
    original = move[0] == "ALL_IN" and move[1] > view.high
    called = label["called"]
    if (label["bb"] != view.bb or label["jam"] is not original or
            (original and (type(called) is not bool or not isinstance(label["callers"], list)
                           or called != bool(label["callers"]))) or
            (not original and (called is not None or label["callers"] is not None))):
        raise ValueError("原始推注和跟注标签不一致")
    return dict(input_sha256=label["input_sha256"], group=label["group"], hand_seed=label["hand_seed"],
                index=label["index"], bb=view.bb, street=view.street,
                phase="preflop" if view.street == "preflop" else "postflop",
                original_move=list(move), original_jam=original, called=called, review=review,
                fixed=fixed, dynamic=dynamic)


def _rate(num, denom):
    return num / denom if denom else None


def _calibration(rows, key):
    pairs = [(r[key]["any_continue"], int(r["called"])) for r in rows
             if r["original_jam"] and type(r["called"]) is bool and r[key]["any_continue"] is not None]
    n = len(pairs)
    return dict(n=n, observed_calls=sum(y for _, y in pairs),
                observed_rate=_rate(sum(y for _, y in pairs), n),
                mean_prediction=_rate(sum(p for p, _ in pairs), n),
                brier=_rate(sum((p-y)**2 for p, y in pairs), n),
                bias=_rate(sum(p-y for p, y in pairs), n))


def _summary(rows):
    original = [r for r in rows if r["original_jam"]]
    controls = len(rows)-len(original)
    out = dict(decisions=len(rows), hands=len({r["hand_seed"] for r in rows}),
               original_jams=len(original), controls=controls, observed_calls=sum(r["called"] for r in original),
               resampled=sum(r["review"]["triggered"] for r in rows),
               confirmed=sum(bool(r["review"].get("confirm174")) for r in rows),
               action_changes=sum(r["review"]["changed"] for r in rows))
    for key in ("fixed", "dynamic"):
        retained = [r for r in original if r[key]["jam"]]
        added = sum(r[key]["jam"] and not r["original_jam"] for r in rows)
        times = sorted(r[key]["ms"] for r in rows)
        out[key] = dict(jams=len(retained)+added, retained=len(retained), new=added,
                        retained_rate=_rate(len(retained), len(original)), new_rate=_rate(added, controls),
                        calibration=_calibration(original, key), retained_calibration=_calibration(retained, key),
                        ms=dict(mean=mean(times), median=median(times), p95=times[ceil(.95*len(times))-1]))
    return out


def run(archive, *, workers=1):
    batch115.integer("进程数", workers, 1, 32)
    start = perf_counter()
    data = bench169._read(archive)
    if workers == 1:
        rows = [evaluate(c) for c in data["cases"]]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(evaluate, data["cases"]))
    groups = {}
    for keys in (("group",), ("phase",), ("street",), ("bb",), ("group","phase"), ("group","bb")):
        buckets = {}
        for row in rows:
            name = "/".join(str(row[k]) for k in keys)
            buckets.setdefault(name, []).append(row)
        groups["_".join(keys)] = {name: _summary(bucket) for name, bucket in buckets.items()}
    return dict(schema=175, panel_version=LIVE_PANEL_VERSION, archive_data_sha256=batch115._digest(data),
                workers=workers, limits=LIMITS, summary=_summary(rows), groups=groups,
                elapsed_seconds=perf_counter()-start, rows=rows)


def main(argv=None):
    cli = argparse.ArgumentParser(description="复测 V169 自我对弈基准并对比固定和动态采样")
    cli.add_argument("archive", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args(argv)
    if args.output.exists():
        cli.error("报告路径已存在，请换用新文件名")
    report = run(args.archive, workers=args.workers)
    batch115.publish(args.output, report)
    if batch115._digest(batch115.read(args.output)) != batch115._digest(report):
        raise ValueError("报告回读失败")
    print(LIMITS)
    print("复测耗时", round(report["elapsed_seconds"], 2), "秒")
    print(report["summary"])


if __name__ == "__main__":
    main()
