"""Out-of-model stress test, distinct from tuning and dynamic167 holdouts.

Nine seats fold to SB vs BB. Both live seats already hold squid, so the
projected transfer is constant across actions. The independent opponent
never raises and checks down after a call. Results are chip differences at
this decision, conditional on those assumptions, not live expected profit.
"""
import argparse
from collections import Counter
from itertools import combinations, product
from math import log, sqrt
from pathlib import Path
from random import Random

from . import base73, batch115, engine121, hand112, sampling170, table111, verify81
from .g54.poker_math.cards import DECK, RANKS
from .g54.poker_math.hand_masks import mask_rank
from .g54.poker_math.settlement import capped_fee
from .live_panel_version import LIVE_PANEL_VERSION
from .offline_review.unified69 import estimate
from .round162 import Round


SEED = 1742601
REPEAT_SEED = 1749601
DRAWS = 4096
MARGIN_BB = .5
STYLES = ("tight", "loose")
SPOTS = {
    "aces": (("Ad", "Ac"), ()),
    "seven_two": (("7c", "2d"), ()),
    "royal": (("As", "Ks"), ("Qs", "Js", "Ts", "6h", "4d")),
    "air": (("3s", "2c"), ("Jd", "9s", "8c", "6h", "4d")),
    "middle_pair": (("9c", "7h"), ("Jd", "9s", "8c", "6h", "4d")),
}
LIMITS = ("固定合成压力场景。对手底牌均匀，翻前配对抽样，河牌穷举。紧松对手只跟或弃，"
          "跟后双方过牌到底。双方已持鱼，鱿鱼收益差为零。只比较引擎提供的合法尺寸。"
          "翻前区间只反映固定对手下的抽样误差，同一视角的紧松结果共享牌样。"
          "结果不能外推实战收益、多人底池或未知对手的真实跟注率。")


def _deal(name, bb, seed):
    hero, board = SPOTS[name]
    rest = [c for c in DECK if c not in hero + board]
    Random(f"174/scaffold/{seed}").shuffle(rest)
    holes = (hero,) + tuple(tuple(rest[i:i+2]) for i in range(0, 16, 2))
    return table111.Deal(seed, 0, 2, bb, holes, board or tuple(rest[16:21]))


def _spot(name, bb, depth, seed):
    """Public history built by the live simulation ledger, not a hand-edited record."""
    deal = _deal(name, bb, seed)
    board = SPOTS[name][1]
    views = []

    def policy(v):
        if v.seat not in (1, 9):
            return "FOLD", 0
        if v.seat == 1 and v.board == board:
            views.append(v)
        return ("CALL" if v.due else "CHECK"), v.call

    hand112.play(deal, policy, stacks=dict.fromkeys(table111.SEATS, depth * bb))
    view, = views
    if view.active != (1, 9) or view.minimum is None or view.ceiling != view.high + view.stacks[8]:
        raise ValueError("独立对照场景不满足等深单挑条件")
    return view


def _solve(view, seed, *, confirm=True):
    slots = {s: f"control/P{s}" for s in table111.SEATS}
    state = Round(list(slots.values()), [slots[1], slots[9]], [], view.bb)
    record = engine121.snapshot(view, dynamic=(state, slots))
    raw = record["input_snapshot"]

    def verified(result):
        check = verify81.verify(result, require_baseline=True, snapshot=raw)
        if (check["status"] != "verified" or result["baseline"].get("level") != "B" or
                result["baseline"].get("input_sha256") != base73.digest(raw)):
            raise ValueError("对照决策未通过正式引擎核验")
        decision = estimate(result, lambda _: "", require_verified=True, snapshot=raw)
        if decision["status"] != "ready" or not decision.get("actions"):
            raise ValueError("面板没有可执行建议")
        return decision, _move(view, decision["actions"][0])

    params = dict(samples=24, seed=seed, refine=False, sampling_risk=False)
    result, _, lead, audit = sampling170.review(view, record, params, verified, confirm=confirm)
    actions = [_move(view, a) for a in result["actions"]]
    if lead not in actions or ("ALL_IN", view.ceiling) not in actions or len(set(actions)) < 2:
        raise ValueError("缺少全下或合法非全下对照")
    prediction = result["baseline"].get("jam171", {})
    if prediction and (prediction.get("paths") != result["samples"] or
                       not 0 <= prediction["any_continue"] <= 1):
        raise ValueError("单挑跟注模拟与样本数不符")
    return actions, lead, dict(input_sha256=base73.digest(raw), seed=seed, review=audit,
                              predicted_call=prediction.get("any_continue"),
                              prediction_paths=prediction.get("paths"))


def _move(view, action):
    kind = action["action"]
    return hand112._decision(view, (kind, 0 if kind == "FOLD" else action["target"]))


def _tier(hand, board):
    """Public board and opponent's own cards only. No bots113 policy or solver weights."""
    if board:
        rank = mask_rank(hand + board)
        if rank[0] >= 2:
            return 3
        if rank[0] == 1:
            return 2 if rank[1] >= max(RANKS.index(c[0])+2 for c in board) else 1
        return 0
    high, low = sorted((RANKS.index(c[0])+2 for c in hand), reverse=True)
    if high == low >= 10 or high == 14 and low == 13:
        return 3
    if high == low or high == 14 or low >= 10:
        return 2
    return int(high >= 12 or hand[0][1] == hand[1][1])


def _bins(view, seed):
    """Matched chance draws for all actions and styles, never passed to the solver."""
    deck = [c for c in DECK if c not in view.hand + view.board]
    rng = Random(f"174/opponent/{seed}")
    samples = (combinations(deck, 2) if view.board else
               (tuple(rng.sample(deck, 7)) for _ in range(DRAWS)))
    bins = Counter()
    for cards in samples:
        hand, board = cards[:2], view.board or cards[2:]
        hero, other = mask_rank(view.hand + board), mask_rank(hand + board)
        bins[_tier(hand, view.board), (hero > other) - (hero < other)] += 1
    return bins


def _pay(view, move, style, tier, outcome):
    """Chips from now. Return unmatched chips on folds. SB wins the odd split chip."""
    kind, target = move
    if kind == "FOLD":
        return 0, False
    raise_by = target - view.high
    cost = view.due + raise_by
    threshold = (2 if style == "tight" else 1) + int(raise_by > view.pot and style == "tight")
    if raise_by and tier < threshold:
        gross = view.pot + view.due
        fee = capped_fee(gross, view.bb, "floor") if view.board else 0
        return gross - fee - view.due, False
    gross = view.pot + cost + raise_by
    pool = gross - capped_fee(gross, view.bb, "floor")
    payout = pool if outcome > 0 else 0 if outcome < 0 else (pool+1)//2
    return payout - cost, True


def _score(view, actions, lead, style, bins):
    """Paired shove-minus-alternative contrasts. Simultaneous 95% bounds per spot/style."""
    jam = ("ALL_IN", view.ceiling)
    alternatives = [a for a in actions if a != jam]
    n = sum(bins.values())
    ev = {}
    for action in actions:
        ev[action] = sum(k * _pay(view, action, style, *key)[0] for key, k in bins.items()) / (view.bb*n)
    best = max(alternatives, key=ev.get)
    called = sum(k for key, k in bins.items() if _pay(view, jam, style, *key)[1]) / n
    bounds = []
    options = []
    for alt in alternatives:
        delta = ev[jam] - ev[alt]
        width = 0.
        if not view.board:
            # Hoeffding over the full paired payoff support (not the observed range).
            support = [(_pay(view, jam, style, t, r)[0] - _pay(view, alt, style, t, r)[0]) / view.bb
                       for t, r in product(range(4), (-1, 0, 1))]
            width = (max(support)-min(support))*sqrt(log(2*len(alternatives)/.05)/(2*n))
        bounds.append((delta-width, delta+width))
        options.append(dict(move=alt, ev_bb=ev[alt], jam_minus_alt_bb=delta, radius_bb=width))
    lower, upper = map(min, zip(*bounds))
    pushed = lead == jam
    if lower > MARGIN_BB:
        status = "strong_jam" if pushed else "missed_jam"
    elif upper < -MARGIN_BB:
        status = "false_jam" if pushed else "avoided_jam"
    else:
        status = "uncertain"
    return dict(style=style, samples=n, exact=bool(view.board), status=status, lead=lead,
                jam_call=called, jam_ev_bb=ev[jam], best_other=best, best_other_ev_bb=ev[best],
                lead_ev_bb=ev[lead], jam_minus_best_other_bb=ev[jam]-ev[best],
                interval_bb=[lower, upper], alternatives=options)


def _summary(rows):
    statuses = Counter(r["status"] for r in rows)
    errors = [abs(r["predicted_call"]-r["jam_call"]) for r in rows if r["predicted_call"] is not None]
    return dict(count=len(rows), statuses=dict(statuses), predicted_count=len(errors),
                call_mae=sum(errors)/len(errors) if errors else None,
                mean_call=sum(r["jam_call"] for r in rows)/len(rows))


def direction(rows):
    """Minimum errors of any common binary decision per public input.

    Styles have equal weight. For p = Pr(jam X), expected errors for X
    equal (1-p)*positive + p*negative, bounded below by their minimum.
    The labels are computed only after solving. This finite-grid bound makes
    no claim about more informative inputs or population frequencies.
    """
    by_input = {}
    for row in rows:
        by_input.setdefault(row["input_sha256"], []).append(row)
    if not by_input:
        raise ValueError("缺少独立对照视角")
    evaluated = errors = lower = 0
    conflicts, excess = [], []
    for key, pair in by_input.items():
        common = ("seed", "spot", "bb", "depth_bb", "street", "lead",
                  "review", "predicted_call", "prediction_paths")
        if (sorted(r["style"] for r in pair) != sorted(STYLES) or
                any(pair[0][field] != pair[1][field] for field in common)):
            raise ValueError("同一输入必须有完整紧松对照及相同的引擎输出")
        pushed = pair[0]["lead"][0] == "ALL_IN"
        positive = negative = 0
        for row in pair:
            lo, hi = row["interval_bb"]
            if not lo <= hi:
                raise ValueError("无效的方向区间")
            status = "uncertain"
            if lo > MARGIN_BB:
                positive += 1
                status = "strong_jam" if pushed else "missed_jam"
            elif hi < -MARGIN_BB:
                negative += 1
                status = "false_jam" if pushed else "avoided_jam"
            if row["status"] != status:
                raise ValueError("原方向判定不符")
        minimum = min(positive, negative)
        wrong = negative if pushed else positive
        evaluated += positive + negative
        errors += wrong
        lower += minimum
        info = dict(input_sha256=key, spot=pair[0]["spot"], bb=pair[0]["bb"],
                    depth_bb=pair[0]["depth_bb"], move=pair[0]["lead"],
                    statuses={r["style"]: r["status"] for r in pair})
        if minimum:
            conflicts.append(info)
        if wrong > minimum:
            excess.append(dict(info, extra=wrong-minimum))
    return dict(views=len(by_input), classified=evaluated, uncertain=len(rows)-evaluated,
                observed_errors=errors, minimum_errors=lower, extra_errors=errors-lower,
                conflict_views=conflicts, excess_views=excess,
                scope="仅对当前等权紧松对照的明确方向计数。同一公开输入只能统一决策，"
                      "推或不推至少错两类明确方向数的较小值，随机决策的期望也不能更低。"
                      "这是已评测样本的下界，不改变原判定或代表实战错误率。")


def run(*, repeat=False, confirm=True):
    first = REPEAT_SEED if repeat else SEED
    rows = []
    for i, (name, bb, depth) in enumerate(product(SPOTS, (4, 6), (12, 120))):
        seed = first + i
        view = _spot(name, bb, depth, seed)
        actions, lead, engine = _solve(view, seed, confirm=confirm)
        bins = _bins(view, seed)
        for style in STYLES:
            row = _score(view, actions, lead, style, bins)
            rows.append(dict(row, spot=name, bb=bb, depth_bb=depth, street=view.street, **engine))
    groups = {key: {str(value): _summary([r for r in rows if r[key] == value])
                    for value in sorted({r[key] for r in rows})}
              for key in ("style", "street", "bb", "depth_bb", "spot")}
    summary = _summary(rows)
    statuses = summary["statuses"]
    anchors = {name: [r for r in rows if r["spot"] == name and r["style"] == "loose"]
               for name in ("royal", "air")}
    controls = (all(len(items) == 4 for items in anchors.values()) and
                all(r["jam_minus_best_other_bb"] > 0 for r in anchors["royal"]) and
                all(r["jam_minus_best_other_bb"] < 0 for r in anchors["air"]))
    ok = (controls and summary["predicted_count"] == len(rows) and
          not statuses.get("missed_jam") and not statuses.get("false_jam") and
          statuses.get("strong_jam", 0) > 0 and statuses.get("avoided_jam", 0) > 0)
    rules = dict(spots=SPOTS, draws=DRAWS, pilot=24, simultaneous_per_row=.95,
                 tight="翻前任意对子、Ax、两张十以上。河牌顶对及以上。超过底池时只跟 TT+ 或 AK、河牌两对及以上。",
                 loose="紧型基础上增加 Q 高及以上或同花手牌，河牌任意对子，不随尺寸变化。",
                 definition="全下减最佳非全下。整个区间高于 +0.5BB 记强推或漏推，低于 -0.5BB 记误推或正确避开。")
    if confirm:
        rules["confirm174"] = True
    return dict(schema=174, panel_version=LIVE_PANEL_VERSION, seed=first, rules=rules,
                margin_bb=MARGIN_BB, limits=LIMITS, views=len(rows)//2,
                summary=summary, groups=groups, controls_valid=controls,
                zero_direction_errors=ok, rows=rows, direction=direction(rows))


def verify(path):
    """Re-solve and compare every original field, including the raw verdict."""
    old = batch115.read(path)
    if old["schema"] != 174 or old["seed"] not in (SEED, REPEAT_SEED):
        raise ValueError("无法识别留出协议或种子")
    previous = direction(old["rows"])
    if "direction" not in old and old["seed"] == SEED and old["panel_version"] == 174:
        # The first V174 archive predates this additional descriptive statistic.
        old["direction"] = previous
    fresh = run(repeat=old["seed"] == REPEAT_SEED, confirm=old["rules"].get("confirm174", False))
    if batch115._digest(fresh) != batch115._digest(old):
        raise ValueError("重新求解结果与报告不一致，请核对引擎版本、输入及明细")
    return fresh


def main(argv=None):
    cli = argparse.ArgumentParser(description="独立紧松对手压力对照，报告文件不可覆盖")
    cli.add_argument("report", type=Path)
    option = cli.add_mutually_exclusive_group()
    option.add_argument("--repeat", action="store_true", help="同一公开视角，独立采样种子复测，河牌仍为穷举")
    option.add_argument("--verify", action="store_true", help="使用出报告时的引擎版本重新求解并核对已有报告")
    args = cli.parse_args(argv)
    if args.verify:
        report = verify(args.report)
        print("同版逐项复验一致")
    else:
        if args.report.exists():
            cli.error("报告已存在，请使用 --verify 复验或指定新文件")
        report = run(repeat=args.repeat)
        batch115.publish(args.report, report)
        if batch115._digest(batch115.read(args.report)) != batch115._digest(report):
            raise ValueError("独立对照报告校验失败")
    print(report["limits"])
    print("独立视角", report["views"], "正负对照有效", report["controls_valid"], report["summary"])
    print("明确方向零错验收", "通过" if report["zero_direction_errors"] else "未通过")
    d = report["direction"]
    print("起始种子", report["seed"], "明确方向", d["classified"], "方向错误", d["observed_errors"],
          "同输入下界", d["minimum_errors"], "额外错误", d["extra_errors"])
    print(d["scope"])


if __name__ == "__main__":
    main()
