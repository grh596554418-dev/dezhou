"""Simulation-only sensitivity checks. Nothing here certifies a missing round.

For a blocked round the tree supplies common chip paths and main-pot winners.
No hypothetical observation, player, action, or verification record is created.
"""
from itertools import product
from math import isfinite, isclose
from time import monotonic
from types import SimpleNamespace

from ..advice184 import checkpoint
from ..base73 import digest
from ..dynamic_ev165 import _binding
from ..g54.p1_engine import bind_input, LegalActionEngine, _fingerprint
from ..g54.p1_rules import derive_limits
from ..g54.state import TableState
from ..sampling76 import Grouped
from ..squid86 import COUNTERS, COVERED
from .unified69 import LABELS

# A conflict, identity change not yet resolved, settlement or incomplete source
# is never a request for counterfactual calculations.
_REASONS = {"换轮或新玩家，需直读本方鱼标", "本手已有离座或遮挡，等待重新核对",
            "等待本手本方直接鱼标", "被遮挡的本方鱼标无法按账本核实",
            "中途接入，需补充离座记录", "未见开轮，需补充离座记录",
            "有未核实的在座鱼标", "等待第二帧独立确认"}
_ERRORS = (KeyError, TypeError, ValueError, IndexError, AttributeError, ArithmeticError)
SAMPLES = 400


def _require(test):
    if not test:
        raise ValueError("情景输入或金额未通过绑定复核")


def _menu(result):
    snapshot = result["input_snapshot"]
    _require(result["ledger_status"] == "READY" and result["input_snapshot_hash"] == _fingerprint(snapshot))
    fields = {k: tuple(v) if isinstance(v, list) else v for k,v in snapshot["state"].items()}
    bound = bind_input(TableState(**fields), snapshot["replay"])
    menu = LegalActionEngine().generate(bound, derive_limits(bound))
    _require(digest(result["legal_actions"]) == digest(menu))
    return menu


def _legal(menu, rows):
    rules = {x["action_type"]: x for x in menu}
    choices = [(x["action"], x["target"]) for x in rows]
    _require(len(choices) >= 2 and len(choices) == len(set(choices)))
    for k, v in choices:
        LegalActionEngine().validate(rules[k], v)
    return choices


def _common(menu):
    call = next((x for x in menu if x["action_type"] == "CALL"), {})
    return dict(menu_sha256=digest(menu), call_cost=call.get("additional_cost", 0),
                call_target=call.get("target_amount"))


def _plans(seated, owners, left):
    # Number of away holders cancels from conservation. Never set it to a
    # guessed value or bound it by the number of empty seats.
    unknown = sorted(s for s in seated if owners[s-1] is None)
    _require(len(unknown) <= 2)
    known = {s for s in seated if owners[s-1] == "present"}
    plans = []
    for flags in product((False, True), repeat=len(unknown)):
        held = known | {s for s, value in zip(unknown, flags) if value}
        away_free = left + 1 - len(seated) + len(held)
        if away_free < 0:
            continue
        if away_free >= 2 or (away_free and left == 1):
            # Payment can be undefined or already triggered. Omit this branch,
            # and keep the whole comparison ineligible for recommendation.
            continue
        plans.append((tuple(sorted(held)), away_free, len(seated) + away_free))
    return tuple(plans)


def request(result):
    """Small, frame-bound preflight. The worker independently rebinds the menu."""
    try:
        snap = result["input_snapshot"]
        r, s = snap["replay"], snap["state"]
        p, e, c = r["dynamic164"], r["squid_evidence86"], r["squid_counter_evidence"]
        if p["status"] != "blocked" or p["detail"] not in _REASONS:
            return None
        left, owners = s["squid_remaining"], list(s["squid_owners"])
        seated = frozenset(r["legal_rule_profile"]["clockwise_dealt_seats"])
        raw = c["raw"]
        _require(r["game"] == "classic-squid" and r["hero_seat"] == s["actor"] == 1
                 and s["status"] == "ok" and s["hero_to_act"] is True and not r.get("binding_error")
                 and r["data_class"] == "VERIFIED" and r["source_basis"] == "capture_frame_sha256"
                 and not {"squid_proof101", "round_evidence86"}.intersection(r)
                 and r["round_binding165"] == _binding(SimpleNamespace(**s), r, p)
                 and p["frame_id"] == e["frame"] == s["evidence"]
                 and p["hand_id"] == e["hand"] == s["hand_id"] == r["hand_id"]
                 and p["revision"] == s["revision"] == r["state_version"]
                 and type(p["capture_ns"]) is int and p["capture_ns"] >= 0
                 and type(left) is int and 1 <= left <= 8
                 and c["frame"] == r["frame"] and raw["reason"] in COUNTERS
                 and raw["value"] == c["accepted"] == e["remaining"] == left
                 and raw == e["counter"] and .78 <= raw["confidence"] <= 1
                 and list(e["owners"]) == owners and r["observed_squid"]["remaining"] == left
                 and list(r["observed_squid"]["ownership"]) == owners
                 and e["reason"] in {"nine_seats_unconfirmed", "nine_dealt_unconfirmed",
                                     "one_obscured_conservation", "same_hand_hero_badge"}
                 and 1 in seated and 2 <= len(seated) <= 9 and len(owners) == 9
                 and set(map(str, seated)) == set(r["stacks"])
                 and all(s["seats"][i-1] is (i in seated) and
                         x in ((None, "present", "absent") if i in seated else (None, "absent"))
                         for i,x in enumerate(owners, 1)))
        payment = r["squid_payment_rule"]
        _require(payment == dict(status="USER_CONFIRMED", timing="round_end",
                                 payer="sole_player_without_squid", recipients="players_with_squid",
                                 amount_per_recipient=6, unit="BB"))
        badge = c["hero_badge"]
        if e["recoveries"]:
            rec, = e["recoveries"]
            _require(rec["seat"] == 1 and rec["raw"] == badge and rec["value"] == owners[0]
                     and rec["reason"] == e["reason"] and badge["value"] is None)
            if rec["reason"] == "one_obscured_conservation":
                owners[0] = None  # Cannot assume exactly nine participants.
            else:
                _require(rec["reason"] == "same_hand_hero_badge"
                         and rec["source_badge"]["value"] == owners[0]
                         and .78 <= rec["source_badge"]["confidence"] <= 1
                         and 0 < p["capture_ns"] - rec["source_ns"] < 2_000_000_000)
        else:
            _require(badge["value"] == owners[0])
        _require((badge["value"] is None and badge["reason"] in COVERED) or
                 (badge["value"] in ("present", "absent") and .78 <= badge["confidence"] <= 1))
        plans = _plans(seated, owners, left)
        _require(plans and result["input_snapshot_hash"] == _fingerprint(snap))
        return (p["detail"], plans, tuple(owners), left)
    except _ERRORS:
        return None


class Paths:
    """Read-only observer for blocked simulations. All alternatives share draws."""
    def __init__(self, deadline):
        self.deadline = deadline
        self.draws = {}

    def __call__(self, choice, chips, winners):
        if monotonic() >= self.deadline:
            raise TimeoutError("情景计算超时")
        _require(isfinite(chips) and winners)
        self.draws.setdefault(choice, []).append((chips, next(iter(winners)) if len(winners) == 1 else None))

    def compare(self, data, result, menu, plan):
        reason, plans, raw, left = plan
        snap = result["input_snapshot"]
        base = data["baseline"]
        _require(base["level"] == "blocked" and base["squid86"]["status"] == "blocked"
                 and data["samples"] == SAMPLES and base["input_sha256"] == digest(snap))
        choices = _legal(menu, data["actions"])
        ref = next((c for c in choices if c[0] == "FOLD"), None)
        ref = ref or next((c for c in choices if c[0] == "CHECK"), None)
        _require(ref is not None)
        paths = [self.draws[c] for c in choices]
        _require(all(len(p) == SAMPLES for p in paths))
        ref_paths = self.draws[ref]
        for row, path in zip(data["actions"], paths):
            mean = sum(a[0]-b[0] for a,b in zip(path, ref_paths))/SAMPLES
            _require(isclose(mean, row["chip_ev"], abs_tol=1e-7) and row["total_ev"] is None)
        cases = []
        for holders, away, count in plans:
            checkpoint()
            # If no one joins or returns, relative EV is affine in the
            # unobserved number of away holders x. Constant transfers cancel.
            def slope(winner):
                if 1 in holders or away or winner == 1:
                    return 0.
                missing = left + 1 - int(winner is not None and winner not in holders)
                return -6 * snap["replay"]["blinds"][1] / missing
            paired = Grouped(choices)
            totals = {c:[0.,0.] for c in choices}
            for draws in zip(*paths):
                chips, winner = draws[choices.index(ref)]
                deltas = []
                for c, (chip, won) in zip(choices, draws):
                    delta = chip - chips
                    coeff = slope(won) - slope(winner)
                    totals[c][0] += delta
                    totals[c][1] += count * coeff
                    deltas.append(delta + count * coeff)
                paired.add(deltas)
            report = paired.inspect(totals, 0., fixed=True)
            rows = [dict(action=c[0], target=c[1], ev=sum(totals[c])/SAMPLES,
                         per_away_holder=totals[c][1]/(count*SAMPLES), mc95=paired.margin(i))
                    for i,c in enumerate(choices)]
            lead = rows[report["leader"]]
            label = ("本方有鱼" if 1 in holders else "本方无鱼") + f"，离座无鱼 {away} 人"
            if any(v is None and i in snap["replay"]["legal_rule_profile"]["clockwise_dealt_seats"]
                   for i,v in enumerate(raw,1) if i != 1):
                label += "，在座有鱼 " + ("/".join(map(str, holders)) or "无")
            cases.append(dict(lead, holders=list(holders), away_missing=away, min_players=count,
                              label=label, overlap=report["overlap"], rows=rows))
        if monotonic() >= self.deadline:
            raise TimeoutError("情景计算超时")
        return dict(complete=False, verified=False, significant=False, cases=cases,
                    unanimous=len({(c["action"], c["target"]) for c in cases}) == 1,
                    reason=reason, remaining=left, owners=list(raw), samples=SAMPLES,
                    reference=list(ref), input_sha256=digest(snap), **_common(menu))


def _name(row):
    return LABELS[row["action"]] + ("" if row["action"] in ("CHECK", "FOLD") else f" {row['target']}")


def conditional(report):
    # No candidate is placed in the unified actionable rows.
    lines = ["条件对照 · 本轮未核实，暂无统一建议",
             "假设无人进出、离座持鱼 0 人，等概率续局"]
    for c in report["cases"]:
        lines.append(f"{c['label']}时，{_name(c)} EV {c['ev']:+.1f} ±{c['mc95']:.1f}" +
                     ("（区间重叠）" if c["overlap"] else ""))
    info = [" · ".join((report["reason"], f"余 {report['remaining']} 条", f"{SAMPLES} 次配对采样")),
            "每增加一位离座持鱼者，EV 按下列斜率变化。离座无鱼者按不返回估算。",
            "区间仅针对零名持鱼离座的抽样误差，未覆盖换人、回桌或未完轮。"]
    for c in report["cases"]:
        info.append(c["label"] + "\n" + "\n".join(
            f"{_name(x)}　{x['ev']:+.2f} ±{x['mc95']:.2f}　每人 {x['per_away_holder']:+.2f}"
            for x in c["rows"]))
    return dict(status="hint", source="simulation", kind="conditional", level="blocked",
                actions=[], scenario211=report, text="\n".join(lines), detail="\n".join(info))


def observe(result, engine, options, queued):
    """Only called for bound blocked packets, on the cancellable worker."""
    plan = request(result)
    _require(plan)
    menu = _menu(result)
    paths = Paths(queued + 6.)
    data = engine(result, **options, refine=False, observe211=paths)
    report = paths.compare(data, result, menu, plan)
    return dict(data, conditional211=report, digest211=digest([report, data["actions"]]))


def reviewed(data, result, audit):
    """Compare every column and size of the already independently audited game.

    The paired penalty uses neutral contrasts. It is a conservative stress
    screen across columns, not a statistical interval for every column.
    """
    try:
        base = data["baseline"]
        if (audit["status"] != "verified" or base.get("method") != "restricted_maximin"
                or base.get("level") != "B" or not base.get("sampling_risk")):
            return None
        menu = _menu(result)
        rows, risk = data["actions"], base["sampling_risk"]
        choices = _legal(menu, rows)
        lead = risk["lead"]
        stress = risk["full_deduction"]
        cases = []
        for column, values in zip(base["columns"], zip(*base["payoff"], strict=True), strict=True):
            i = max(range(len(rows)), key=values.__getitem__)
            margin = min(values[i]-v-stress[i]-stress[j] for j,v in enumerate(values) if j != i)
            label = ("大额压力" if column[0] == "deep_price_stress" else
                     f"继续赔率 ×{column[0]:g}，获鱼速度 ×{column[1]:g}")
            cases.append(dict(label=label, action=choices[i][0], target=choices[i][1],
                              ev=values[i], margin=margin, column=column))
        unanimous = all((c["action"], c["target"]) == choices[lead] for c in cases)
        separated = (risk["overlap"] is False and not risk["changed"] and not risk["full_changed"]
                     and all(c["margin"] > 1.e-6 for c in cases))
        reason = ("动作或尺寸随情景变化" if not unanimous else
                  "抽样压力下优势不足" if not separated else "已核验矩阵内首选和尺寸一致")
        return dict(complete=True, verified=True, unanimous=unanimous, significant=separated,
                    reason=reason, cases=cases, samples=data["samples"],
                    input_sha256=base["input_sha256"], **_common(menu))
    except _ERRORS:
        return None


def show(data, decision, snapshot, result):
    """Applied after fresh verification, never to formal or unverified results."""
    report = data.get("conditional211") or data.get("review211")
    if (not report or report.get("menu_sha256") != digest(result["legal_actions"])
            or result.get("input_snapshot_hash") != _fingerprint(result["input_snapshot"])
            or data.get("digest211") != digest([report, data.get("actions")])):
        return decision
    if decision["status"] == "missing_total" and data.get("conditional211"):
        report = data["conditional211"]
        if report["input_sha256"] == digest(snapshot):
            return conditional(report)
    report = data.get("review211")
    if (not report or decision["status"] != "ready" or decision.get("source") != "estimate"
            or (decision.get("verify81") or {}).get("status") != "verified"
            or report["input_sha256"] != digest(snapshot)):
        return decision
    lead = decision["actions"][0]
    ready = (decision["level"] == "B" and decision["sampling_overlap"] is False
             and decision["criterion_changed"] is False and decision["scenario_sensitive"] is False
             and (decision.get("confidence") or {}).get("label") == "较稳定"
             and all(report[k] is True for k in ("complete","verified","unanimous","significant"))
             and all((c["action"], c["target"]) == (lead["action"], lead["target"])
                     for c in report["cases"]))
    detail = [report["reason"] + "。仅限已核验模型列，抽样压力来自中性情景。"]
    detail.extend(f"{c['label']}　{_name(c)} EV {c['ev']:+.1f}　扣除压力后优势 {c['margin']:+.1f}"
                  for c in report["cases"])
    return dict(decision, scenario211=report, scenario_detail211="\n".join(detail),
                **({"kind":"robust"} if ready else {}))
