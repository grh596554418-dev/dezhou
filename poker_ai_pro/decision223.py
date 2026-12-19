"""Stable audit IDs follow the original 38-entry live decision inventory."""
from typing import NamedTuple


class Rule(NamedTuple):
    name: str
    scope: str
    after_fold: str = "retain"


RULES = {
    1: Rule("启动模式", "live"),
    2: Rule("有效画面", "live"),
    3: Rule("采集恢复", "derive"),
    4: Rule("盲注及桌规", "round"),
    5: Rule("牌局边界", "live"),
    6: Rule("庄位及公共牌", "hand"),
    7: Rule("新手及换街确认", "live"),
    8: Rule("本方底牌", "hand"),
    9: Rule("本方行动权", "live"),
    10: Rule("发牌名单及位置", "hand"),
    11: Rule("底池与本街下注", "live", "history_only"),
    12: Rule("后手与投入变化", "live", "ignore"),
    13: Rule("跟注金额", "derive"),
    14: Rule("后手缺失恢复", "derive", "ignore"),
    15: Rule("起始筹码与守恒", "derive", "history_only"),
    16: Rule("行动连续性", "live", "history_only"),
    17: Rule("换街缺口恢复", "derive", "history_only"),
    18: Rule("单帧金额异常", "derive", "history_only"),
    19: Rule("开局与多人行动", "derive"),
    20: Rule("动作、弃牌及漏跟注", "derive", "history_only"),
    21: Rule("各街逐笔对账", "derive"),
    22: Rule("来源与状态一致性", "live"),
    23: Rule("合法动作及边池", "live"),
    24: Rule("本轮参赛记录", "round"),
    25: Rule("占座与身份", "hand", "ignore"),
    26: Rule("剩余鱿鱼数", "hand"),
    27: Rule("每人鱼标", "hand", "history_only"),
    28: Rule("遮挡与人数推导", "derive"),
    29: Rule("综合估值再核验", "live"),
    30: Rule("离座与付款责任", "round"),
    31: Rule("昵称、画像与历史", "fallback", "ignore"),
    32: Rule("建议入口", "live"),
    33: Rule("A级精确策略", "fallback"),
    34: Rule("条件提示", "fallback"),
    35: Rule("模拟与估值", "fallback"),
    36: Rule("B级与C级分类", "fallback"),
    37: Rule("计算复用与取消", "live"),
    38: Rule("结果上屏与撤回", "live"),
}


def diagnose(replay, result):
    """Collect independent evidence even when ledger validation short-circuits.

    Formal engine availability is separate from simulation eligibility.
    """
    issues = []
    def record(number, detail, channel="input"):
        if detail:
            issues.append(dict(rule=number, scope=RULES[number].scope,
                               channel=channel, detail=str(detail)))

    binding = replay.get("binding_error")
    if binding:
        record(14 if "stacks" in binding else 21, binding)
        if "dealer" in binding:
            record(10, binding)
    for step in replay.get("panel_route") or ():
        if step.get("kind") == "unknown":
            record(16, step.get("evidence") or "行动顺序未确认")
    dynamic = replay.get("dynamic164") or {}
    if dynamic.get("status") == "blocked":
        record(24, dynamic.get("detail") or "本轮参赛记录未确认", "round")
    reason = result.get("failure_reason")
    if reason and reason != binding:
        if result.get("ledger_status") != "READY":
            record(21, reason)
        elif result.get("selected_action") is None:
            record(33, reason, "formal")
    return issues
