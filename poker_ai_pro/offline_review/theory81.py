"""Explain exactly what has been checked, separately from sampling confidence."""
from ..g54.p1_engine import _fingerprint

FAILED = "模拟下注建议：数值复核失败，已停用候选"


def full_record(result):
    final=result.get("final_decision") or {}
    return any(key in result or key in final for key in (
        "decision_id","state_version","input_snapshot_hash","strategy","evidence"))


def bound_exact(result):
    """A bundle being present does not prove an exact, current-frame match."""
    try:
        final=result["final_decision"]
        snapshot=result["input_snapshot"]
        replay,state=snapshot["replay"],snapshot["state"]
        evidence=final["evidence"]
        strategy=result["strategy"]
        return (replay["strategy_context_status"]=="EXACT_FRAME_CONTEXT_SUPPLIED"
                and result["ledger_status"]=="READY"
                and result["data_class"]==replay["data_class"]==strategy["source_type"]=="VERIFIED"
                and strategy["strategy_quality"]=="EXACT_SOLVER"
                and result["decision_id"]==final["decision_id"] and bool(result["decision_id"])
                and result["hand_id"]==final["hand_id"]==replay["hand_id"]==state["hand_id"]
                and result["state_version"]==final["state_version"]==replay["state_version"]==state["revision"]
                and result["legal_actions"]==final["legal_actions"]
                and evidence["input_snapshot_hash"]==result["input_snapshot_hash"]==_fingerprint(snapshot)
                and evidence["strategy_source_hash"]==strategy["source_hash"]
                and isinstance(strategy["source_hash"],str) and len(strategy["source_hash"])==64
                and evidence["strategy_version"]==result["strategy_version"])
    except (TypeError,KeyError,ValueError,ArithmeticError):
        return False


def check(data,*,require_baseline,snapshot=None):
    from ..verify81 import verify
    return verify(data,require_baseline=require_baseline,snapshot=snapshot)


def rejected(audit):
    return audit and audit.get("status")=="rejected"


def failure(audit):
    formal=audit.get("reason")=="formal_binding"
    label="精确策略匹配复核失败" if formal else "数值复核失败"
    text="模拟下注建议："+label+"，已停用候选"
    return dict(status="verification_failed",source="none",actions=[],text=text,verify81=audit,
                theory81=dict(kind="rejected",label=label,detail=label+" · "+audit["detail"]))


def describe(data,audit):
    base=data.get("baseline") or {}
    checked=(audit or {}).get("status")=="verified"
    stamp=" · 数值复核通过" if checked else " · 未独立复核"
    if data.get("enumeration"):
        count=data["enumeration"].get("enumerated_combos")
        label="仅河牌范围枚举"
        line=f"按给定范围枚举 {count} 种底牌" if count else "按给定范围枚举对手底牌"
        return dict(kind="conditional_enumeration",label=label,detail=label+stamp+"\n"+line+
                    "，只比较本次封闭河牌的跟注与弃牌。范围权重和结算规则仍属假设。")
    if base.get("method")=="restricted_maximin":
        label="B 受限矩阵"
        detail=label+stamp
        if checked:
            detail+=f" · {audit['rows']} 个动作 × {audit['columns']} 个情景 · 对偶间隙 {audit['gap']:.3g} 筹码"
            detail+=(f"\n整套混合策略的矩阵价值 {audit['value']:+.2f} 筹码 · 中性情景 {audit['neutral_value']:+.2f} 筹码。"
                     "两者均为模型估算。")
        detail+="\n只在给定动作、范围和情景内求稳健策略。占比表示动作分配，正确率未知。抽样和模型仍有误差。"
        return dict(kind="restricted_maximin",label=label,detail=detail)
    label="C 条件 EV 估算" if base.get("level")=="C" else "条件 EV 估算"
    scope="矩阵策略未获校验通过，仅按中性条件 EV 比较。" if base.get("level")=="C" else "按当前假设比较可用动作。"
    return dict(kind="conditional_ev",label=label,detail=label+" · "+scope+"对手范围和后续行动仍有不确定性。")

