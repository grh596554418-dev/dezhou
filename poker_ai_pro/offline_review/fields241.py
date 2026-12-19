"""Panel input policy, separate from advice quality grades.

A verifies the current action. B selects optional opponent history. C never
supplies the action price or changes an already established contribution.
"""

CORE = ("hero_cards","visible_cards","dealer","position","hero_to_act","actor",
        "pot","committed_chips","active_stacks","action_order","squid_eligibility")
IGNORED = ("nickname","hero.call_cost","folded_live_stack","folded_live_bet","folded_occupancy")


def folded(replay):
    """Ignore live plates only for folds also present in the historical route."""
    roles = replay.get("participants215") or {}
    seats = set(roles.get("folded", ()))
    if seats and seats == {a["seat"] for a in replay["panel_route"] if a["kind"]=="fold"}:
        return seats
    return set()


def opponents(replay):
    roles = replay.get("participants215") or {}
    seats = roles["contenders"] if roles.get("dealt") else map(int,replay.get("reviewed_player_ids",{}))
    return set(seats)-{replay.get("hero_seat")}


def generic(replay):
    if "panel_ids216" not in replay:
        return ()
    ids = replay.get("reviewed_player_ids") or {}
    return tuple(s for s in sorted(opponents(replay)) if str(s) not in ids)


def explanation(replay):
    seats = generic(replay)
    note = "、".join(map(str,seats))+" 号位缺少可用历史，采用通用对手模型。" if seats else ""
    history = replay.get("history243")
    if history:
        note += f"历史金额有差异，画面底池 {history['displayed']}，仅按行动合计 {history['route']} 模拟。"
    return note


def core_issue(state,replay):
    """Additional veto only. The ledger, menu, round proof and solver remain mandatory."""
    if "panel_ids216" not in replay:
        return None  # Legacy/non-panel solver records use their own verification.
    try:
        roles = replay["participants215"]
        hero = replay["hero_seat"]
        contenders = set(roles["contenders"])
        if state.get("status")!="ok" or state.get("actor")!=hero or state.get("hero_to_act") is not True:
            return "本方行动权"
        cards,board = state["hero_cards"],state["visible_cards"]
        if (len(cards)!=2 or len(board)!={"preflop":0,"flop":3,"turn":4,"river":5}.get(state["street"])
                or any(not isinstance(c,str) or len(c)!=2 or c[0] not in "23456789TJQKA"
                       or c[1] not in "cdhs" for c in (*cards,*board))
                or len(set((*cards,*board)))!=2+len(board)):
            return "手牌或公共牌"
        if (not replay.get("position") or state["dealer"] not in roles["dealt"]
                or roles["hand_id"]!=state["hand_id"] or hero not in contenders
                or contenders != set(roles["dealt"])-folded(replay)):
            return "庄位或在局座位"
        if (replay.get("binding_error") or replay["action_reconciliation87"]["status"]!="balanced"):
            return "行动顺序或投入核对"
        stacks, paid = state["stacks"],state["contributions"]
        if (len(stacks)!=9 or len(paid)!=9 or type(state["pot"]) is not int or state["pot"]<=0
                or any(type(s) is not int or not 1<=s<=9 for s in contenders)
                or any(type(n) is not int or n<0 for n in (*paid,*(stacks[s-1] for s in contenders)))
                or sum(paid)>state["pot"]):
            return "底池、已投入金额或在局后手"
        # Squid mode is checked separately through _blocked_round and the
        # solver. Missing raw badges may have a valid round ledger proof.
    except (KeyError,TypeError,IndexError,AttributeError):
        return "核心决策字段"
    return None


def audit(replay):
    return dict(A=CORE, B=dict(generic_seats=generic(replay)), C=dict(
        excluded=IGNORED, folded_seats=sorted(folded(replay))))
