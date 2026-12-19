"""Separate current-street legal, no-additional-chip decisions from EV results."""
from ..reveal208 import read, chips, confirmed, _valid_row


def capture(result, state, obs, dealt):
    if (result.get("ledger_status")!="NOT_EXECUTED" or not obs or state.status!="ok"
            or state.street not in ("flop","turn","river") or state.evidence!=obs.frame_id
            or not state.hand_id or state.hero_to_act is not True or state.actor not in (None,1)
            or read(obs,"hero.to_act") is not True or not _valid_row(obs,state)
            or 1 not in dealt or state.dealer not in dealt or len(dealt)<2):
        return
    reason=str(result.get("failure_reason"))
    if reason=="Action order unverified: 采集连续，识别缺口内行动尚未核实":
        detail="前序行动记录不完整"
    elif reason=="('preflop:unmatched_active_action', 'action_not_closed')":
        detail="翻前行动记录不完整"
    else:
        return
    replay=result["input_snapshot"]["replay"]
    if (replay.get("rules_status")!="VERIFIED" or replay.get("game")=="classic-squid"
            and (replay.get("dynamic164") or {}).get("status")!="verified"):
        return
    cards=tuple(state.hero_cards or ())+tuple(state.visible_cards or ())
    if (len(state.hero_cards or ())!=2 or len(cards)!={"flop":5,"turn":6,"river":7}[state.street]
            or len(set(cards))!=len(cards) or any(not isinstance(c,str) or len(c)!=2
               or c[0] not in "23456789TJQKA" or c[1] not in "cdhs" for c in cards)):
        return
    money=chips(obs)
    if (not confirmed(money) or money[0]!=state.pot or money[2]!=state.contributions
            or not state.stacks or not state.seats or not state.pot):
        return
    labels=read(obs,"hand.action_labels")
    if not labels or len(labels)!=9 or labels[0]=="fold":
        return
    folded=set(state.folded217)|{n for n,k in enumerate(labels,1) if k=="fold"}
    active=dealt-folded
    if (1 not in active or len(active)<2 or any(state.seats[i-1] is not True
            or type(state.stacks[i-1]) is not int or state.stacks[i-1]<=0 for i in active)):
        return
    due=max(money[2])-money[2][0]
    if due==0:
        if any(money[2]):
            return
        action="CHECK"
    else:
        # A legal fold alone cannot justify giving up a potentially winning hand.
        return
    return dict(action=action,cost=due,detail=detail,hand=state.hand_id,street=state.street,
                evidence=state.evidence,pot=state.pot,source=replay["source_sha256"])


def decision(result):
    proof=result.get("conservative231")
    if not proof or result.get("ledger_status")!="NOT_EXECUTED":
        return
    snapshot=result["input_snapshot"]
    s,p=snapshot["state"],snapshot["replay"]
    if (s.get("hero_to_act") is not True or s.get("actor")!=1 or proof["hand"]!=s.get("hand_id")
            or proof["hand"]!=p.get("hand_id") or proof["street"]!=s.get("street")
            or s.get("evidence")!=proof["evidence"] or s.get("pot")!=proof["pot"]
            or p.get("source_sha256")!=proof["source"]):
        return
    if (proof.get("action")!="CHECK" or proof.get("cost")!=0 or s.get("status")!="ok"
            or tuple(s.get("contributions") or ())!=(0,)*9
            or (p.get("game")=="classic-squid" and (p.get("dynamic164") or {}).get("status")!="verified")):
        return
    name="过牌"
    return dict(status="ready",source="conservative",kind="conservative",level="C",
                action=proof["action"],actions=[dict(action=proof["action"],amount=0)],
                text=f"保守建议 · {name}（{proof['detail']}）",proof231=proof,
                theory81=dict(kind="conservative",detail="当前金额和操作权已核对，仅建议不追加筹码的动作。"))


def annotate(row, replay):
    if row.get("status")!="ready" or row.get("source") not in ("estimate","simulation"):
        return row
    active=(replay.get("participants215") or {}).get("contenders") or ()
    generic=[str(i) for i in active if i!=1 and
        (replay.get("history_evidence",{}).get(str(i)) or {}).get("status") in
        {"NO_MATCHING_GAME","PLAYER_ID_NOT_FOUND","NO_PRIOR_PROVABLE_RECORDS","IDENTITY_UNCONFIRMED"}]
    if not generic:
        return row
    return dict(row,generic231=generic,text=row["text"]+"\n"+"、".join(generic)+"号位缺少历史，采用默认策略")
