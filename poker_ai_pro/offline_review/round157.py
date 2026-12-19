"""Anonymous round cues for replay. These observations never authorize play."""
from ..squid86 import BADGES,COUNTERS
from .quality156 import lines,obj

SEATS = range(1,10)


def seats(value):
    if (not isinstance(value,(list,tuple)) or not value or
            any(type(s) is not int or s not in SEATS for s in value) or len(set(value))!=len(value)):
        return []
    return sorted(value)


def ledger(row,index):
    replay = obj(obj(obj(row).get("input_snapshot")).get("replay"))
    if (replay.get("game")!="classic-squid" or type(index) is not int or index<0
            or replay.get("frame")!=index or row.get("ledger_status")!="READY"
            or replay.get("binding_error")):
        return []
    return seats(obj(replay.get("legal_rule_profile")).get("clockwise_dealt_seats"))


def collect(panel,obs,state,audit,isolated):
    if getattr(panel.args,"game",None)!="classic-squid":
        return
    rec = panel.recording
    index = rec.count-1
    identity = panel.identities
    def read(key,allowed=None):
        field = obs.fields.get(key)
        if field and .78<=field.confidence<=1 and (allowed is None or field.reason in allowed):
            return field.value
    raw_change = getattr(identity,"changed_seats",None)
    changed = seats(list(raw_change)) if isinstance(raw_change,set) else []
    switched = getattr(identity,"room_changed",False) is True
    previous = getattr(panel,"_round157",None)
    if not previous or previous[0]!=rec.video:
        previous = (rec.video,None,0,None)
    prior,serial = previous[1:3]
    hand = state.hand_id or prior
    if hand and hand!=prior:
        serial += 1
    usable = (not isolated and obs.status=="ok" and state.hand_id and state.evidence==obs.frame_id)
    missing = []
    held = []
    for seat in SEATS:
        k = f"squid.seat.{seat}"
        v = read(k) if usable else None
        if v not in ("present","absent") or obs.fields[k].reason not in BADGES[v]:
            missing.append(seat)
        elif v=="present":
            held.append(seat)
    left = read("squid.remaining",COUNTERS) if usable else None
    if type(left) is not int or not 1<=left<=8:
        left = None
    undealt = [s for s in SEATS if usable and read(f"seat.{s}.not_dealt",
               {"buy_in_or_approval_overlay_zero_stack"}) is True]
    dealt = ledger(getattr(panel,"training_result",None),index) if usable else []
    blocked = bool(isolated or (audit or {}).get("gap_reason") or
                   state.status in ("table_rules_conflict","squid_eligibility_conflict"))
    if not usable and not (blocked or changed or switched):
        return
    data = dict(serial=serial,dealt=dealt,undealt=undealt,holders=held,covered=missing,
                remaining=left,changed=changed,switched=switched,blocked=blocked)
    if previous[3]==data:
        return
    panel._round157 = (rec.video,hand,serial,data)
    panel.latency_stream.submit(rec.video.with_name("round157.jsonl"),
                                dict(data,schema=157,frame=index))


def _seats(values):
    return "、".join(map(str,values)) or "无"


def timeline(directory,errors):
    """Display only numeric seat facts and a fixed vocabulary. Never join tables."""
    by_frame = {}
    for row in lines(directory/"p2g54_decisions.jsonl",errors):
        replay = obj(obj(row.get("input_snapshot")).get("replay"))
        frame = replay.get("frame")
        dealt = ledger(row,frame)
        if dealt:
            by_frame[frame] = dealt
    previous = None
    for item in lines(directory/"round157.jsonl",errors):
        frame = item.get("frame")
        if item.get("schema")!=157 or type(frame) is not int or frame<0:
            errors["round157.jsonl"] += 1
            continue
        dealt = by_frame.pop(frame,[]) or seats(item.get("dealt"))
        excluded = seats(item.get("undealt"))
        changed = seats(item.get("changed"))
        held = seats(item.get("holders"))
        left = item.get("remaining")
        if type(left) is not int or not 1<=left<=8:
            left = None
        serial = item.get("serial")
        if type(serial) is not int or serial<0:
            serial = 0
        facts = [f"第{serial}手" if serial else "手号未定"]
        if item.get("switched"):
            facts.append("换桌信号")
        if changed:
            facts.append("换人信号 "+_seats(changed)+"号")
        if item.get("blocked"):
            facts.append("连续性中断")
        if changed or item.get("switched") or item.get("blocked"):
            previous = None
        facts.append(f"账本确认{len(dealt)}人发牌（{_seats(dealt)}）" if dealt else "发牌人数缺证")
        if excluded:
            facts.append("画面未发牌标志 "+_seats(excluded)+"号")
        if set(dealt)&set(excluded):
            facts.append("发牌证据冲突")
            previous = None
        facts.append(f"余{left}条" if left else "余数缺证")
        facts.append("可见持鱼席 "+_seats(held))
        valid = (left and item.get("covered")==[] and item.get("holders")==held and
                 len(held)+left==8 and not item.get("blocked") and serial)
        if not valid:
            facts.append("归属缺证或计数冲突")
            previous = None
        else:
            if previous and serial==previous[0]+1:
                old,was = previous[1:]
                if left>old:
                    facts.append("余数回升，疑似重置" if old==1 and left==8 else "余数异常回升")
                else:
                    gained = sorted(set(held)-set(was))
                    lost = sorted(set(was)-set(held))
                    if gained:
                        facts.append("新增持鱼席 "+_seats(gained))
                    if lost or len(gained)>1:
                        facts.append("持鱼变化待核")
            previous = (serial,left,held)
        yield frame," · ".join(facts),len(dealt),serial
    for index,dealt in sorted(by_frame.items()):
        yield index,f"账本确认{len(dealt)}人发牌（{_seats(dealt)}），持鱼连续性缺证",len(dealt),0
