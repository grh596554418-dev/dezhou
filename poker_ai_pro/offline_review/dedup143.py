"""Conservative matching inside the same IMMEDIATE transaction as live import."""
import json
from pathlib import Path

from ..history import store
from ..history.response_models import training_allowed
from .receipt142 import Pending


def route(db,hand):
    return tuple(tuple(r) for r in db.execute("""
        SELECT coalesce(r.seat,e.roster_ordinal),e.street,e.kind,e.amount,
               CASE WHEN e.kind IN ('raise','bet','call') THEN e.amount_semantics END
        FROM events e LEFT JOIN roster r ON r.hand_id=e.hand_id AND r.ordinal=e.roster_ordinal
        WHERE e.hand_id=? ORDER BY e.seq""",(hand,)))


def roster(db,hand,target):
    rows=db.execute("SELECT seat,observed_name FROM roster WHERE hand_id=? AND dealt IS NOT 0 ORDER BY seat",(hand,))
    seats=tuple((s,store.resolve(target,"wepoker",name,suggest=False)["player_id"] if name else None)
                for s,name in rows)
    if not seats or any(not seat or not p for seat,p in seats):
        return None
    return seats


def settlement(row):
    data=json.loads(row["settlement_json"] or "{}") or {}
    return tuple(data.get(k) for k in ("board","blinds","winner","pot","payout","net","refund","undealt"))


def equivalent(source,hand,target,other):
    return (all(hand[k]==other[k] for k in ("sb","bb","mode","button_seat","board_raw"))
            and route(source,hand["id"])==route(target,other["id"])
            and settlement(hand)==settlement(other)
            and roster(source,hand["id"],target)==roster(target,other["id"],target))


def span(raw):
    start,end=raw.get("start"),raw.get("end_frame")
    if type(start)==type(end)==int and 0<=start<=end:
        return start,max([end]+raw.get("receipt_frames",[]))


def overlap(a,b):
    return bool(a and b and max(a[0],b[0])<=min(a[1],b[1]))


def duplicate(source,target,hand,source_hash):
    raw=json.loads(hand["raw_json"])
    interval=span(raw)
    session=Path(raw["video"]).parent.parent.name
    if not training_allowed(dict(source_sha256=source_hash,source_label=session)):
        raise Pending("来源已列入留出范围")
    signature=route(source,hand["id"])
    incoming=roster(source,hand["id"],target)
    rows=target.execute("""SELECT h.*,s.sha256,s.locator FROM hands h JOIN sources s ON s.id=h.source_id
        WHERE s.platform='wepoker' AND (s.sha256=? OR h.content_hash=? OR
        (h.sb=? AND h.bb=? AND h.mode=? AND coalesce(h.board_raw,'')=coalesce(?,'')))
        ORDER BY (s.sha256=?) DESC,h.id""",
        (source_hash,hand["content_hash"],hand["sb"],hand["bb"],hand["mode"],hand["board_raw"],source_hash))
    for existing in rows:
        same=existing["sha256"]==source_hash
        other=span(json.loads(existing["raw_json"]))
        if same and interval and other and not overlap(interval,other):
            # Equal players and wagers in two separate hands are not duplicates.
            continue
        if not same and existing["content_hash"]!=hand["content_hash"]:
            if signature!=route(target,existing["id"]):
                continue
            previous=roster(target,existing["id"],target)
            if previous and incoming and previous!=incoming:
                raise Pending("异源同动作但座位身份不一致，需复核")
        if (existing["review_status"]!="verified" or
                not equivalent(source,hand,target,existing)):
            raise Pending("疑似重复手存在账本、结算或身份冲突")
        store.audit_event(target,"live143_duplicate",dict(matched=existing["id"],
            source_sha256=source_hash,archive_hand=hand["id"],interval=interval,
            basis="session_overlap" if same else "cross_source_ledger"),
            hand_id=existing["id"],source_id=existing["source_id"],external_key=hand["external_key"])
        return True
    return False
