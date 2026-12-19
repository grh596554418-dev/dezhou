"""End-of-recording import audit. Only the verified primary ledger can write.

The review index and auxiliary video enrich the explanation after the commit.
Neither source supplies actions, identity evidence or authority to import.
"""
from collections import Counter
from contextlib import closing
import json
from pathlib import Path

from .. import batch115 as files
from ..history import replay_import, response_models, store
from . import dedup143
from .receipt142 import identities, Pending


def _match(source, target, hand, sha):
    """Detect an overlap or a matching ledger before treating it as a duplicate."""
    incoming = dedup143.span(json.loads(hand["raw_json"]))
    signature = replay_import._action_signature(source,hand["id"])
    matches = []
    for other in target.execute("""
        SELECT h.*,s.sha256 FROM hands h JOIN sources s ON s.id=h.source_id
        WHERE s.platform='wepoker' AND (s.sha256=? OR h.content_hash=? OR
          (h.sb=? AND h.bb=? AND h.mode=? AND coalesce(h.board_raw,'')=coalesce(?,'')))
        ORDER BY h.id""",(sha,hand["content_hash"],hand["sb"],hand["bb"],hand["mode"],hand["board_raw"])):
        if other["sha256"]==sha:
            interval = dedup143.span(json.loads(other["raw_json"]))
            if not incoming or not interval:
                raise Pending("同一录像的时间区间不完整")
            if not dedup143.overlap(incoming,interval) and other["external_key"]!=hand["external_key"]:
                continue
            if incoming!=interval:
                raise Pending("同场旧手牌的起止帧与本次不一致")
        elif (hand["content_hash"]!=other["content_hash"]
              and (not signature or signature!=replay_import._action_signature(target,other["id"]))):
            continue
        if (other["review_status"]!="verified" or
                not dedup143.equivalent(source,hand,target,other)):
            raise Pending("疑似重复，已有记录的身份、动作、桌规或结算不一致")
        matches.append(other["id"])
    if len(matches)>1:
        raise Pending("多条历史记录同时匹配")
    return matches[0] if matches else None


def commit(archive, history, approved, guard, *, bound):
    """Record the outcome of every hand, including a second pass on the same clip."""
    notes = {}
    fresh = {}
    def decide(source,target,hand,origin):
        key = hand["id"]
        sha = origin["sha256"]
        try:
            if not response_models.training_allowed(dict(source_sha256=sha,
                    source_label=Path(origin["locator"]).parent.name)):
                raise Pending("来源已列入留出范围")
            if bound:
                identities(source,target,hand,origin)
            matched = _match(source,target,hand,sha)
            if matched is not None:
                notes[key] = dict(status="duplicate",history_id=matched,reason="与已核实的历史手牌相同")
            elif replay_import._sheet_duplicate(source,target,hand):
                notes[key] = dict(status="duplicate",reason="同场手录表的牌面、赢家和净赢匹配")
            elif replay_import._duplicate(source,target,hand,sha):
                raise Pending("已有相近历史，无法唯一排除重复")
            else:
                fresh[key] = hand['content_hash']
                return False
        except Pending as exc:
            notes[key] = dict(status="blocked",reason=str(exc))
        return True

    result = replay_import.import_verified(archive.db,history,approved,guard=guard,target_guard=decide)
    missing = set(approved)-notes.keys()
    if len(missing)!=result["inserted"]:
        raise ValueError("录像写入数量与已核实候选不符")
    if missing:
        with closing(store.connect(history,read_only=True)) as db:
            for key in missing:
                ids = [r[0] for r in db.execute("""
                    SELECT h.id FROM hands h JOIN sources s ON s.id=h.source_id
                    JOIN audits a ON a.hand_id=h.id WHERE a.code='verified_replay_auto_import'
                    AND json_extract(a.details_json,'$.archive_hand')=?
                    AND s.sha256=? AND h.content_hash=? AND h.review_status='verified'""",
                    (key,archive.sha256,fresh[key]))]
                if len(ids)!=1:
                    raise ValueError("入库后的手牌编号或来源核验失败")
                notes[key] = dict(status="inserted",reason="主录像核验后新增",history_id=ids[0])
    return dict(result,decisions183=notes)


def _bound(video,state,report):
    path = Path(report["path"]).resolve()
    if path.parent!=Path(video).resolve().parent:
        raise ValueError("审核结果未绑定本场目录")
    data = files.read(path)
    if data["video_sha256"]!=state["video_sha256"] or data["frames_sha256"]!=state["frames_sha256"]:
        raise ValueError("审核结果未绑定本场录像和时间轴")
    return data


def write(video,state,archive,result,report178,review):
    data = _bound(video,state,report178)
    secondary = _bound(video,state,review) if review.get("path") else {}
    decisions = result["decisions183"].copy()
    live = []
    if result.get("reconciliation145"):
        recon = files.read(Path(result["reconciliation145"]["path"]))
        if recon["video_sha256"]!=archive.sha256:
            raise ValueError("对账结果属于另一录像")
        for row in recon["rows"]:
            key = row["final_id"]
            if row["live_id"] is not None:
                live.append(row)
            if key is not None and row["status"]!="final_only":
                status = "confirmed" if row["status"]=="confirmed" else "blocked"
                decisions.setdefault(key,dict(status=status,history_id=row["live_id"],reason=row["reason"]))
    counts = Counter()
    groups = []
    with closing(store.connect(archive.db,read_only=True)) as db:
        for hand in data["hands"]:
            parts = []
            for part in hand["parts"]:
                key = part["id"]
                row = db.execute("""SELECT h.raw_json,h.review_status,h.content_hash FROM hands h
                     JOIN sources s ON s.id=h.source_id WHERE h.id=? AND s.sha256=?""",
                     (key,archive.sha256)).fetchone()
                raw = json.loads(row["raw_json"])
                if (store.digest(raw)!=row["content_hash"] or row["review_status"]!=part["status"]
                        or raw["start"]!=part["start"] or raw["end_frame"]!=part["end"]):
                    raise ValueError("待审片段与回放库不一致")
                note = decisions.pop(key,None)
                if not note:
                    if row["review_status"]=="verified":
                        note=dict(status="blocked",reason="无法唯一匹配实时账本，保留复核")
                    else:
                        note=dict(status="pending",reason="主录像未完整核验")
                counts[note["status"]] += 1
                parts.append(dict(id=key,start=part["start"],end=part["end"],**note,
                    reasons=raw.get("pending_reasons",[]),first_failure=raw.get("first_failure160"),
                    unconfirmed_seats=raw.get("unconfirmed_seats160",[]),
                    caption=raw.get("caption181"),receipt=raw.get("receipt_frames",[]),
                    terminal=part["terminal"],board=part["board"],dealer=part["dealer"],
                    basis=raw.get("review_basis"),bounds=part.get("boundary"),
                    actions=len((raw.get("observed_route") or {}).get("actions",[]))))
            groups.append(dict(number=hand["number"],start=hand["start"],end=hand["end"],
                              pair=hand["pair"],parts=parts,links=hand["links"]))
    if decisions or counts["inserted"]!=result["inserted"]:
        raise ValueError("主录像写入结果与片段数不符")
    stats = {k:counts[k] for k in ("inserted","confirmed","duplicate","blocked","pending")}
    payload=dict(schema=183,video_sha256=archive.sha256,frames_sha256=state["frames_sha256"],
        groups=groups,counts=stats,live=live,
        auxiliary=dict(role="review_only",status=review.get("status"),
            candidate_ids=secondary.get("verified",[]),fragments=len(secondary.get("parts",[]))))
    digest = files._digest(payload)
    path = Path(video).with_name("import183-"+digest[:16]+".json")
    if not path.exists():
        files.publish(path,payload)
    if files._digest(files.read(path))!=digest:
        raise ValueError("逐手入库报告校验失败")
    return dict(path=str(path),groups=len(groups),**stats)
