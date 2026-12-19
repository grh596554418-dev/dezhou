"""Review two new-source holdout hands and replay the next calibration batch."""
import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
from unittest.mock import patch

import cv2

from import_232726_reviewed import verified_actions
from poker_ai_pro.audit import hash_file
from poker_ai_pro.g54_preflop_approx import evaluate
from poker_ai_pro.history import store
from poker_ai_pro.history.raise_responses import counts, first_large_rows, scan
from poker_ai_pro.history.replay_import import import_verified
from poker_ai_pro.history.response_models import (
    BOOTSTRAP, CANDIDATE, GAME, ResponseModelSession, read, review_candidate,
)
from verify_g54_large_responses import distribution, rates
from verify_g54_model_update import copy_database, playback, score, write

POKER_ROOT = Path("poker_ai_pro_reports")
BATCH_AT = "2026-12-03T11:08:00+00:00"
REVIEW_AT = "2026-12-06T15:00:00+00:00"
AFTER_REVIEW = "2026-12-06T15:00:02+00:00"
# Seat 1 is at the bottom; visual clockwise action goes toward seat 9.
EVIDENCE = (
    dict(session="20261206_002927_4f38ba4a", pending_id=116, frames=[190,196,206,210,214,221,225,235,246,253,266,272,279,285],
         button=4,undealt=[5],board=["Ts","6d","2s","8d"],
         streets=["3b3 2b6 1f 9r45 8f 7f 6f 4c45 3f 2c39","2x 9x 4x","2t102 9f 4f"],
         winner=2,refund=102,pot=162,payout=158,net=110,opening_pot=33,raise_to=45,completed_frame=279,
         initial=[1554,1562,1325,1629,None,3196,5005,1200,2058]),
    dict(session="20261206_014552_f264dcdb",pending_id=123,frames=[327,331,335,339,343,347,351,355,361,367,374,381,389,396,405,410,413],
         button=4,board=["7s","6h","4d","4h","2d"],
         streets=["3b3 2b6 1f 9r57 8c57 7f 6c57 5f 4c57 3f 2c51",*["2x 9x 8x 6x 4x"]*3],
         winner=4,refund=0,pot=315,payout=306,net=246,showdown=True,opening_pot=36,raise_to=57,
         completed_frame=410,initial=[3207,3565,1260,5242,1960,1197,3001,1191,1351],
         cards={"9":["Ad","8d"],"4":["3c","3s"],"2":["Ks","9d"]}),
)


def build_reviewed_holdout(path, out, evidence=EVIDENCE):
    with patch.object(store,"utc_now",return_value=REVIEW_AT),store.transaction(path) as db:
        for hand in evidence:
            video = Path("live_recordings")/hand["session"]/"video.mp4"
            sha = hash_file(video)
            if hand.get("flop_allin"):
                actions, refunds = verified_actions(dict(hand,board=hand["board"][:3]))
                allin_seat = hand["flop_allin"]
                committed = sum(a["amount"] for a in actions if a["player"]==allin_seat)
                if committed+3!=hand["initial"][allin_seat-1]:
                    raise ValueError("All-in runout requires a proven exhausted stack")
            else:
                actions, refunds = verified_actions(hand)
            db.execute("INSERT OR IGNORE INTO sources(locator,sha256,adapter,platform,imported_utc) VALUES(?,?,?,?,?)",
                       (str(video.resolve()),sha,"reviewed_replay","wepoker",REVIEW_AT))
            source = db.execute("SELECT id FROM sources WHERE locator=? AND sha256=?",
                                (str(video.resolve()),sha)).fetchone()[0]
            key = f"manual_held_{hand['pending_id']}"
            raw = dict(review=hand,source_sha256=sha,start=hand["frames"][0],end_frame=hand["completed_frame"])
            hand_id = db.execute("""INSERT INTO hands(source_id,external_key,content_hash,sb,bb,mode,button_seat,
                    board_raw,raw_json,dedup_key,settlement_json,review_status) VALUES(?,?,?,?,?,?,?,?,?,?,?,'verified')""",
                (source,key,store.digest(raw),3,6,GAME[2],hand["button"],",".join(hand["board"]),store.json_text(raw),
                 store.digest([sha,hand["frames"][0]]),
                 store.json_text(dict(winner_seat=hand["winner"],gross_contested=hand["pot"],payout=hand["payout"],
                                      refunds=refunds)))).lastrowid
            for seat,stack in enumerate(hand["initial"],1):
                if stack is None:
                    continue
                db.execute("""INSERT INTO roster(hand_id,ordinal,observed_name,seat,dealt,stack_start)
                              VALUES(?,?,?, ?,1,?)""",(hand_id,seat,f"reviewed seat {seat}",seat,stack))
            for seq,a in enumerate(actions,1):
                db.execute("""INSERT INTO events(hand_id,seq,roster_ordinal,street,kind,amount,raw_amount,
                               amount_semantics,raw_json,provenance) VALUES(?,?,?,?,?,?,?,?,?,?)""",
                           (hand_id,seq,a["player"],a["street"],a["kind"],
                            a["raw_amount"] if a["kind"]=="raise" else a["amount"],str(a["raw_amount"]),
                            a["semantics"],store.json_text(a),a["provenance"]))
            store.audit_event(db,"reviewed_capture_hand",raw,source_id=source,hand_id=hand_id,external_key=key)
            folder=out/str(hand["pending_id"])
            folder.mkdir()
            capture=cv2.VideoCapture(str(video))
            for frame in hand["frames"]:
                capture.set(cv2.CAP_PROP_POS_FRAMES,frame)
                ok,image=capture.read()
                if not ok or not cv2.imwrite(str(folder/f"{frame}.png"),image):
                    raise ValueError("Missing review evidence frame")
            capture.release()
    return first_large_rows(scan(path,GAME,AFTER_REVIEW,""))


def bins(rows):
    return {str(i):dict(counts(rs),hands=len({r["hand_id"] for r in rs}))
            for i in range(3) for rs in [[r for r in rows if min(r["prior_call_count"],2)==i]]}


def category_scores(training, holdout):
    result={}
    for i in range(3):
        rows=[r for r in holdout if min(r["prior_call_count"],2)==i]
        if not rows:
            continue
        p=[rates(r,r["raise_to"],r["active"],r["prior_call_count"],r["raise_active"],
                 training,training,"sequential")[0] for r in rows]
        result[str(i)]=dict(brier=sum(sum((value-(action==r["action"]))**2
                        for action,value in zip(("fold","call","raise"),model)) for r,model in zip(rows,p))/len(rows),
                        mean=[sum(model[j] for model in p)/len(rows) for j in range(3)])
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--samples",type=int,default=4000)
    args=parser.parse_args()
    out=args.out
    out.mkdir(parents=True)
    clone=out/"history_clone.sqlite"
    copy_database(POKER_ROOT/"g54_v14_update/history_clone.sqlite",clone)
    with patch.object(store,"utc_now",return_value=BATCH_AT):
        imported=import_verified(Path("poker_ai_pro_history.sqlite"),clone,[1117,1118])
        duplicate=import_verified(Path("poker_ai_pro_history.sqlite"),clone,[1117,1118])
    assert imported=={"inserted":2,"skipped":0} and duplicate=={"inserted":0,"skipped":2}
    with closing(store.connect(clone,read_only=True)) as db:
        old, = read(db,BOOTSTRAP)
        previous_new,candidate=read(db,CANDIDATE)
    held=build_reviewed_holdout(out/"new_source_holdout.sqlite",out)
    assert len({r["source_sha256"] for r in held})==2 and len({r["hand_id"] for r in held})==2
    assert {r["hand_id"] for r in held}.isdisjoint({r["hand_id"] for r in old["rows"]+candidate["rows"]})
    with patch.object(store,"utc_now",return_value=AFTER_REVIEW):
        verdict=review_candidate(clone,candidate["model_id"],held,score)
    assert not verdict["enabled"]
    prior_keys={(r["hand_id"],r["seq"]) for r in previous_new["rows"]}
    just_entered=[r for r in candidate["rows"] if (r["hand_id"],r["seq"]) not in prior_keys]
    write(out/"assessment.json",dict(imported=imported,repeated=duplicate,
        old=bins(old["rows"]),previous_candidate=bins(previous_new["rows"]),candidate=bins(candidate["rows"]),
        this_batch=bins(just_entered),holdout=bins(held),holdout_hands=distribution(held),held_rows=held,
        by_category_old=category_scores(old["rows"],held),by_category_candidate=category_scores(candidate["rows"],held),
        reviewed_hands=EVIDENCE,verdict=verdict))
    for frame,source in [(201,POKER_ROOT/"g54_v11_acceptance/000717_201/conditions.jsonl"),
                         (1664,POKER_ROOT/"g54_v5_replay_1664_decisions.jsonl")]:
        record=playback(source)
        old_ev=evaluate(record,samples=args.samples,history_db=clone,model_session=ResponseModelSession())
        strict=evaluate(record,samples=args.samples,history_db=clone,shadow_response_model=candidate)
        later=evaluate(record,samples=args.samples,history_db=clone,shadow_response_model=candidate,
                       shadow_history_as_of=AFTER_REVIEW)
        write(out/f"{frame}.json",dict(active=old_ev,historical_shadow=strict,later_evidence_shadow=later))


if __name__=="__main__":
    main()
