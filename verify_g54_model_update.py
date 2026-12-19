"""Three-time-window acceptance of automatic candidate refresh, on a cloned history."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from unittest.mock import patch

from poker_ai_pro.g54_preflop_approx import evaluate
from poker_ai_pro.history import store
from poker_ai_pro.history.raise_responses import counts, first_large_rows, scan
from poker_ai_pro.history.replay_import import import_verified
from poker_ai_pro.history.response_models import (
    ASSESSMENT, BOOTSTRAP, CANDIDATE, GAME, ResponseModelSession, read, review_candidate,
)
from verify_g54_baseline import END_CUTOFF, HELD_SOURCES
from verify_g54_large_responses import distribution, forecast, hands, rates

BATCH_IDS = (1115,1116)
BATCH_TIME = "2026-12-01T16:16:00+00:00"
ASSESS_TIME = "2026-12-06T16:00:00+00:00"
REMOVED_IDS = (1,5,1117,1118,*range(1119,1133),*BATCH_IDS)


def copy_database(source, target):
    with closing(store.connect(source,read_only=True)) as src, closing(sqlite3.connect(target)) as dst:
        src.backup(dst)


def stage_a(path):
    # This is an isolated copy. Keep older identities, audits and duplicate decisions.
    with store.transaction(path) as db:
        marks = ",".join("?" for _ in REMOVED_IDS)
        db.execute(f"DELETE FROM duplicate_reviews WHERE first_hand IN ({marks}) OR second_hand IN ({marks})",
                   REMOVED_IDS+REMOVED_IDS)
        for table in ("audits","opponent_reveals","preflop_opportunities","events","roster","hands"):
            key = "id" if table=="hands" else "hand_id"
            db.execute(f"DELETE FROM {table} WHERE {key} IN ({marks})",REMOVED_IDS)


def score(training, holdout):
    rows = [rates(r,r["raise_to"],r["active"],r["prior_call_count"],
                  r["raise_active"],training,training,"sequential")[0] for r in holdout]
    groups = hands(holdout)
    outcomes = ("fold","call","raise")
    seat_score = sum(sum((prob-(outcomes[i]==r["action"]))**2 for i,prob in enumerate(p))
                     for r,p in zip(holdout,rows))/len(holdout)
    predictions = [forecast(h,training,training,"sequential") for h in groups]
    keys = [f"{n}:{r}" for n in range(3) for r in (0,1)]
    hand_score = sum(sum((p.get(k,0)-(k in distribution(h)["joint"]))**2 for k in keys)
                     for h,p in zip(groups,predictions))/len(groups)
    joint = {k:sum(p.get(k,0) for p in predictions)/len(groups) for k in keys}
    return dict(seat_brier=seat_score,hand_brier=hand_score,joint=joint,
                calls=[sum(joint[f"{n}:{r}"] for r in (0,1)) for n in range(3)],
                reraised=sum(joint[f"{n}:1"] for n in range(3)),
                mean_seat=[sum(p[i] for p in rows)/len(rows) for i in range(3)])


def playback(path):
    with path.open(encoding="utf-8") as stream:
        return next(row for line in stream if (row:=json.loads(line)).get("ledger_status")=="READY")


def write(path, payload):
    with path.open("x",encoding="utf-8") as dst:
        json.dump(payload,dst,indent=2,ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history",type=Path,default=Path("poker_ai_pro_history.sqlite"))
    parser.add_argument("--pending-archive",type=Path,default=Path("poker_ai_pro_replay.sqlite"))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--samples",type=int,default=10000)
    parser.add_argument("--prepare-only",action="store_true")
    args=parser.parse_args()
    args.out.mkdir(parents=True)
    destination=args.out/"history_clone.sqlite"
    copy_database(args.history,destination)
    stage_a(destination)
    with patch.object(store,"utc_now",return_value=BATCH_TIME):
        pending = import_verified(args.pending_archive,destination,[1])
        inserted = import_verified(args.history,destination,BATCH_IDS)
        repeated = import_verified(args.history,destination,BATCH_IDS)
    with closing(store.connect(destination,read_only=True)) as db:
        old, = read(db,BOOTSTRAP)
        candidate, = read(db,CANDIDATE)
        assert db.execute("PRAGMA integrity_check").fetchone()[0]=="ok"
        assert not db.execute("PRAGMA foreign_key_check").fetchall()
    assert pending==dict(inserted=0,skipped=0)
    assert inserted==dict(inserted=2,skipped=0)
    assert repeated==dict(inserted=0,skipped=2)
    # Segment C is read exclusively from the original, never inserted into the model clone.
    holdout=[r for r in first_large_rows(scan(args.history,GAME,END_CUTOFF,""))
             if r["source_sha256"] in HELD_SOURCES]
    with patch.object(store,"utc_now",return_value=ASSESS_TIME):
        verdict=review_candidate(destination,candidate["model_id"],holdout,score)
    assert not verdict["enabled"]
    roots=Path("poker_ai_pro_reports")
    real={201:playback(roots/"g54_v11_acceptance/000717_201/conditions.jsonl"),
          1664:playback(roots/"g54_v5_replay_1664_decisions.jsonl")}
    session=ResponseModelSession()
    q=dict(real[1664]["input_snapshot"]["replay"])
    assert session.pin(destination,q)["model_id"]==old["model_id"]
    # Simulate a passing review only in a disposable clone, to test rollover.
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as temporary:
        pin_path=Path(temporary)/"pin.sqlite"
        copy_database(destination,pin_path)
        pin = ResponseModelSession()
        assert pin.pin(pin_path,q)["model_id"]==old["model_id"]
        published = "2026-12-02T00:00:00+00:00"
        with patch.object(store,"utc_now",return_value=published),store.transaction(pin_path) as db:
            store.audit_event(db,ASSESSMENT,dict(candidate_id=candidate["model_id"],enabled=True,
                                                 synthetic_pin_test=True))
        later=dict(q,timestamp="2026-12-02T00:01:00+00:00")
        assert pin.pin(pin_path,later)["model_id"]==old["model_id"]
        assert pin.pin(pin_path,dict(later,hand_id="next-hand-pin-test"))["model_id"]==candidate["model_id"]
    write(args.out/"assessment.json",dict(imported=inserted,repeated=repeated,pending=pending,
          old=counts(old["rows"]),candidate=counts(candidate["rows"]),holdout=distribution(holdout),
          old_hands=len(hands(old["rows"])),candidate_hands=len(hands(candidate["rows"])),
          verdict=verdict, active_model=old["model_id"], shadow_only=True, pin_rotation="PASS",
          batch_clock=BATCH_TIME,assessment_clock=ASSESS_TIME))
    if args.prepare_only:
        return
    for frame,record in real.items():
        q=record["input_snapshot"]["replay"]
        baseline=evaluate(record,history_db=destination,samples=args.samples,shadow_response_model=old)
        shadow=evaluate(record,history_db=destination,samples=args.samples,shadow_response_model=candidate)
        deployed=evaluate(record,history_db=destination,samples=args.samples,model_session=session)
        assert baseline["estimates"]==deployed["estimates"]
        if frame==201:
            assert shadow["estimates"]==baseline["estimates"]
        else:
            assert shadow["estimates"]!=baseline["estimates"]
        write(args.out/f"{frame}.json",dict(frame=frame,decision_time=q["timestamp"],old=baseline,
                                           shadow=shadow,deployed=deployed))


if __name__=="__main__":
    main()
