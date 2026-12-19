"""Versioned offline first-large-raise response snapshots."""
from contextlib import closing
from datetime import datetime, timedelta
import json

from . import store
from .raise_responses import first_large_rows, scan

GAME = (3,6,"classic_squid")
BOOTSTRAP = "large_response_bootstrap"
CANDIDATE = "large_response_candidate"
ASSESSMENT = "large_response_assessment"
# Fixed before looking at the version 14 held-out scores.
GATE = dict(new_hands=3,new_opportunities=12,holdout_hands=10,holdout_opportunities=50,
            holdout_sources=2,seat_brier_improvement=.02,hand_brier_improvement=.03)


HELD_OUT_SOURCES = frozenset({
    "3f9946f2a879eb8858906de90c9452b1a57611c39ce1d90bd8fcd2f1455ae573",
    "4bde7cbb818879d2c83d8d1a0ec1df2c0415f2e559fbbe2c26d4716158010f37",
    "8082ebe7dfb017fb83a4bd58b967c40bfb76d9171f3fb316d822e11e53fcb94e",
    "82a8b3f59b82a81939a6b73667de4370dcdc89318ba16ce461aa8d85a12e2d20",

    "14ad25a3e3109553597d79068690aa50c4339e33996bee210efcaaaa7a5ea50d",
    "07584ddcaedb3f1bcb553055f0c38dbf8a9733af4a6a7c085c7713019f650bd2",
})

HELD_OUT_ALIASES = frozenset({"video_20261204_1849","video_20261205_2001"})


def training_allowed(row):
    return (row.get("source_sha256") not in HELD_OUT_SOURCES
            and row.get("source_label") not in HELD_OUT_ALIASES)


def training_rows(db, cutoff, source=""):
    rows = first_large_rows(scan(None,GAME,cutoff,source,connection=db))
    return [row for row in rows if training_allowed(row)]


def snapshot(db):
    # SQLite timestamps have millisecond precision. Use the following tick for
    # the atomic import batch; each decision still applies its own strict cutoff.
    cutoff = (datetime.fromisoformat(store.utc_now())+timedelta(milliseconds=1)).isoformat()
    rows = training_rows(db, cutoff)
    return dict(model_id=store.digest(rows), rows=rows)


def read(db, code):
    return [dict(json.loads(row["details_json"]), recorded_utc=row["created_utc"])
            for row in db.execute("SELECT details_json,created_utc FROM audits WHERE code=? ORDER BY id",(code,))]


def refresh(db, before):
    """Persist exactly one candidate per change to the qualifying corpus."""
    after = snapshot(db)
    if before["model_id"]==after["model_id"]:
        return None
    if not read(db,BOOTSTRAP):
        store.audit_event(db,BOOTSTRAP,before)
    if not any(row["model_id"]==after["model_id"] for row in read(db,CANDIDATE)):
        store.audit_event(db,CANDIDATE,after)
    return after["model_id"]


def review_candidate(path, candidate_id, holdout, score):
    """Run the frozen gate on independent rows; publish only after it passes."""
    with store.transaction(path) as db:
        assessments = read(db,ASSESSMENT)
        candidate = next(row for row in read(db,CANDIDATE) if row["model_id"]==candidate_id)
        previous = read(db,BOOTSTRAP)[-1]
        approvals = [row for row in assessments if row["enabled"]]
        if approvals:
            approved = approvals[-1]["candidate_id"]
            previous = next(row for row in read(db,CANDIDATE) if row["model_id"]==approved)
        if any(row["candidate_id"]==candidate_id for row in assessments):
            raise ValueError("Candidate already assessed on a frozen holdout")
        training = previous["rows"]+candidate["rows"]
        used_hands = {r["hand_id"] for r in training}
        used_sources = {r["source_sha256"] for r in training}
        held_sources = {r["source_sha256"] for r in holdout}
        if used_hands.intersection(r["hand_id"] for r in holdout) or used_sources & held_sources:
            raise ValueError("Training and holdout overlap")
        if training and any(r["as_of_julian"]<=max(x["as_of_julian"] for x in training) for r in holdout):
            raise ValueError("Holdout must be later than training")
        old_keys = {(row["hand_id"],row["seq"]) for row in previous["rows"]}
        ahead = [r for r in candidate["rows"] if (r["hand_id"],r["seq"]) not in old_keys]
        before_score,after_score = (score(model["rows"],holdout) for model in (previous,candidate))
        metrics = dict(new_hands=len({r["hand_id"] for r in ahead}),new_opportunities=len(ahead),
                       holdout_hands=len({r["hand_id"] for r in holdout}),holdout_opportunities=len(holdout),
                       holdout_sources=len(held_sources),
                       **{f"{key}_improvement":before_score[key]-after_score[key]
                          for key in ("seat_brier","hand_brier")})
        failed = {key:dict(actual=metrics[key],required=value) for key,value in GATE.items()
                  if metrics[key]+1e-12<value}
        result = dict(candidate_id=candidate_id,previous_id=previous["model_id"],enabled=not failed,
                      gate=GATE,metrics=metrics,failed=failed,old=before_score,new=after_score,
                      new_rows=ahead)
        # A truly independent holdout is consumed by this promotion attempt.
        result["holdout_sources"] = sorted(held_sources)
        if any(held_sources.intersection(row["holdout_sources"]) for row in assessments):
            raise ValueError("A holdout source cannot be reused for another promotion")
        store.audit_event(db,ASSESSMENT,result)
        return result


class ResponseModelSession:
    """A decision stream pins a version at the first observed decision of each hand."""

    def __init__(self):
        self.key = None
        self.model = None

    def pin(self, path, replay):
        key = (path.resolve(),replay["source_sha256"],replay["table_id"],replay["hand_id"])
        if key!=self.key:
            with closing(store.connect(path,read_only=True)) as db:
                as_of = datetime.fromisoformat(replay["timestamp"])
                bootstrap = read(db,BOOTSTRAP)
                self.model = next((row for row in bootstrap
                    if datetime.fromisoformat(row["recorded_utc"])<=as_of),None)
                for row in read(db,ASSESSMENT):
                    if row["enabled"] and datetime.fromisoformat(row["recorded_utc"])<=as_of:
                        self.model = next(c for c in read(db,CANDIDATE) if c["model_id"]==row["candidate_id"])
                if self.model is None:
                    rows = training_rows(db, replay["timestamp"], replay["source_sha256"])
                    self.model = dict(model_id=store.digest(rows),rows=rows,recorded_utc=replay["timestamp"])
            self.key = key
        return self.model
