"""Nine-seat same-frame badge proof through the real worker and EV checks."""
from contextlib import closing
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from poker_ai_pro.base73 import digest, run
from poker_ai_pro.g54.state import TableState
from poker_ai_pro.offline_review import squid_ui79
from poker_ai_pro.offline_review.training_capture import TrainingAdvice, display
from poker_ai_pro.offline_review.unified69 import estimate
from poker_ai_pro.squid_proof101 import capture
from poker_ai_pro.verify81 import verify
from tests.test_squid_proof101 import example


def _json(record):
    return json.loads(json.dumps(record, allow_nan=False))


def _advance(record, obs):
    """Fresh evidence and frame, same legal decision."""
    record = deepcopy(record)
    state, replay = (record["input_snapshot"][k] for k in ("state", "replay"))
    obs = replace(obs, frame_id="desktop:3", capture_ns=obs.capture_ns+300_000_000)
    state.update(revision=3, evidence=obs.frame_id, valid_until_ns=state["valid_until_ns"]+300_000_000)
    replay.pop("squid_proof101")
    replay.update(frame=3, state_version=3, source_sha256="c"*64)
    replay["squid_counter_evidence"].update(frame=3, capture_frame_id=obs.frame_id,
                                             capture_ns=obs.capture_ns)
    replay["squid_evidence86"]["frame"] = obs.frame_id
    record["input_snapshot"]["replay"] = capture(TableState(**state),replay,obs,range(1,10))
    return record


class Training101(TestCase):
    def test_raw_input_unchanged_and_equivalent_to_explicit_owner(self):
        for unit, held in ((2,True), (3,False)):
            r = _json(example(unit=unit, held=held)[0])
            snapshot = r["input_snapshot"]
            before = deepcopy(r)
            q = _json(run(r,refine=False,samples=24))
            self.assertEqual(r, before)
            self.assertIsNone(snapshot["state"]["squid_owners"][0])
            self.assertIsNone(snapshot["replay"]["observed_squid"]["ownership"][0])
            self.assertEqual(q["baseline"]["input_sha256"], digest(snapshot))
            self.assertEqual(verify(q,snapshot=snapshot)["status"],"verified")
            facts = q["baseline"]["settlement95"]
            part = q["baseline"]["squid86"]
            self.assertEqual(part["reason"], "nine_dealt_conservation")
            self.assertEqual(part["recovery101"], facts["recovery101"])
            self.assertEqual(part["recovery101"]["raw_owners"], snapshot["state"]["squid_owners"])
            self.assertEqual(facts["owners"][0], "present" if held else "absent")
            self.assertIs(q["baseline"]["squid79"]["hero_holds"],held)
            direct = deepcopy(r)
            snap = direct["input_snapshot"]
            for key in ("squid_proof101", "squid_counter_evidence", "squid_evidence86"):
                snap["replay"].pop(key)
            snap["state"]["squid_owners"][0] = facts["owners"][0]
            snap["replay"]["observed_squid"]["ownership"][0] = facts["owners"][0]
            control = _json(run(direct,refine=False,samples=24))
            self.assertEqual(control["actions"],q["actions"])
            self.assertEqual(control["baseline"]["payoff"],q["baseline"]["payoff"])

    def test_missing_or_conflicting_proof_cannot_unlock_single_unknown(self):
        original = _json(example()[0])
        for damage in ("absent", "corrupt", "conflict", "settlement", "second_unknown",
                       "replaced_raw", "eight_seat_proof"):
            r = deepcopy(original)
            replay = r["input_snapshot"]["replay"]
            if damage == "absent":
                replay.pop("squid_proof101")
            elif damage == "corrupt":
                replay["squid_proof101"]["digest"] = "0"*64
            elif damage == "replaced_raw":
                replay.pop("squid_proof101")
                r["input_snapshot"]["state"]["squid_owners"][0] = "absent"
                replay["observed_squid"]["ownership"][0] = "absent"
            elif damage == "eight_seat_proof":
                replay["round_evidence86"] = {"prior": {}, "current": {}}
            elif damage == "second_unknown":
                r["input_snapshot"]["state"]["squid_owners"][3] = None
                replay["observed_squid"]["ownership"][3] = None
            else:
                replay["squid_evidence86"]["reason"] = "holder_conflict" if damage=="conflict" else damage
            q = run(r,refine=False,samples=12)
            self.assertEqual(q["baseline"]["level"], "blocked", damage)
            self.assertNotIn("squid79",q["baseline"])
            self.assertTrue(all(row["total_ev"] is None for row in q["actions"]))
            self.assertFalse(estimate(q,display,require_verified=True,snapshot=r["input_snapshot"])["actions"])

    def test_independent_check_rejects_modified_summary_or_certificate(self):
        r = _json(example()[0])
        snapshot = r["input_snapshot"]
        q = _json(run(r,refine=False,samples=24))
        for damage in ("digest", "counter", "raw", "remove", "owner", "value", "detail"):
            altered = deepcopy(q)
            base = altered["baseline"]
            part, facts = base["squid86"], base["settlement95"]
            if damage == "detail":
                part["detail"] = "direct"
            elif damage == "owner":
                facts["owners"][0] = "present"
            elif damage == "digest":
                part["recovery101"]["digest"] = "0"*64
            else:
                for container in (part, facts):
                    proof = container["recovery101"]
                    if damage == "remove":
                        del container["recovery101"]
                    elif damage == "raw":
                        proof["raw_owners"][0] = "absent"
                    else:
                        proof[damage] = 1 if damage == "counter" else "present"
            self.assertEqual(verify(altered)["reason"],"settlement95",damage)
            self.assertEqual(verify(altered,snapshot=snapshot)["reason"],"settlement95",damage)
        wrong = deepcopy(snapshot)
        wrong["replay"]["squid_proof101"]["digest"] = "0"*64
        q["baseline"]["input_sha256"] = digest(wrong)
        self.assertEqual(verify(q,snapshot=wrong)["status"],"rejected")
        self.assertFalse(squid_ui79.build(q,q["actions"][0],wrong)["valid"])

    def test_async_worker_reuses_confirmed_fact_and_drops_expired_evidence(self):
        record, obs = example()
        fresh = _advance(record,obs)
        self.assertIn("squid_proof101", fresh["input_snapshot"]["replay"])
        with closing(TrainingAdvice(clock=lambda:0.)) as ui, TemporaryDirectory() as tmp:
            ui.update(record)
            original = ui.job
            original.result(timeout=30)
            text = ui.update(fresh)
            self.assertIs(original,ui.job)
            self.assertEqual(ui.decision["status"],"ready",text)
            self.assertIn("鱼标已补证",text)
            self.assertIn("同帧另八席",ui.profile_text)
            path = Path(tmp)/"decision.jsonl"
            ui.log_rendered(path,3,text)
            entry = json.loads(path.read_text(encoding="utf8"))
            self.assertEqual((entry["frame"],entry["decision_frame"]),(3,2))
            self.assertEqual(entry["squid_proof101"],_json(record["input_snapshot"]["replay"]["squid_proof101"]))
            self.assertEqual(entry["baseline"]["verify81"]["status"],"verified")
            self.assertIn("鱼标已补证",entry["squid_view79"]["summary"])
            fresh["input_snapshot"]["replay"]["squid_proof101"]["digest"] = "0"*64
            ui.update(fresh)
            self.assertIsNot(ui.job,original)
            self.assertFalse(ui.decision["actions"])
            ui.job.result(timeout=30)
            self.assertIn("补证未通过",ui.update(fresh))
            self.assertEqual(ui.decision["status"],"missing_total")
            self.assertFalse(ui.decision["actions"])
