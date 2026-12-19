from unittest import TestCase
from poker_ai_pro.decision223 import RULES, diagnose
from poker_ai_pro.observation import Field
from poker_ai_pro.offline_review.identities import HistoryDirectory, SeatIdentities
from tests.test_panel83 import frame


class Decision223(TestCase):
    def test_inventory(self):
        self.assertEqual(set(RULES), set(range(1,39)))
        self.assertEqual(RULES[12].after_fold, "ignore")
        self.assertEqual(RULES[11].after_fold, "history_only")
        self.assertEqual(RULES[31].scope, "fallback")

    def test_concurrent_blockers(self):
        replay = dict(binding_error="Unconfirmed stacks at seats [1]",
                      panel_route=[dict(kind="unknown", evidence="gap")],
                      dynamic164=dict(status="blocked", detail="badges"))
        issues = diagnose(replay, dict(failure_reason=replay["binding_error"]))
        self.assertEqual([i["rule"] for i in issues], [14,16,24])

    def test_formal_unavailable_does_not_block_simulation(self):
        issues = diagnose({}, dict(ledger_status="READY", failure_reason="No configured source"))
        self.assertEqual([i["channel"] for i in issues], ["formal"])

    def test_first_editable_name_needs_no_confidence_threshold(self):
        ids = SeatIdentities(HistoryDirectory(None), lock_until_restart=True, panel_names=True)
        ids.start_playback()
        obs = frame(1,name="North")
        obs.fields["seat.3.name"] = Field("North",.12,reason="nickname_ocr")
        ids.update(obs)
        self.assertEqual(ids.panel_rows216()[2].name, "North")
        self.assertIsNone(ids.value("seat.3.name"))
