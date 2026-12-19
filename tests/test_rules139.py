from unittest import TestCase
from poker_ai_pro.observation import Field
from poker_ai_pro.state import StateTracker
from tests.test_squid86 import view


class Rules139(TestCase):
    def test_both_stakes_open_with_actual_post_values(self):
        for unit in (2,3):
            t = StateTracker(require_table_id=False,ante=unit,game="classic-squid")
            t.apply(view(1,ante=unit))
            s = t.apply(view(2,ante=unit))
            self.assertEqual((s.status,s.hand_start_kind),("ok","opening"))
            self.assertEqual(t.rules139["observed_ante"],unit)

    def test_mismatch_not_released_by_a_missing_frame(self):
        t = StateTracker(require_table_id=False,ante=3,game="classic-squid")
        self.assertEqual(t.apply(view(1,ante=2)).status,"table_rules_conflict")
        self.assertEqual(t.apply(view(2,opening=False)).status,"table_rules_conflict")
        t.apply(view(3))
        self.assertEqual(t.apply(view(4)).status,"ok")

    def test_ordinary_mode_rejects_consistent_squid_evidence(self):
        t = StateTracker(require_table_id=False,ante=3,game="standard")
        t.apply(view(1,(1,)))
        self.assertNotIn("game",t.rules139["conflicts"])
        self.assertEqual(t.apply(view(2)).status,"table_rules_conflict")
        self.assertEqual(t.apply(view(3,(1,))).status,"table_rules_conflict")

    def test_wrong_seats_do_not_certify_a_limit(self):
        t = StateTracker(require_table_id=False,ante=3)
        obs = view(1)
        obs.fields.update({"seat.9.bet":Field(0,.9),"seat.6.bet":Field(3,.9)})
        t.apply(obs)
        self.assertEqual(t.rules139["status"],"unknown")
