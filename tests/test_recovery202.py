"""A fresh reading may replace grey text but may never renew stale evidence."""
from unittest import TestCase

from tests import test_independent192 as fixture


class Recovery202(TestCase):
    def setUp(self):
        self.t=fixture.Independent192()
        self.t.setUp()
        self.t.show(self.frame(1))
        self.t.show(self.frame(8,missing=True))

    def frame(self,i,missing=False,hand="a",street="flop",stack=2415):
        v=self.t.frame(i,"ok",hand,street)
        for key,n in (("stack",stack),("bet",0)):
            item=v["seats"][4][key]
            item.update(value=None if missing else n,status="unknown" if missing else "known",
                        evidence=v["frame"],frame=v["frame"],source="frame",
                        raw={"value":None if missing else n})
        return v

    def test_old_text_original_deadline_and_fresh_agreement_only_in_ui(self):
        t=self.t
        self.assertTrue({(5,"bet"),(5,"stack")} <= t.history.grey)
        self.assertEqual(t.history.saved[5,"stack"].until,2_100_000_000)
        t.show(self.frame(16))
        self.assertFalse(t.history.grey)
        self.assertIsNone(t.view.stable.accepted[5,"stack"]["value"])
        self.assertIsNone(t.view.stable.accepted[5,"bet"]["value"])
        t.view.expire187(2_300_000_000)
        self.assertEqual(t.seat(5)[1:3],["0","2415"])
        t.view.expire187(3_600_000_000)
        self.assertEqual(t.seat(5)[1:3],["—","—"])

    def test_expiry_no_reuse_through_occlusion_or_withdrawal(self):
        t=self.t
        t.view.revoke186({5})
        t.show(self.frame(16))
        self.assertIn((5,"stack"),t.history.grey)
        t.view.expire187(2_100_000_000)
        self.assertEqual(t.seat(5)[1:3],["—","—"])

    def test_changed_or_mismatched_direct_evidence_cannot_replace_grey(self):
        t=self.t
        v=self.frame(16,stack=2400)
        v["seats"][4]["bet"]["evidence"]="earlier"
        t.show(v)
        self.assertTrue({(5,"bet"),(5,"stack")} <= t.history.grey)
        t.view.expire187(2_100_000_000)
        self.assertEqual(t.seat(5)[1:3],["—","—"])
        t.show(self.frame(23,stack=2400))
        self.assertEqual(t.seat(5)[2],"2400")

    def test_street_and_hand_boundaries(self):
        t=self.t
        t.show(self.frame(14,street="turn",missing=True))
        self.assertEqual(t.seat(5)[1],"—")
        t.show(self.frame(15,hand="next",street="preflop",missing=True))
        self.assertEqual(t.seat(5)[1:3],["—","—"])
        self.assertNotIn((5,"stack"),t.history.missing202)
