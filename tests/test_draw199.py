"""An expiring dealing animation may switch only to fresh direct seat evidence."""
from unittest import TestCase

from tests import test_independent192 as fixture


class Draw199(TestCase):
    def setUp(self):
        self.t = fixture.Independent192()
        self.t.setUp()
        self.t.show(self.t.frame(1,"ok","hand","preflop"))

    def deal(self, i=16):
        raw = self.t.frame(i,"board_in_transition")
        raw["seats"][5]["stack"]["value"] = 1137
        for row in raw["seats"]:
            row["bet"]["value"] = 54
            for k in ("stack","squid"):
                item = row[k]
                item.update(frame=raw["frame"],evidence=raw["frame"],source="frame",
                            raw=dict(value=item["value"]))
        return raw

    def test_slow_deal_shows_only_new_seat_readings_not_old_wagers(self):
        t = self.t
        raw = self.deal()
        t.show(raw)
        self.assertFalse(t.history.saved)
        self.assertFalse(t.view.stable.accepted)
        self.assertEqual(t.history.independent_until,raw["valid_until_ns"])
        t.view.expire187(2_300_000_000)
        self.assertEqual(t.seat(6)[1:5],["—","1137","无","—"])
        self.assertTrue(all(t.seat(k)[1] == "—" for k in range(1,10)))
        self.assertEqual(t.view.advice.get(),"")
        t.view.expire187(raw["valid_until_ns"])
        self.assertEqual(t.seat(6)[1:4],["—","—","—"])

    def test_short_deal_and_incomplete_or_stale_evidence_keep_original_expiry(self):
        for mismatch in (None, dict(raw={"value":"present"}),dict(source="squid86"),
                         dict(evidence="other"),dict(held=True),dict(status="unknown")):
            with self.subTest(mismatch=mismatch):
                t = self.t
                t.show(t.frame(1,"ok","hand","preflop"))
                raw = self.deal(16 if mismatch else 3)
                if mismatch:
                    raw["seats"][8]["squid"].update(mismatch)
                t.show(raw)
                self.assertIsNone(t.history.independent_until)
                self.assertEqual(t.seat(6)[1:4],["—","2415","无"])
                t.view.expire187(2_100_000_000)
                self.assertEqual(t.seat(6)[1:4],["—","—","—"])
