"""Verified round captions never become selectable evidence."""
from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase

from poker_ai_pro.offline_review.display187 import COUNTER
from poker_ai_pro.offline_review.panel import Panel
from poker_ai_pro.offline_review.readouts import display_locks218
from tests import test_dynamic164 as dynamic, test_readouts186 as ui


class Display218(TestCase):
    def setUp(self):
        f = dynamic.DynamicEvidence()
        f.setUp()
        self.assertEqual(f.pair(1,9,(1,9),6),"verified")
        self.d = f.d
        v = ui.Readouts186()
        v.setUp()
        self.view = v.v
        self.now = 710_000_000
        self.view.enable187(lambda:self.now)
        p = self.p = Panel.__new__(Panel)
        p.desktop = p.playing = True
        p.tracker = SimpleNamespace(dynamic164=self.d)
        p.readouts = self.view
        p.identities = SimpleNamespace(display_labels=lambda:tuple("abcdefghi"),can_edit=lambda s:False)
        p.training_advice = p.confirmed_readings = ()
        r = self.reading = ui.frame(7)
        r.update(current=True,status="ok",state_status="ok",boundary=("desktop","T","desktop:1","flop"))
        r["table"]["squid.remaining"] = ui.value(None,"unknown")
        for seat in (1,2,9):
            r["seats"][seat-1]["squid"] = ui.value(None,"unknown")
        locks = dict(serial=self.d.ledger.serial,source_hand="desktop:1",source_ns=400_000_000,
                     remaining=6,owners={"1":"present","2":"absent","9":"present"})
        self.d.latest.update(frame_id=r["frame"],capture_ns=r["capture_ns"],locks218=locks)

    def show(self):
        before = deepcopy(self.reading)
        self.p._write_readouts(dict(table_readings=self.reading))
        self.assertEqual(before,self.reading)
        return [v[3].get() for v in self.view.values]

    def test_held_and_free_and_count_rendered_only(self):
        rows = self.show()
        self.assertEqual((rows[0],rows[1],rows[-1]),("有（沿）","有（沿）","无（沿）"))
        self.assertIn("剩余鱿鱼 6（沿）",self.view.head.get())
        self.assertIn("沿用",self.view.source.get())
        for key in (COUNTER,(9,"squid")):
            self.assertEqual(self.view.history187.saved[key].text,"")
        self.assertIsNone(self.view.stable.accepted[(9,"squid")]["value"])
        self.assertIsNone(self.view.stable.accepted["squid.remaining"]["value"])
        self.view.expire187(self.reading["valid_until_ns"])
        self.assertEqual(self.view.values[1][3].get(),"—")
        self.assertNotIn("（沿）",self.view.head.get())

    def test_no_stale_reuse_across_hand_or_round(self):
        self.show()
        self.d.latest["locks218"]["serial"] += 1
        self.assertNotIn("有（沿）",self.show())
        self.assertNotIn("（沿）",self.view.head.get())
        self.d.latest["locks218"]["serial"] -= 1
        self.reading["boundary"] = ("desktop","T","desktop:2","preflop")
        self.assertNotIn("有（沿）",self.show())
        self.assertNotIn("（沿）",self.view.head.get())

    def test_mismatch_or_blocked_packet_rejected(self):
        for change in (dict(status="blocked"),dict(capture_ns=123),dict(frame_id="else")):
            with self.subTest(change=change):
                other = SimpleNamespace(ledger=self.d.ledger,latest=dict(self.d.latest,**change))
                self.assertIs(display_locks218(self.reading,other),self.reading)
        self.d.latest["locks218"]["owners"]["1"] = "absent"
        self.assertIs(display_locks218(self.reading,self.d),self.reading)

    def test_direct_dynamic_packet_honors_clockwise_order(self):
        f = dynamic.DynamicEvidence()
        f.setUp()
        f.d = dynamic.Dynamic164(6,panel_names=True)
        self.assertEqual(f.pair(1,9,(1,9),6),"verified")
        f.frame(1,9,(1,9),6,unknown=(2,9))
        self.p.tracker.dynamic164 = f.d
        self.reading.update(frame=f.o.frame_id,capture_ns=f.o.capture_ns)
        self.reading["seats"][0]["squid"] = ui.value("present")
        self.reading["table"]["squid.remaining"] = ui.value(6)
        rows = self.show()
        self.assertEqual(rows[1],"有（沿）")
        self.assertEqual(rows[-1],"无（沿）")
        self.assertNotIn("（沿）",self.view.head.get())

    def test_direct_and_conflicting_data_do_not_turn_into_locks(self):
        self.reading["seats"][0]["squid"] = ui.value("present")
        self.assertEqual(self.show()[0],"有")
        self.reading["seats"][0]["squid"] = ui.value(None,"conflict")
        self.assertIs(display_locks218(self.reading,self.d),self.reading)
