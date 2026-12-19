import os
from unittest import TestCase, skipUnless

from poker_ai_pro.offline_review import squid_ui166 as ui
from tests import test_squid_ui166 as fixtures


class Review206(TestCase):
    def test_popup_numbers_follow_clockwise_seats(self):
        f = fixtures.examples.DynamicEvidence()
        f.setUp()
        f.frame(1,9,unknown=(8,2))
        self.assertIn("3、9 号位",ui.review206(f.d,f.d.screen()))
        f.ids.transitions = {9:"occupied"}
        self.assertIn("2 号位",ui.review206(f.d,None))

    def test_math_never_infers_away_holders(self):
        self.assertIn("54 BB",ui.estimate206(9,6,[1,0],2,6))
        self.assertIn("48 BB",ui.estimate206(9,6,[0,0],2,6))
        self.assertIn("未对齐",ui.estimate206(9,6,[1,0],3,6))
        self.assertIn("暂停结算",ui.estimate206(7,6,[0,2],2,6))


@skipUnless(os.environ.get("POKER_TEST_TK") == "1", "Tk desktop")
class Form206(TestCase):
    view = fixtures.Widgets166.view
    setup_form = fixtures.Widgets166.setup_form

    def _move(self,p,f,bar,clock,**kwargs):
        f.frame(1,8,(8,),6,opening=False,**kwargs)
        p.review_input = f.o,f.st,1,(834,1478)
        clock.return_value = f.o.capture_ns + 1

    def test_shortcut_never_commits(self):
        p,f,bar,clock = self.setup_form()
        self._move(p,f,bar,clock,unknown=(8,2))
        bar.refresh(True)
        bar.load()
        self.assertIn("3 号位",bar.preview.cget("text"))
        bar.yes206.invoke()
        self.assertEqual(bar.options[8].get(),"有")
        self.assertEqual(bar.options[2].get(),"待核")
        self.assertIsNone(f.d.ledger.current)
        bar.no206.invoke()
        self.assertEqual(bar.options[2].get(),"无")
        bar.commit()
        self.assertIsNone(f.d.ledger.current)
        self.assertIn("原因",bar.notice.cget("text"))
        bar.reason.current(0)
        bar.commit()
        self.assertIsNotNone(f.d.ledger.current)
        self.assertEqual(f.d.latest["status"],"blocked")

    def test_badge_changed_before_commit(self):
        p,f,bar,clock = self.setup_form()
        self._move(p,f,bar,clock,unknown=(1,))
        bar.reason.current(0)
        bar.commit()
        self.assertIsNone(f.d.ledger.current)
        self.assertIn("重新读取",bar.notice.cget("text"))
        bar.refresh(True)
        self.assertIsNone(bar.form_key)

    def test_capture_gap_invalidates_even_when_values_return(self):
        p,f,bar,clock = self.setup_form()
        self._move(p,f,bar,clock,gap=True)
        self._move(p,f,bar,clock)
        bar.reason.current(1)
        bar.commit()
        self.assertIsNone(f.d.ledger.current)
        self.assertIn("重新读取",bar.notice.cget("text"))
