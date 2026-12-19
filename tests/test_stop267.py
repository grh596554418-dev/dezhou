"""Recording controls consume observed evidence but cannot settle or import hands."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro.offline_review import stop267


class StopOnReceipt(TestCase):
    def setUp(self):
        self.watch = stop267.Stop267()
        self.now = 0
        self.active = ["6d","7h","Ks",False,False]
        self.blank = [False]*5

    def sample(self, **changes):
        self.now += 100_000_000
        row = dict(capture_ns=self.now, status="ok", dealer=2, room="A",
                   layout="compact", pot=80, banner=False, board=self.active,
                   stack_candidates=[100]*9)
        row.update(changes)
        return row

    def observe(self, **changes):
        return self.watch.observe(self.sample(**changes))

    def arm(self, **changes):
        self.assertIsNone(self.observe(**changes))
        self.assertIsNone(self.watch.request(self.now))
        self.assertTrue(self.watch.pending)

    def test_no_hand_or_old_hand_never_arms_the_next(self):
        self.assertTrue(self.watch.request(self.now))
        self.observe(board=self.blank, pot=None)
        self.assertTrue(self.watch.request(self.now))
        self.observe()
        self.observe(board=self.blank, pot=None)
        self.assertTrue(self.watch.request(self.now))
        self.observe()
        self.assertTrue(self.watch.request(self.now + stop267.GAP_NS))
        self.assertFalse(self.watch.pending)

    def test_runout_insurance_animations_and_unknown_cards_do_not_stop(self):
        self.arm()
        for item in [dict(stack_candidates=[0]+[100]*8), dict(pot=None),
                     dict(status="layout_mismatch"), dict(banner=True),
                     dict(banner=True, board=self.blank, squid_animation=True),
                     dict(banner=True, board=[False]*4+[None]),
                     dict(banner=True, board=self.blank, stack_candidates=[None]*9)]:
            self.assertIsNone(self.observe(**item))
            self.assertTrue(self.watch.pending)
        self.assertIn("收池", self.observe(banner=True, board=self.blank))
        self.assertTrue(self.watch.keep_frame)
        self.assertFalse(self.watch.pending)
        self.assertIsNone(self.watch.poll(self.now+stop267.WAIT_NS))

    def test_preflop_with_no_board_requires_stable_credit(self):
        self.arm(board=self.blank)
        for stack in [100,100,230,245]:
            self.assertIsNone(self.observe(board=self.blank, banner=True, pot=None,
                                           stack_candidates=[stack]+[100]*8))
        self.assertIn("收池", self.observe(board=self.blank, banner=True, pot=None,
                                         stack_candidates=[245]+[100]*8))

    def test_source_loss_or_change_stops_without_appending_other_table(self):
        for change in [dict(room="B"), dict(room_change=True), dict(dealer=6),
                       dict(status="lobby"), dict(layout="full"), dict(status="failed")]:
            with self.subTest(change=change):
                self.arm()
                self.assertTrue(self.observe(**change))
                self.assertFalse(self.watch.pending)
                self.assertFalse(self.watch.keep_frame)

    def test_repeat_click_does_not_extend_wait(self):
        self.arm()
        deadline = self.watch.deadline
        self.watch.request(self.now+1000)
        self.assertEqual(self.watch.deadline,deadline)
        self.assertIn("超时", self.watch.poll(deadline))
        self.assertFalse(self.watch.pending)
        self.arm()
        self.assertIn("中断", self.watch.poll(self.now+stop267.GAP_NS))

    def test_duplicate_capture_is_not_an_independent_receipt(self):
        self.arm()
        row = self.sample(banner=True, board=self.blank)
        self.assertIsNone(self.watch.observe(row))
        self.assertIn("中断", self.watch.observe(row))
        self.assertFalse(self.watch.keep_frame)

    def test_blinds_after_receipt_are_not_recorded_even_if_dealer_is_obscured(self):
        self.arm()
        self.observe(banner=True)
        self.observe(banner=True)
        result = self.observe(dealer=None, board=self.blank, contributions=[3,6]+[0]*7, pot=36)
        self.assertIn("盲注",result)
        self.assertFalse(self.watch.keep_frame)

    def test_compact_caption_is_local_to_the_active_request(self):
        with patch.object(stop267, "_compact_caption",return_value=True) as match:
            frame = object()
            self.watch.observe(self.sample(pot=None), frame)
            match.assert_not_called()
            self.watch.request(self.now)
            r = self.sample(pot=None)
            before = deepcopy(r)
            self.assertIsNone(self.watch.observe(r,frame))
            self.assertEqual(before,r)
            r = self.sample(board=self.blank,pot=None)
            self.assertIn("收池", self.watch.observe(r,frame))
            self.assertIs(r["banner"],False)
            self.assertEqual(match.call_count,2)

    def test_cancel_and_rearm_require_fresh_evidence(self):
        self.arm()
        self.watch.cancel()
        self.assertFalse(self.watch.pending)
        self.assertIsNotNone(self.watch.request(self.now))
        self.assertIsNone(self.observe(banner=True, board=self.blank))
        self.assertIsNone(self.observe(banner=True, board=self.blank))
        self.arm()
