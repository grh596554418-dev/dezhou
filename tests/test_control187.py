"""Hold only bounded UI captions, while all original evidence is revoked."""
from copy import deepcopy
from types import SimpleNamespace as Obj
from unittest import TestCase

from tests import test_flicker186 as fixture
from tests.test_flicker186 import signal
from poker_ai_pro.offline_review.control187 import fast_hold


class Control187(TestCase):
    def setUp(self):
        base = self.base = fixture.Flicker186()
        base.setUp()
        self.addCleanup(base.doCleanups)
        ui = self.ui = base.ui
        ui.identities.changed_seats = set()
        ui.identities.room_changed = False
        ui.enable187()
        base.show(1)
        ui.training_frame = ui.training_result = ui.g54_input = ui.review_input = "obsolete"
        self.row = base.row
        self.history = ui.readouts.history187

    def observe(self, *, status="ok", room="T", hand="hand", street="flop", isolated=False):
        obs = Obj(source_id="desktop",status="ok",frame_id="live:1")
        state = Obj(table_id=room,hand_id=hand,street=street,status=status,
                    evidence=obs.frame_id,seats=(True,)*9,money_conflict=None)
        self.ui.before187(obs,state,isolated)

    def test_board_transition_removes_wagers_only_and_revokes_decision(self):
        ui = self.ui
        old = deepcopy(ui.latest)
        self.base.event(signal(2,changed=("board.count",),board_count=None))
        ui._superseded186(dict(seq=1))
        self.assertEqual(self.row(9)[1:4],("—","88","无"))
        self.assertIn((9,"stack"),self.history.grey)
        self.assertIsNone(ui.latest)
        self.assertIsNone(ui.review_input)
        self.assertIsNone(ui.training_frame)
        self.assertIsNone(ui.g54_input)
        self.assertEqual(old["table_readings"]["seats"][8]["bet"]["value"],12)
        self.assertEqual(ui._display187.deadline,2_100_000_000)
        self.base.clock.return_value = 2_100_000_000
        ui._display187._expire(ui._display187.ticket)
        self.assertEqual(self.row(9)[1:4],("—","—","—"))
        self.assertIsNone(ui._display187.timer)

    def test_partial_revoke_no_extension_and_no_delayed_old_timer(self):
        ui = self.ui
        deadline = ui._display187.deadline
        ticket = ui._display187.ticket
        old = ui.latest
        self.base.event(signal(2,changed=("pot.total","seat.9.bet")))
        self.assertEqual(self.row(9)[1:4],("12","88","无"))
        self.assertEqual(old["table_readings"]["seats"][8]["stack"]["value"],88)
        self.assertEqual(old["table_readings"]["seats"][8]["stack"]["status"],"known")
        self.assertTrue({(9,"stack"),(9,"bet")} <= self.history.grey)
        self.assertNotIn((1,"stack"),self.history.grey)
        self.assertEqual(ui._display187.deadline,deadline)
        self.base.clock.return_value = 350_000_000
        self.base.show(3)
        self.base.clock.return_value = 450_000_000
        self.base.show(4)
        self.assertGreater(ui._display187.deadline,deadline)
        self.base.clock.return_value = deadline
        ui._display187._expire(ticket)
        self.assertEqual(self.row(9)[1:4],("12","88","无"))
        self.assertNotIn((9,"bet"),self.history.grey)

    def test_new_source_hand_freeze_and_vacancy(self):
        self.observe()
        self.ui.identities.changed_seats={9}
        self.observe()
        self.assertFalse((9,"stack") in self.history.saved)
        self.assertEqual(self.row(4)[1:4],("0","200","无"))
        self.ui.identities.changed_seats.clear()
        for fields in (dict(room="other"),dict(hand="new"),dict(isolated=True)):
            self.observe()
            self.base.show(1)
            self.observe(**fields)
            self.assertFalse(self.history.saved)
            self.assertIsNone(self.ui._display187.timer)
            self.assertEqual(self.row(4)[1:4],("—","—","—"))

    def test_conflict_is_never_decision_evidence(self):
        self.base.event(signal(2,reason="money_conflict",status="conflict"))
        self.assertIsNone(self.ui.latest)
        self.assertIsNone(self.ui.g54_input)
        self.assertIn((3,"stack"),self.history.grey)
        self.base.event(signal(3,2,reason="source_change"))
        self.assertFalse(self.history.saved)
        self.assertIsNone(self.ui._display187.timer)

    def test_explicit_boundaries_broken_chain_and_unknown_time_fail_closed(self):
        for event in (signal(2,0),signal(2,reason="layout_change"),
                      signal(2,reason="room_change"),signal(2,reason="capture_gap"),
                      signal(2,changed=("board.count",),board_count=0),
                      signal(2,freeze92={"blocked":True}),signal(5)):
            with self.subTest(event=event):
                notice=dict(revocations186=(event,),last_clear_seq=event["seq"])
                self.assertIsNone(fast_hold(notice,-1,300_000_000))

    def test_settlement_after_unconfirmed_street(self):
        self.observe()
        self.observe(status="key_field_unconfirmed",hand=None,street=None)
        self.observe(status="ok",street="turn")
        self.assertEqual(self.row(9)[1:4],("—","88","无"))
        self.observe(status="settlement_candidate",hand=None,street=None)
        self.assertTrue(self.history.candidate)
        self.observe(status="hand_settled",hand=None,street=None)
        self.assertTrue(self.history.settled)
        self.assertEqual(self.row(9)[1:4],("—","88","无"))
        self.observe(hand="next",street="preflop")
        self.assertFalse(self.history.saved)
        self.assertFalse(self.history.settled)
