"""A direct unbound table may remain visible only through verified action changes."""
from types import SimpleNamespace as Obj
from unittest import TestCase

from tests import test_flicker186 as fixture, test_independent192 as direct
from tests.test_flicker186 import signal


class Control196(TestCase):
    def setUp(self):
        base = self.base = fixture.Flicker186()
        base.setUp()
        self.addCleanup(base.doCleanups)
        ui = self.ui = base.ui
        ui.identities.changed_seats = set()
        ui.identities.room_changed = False
        ui.enable187()
        self.display = ui._display187
        self.history = ui.readouts.history187
        self.show(1)

    def observe(self, source="desktop", room=None, hand=None, street=None):
        obs = Obj(source_id=source, status="ok", frame_id="live:1")
        state = Obj(table_id=room, hand_id=hand, street=street, status="key_field_unconfirmed",
                    evidence=obs.frame_id, seats=(True,)*9, money_conflict=None)
        self.ui.before187(obs, state, False)

    def show(self, i, pot=69, **fields):
        self.base.clock.return_value = i*100_000_000 + 50_000_000
        self.observe()
        raw = direct.Independent192.frame(i, "key_field_unconfirmed", pot=pot)
        fast = dict(signal(i, pot=69, collected=69, contributions=(0,)*9), **fields)
        capture = dict(seq=i, capture_ns=raw["capture_ns"], fast90=fast)
        payload = dict(table_readings=raw, status={})
        self.ui.write(payload, capture=capture, deadline=raw["valid_until_ns"])
        self.ui.latest = payload

    def test_action_only_preserves_pixels_but_withdraws_every_input_until_deadline(self):
        ui = self.ui
        ui.training_frame = ui.training_result = ui.g54_input = ui.review_input = "obsolete"
        writes = self.base.writes()
        deadline = self.display.deadline
        self.assertEqual(deadline, 2_100_000_000)
        for chain in [(signal(2),), (signal(2), signal(3,2,changed=("hero.to_act",)))]:
            self.base.event(*chain)
            ui._superseded186(dict(seq=1))
            self.assertEqual(self.base.writes(), writes)
            self.assertEqual(self.base.row(9)[1:4], ("0","2415","无"))
            self.assertEqual(self.display.deadline, deadline)
            self.assertFalse(self.history.saved)
            self.assertTrue(all(button.state == "disabled" for button in ui.readouts.buttons))
            self.assertEqual((ui.latest,ui.review_input,ui.training_frame,ui.g54_input), (None,)*4)
        self.base.clock.return_value = deadline
        self.display._expire(self.display.ticket)
        self.assertEqual(self.base.row(9)[1:4], ("—","—","—"))

    def test_partial_or_conflicting_ledger_displays_current_only(self):
        self.show(2, pot=522)
        self.assertEqual(self.ui.readouts.header_cells[2].get(), "总底池 522")
        self.assertEqual(self.base.row(9)[2], "2367")
        self.assertFalse(self.display.money_verified)
        self.base.event(signal(3, status="missing", reason="money_missing"))
        self.assertEqual(self.base.row(9)[1:4], ("—","2367","无"))
        self.assertIn((9,"stack"), self.history.grey)
        self.assertNotIn("522", self.ui.readouts.header_cells[2].get())
        self.show(4, collected=70)
        self.assertFalse(self.display.money_verified)

    def test_delayed_clear_before_a_verified_frame_does_not_hide_its_amount(self):
        self.show(5, pot=522, status="missing", reason="money_missing")
        before = self.base.writes()
        ui = self.ui
        ui.capture_worker.latest_notice.return_value = dict(
            seq=6, last_clear_seq=4, clear=False,
            revocations186=(signal(4, status="missing", reason="money_missing"),))
        ui.check_fast90()
        self.assertEqual(self.base.writes(), before)
        self.assertEqual(ui.readouts.header_cells[2].get(), "总底池 522")
        self.assertEqual(ui.fast_clear_seq, 4)
        self.base.event(signal(6,4,status="missing",reason="money_missing"))
        self.assertNotIn("522", ui.readouts.header_cells[2].get())
        self.assertEqual(self.base.row(9)[1:4], ("—","2367","无"))
        self.assertIsNone(ui.latest)

    def test_street_and_price_changes_only_remove_affected_fields(self):
        self.base.event(signal(2, changed=("seat.9.bet","pot.total")))
        self.assertEqual(self.base.row(9)[1:4], ("—","—","无"))
        self.assertEqual(self.base.row(8)[1:4], ("0","2415","无"))
        self.assertIn((8,"bet"), self.history.grey)
        self.show(3)
        self.assertFalse(self.history.grey)
        self.base.event(signal(4, 2, changed=("board.count",), board_count=4))
        self.assertEqual(self.base.row(9)[1:4], ("—","2415","无"))
        self.assertNotIn((9,"bet"), self.history.grey)
        self.assertIn((9,"stack"), self.history.grey)
        self.assertNotIn("6c", self.ui.readouts.header_cells[1].get())

    def test_unsafe_event_never_preserves_previous_wager(self):
        for kwargs in [dict(changed=("pot.total","seat.2.bet")), dict(regions=("room",)),
                       dict(geometry="full"), dict(board_count=4), dict(previous_clear_seq=2),
                       dict(regions=("board.count",)), dict(freeze92={"blocked":True}),
                       dict(changed=("board.count",)), dict(reason="money_missing", status="missing")]:
            with self.subTest(event=kwargs):
                self.ui.fast_clear_seq = -1
                self.show(1)
                self.assertIsNotNone(self.display.independent)
                self.base.event(signal(2,**kwargs))
                self.assertEqual(self.base.row(2)[1], "—")
                self.assertIsNone(self.ui.latest)

    def test_same_money_does_not_bridge_source_table_street_hand_or_replacement(self):
        for kwargs in [dict(source="other"), dict(room="other"),
                       dict(street="turn"), dict(hand="next")]:
            with self.subTest(boundary=kwargs):
                self.show(1)
                self.observe(**kwargs)
                self.assertEqual(self.base.row(4)[1:4], ("—","—","—"))
                self.assertIsNone(self.display.independent)
        self.show(1)
        self.ui.identities.changed_seats = {4}
        self.observe()
        self.assertEqual(self.base.row(4)[1:4], ("—","—","—"))
        self.assertEqual(self.base.row(9)[1:4], ("0","2415","无"))
        self.assertIsNone(self.display.independent)
