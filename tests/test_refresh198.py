"""A partial fast ledger must not paint unrelated seats as having moved chips."""
from copy import deepcopy
from unittest import TestCase

from poker_ai_pro.offline_review.control187 import localized198
from poker_ai_pro.offline_review.flicker186 import ALL_SEATS, BET_FIELDS, Visible
from tests import test_flicker186 as fixture, test_readouts186
from tests.test_flicker186 import signal


UNAVAILABLE = ("pot.total", "pot.collected", "status", *BET_FIELDS)


def missing(seq, previous=-1, **changes):
    return signal(seq, previous, **{
        "status":"missing", "reason":"money_missing",
        "changed":(*UNAVAILABLE, "seat.6.action","seat.7.action"),
        "regions":("pot.total","terminal","seat.8.bet","seat.6.action","seat.7.action"),
        **changes})


def notice(*events):
    return dict(revocations186=events, last_clear_seq=events[-1]["seq"])


class Refresh198(TestCase):
    def setUp(self):
        self.token = Visible(1,100_000_000,2_100_000_000,"compact",
                             ("desktop","T","hand","flop"),(True,)*9,3)

    def test_missing_and_followup_accumulate_only_actual_chip_regions(self):
        # FastScan reports all nine cells on initial loss (1096), then
        # changed=() with a new chip crop during the same gap (1111).
        first = missing(2)
        second = missing(3,2,changed=(),regions=("pot.total","terminal","board.count",
                                                "seat.3.bet","seat.2.action","seat.3.action"))
        before = deepcopy(first)
        self.assertEqual(self.token.affected(notice(first),1,250_000_000)[0],ALL_SEATS)
        self.assertEqual(localized198(self.token,notice(first),1,250_000_000),({8},False,True))
        self.assertEqual(localized198(self.token,notice(first,second),2,350_000_000),({3,8},True,True))
        self.assertEqual(first,before)
        self.assertEqual(self.token.until,2_100_000_000)

    def test_ledger_restoration_cannot_undo_a_pending_seat_or_real_collection(self):
        base = missing(2)
        label = missing(3,2,changed=("seat.2.action",),regions=("seat.2.action",))
        back = signal(4,3,changed=UNAVAILABLE,regions=("pot.total","seat.6.bet"))
        change = signal(5,4,changed=("seat.5.bet","pot.total"))
        batch = (base,label,back,change)
        mask = localized198(self.token,notice(*batch),1,600_000_000)
        self.assertEqual(mask,({5,6,8},False,True))
        collect = signal(6,5,changed=("pot.collected",))
        self.assertEqual(localized198(self.token,notice(*batch,collect),1,650_000_000)[0],ALL_SEATS)

    def test_no_localization_without_location_boundary_continuity_or_time(self):
        for args in (dict(regions=()),dict(regions=("seat.7.action",)),dict(changed=("unrecognized",))):
            with self.subTest(args=args):
                mask = localized198(self.token,notice(missing(2,**args)),1,250_000_000)
                self.assertEqual(mask[0],ALL_SEATS)
        for args in (dict(regions=("room","seat.1.bet")),dict(board_count=None),
                     dict(board_count=4),dict(changed=("board.count",)),dict(geometry="full"),
                     dict(reason="source_change"),dict(freeze92={"blocked":True}),
                     dict(freeze92={"gap":True}),dict(status="conflict",reason="money_conflict"),
                     dict(previous_clear_seq=2),dict(capture_ns=90_000_000)):
            with self.subTest(args=args):
                self.assertIsNone(localized198(self.token,notice(missing(2,**args)),1,250_000_000))
        self.assertIsNone(localized198(self.token,notice(missing(2)),1,self.token.until))

    def test_already_missing_fast_ledger_uses_only_current_render_deadline(self):
        base = fixture.Flicker186()
        base.setUp()
        self.addCleanup(base.doCleanups)
        ui = base.ui
        ui.enable187()
        display = ui._display187
        raw = dict(test_readouts186.frame(1),state_status="ok",status="ok",current=True,
                   boundary=("desktop",None,"hand","preflop"))
        capture = dict(seq=1,capture_ns=raw["capture_ns"],fast90=missing(1,board_count=0))
        ui.write(dict(table_readings=raw,status={}),capture=capture,deadline=raw["valid_until_ns"])
        second = missing(2,changed=(),board_count=0,regions=("pot.total","terminal","board.count",
                                                           "seat.3.bet","seat.2.action","seat.3.action"))
        self.assertEqual(display.mask198(notice(second),250_000_000),({3},True,True))
        self.assertIsNone(display.mask198(notice(second),raw["valid_until_ns"]))
        for args in (dict(money_conflict=True),dict(current=False),dict(state_status="hand_settled"),
                     dict(boundary=("desktop",None,"hand","turn")),dict(surface="lobby")):
            display.remember_direct(capture,dict(raw,**args))
            self.assertIsNone(display.token198)
        display.remember_direct(capture,raw)
        display.reset()
        self.assertIsNone(display.token198)

    def test_live_path_retires_advice_and_shades_only_seats_with_chip_motion(self):
        for partial in (False, True):
            with self.subTest(already_missing=partial):
                base = fixture.Flicker186()
                base.setUp()
                self.addCleanup(base.doCleanups)
                ui = base.ui
                ui.enable187()
                base.show(1)
                if partial:
                    payload = ui.latest
                    capture = dict(seq=1,capture_ns=100_000_000,fast90=missing(1))
                    ui.write(payload,capture=capture,deadline=2_100_000_000)
                    self.assertIsNone(ui._visible186)
                history = ui.readouts.history187
                before = base.row(9)[1:4]
                base.event(missing(2))
                self.assertIsNone(ui.latest)
                self.assertIsNone(ui.review_input)
                self.assertIsNone(ui.training_frame)
                self.assertIsNone(ui.g54_input)
                self.assertEqual({s for s,k in history.grey if k in ("stack","bet")},{8})
                self.assertEqual(base.row(9)[1:4],before)
                self.assertEqual(ui._display187.deadline,2_100_000_000)
                base.clock.return_value = 2_100_000_000
                ui._display187._expire(ui._display187.ticket)
                self.assertEqual(base.row(9)[1:4],("—","—","—"))
                base.doCleanups()
