"""Cross-version regression from original image crops to the action price."""
from pathlib import Path
from unittest import TestCase

import numpy as np

from poker_ai_pro.h5_831 import board_suit239, reconcile_wagers
from poker_ai_pro.observation import Field
from poker_ai_pro.offline_review.decision_inputs import select_inputs
from poker_ai_pro.offline_review.integrity87 import conservation
from poker_ai_pro.offline_review.review import visible_price
from poker_ai_pro.pot236 import covered_base
from poker_ai_pro.replay_evidence import _wager_candidates
from poker_ai_pro.stack238 import check
from poker_ai_pro.h5_stacks import stack_boxes
from poker_ai_pro.state import StateTracker
from tests.test_collect237 import frame


HERE = Path(__file__).parent


def stakes(name, seats):
    with np.load(HERE / name) as data:
        return [_wager_candidates(data[s], True) for s in seats]


class Readiness240(TestCase):
    def tracker(self):
        return StateTracker(require_table_id=False, panel_folds=True, game="classic-squid", ante=3)

    def test_reconciled_price_and_wrong_player(self):
        pair = stakes("wagers234.npz", ["5-1197-5", "5-1197-6"])
        paid = reconcile_wagers(108, 27, [{6},{3},{0},{0},*pair,{0},{6},{0}])
        self.assertEqual(paid[4:6], (60,6))
        for button in (None, 0, 999):
            t = self.tracker()
            for n in (1,2,3):
                # Equal grand total, but the final row wrongly transfers
                # six chips between seats without any stack movements.
                wagers = paid if n<3 else (*paid[:4],66,0,*paid[6:])
                edits = {f"seat.{i}.bet":b for i,b in enumerate(wagers,1)}
                edits.update({"hero.call_cost":button, "table_id":"123456",
                              "pot.total":108, "hand.action_labels":(None,)*9})
                o = frame(n,edits=edits)
                s = t.apply(o)
                if n==2:
                    self.assertEqual(s.status,"ok")
                    price,_ = visible_price(o,select_inputs(o,s),1)
                    self.assertEqual(dict(price)["call_cost"],54)
                    self.assertEqual(conservation(o,s)["status"],"balanced")
            self.assertEqual(s.status,"amount_unconfirmed")
            self.assertIsNone(s.contributions)
            self.assertEqual(conservation(o,s)["status"],"conflict")

    def test_partial_base_and_cost_capped_by_hero(self):
        rows = stakes("stakes235.npz",[f"5-3673-{i}" for i in range(1,10)])
        with np.load(HERE/"pot236.npz") as data:
            base,paid = covered_base(data["5-3673-0"],1257,rows)
        self.assertEqual((base,paid[0],paid[7],paid[8]),(249,168,672,168))
        for stack,due in ((1200,504),(203,203)):
            t = self.tracker()
            edits = {f"seat.{i}.bet":b for i,b in enumerate(paid,1)}
            edits.update({"hero.call_cost":0,"pot.total":1257,"pot.collected":base,
                          "table_id":"123456","seat.1.stack":stack})
            for n in (1,2):
                o = frame(n,True,edits)
                s = t.apply(o)
            self.assertEqual(s.status,"ok")
            price,_ = visible_price(o,select_inputs(o,s),1)
            self.assertEqual(dict(price)["call_cost"],due)

    def test_change_of_street_cannot_revive_bad_stack_or_switch_suit(self):
        t = self.tracker()
        for n in (1,2):
            t.apply(frame(n))
        with np.load(HERE/"suits239.npz") as data:
            last = "A"+board_suit239(data["19-198"])
        self.assertEqual(last,"Ad")
        for n in (3,4):
            o = frame(n,True,{"board.3":last, "hero.call_cost":74})
            s = t.apply(o)
        self.assertEqual(s.collected237[1],42)
        self.assertEqual(s.contributions,(0,)*9)
        self.assertEqual(conservation(o,s)["status"],"balanced")
        o = frame(5,True,{"board.3":"Ah", "pot.collected":42})
        x,y,r,b = stack_boxes("compact")[4]
        canvas = np.zeros((984,556,3),np.uint8)
        with np.load(HERE/"edges238.npz") as data:
            canvas[y-3:b+3,x:r]=data["1-1088-5"]
        for suffix in ("","_candidate","_supplement"):
            o.fields["seat.5.stack"+suffix]=Field(247,.95)
        check(canvas,"compact",o.fields)
        for suffix in ("","_candidate","_supplement"):
            self.assertIsNone(o.fields["seat.5.stack"+suffix].value)
        self.assertEqual(t.apply(o).status,"board_conflict")
