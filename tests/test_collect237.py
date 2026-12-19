from unittest import TestCase
from poker_ai_pro.state import StateTracker
from poker_ai_pro.observation import Field
from poker_ai_pro.live_g54 import LivePrefix
from poker_ai_pro.offline_review.integrity87 import conservation
from poker_ai_pro.offline_review.decision_inputs import select_inputs
from tests.test_state86 import action


def frame(n, change=False, edits=None):
    o = action(n,False)
    values = {"identity.table_id":"111111"}
    if change:
        values.update({"board.1":"2s","board.2":"4d","board.3":"7s",
                       "hand.action_labels":(None,)*9})
        values.update({f"seat.{i}.bet":0 for i in range(1,10)})
    values.update(edits or {})
    o.fields.update({k:Field(v,.95) for k,v in values.items()})
    return o


def ready():
    t = StateTracker(require_table_id=False,game="classic-squid",ante=3,panel_folds=True)
    t.apply(frame(1))
    assert t.apply(frame(2)).status=="ok"
    return t


class Collection237(TestCase):
    def test_street_carry_bound_to_frame(self):
        t = ready()
        o = frame(3,edits={"pot.collected":None})
        s = t.apply(o)
        self.assertEqual(s.status,"ok")
        self.assertEqual(select_inputs(o,s).value("pot.collected"),27)
        self.assertEqual(conservation(o,s)["status"],"balanced")
        p = LivePrefix()
        p.capture(3,o,s)
        self.assertEqual(p.rows[-1]["collected"],27)
        self.assertIsNone(o.fields["pot.collected"].value)

    def test_only_confirmed_board_and_clean_street(self):
        t = ready()
        self.assertEqual(t.apply(frame(3,True)).status,"awaiting_confirmation")
        o = frame(4,True)
        s = t.apply(o)
        self.assertEqual((s.status,t.collected.get("flop")),("ok",42))
        self.assertEqual(conservation(o,s)["status"],"balanced")
        self.assertEqual(o.fields["pot.collected"].value,27)
        for edit in ({"seat.7.bet":None},{"seat.7.bet_candidate":3},
                     {"seat.1.stack":1182},{"pot.total":45},{"hand.side_pot":True}):
            t = ready()
            t.apply(frame(3,True))
            self.assertNotEqual(t.apply(frame(4,True,edit)).status,"ok",edit)

    def test_no_carry_over_gap_settlement_or_conflicting_base(self):
        for n,edit in [(7,{}),(3,{"identity.room_change":True}),
                       (3,{"hand.settlement_banner":True}),(3,{"pot.total":43})]:
            t = ready()
            s = t.apply(frame(n,edits={"pot.collected":None,**edit}))
            self.assertFalse(s.collected237)
            self.assertNotEqual(s.status,"ok")
        t = ready()
        s = t.apply(frame(3,edits={"pot.collected":30,"pot.total":45}))
        self.assertEqual(s.status,"amount_unconfirmed")
        self.assertEqual(t.collected["preflop"],27)
