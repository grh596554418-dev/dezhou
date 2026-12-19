"""Live panel scope: keep dead money, ignore subsequent plate noise."""
from unittest import TestCase
from pathlib import Path
from tempfile import TemporaryDirectory

from poker_ai_pro.observation import Field
from poker_ai_pro.offline_review.integrity87 import conservation
from poker_ai_pro.state import StateTracker
from tests.test_state86 import action


def frame(n, *, label=None, confidence=.96, seat=3, stack=1256, bet=6, occupied=True):
    o = action(n)
    labels = [None]*9
    labels[seat-1] = label
    o.fields.update({"hand.action_labels":Field(tuple(labels),confidence),
                     "seat.3.occupied":Field(occupied,.95),
                     "seat.3.stack":Field(stack,.95),"seat.3.bet":Field(bet,.95),
                     "seat.7.stack":Field(75,.95),"seat.7.bet":Field(12,.95),
                     "hero.call_cost":Field(12,.95),"pot.total":Field(54,.95)})
    return o


class Money217(TestCase):
    def setUp(self):
        self.t = StateTracker(require_table_id=False,game="classic-squid",ante=3,panel_folds=True)
        self.t.apply(action(1))
        s = self.t.apply(action(2))
        self.assertEqual(s.folded217,(2,4))
        self.assertEqual(self.t.apply(frame(3,label="raise",seat=7)).status,"ok")

    def fold(self):
        s = self.t.apply(frame(4,label="fold"))
        self.assertEqual(s.status,"ok")
        self.assertIn(3,s.folded217)
        self.assertEqual(self.t.fold_amounts217[3][1],6)

    def test_only_current_ready_route_can_supply_a_missing_fold(self):
        from poker_ai_pro.live_g54 import LiveG54, LivePrefix
        from poker_ai_pro.offline_review.readouts import HandPositions, table_readings
        t = StateTracker(require_table_id=False,game="classic-squid",ante=3,panel_folds=True)
        prefix, positions = LivePrefix(), HandPositions(3)
        for i, obs in enumerate((action(125,False),action(126)),125):
            s = t.apply(obs)
            prefix.capture(i,obs,s)
            seats = positions.update(table_readings(obs,s))
        with TemporaryDirectory() as folder:
            live = LiveG54(Path(folder)/"unused","3/6","classic-squid")
            record = live.evaluate(s,tracker=t,route=prefix.actions(s,seats),positions=seats,
                                   identities=(),source="a"*64,frame=126,scope="desktop",
                                   observation=obs,log_path=Path(folder)/"test.jsonl")
        t.fold_amounts217.clear()  # Only route evidence is available to the next frame.
        self.assertFalse(t.accept_folds217(s,dict(record,legal_actions=[])))
        self.assertFalse(t.accept_folds217(s,dict(record,input_snapshot_hash="wrong")))
        self.assertFalse(t.fold_amounts217)
        self.assertTrue(t.accept_folds217(s,record))
        self.assertEqual(set(t.fold_amounts217),{2,4})
        next_frame = action(127)
        next_frame.fields["seat.2.bet"] = Field(999,.95)
        self.assertEqual(t.apply(next_frame).status,"ok")
        self.assertFalse(t.accept_folds217(s,record))

    def test_keep_paid_amount_visible_evidence_and_ignore_noise(self):
        self.fold()
        for i,(bet,stack,occupied) in enumerate(((None,None,True),(888,4321,True),
                                                (0,None,False),(100,1,None)),5):
            o = frame(i,stack=stack,bet=bet,occupied=occupied)
            s = self.t.apply(o)
            self.assertEqual(s.status,"ok")
            self.assertEqual(s.pot,54)
            self.assertEqual(s.stacks[2],stack)
            self.assertEqual(s.contributions[2],6)
            row = conservation(o,s)
            self.assertEqual(row["status"],"balanced")
            self.assertEqual(row["visible_wagers"][2],bet)
            self.assertEqual(row["wagers"][2],6)
            self.assertEqual(self.t.street_wagers["preflop",3].amount,6)

    def test_next_street_does_not_double_count(self):
        self.fold()
        for n in (5,6):
            o = frame(n,occupied=False,stack=None)
            for i,card in enumerate(("2s","4h","Ac"),1):
                o.fields[f"board.{i}"] = Field(card,.9)
            for i in range(1,10):
                o.fields[f"seat.{i}.bet"] = Field(999 if i==3 else 0,.9)
            o.fields["pot.collected"] = Field(54,.95)
            o.fields["hero.call_cost"] = Field(0,.95)
            s = self.t.apply(o)
        self.assertEqual((s.street,s.status,s.contributions[2]),("flop","ok",0))
        self.assertEqual(self.t.balanced["preflop"][0][2],6)
        self.assertEqual(conservation(o,s)["status"],"balanced")

    def test_true_pot_conflict_remains_blocked(self):
        self.fold()
        o = frame(5,bet=10,stack=1252)
        o.fields["pot.total"] = Field(58,.98)
        s = self.t.apply(o)
        self.assertEqual(s.status,"amount_unconfirmed")
        self.assertEqual(conservation(o,s)["status"],"conflict")

    def test_folded_departure_does_not_disable_live_checks(self):
        self.fold()
        o = frame(5,occupied=False,bet=999)
        o.fields["seat.7.stack"] = Field(900,.98)
        self.assertIn("7",self.t.apply(o).money_conflict)

    def test_unconfirmed_label_or_zero_stack_is_not_a_fold(self):
        self.assertNotIn(3,self.t.apply(frame(4,label="fold",confidence=.5)).folded217)
        self.assertEqual(self.t.apply(frame(5,stack=654)).status,"amount_unconfirmed")
        o = frame(6,label="call",stack=0,bet=1262)
        o.fields["pot.total"] = Field(1310,.95)
        o.fields["hero.call_cost"] = Field(1185,.95)
        self.assertEqual(self.t.apply(o).status,"ok")
        self.assertIn(3,self.t.all_in217)
        later = frame(7,label="fold",stack=None,bet=1262)
        later.fields["pot.total"] = Field(1310,.95)
        later.fields["hero.call_cost"] = Field(1185,.95)
        self.assertNotIn(3,self.t.apply(later).folded217)

    def test_restart_drops_previous_fold(self):
        self.fold()
        self.t.invalidate("new_capture")
        self.t.apply(action(5))
        s = self.t.apply(action(6))
        self.assertNotIn(3,s.folded217)
        o = action(7)
        o.fields["seat.3.stack"] = Field(500,.9)
        self.assertEqual(self.t.apply(o).status,"amount_unconfirmed")
