from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from poker_ai_pro.live_g54 import LiveG54, LivePrefix
from poker_ai_pro.observation import Field
from poker_ai_pro.offline_review.readouts import HandPositions, table_readings
from poker_ai_pro.state import StateTracker
from tests.test_state86 import action
from tests.test_squid86 import view


def obs(n, board=(), hidden=(), **fields):
    o=action(n)
    if board:
        fields.update({f"board.{s}":c for s,c in enumerate(board,1)})
        fields.update({f"seat.{s}.bet":0 for s in range(1,10)})
        fields["pot.collected"]=42
        fields["hero.call_cost"]=0
    for k,v in fields.items():
        o.fields[k]=Field(v,.95)
    for k in hidden:
        o.fields[k]=Field()
    return o


class Lock219(TestCase):
    def setUp(self):
        self.t = StateTracker(require_table_id=False,panel_folds=True,game="classic-squid",ante=3)
        for i in (1,2):
            self.state=self.t.apply(obs(i))

    def test_hero_dealer_and_original_frame_unchanged(self):
        for i in range(3,17):
            o=obs(i,hidden=("hero.1","hero.2","dealer"))
            raw=deepcopy(o.fields)
            s=self.t.apply(o)
            self.assertEqual(s.hero_cards,("Qc","Kh"))
            self.assertEqual(s.dealer,7)
            self.assertEqual(s.hand_id,self.state.hand_id)
            self.assertEqual(set(s.locked219),{"dealer","hero.1","hero.2"})
            self.assertEqual(set(dict(s.sources219).values()),{"frame-2"})
            self.assertEqual(raw,o.fields)

    def test_flop_then_append_turn_and_river(self):
        board=("As","Qd","7h","8s","Ac")
        for size in (3,4,5):
            hide=("hero.1","dealer")+tuple(f"board.{i}" for i in range(1,size) if size>3)
            for n in (2*size-3,2*size-2):
                s=self.t.apply(obs(n,board[:size],hide))
            self.assertEqual(s.visible_cards,board[:size])
            self.assertEqual(s.hero_cards,("Qc","Kh"))
            self.assertEqual(s.hand_id,self.state.hand_id)
        self.assertEqual(dict(s.sources219)["board.4"],"frame-6")

    def test_new_unseen_slots_never_synthesized(self):
        self.assertIsNone(self.t.apply(obs(3,hidden=("board.1",))).hand_id)
        self.assertIsNone(self.t.apply(obs(4,("As","Qd","7h"),("board.3",))).hand_id)

    def test_no_false_reuse_after_discontinuity(self):
        for changed in ({"hero.1":False},{"identity.room_change":True},{"hero.card_backs":True,"hero.1":None},
                        {"hand.settlement_banner":True},{"hero.1":"As"},{"table_id":"different"},
                        {"hand.external_transfers":True},{"dealer":2},{"pot.total":36}):
            self.setUp()
            self.t.apply(obs(3,**changed))
            s=self.t.apply(obs(4,hidden=("hero.1","hero.2")))
            self.assertIsNone(s.hero_cards,changed)
        self.setUp()
        self.assertIsNone(self.t.apply(obs(9,hidden=("hero.1",))).hero_cards)
        self.setUp()
        self.assertIsNone(self.t.apply(replace(obs(3,hidden=("hero.1",)),source_id="new")).hero_cards)

    def test_duplicate_and_conflict_cannot_seed(self):
        for board in (("Ac","Ac","Jh"),("Qc","Js","8h")):
            self.setUp()
            self.assertEqual(self.t.apply(obs(3,board,("hero.1",))).status,"card_conflict")
        self.setUp()
        o=obs(3)
        o.fields["hero.1"]=Field(reason="duplicate_card")
        self.assertIsNone(self.t.apply(o).hero_cards)

    def test_table_rules_carried_and_conflict_is_never_masked(self):
        t=StateTracker(require_table_id=False,panel_folds=True,game="classic-squid",ante=3)
        for n in (1,2):
            t.apply(view(n,button=7,room=None))
        self.assertEqual(t.rules139["status"],"matched")
        t.apply(obs(3))
        self.assertEqual(t.rules139["source219"],"frame-2")
        self.assertTrue(t.rules139["carried219"])
        self.assertEqual(t.apply(view(4,button=7,room=None,ante=2)).status,"table_rules_conflict")

    def test_decision_audit_keeps_both_raw_and_source(self):
        p=LivePrefix()
        seats=HandPositions(3)
        for i in (3,4):
            o=obs(i,hidden=("hero.1",))
            s=self.t.apply(o)
            p.capture(i,o,s)
            positions=seats.update(table_readings(o,s))
        with TemporaryDirectory() as folder:
            engine=LiveG54(Path(folder)/"unused","3/6","classic-squid")
            result=engine.evaluate(s,tracker=self.t,route=p.actions(s,positions),positions=positions,
                                   identities=(),source="a"*64,frame=4,log_path=Path(folder)/"log",observation=o)
        row=result["input_snapshot"]["replay"]["locks219"]["hero.1"]
        self.assertEqual(row["source_frame"],"frame-2")
        self.assertIsNone(row["raw"]["value"])
